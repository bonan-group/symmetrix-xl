# What Symmetrix-XL Does

Symmetrix-XL is a package for functions equivariant under translation, rotation,
inversion, and exchange of particles. It provides compact inference for standard
MACE (MH-0), MACE-MH-1 (`MACE_Nonlinear`), MACEField, MACELES, and MACE-POLAR-1
(`MACE_Polar`) through a Python frontend, an ASE calculator, Kokkos CPU/GPU
backends, Apple Metal, and LAMMPS pair styles where the selected model family
supports them.

The package is split into a stable Python frontend and a native execution
backend. The default installation includes the CPU/OpenMP backend. Additional
CUDA and HIP backends are installed separately for a specific GPU architecture
and are selected at process startup. This lets the same Python-facing API be
used on a host CPU, an NVIDIA GPU, or an AMD GPU without mixing incompatible
native extensions.

The frontend provides the Python API, ASE calculator, multi-structure batch
evaluation, model conversion, and CLI; the backend provides the native graph
and model evaluation kernels. When a matching wheel is available, a
pre-compiled pip package avoids the local C++/Kokkos/CUDA or HIP toolchain and
supplies a tested architecture-specific extension. Source builds remain
available for custom targets and backend development.

## What It Computes

- **Standard MACE (MH-0)**: total energy, per-atom energies, forces, and
  stress. Multi-head model files retain every prediction head,
  `SymmetrixEnsemble` evaluates committees and reports means and population
  variances, `alchemical=` enables training-free alchemical message mixing, and
  `DirectMACEEnergyTrainer` supports staged E/F/S fine-tuning.
- **MACE-MH-1 (`MACE_Nonlinear`)**: nonlinear conditioned-message foundation
  models with energy, per-atom energies, forces, and stress on both
  whole-module and staged routes.
- **MACEField**: extends MACE with polarization and qualified analytical
  field-response properties (Born effective charges and polarizability), along
  with `FieldAwareCalculator` and `FieldContributionCalculator`.
- **MACE-POLAR-1 (`MACE_Polar`)**: polarisable electrostatics built on the
  shared neutral backbone engine with its own native electrostatic transaction.
  One solver-neutral JSON evaluates non-periodic systems in real space and
  periodic systems with direct reciprocal electrostatics. Fully periodic
  systems can use PME with FFTW on OpenMP, cuFFT on CUDA, or hipFFT on HIP
  (`gfx1151` source builds). The ASE calculator and the
  `symmetrix/mace/polar/kk` LAMMPS style share the native evaluator. For
  multiple MPI ranks, select explicit PME on OpenMP or CUDA in {doc}`lammps_md`.
- **MACELES**: combines the two-interaction MACE backbone and fitted scalar
  monopole LES stage in one model, publishing `les_energy`, `mace_les_energy`,
  and `latent_charges` alongside energy, forces, and stress, with automatic
  periodic PME switchover (`les_electrostatics="auto"`) when an FFT provider is
  compiled in.
- **Native additive corrections**: `D2Correction`, `D3Correction`, and
  reciprocal `FourierD3Correction` run natively alongside ASE calculators (and
  native two-body `dispersion d3` is also available in `pair_symmetrix`).
- **Batched evaluation, small-cell MD, and high-throughput relaxation**:
  `Symmetrix.evaluate_batch`, `JoinedBatchEvaluator`, `SimulationBatch`, and
  `symmetrix.torchsim` (`TorchSimModel` and in-flight `relax`) drive multiple
  independent structures across all five model families on admitted
  whole-module and staged routes, alongside AtomBatch integration (see
  {doc}`batch_md` and {doc}`batch_relaxation`).

### Model and backend coverage

See the generated {doc}`/reference/execution_support_matrix` for exact model,
backend, precision, batching, and LAMMPS support boundaries, and
{doc}`/reference/build_frontend` for the artifacts shipped in release wheels.

In summary:

- **Format-4 compact JSON**: `symmetrix_extract_mace` writes format version 4
  across all compact model families (earlier format-3 MH-1/Polar exports
  remain accepted on read). Once exported, JSON evaluation and LAMMPS
  execution do not require PyTorch.
- **MACE-POLAR-1**: CPU and CUDA FP32/FP64 are qualified for released Polar-M,
  and HIP `gfx1151` source builds cover Polar S/M/L FP32/FP64 direct
  execution. Polar S, M, and L support staged execution in ASE and LAMMPS.
  Distributed Polar PME requires OpenMP or CUDA with an FFT provider.
- **MACELES**: supports fully periodic or non-periodic ASE structures and
  multi-structure batches on CPU/OpenMP, CUDA, and HIP `gfx1151` in FP32/FP64
  (whole-module) and FP32 (staged). Mixed periodicity, fixed workspace,
  alchemical mixing, Metal, distributed execution, and LAMMPS remain excluded.
- **LAMMPS**: `pair_symmetrix` supports whole-module and staged execution for
  MH-0, MH-1, and Polar S, M, and L; see {doc}`lammps`.

## Demonstrated Scale

The paper's FP32 single-GPU LAMMPS capacity benchmark uses the MACE-OMAT-0
medium checkpoint on cubic SrTiO₃, with a 6.0 Å model cutoff and a 0.5 Å
neighbor-list skin:

| Execution | A100 80 GB atoms | RTX 5090 32 GB atoms |
|---|---:|---:|
| ML-IAP + cuEquivariance | 24,565 | 8,640 |
| Symmetrix-XL standard streaming | 1,250,235 | 486,680 |
| Symmetrix-XL tiled streaming | 11,240,455 | 4,152,920 |

Tiled streaming is an explicitly enabled capacity mode; standard streaming
remains the default. These are capacity-boundary probes under the stated
protocol, not general capacity guarantees or sustained 20-step MD results. On
64 A800 GPUs, tiled streaming weak-scaled to 703.04 million atoms at 93.81%
efficiency.

## Demonstrated Speed

![Symmetrix-XL and upstream Symmetrix throughput in million atom-steps per second on RTX 5090 and A100](../figures/symmetrix-xl-release-performance.png)

The release series uses MACE-OMAT-0 medium in FP32 on 40,000 cubic SrTiO₃
atoms. Points show median throughput over ten complete ASE calls for energy,
forces, and stress after warm-up. Symmetrix-XL uses a 6.0 Å model cutoff and a
0.5 Å neighbor skin.

On December 16, 2026, Symmetrix-XL v0.3.0 staged (build `ea530d31`)
reached 2.225 million atom-steps/s on the RTX 5090 and 0.894 on the A100.
Upstream Symmetrix v0.3.0 reached 1.437 and 0.867, respectively, using its
`MACEFoundation` ASE calculator. The upstream builds omitted the NequIP target
and retained the MACE foundation target. [Upstream release](https://github.com/wcwitt/symmetrix/releases/tag/v0.3.0)

The published `mace-torch` + cuEquivariance reference is 0.0390 million
atom-steps/s for a separate 5,000-atom RTX 5090 benchmark. That baseline
builds the exact 6.0 Å graph as part of the complete ASE call.
[Fu et al., Fig. 2a](https://arxiv.org/html/2610.01036v1#S7.F2)

## How Execution Is Chosen

Symmetrix-XL provides two native execution pipelines:

- **`execution_pipeline="whole-module"` (default)**: runs streamed-edge
  `direct` execution with capacity-aware planning (`execution_profile="capacity"`
  or `"speed"`). Two-interaction models require a contract-matched R1 (or MH-1)
  artifact; admitted single-layer models use built-in direct execution with
  optional specialized M0/R0 operators.
- **`execution_pipeline="staged"` (opt-in)**: compiles and caches independent
  per-stage artifacts keyed by the semantic generated source (9 stages for
  two-layer MH-0, 5 for admitted single-layer MH-0, 9, 17, or 25 for MH-1
  backbones with one, two, or three interactions, including Polar S/M/L). This is the fastest route shown in the v0.3.0 benchmarks above; see
  {doc}`execution`.

Model evaluation defaults to FP32, which is the primary performance and
capacity mode on CPU and GPU backends. Request `dtype="float64"` explicitly
when higher numerical precision is required; JIT artifacts are
precision-specific.

`mace-torch` is the reference implementation and comparison path. Symmetrix-XL
fails clearly on incompatible models or missing artifacts rather than silently
falling back to a slower algorithm.

## What Is Installed

Installing `symmetrix-xl` provides the Python frontend and CPU/OpenMP backend;
GPU add-on wheels install alongside it. Converting a PyTorch checkpoint to
compact JSON is an optional workflow (`symmetrix-xl[mace]`); once JSON has been
created, normal inference and LAMMPS execution do not require PyTorch. See
{doc}`models` for conversion and {doc}`installation` for backend setup.
