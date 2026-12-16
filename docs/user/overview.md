# What Symmetrix-XL Does

Symmetrix-XL is a package for functions equivariant under translation, rotation,
inversion, and exchange of particles. It provides compact MACE, MACELES, and
MACEField inference through a Python frontend, an ASE calculator, Kokkos CPU/GPU
backends, and LAMMPS pair styles where the selected model family supports them.

The package is split into a stable Python frontend and a native execution
backend. The default installation includes the CPU/OpenMP backend. Additional
CUDA and HIP backends are installed separately for a specific GPU architecture
and are selected at process startup. This lets the same Python-facing API be
used on a host CPU, an NVIDIA GPU, or an AMD GPU without mixing incompatible
native extensions.

The frontend provides the Python API, ASE calculator, model conversion, and CLI;
the backend provides the native graph and model evaluation kernels. When a
matching wheel is available, a pre-compiled pip package avoids the local
C++/Kokkos/CUDA or HIP toolchain and supplies a tested architecture-specific
extension. Source builds remain available for unsupported targets and backend
development.

## What It Computes

For ordinary MACE models, Symmetrix-XL evaluates total energy, per-atom energies,
forces, and stress. MACEField models extend this interface with polarization
and supported analytical field-response properties. Multi-head model files can
retain every prediction head, and `SymmetrixEnsemble` can evaluate compatible
models together and report member values, means, and population variances.

MACE Polar is a separate native family evaluator that shares the non-public
MACE backbone engine but owns its complete electrostatic forward and reverse
transaction. One solver-neutral JSON evaluates fully non-periodic systems in
real space and periodic systems with direct reciprocal electrostatics. The ASE
layer is a thin adapter; the compact C++ consumer and the one-rank,
complete-system `symmetrix/mace/polar/kk` LAMMPS style call the same native
evaluator. PME and distributed Polar LAMMPS are not yet implemented.

MACELES models combine the MACE backbone and fitted LES stage in one model.
Every call evaluates the complete model and publishes `les_energy`,
`mace_les_energy`, and `latent_charges` alongside the standard energy, force,
and stress results. D2 and D3 remain independently configured additive
corrections.

### v0.2.0 support contract

The public contract separates implementation availability, artifact availability,
runtime qualification, wheel inclusion, and published support. HIP, multi-GPU,
and LAMMPS/MPI are unsupported where not stated below; repaired-wheel inclusion
remains an open gate. Ordinary MACE HIP does not imply Polar HIP support.

Released Polar-M CPU/CUDA FP32/FP64 remains qualified. Polar S/M/L HIP
`gfx1151` source-build/runtime evidence covers FP32/FP64 direct execution on
single-GPU molecule, slab, and bulk energy/forces/stress. HIP wheels,
other HIP architectures, multi-GPU/distributed execution, PME publication,
and distributed Polar LAMMPS remain outside this support contract.

MACELES is implemented for one fully periodic or nonperiodic ASE structure on
CPU/OpenMP, CUDA, and HIP in FP32/FP64. The checkpoint-free qualification
packet passed on CPU/OpenMP and HIP `gfx1151` for FP32/FP64 direct execution,
periodic and nonperiodic structures, and energy, forces, stress, and
latent charges. Mixed periodicity, batches, fixed workspace, alchemical
mixing, Metal, multi-GPU/distributed execution, and LAMMPS are excluded. HIP
remains experimental and source-build/runtime only; HIP wheels and other HIP
architectures are outside the v0.2.0 contract.

Compatible format-version-2 MACE and MACEField JSON can be used from Python/ASE
or from the `pair_symmetrix` LAMMPS integration. Two-interaction direct LAMMPS
runs consume a prepared JIT artifact; LAMMPS does not invoke the runtime
compiler during a simulation. Compiler-free and single-layer paths do not
require an R1 artifact.

## Demonstrated Scale

The paper's FP32 single-GPU LAMMPS capacity benchmark uses the MACE-OMAT-0
medium checkpoint on cubic SrTiO3, with a 6.0 A model cutoff and a 0.5 A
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

The first-class performance path is streamed-edge `direct` execution. For
Kokkos evaluation, the default `capacity` profile estimates device memory and
chooses the fastest qualified plan that fits. A matching runtime-specialized
R1 artifact is required for two-interaction direct execution. Admitted
single-layer models have no R1 stage and use built-in direct execution. Their
capacity plans may still compile or load specialized M0/R0 operator modules.
Incompatibilities fail clearly rather than silently changing algorithms.

Model evaluation defaults to FP32. This is the primary performance and
capacity mode on CPU and GPU backends. Request `dtype="float64"` explicitly
when a calculation requires higher numerical precision; JIT artifacts are
precision-specific.

mace-torch is the reference implementation and comparison path. Symmetrix
serves only the prepared direct route; incompatibilities fail clearly rather
than silently changing algorithms or falling back to another implementation.

## What Is Installed

Installing the Python package provides the frontend and CPU backend. Converting
a PyTorch checkpoint to compact JSON is a separate optional workflow that uses
`mace-torch`; once JSON has been created, normal inference and LAMMPS execution
do not require the converter package. See {doc}`models` for conversion and
{doc}`installation` for backend setup.
