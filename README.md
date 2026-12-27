# Symmetrix-XL

[![CI](https://github.com/bonan-group/symmetrix-xl/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/bonan-group/symmetrix-xl/actions/workflows/ci.yaml?query=branch%3Amain)
[![Documentation](https://github.com/bonan-group/symmetrix-xl/actions/workflows/docs-pages.yaml/badge.svg)](https://bonan-group.github.io/symmetrix-xl/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.01036-b31b1b.svg)](https://arxiv.org/abs/2610.01036)

Symmetrix-XL runs equivariant MACE atomistic foundation models at large scale
and low latency on CPUs and GPUs—supporting **standard MACE (MH-0)**,
**MACE-MH-1 (`MACE_Nonlinear`)**, **MACE-POLAR-1 (`MACE_Polar` S/M/L)**,
**MACEField**, and **MACELES** through Python/ASE, batched **TorchSim** and
**AtomBatch** workflows, and single- or multi-GPU **LAMMPS** (`pair_symmetrix`).
Install the Python package as `symmetrix-xl` and import it as `symmetrix`.

## Feature matrix

| Model family (`model_type`) | Outputs & physics | Execution routes | `tile-v4` $O(B)$ streaming | Batched (ASE / TorchSim / AtomBatch) | LAMMPS (`pair_symmetrix`) | Multi-GPU MPI LAMMPS |
|---|---|---|---|---|---|---|
| **Standard MACE / MH-0** (`MACE`, 1L & 2L) | Energy, atomic energies, forces, stress; multi-head, committees, alchemical mixing, staged E/F/S fine-tuning | Whole-module `direct` (default), `staged` (FP32 & FP64), `deterministic` | Yes (ASE & LAMMPS, incl. 2L alchemical) | Yes (incl. native DLPack GPU/CPU bridge for staged FP32) | `symmetrix/mace[/float32]/kk` (whole-module, staged, native D3) | Yes (`H1` exchange, `tile-v3`, and zero-`H1` `tile-v4`) |
| **MACE-MH-1** (`MACE_Nonlinear`, 1L–3L) | Energy, atomic energies, forces, stress; nonlinear conditioned messages | Whole-module plugin (default), `staged` (9/17/25 stages, FP32 & FP64) | Yes (ASE & LAMMPS) | Yes (whole-module & staged via host bridge) | `symmetrix/mace[/float32]/kk` (whole-module & staged) | Yes (NCCL / GPU-aware MPI halo exchange & zero-halo `tile-v4`) |
| **MACE-POLAR-1** (`MACE_Polar`, S/M/L) | Energy, forces, stress, total dipole; real-space, direct-reciprocal & PME electrostatics (`total_charge`, `total_spin`, `fermi_level`, `electric_field`) | Whole-model direct (default), `staged` MH-1 backbone (FP32 & FP64) | Yes (barrier-partitioned, ASE & LAMMPS) | Yes (incl. grouped PME up to 4 cells/FFT batch) | `symmetrix/mace/polar[/float32]/kk` (whole-model & staged) | Yes (distributed PME on OpenMP/CUDA via NCCL / GPU-aware MPI; optional `tile-v4`) |
| **MACEField** (`MACEField`, 2L) | Energy, atomic energies, forces, stress, polarization, Born effective charges (`becs`), polarizability; `FieldAwareCalculator` | Whole-module `direct` (default), `staged` (FP32, incl. 2L alchemical v4) | Yes (in-tile 6-field response diffs, ASE & LAMMPS) | Yes (whole-module & staged; no second-order responses in batch) | `symmetrix/mace[/float32]/kk` (`electric_field Ex Ey Ez`) | Yes (under `tile_mode tile-v4`) |
| **MACELES** (`MACELES`, 2L) | Standard MACE + `les_energy`, `mace_les_energy`, `latent_charges`; explicit reciprocal & automatic PME switchover | Whole-module `direct` (FP32/FP64), `staged` (FP32) | Yes (barrier-partitioned, ASE) | Yes (whole-module & staged) | Unsupported (ASE only) | Unsupported (ASE only) |

Additional cross-family capabilities:

- **Native additive dispersion**: `D2Correction`, `D3Correction` (`zero`/`bj`/`zerom`/`bjm`), and reciprocal `FourierD3Correction` (FFTW / cuFFT / hipFFT) in ASE, plus native two-body `dispersion d3` in `pair_symmetrix/mace`.
- **Checkpoints & conversion**: Export `mace-torch` and **Metatrain** (`.ckpt` and metatomic `.pt`) checkpoints to format-4 compact JSON once; normal inference and LAMMPS runs require no PyTorch.

## Backend and interface support levels

See the generated [Execution Support Matrix](docs/reference/execution_support_matrix.md) for the exact release-facing capability contract and qualification scope.

| Backend / platform | Support level | Distribution | Qualified scope | Known limits |
|---|---|---|---|---|
| **Linux x86-64 CPU (OpenMP)** | **Qualified** | PyPI wheels (`x86-64-v3`) & source builds | All 5 families (FP32/FP64 whole-module; staged FP32 for all 5, FP64 for MH-0/MH-1/Polar), `tile-v4`, D2/D3/FourierD3 (FFTW), batched ASE/TorchSim/AtomBatch, LAMMPS + MPI | Portable wheels require AVX2/FMA (`x86-64-v3`); use `--cpu-target native` for local builds |
| **NVIDIA CUDA (`sm_80`, `sm_120`, other `sm_<arch>`)** | **Qualified** (`sm_80`, `sm_120` reference) | Architecture-specific wheels (`cuda12-sm80`, `cuda13-sm120`, ...) & source builds | All 5 families, `tile-v4` with Kokkos device spatial search & multi-tile Verlet cache, D2/D3/FourierD3 (`cuFFT`), TorchSim native DLPack GPU bridge, AtomBatch, multi-GPU MPI LAMMPS (NCCL / GPU-aware MPI / host-staged MPI, Polar distributed PME) | Other `sm_<arch>` targets derive stage code from the loaded device (separate qualification gate); 4 MPI ranks sharing 1 GPU unqualified |
| **AMD ROCm / HIP (`gfx1151`)** | **Source-build qualified** | Source builds only (`hipcc`, Kokkos Serial) | Staged & whole-module MH-0 (`MACE`, `MACEField`, `MACELES`), staged MH-1 (legacy L0), Polar S/M/L (single-device + `hipFFT` PME), `tile-v4`, FourierD3 (`hipFFT`), single-GPU LAMMPS | Excludes prebuilt wheels, other `gfx` targets, FP64 staged MH-0, and multi-rank HIP MPI |
| **Apple Silicon (Metal)** | **Qualified (narrow scope)** | Source builds on macOS | Whole-module FP32 two-layer standard `MACE` in ASE | No staged pipeline, MH-1, Polar, MACEField, MACELES, or LAMMPS |

| Interface | Common usage guide | Target workload |
|---|---|---|
| **ASE MD** | [Molecular Dynamics with ASE](docs/user/ase_md.md) | Single-trajectory NVE, NVT (`Langevin`, `Bussi`), NPT (`IsotropicMTKNPT`, `MelchionnaNPT`), single-GPU `tile-v4` large cells, and experimental [same-host multi-GPU ASE](docs/user/ase_md.md#one-ase-trajectory-on-multiple-gpus-on-the-same-host) on HIP with RCCL |
| **LAMMPS MD & Multi-Rank MPI** | [LAMMPS MD and Multi-Rank MPI](docs/user/lammps_md.md) | Production MD and multi-GPU / multi-node MPI (`mpi_message_passing`, `tile-v4`, MH-1 halo exchange, Polar distributed PME, `SYMMETRIX_MPI_TRANSPORT`) |
| **Batched Small-Cell MD** | [Batched Small-Cell MD with TorchSim and AtomBatch](docs/user/batch_md.md) | Many independent small periodic cells run simultaneously (TorchSim GPU/CPU NVE & NVT with native DLPack bridge; AtomBatch NVE, NVT & variable-cell NPT) |
| **High-Throughput Geometry Optimization** | [High-Throughput Geometry Optimization](docs/user/batch_relaxation.md) | Screening, defect libraries, and AIRSS with TorchSim in-flight FIRE (fixed cells, `--max-active`/`--max-atoms`) or AtomBatch (`ab.relax`, fixed & variable cells via `FrechetCellFilter`) |
| **Low-Level Batch APIs** | [Batch Evaluation and Molecular Dynamics](docs/user/batch_evaluation.md) | `Symmetrix.evaluate_batch`, `JoinedBatchEvaluator`, and `SimulationBatch` |

## Demonstrated speed

### GPU release throughput

![Symmetrix-XL and upstream Symmetrix throughput in million atom-steps per second on RTX 5090 and A100](docs/figures/symmetrix-xl-release-performance.png)

Symmetrix-XL v0.3.0 staged mode (build `ea530d31`)
reached 2.225 million atom-steps/s on the RTX 5090 and 0.894 on the A100.
Upstream Symmetrix v0.3.0 reached 1.437 and 0.867, respectively. Both
series measure complete FP32 ASE energy, forces, and stress calls for
MACE-OMAT-0 medium on 40,000 cubic SrTiO₃ atoms. [Upstream release](https://github.com/wcwitt/symmetrix/releases/tag/v0.3.0)

The `mace-torch` + cuEquivariance reference is from a separate 5,000-atom
RTX 5090 benchmark. [Fu et al., Fig. 2a](https://arxiv.org/html/2610.01036v1#S7.F2)

### SrTiO₃ throughput (40,000 atoms GPU, 5,000 atoms CPU)

The table compares whole-module `direct` execution with `execution_pipeline="staged"`
on `main` (`d5bead55`) for MACE-OMAT-0 medium (FP32, 6.0 Å cutoff, 0.5 Å
neighbor skin, 0.01 Å Gaussian perturbation with seed 17). GPU runs evaluate
40,000 cubic SrTiO₃ atoms (`20×20×20`) with Kokkos device neighbor graphs; CPU
runs evaluate 5,000 atoms (`10×10×10`) pinned to one physical core and one
thread. Each median combines ten complete warm ASE energy, forces, and stress
calls from each of three fresh processes.

<!-- BEGIN GENERATED SPEED TABLE -->
| Backend | Atoms | Model | Hardware | Whole-module (µs/atom) | Staged (µs/atom) | Staged atoms/s | Speedup |
|---|---:|---|---|---:|---:|---:|---:|
| cpu | 5,000 | MACE-OMAT-0 medium | AMD Ryzen 9 9950X3D2 (1 core) | 182.560 | 100.771 | 9,924 | 1.81× |
| cuda (`sm_120`) | 40,000 | MACE-OMAT-0 medium | NVIDIA GeForce RTX 5090 | 1.515 | 0.456 | 2,194,426 | 3.32× |

Speedup is the whole-module median divided by the staged median on the same build and workload.
<!-- END GENERATED SPEED TABLE -->

### Molecular water timing

These Symmetrix-XL v0.3.0 staged timings use a periodic, deterministic
1,000-water cell (3,000 atoms) at 0.997 g/cm³. Each median combines ten
complete warm FP32 ASE energy, forces, and stress calls from each of three
processes. CPU runs use one physical core and one thread.

<!-- BEGIN GENERATED WATER SPEED TABLE -->
<!-- Generated by tools/update_readme_speed_table.py. -->
<!-- Records are external benchmark outputs and are not committed. -->

| Backend | Model | Hardware | Timing boundary | Median µs/atom | Median atoms/s |
|---|---|---|---|---:|---:|
| cpu | MACE-OFF23 medium | AMD Ryzen 9 9950X3D2 (1 core) | Complete warm E/F/S (staged) | 89.087 | 11,225 |
| cuda | MACE-OFF23 medium | NVIDIA GeForce RTX 5090 | Complete warm E/F/S (staged) | 0.566 | 1,767,466 |
| cuda | MACE-POLAR-1-M | NVIDIA GeForce RTX 5090 | Complete warm E/F/S (staged) | 22.966 | 43,543 |

OFF23 medium uses a 5.0 Å cutoff. Polar-M uses a 6.0 Å cutoff and
direct reciprocal-space electrostatics. Both use a 0.5 Å neighbor skin.
<!-- END GENERATED WATER SPEED TABLE -->

Current `main` admits scalar-only `L_max=0` models (such as OFF23 small) and
field-free first-layer residual models (including `MACELES`) on the staged
route, and adds chunked 1-body delta and lane-chunked PME for `MACE_Polar`
(8.2–8.6 µs/atom untiled on RTX 5090 at 12k–24k atoms for Polar-M with PME);
see the [execution support matrix](docs/reference/execution_support_matrix.md).

## Demonstrated scale

Single-GPU capacity probes on cubic SrTiO₃ using MACE-OMAT-0 medium (FP32,
6.0 Å cutoff, 0.5 Å neighbor-list skin). Paper baselines use whole-module
LAMMPS execution; current `main` (`d5bead55`) rows were measured on one
NVIDIA GeForce RTX 5090 (32 GB, driver 610.43.02, CUDA 13.3).

| Execution | A100 80 GB atoms | RTX 5090 32 GB atoms | Notes |
|---|---:|---:|---|
| ML-IAP + cuEquivariance (paper) | 24,565 | 8,640 | Paper baseline (`skin=0.5`) |
| Symmetrix-XL whole-module untiled (paper) | 1,250,235 | 486,680 | Paper LAMMPS `direct` streaming (`skin=0.5`) |
| Symmetrix-XL staged untiled (`v2`) | — | 425,920 (LAMMPS) / 476,100 (ASE) | `d5bead55`, `foundation-pipeline-v2-active-csr` (`44³` / `46×46×45`, `skin=0.5`) |
| Symmetrix-XL whole-module tiled (paper) | 11,240,455 | 4,152,920 | Paper LAMMPS `use_tiled_execution yes` (`skin=0.5`) |
| **Symmetrix-XL staged `tile-v3`** | — | **1,945,085 (LAMMPS)** / **3,645,000 (ASE)** | `d5bead55`, `use_tiled_execution` (`73³` / `90³`, `skin=0.5`); warm ASE E/F/S `0.698 µs/atom` (1.43M atoms/s) at 3.65M |
| **Symmetrix-XL staged `tile-v4` (`skin=0.5`)** | — | **31,658,125 (LAMMPS)** / **5,306,040 (ASE)** | `d5bead55`, `tile_atoms 8192`; LAMMPS `185³` passed in 47.3 s and OOMed at `190³` (34.30M, dominated by LAMMPS neighbor storage); ASE `102³` caches all-tile Verlet edges in VRAM |
| **Symmetrix-XL staged `tile-v4` (`skin=0.0` streaming)** | — | **250,536,240** (native Python API) | `d5bead55`, `369×369×368`, `tile_atoms 8192`, 275.0 s (`1.098 µs/atom`), 30.1 GiB VRAM (1.08 GB tile workspace), 61.8 GiB host RAM HWM |

Tiled execution (`tile-v3`, `tile-v4`, and whole-module `use_tiled_execution`)
is an explicitly enabled capacity mode; untiled streaming remains the default.
When a standard MACE (MH-0) simulation just exceeds untiled GPU memory,
**start with staged `tile-v3` (`use_tiled_execution=True` / `use_tiled_execution yes`)**:
it retains graph-wide `h1`/`h1_adj` without 2-hop halo recomputation, keeping
nearly 2× higher per-atom throughput (`0.698 µs/atom` vs. `~1.1–1.4 µs/atom`)
than `tile-v4` up to its ~2–3.6M-atom ceiling on 32 GB. Switch to **`tile-v4`**
when a system exceeds `tile-v3` memory, when running other families (`MH-1`,
`MACE_Polar`, `MACEField`, `MACELES`), or for zero-`H1`-exchange multi-GPU MPI
LAMMPS. The extreme single-GPU `tile-v4` probes demonstrate memory capacity
rather than practical single-GPU MD throughput: at ~1.1–1.5 µs/atom, tens to
hundreds of millions of atoms on one GPU require tens of seconds to several
minutes per step, so multi-GPU MPI LAMMPS is the practical route for
large-scale production MD. On 64 A800 GPUs, whole-module tiled streaming
weak-scaled to 703.04 million atoms at 93.81% efficiency.

## Quick start

Install the Python frontend and CPU/OpenMP backend on an x86-64-v3 host.

```bash
python -m pip install symmetrix-xl
```

The base package requires AVX2, FMA, and the other x86-64-v3 CPU features.
It also serves as the required frontend for GPU add-ons. For faster host
neighbor-list construction, install the optional `neighbors` extra
(`python -m pip install "symmetrix-xl[neighbors]"`).

Install a CUDA wheel alongside the base package for the device's compute
capability and CUDA toolkit major version.

```bash
python -m pip install symmetrix-xl-cuda12-sm80   # NVIDIA, compute capability 8.0
python -m pip install symmetrix-xl-cuda13-sm120  # NVIDIA, compute capability 12.0
```

CUDA wheels install their runtime libraries as Python dependencies and
require a compatible NVIDIA driver. Use `symmetrix backend list` and
`symmetrix doctor` to verify the selected backend.

The CLI can resolve and install a published matching GPU wheel automatically:

```bash
symmetrix backend install --arch auto
```

Use an explicit selector such as `--arch cuda13-sm120` on a headless or
multi-GPU host. See the [installation guide](docs/user/installation.md) for
backend selection and compatible wheels.

### ASE calculator and MD

Load a compact MACE JSON model (MH-0, MH-1, Polar, MACEField, or MACELES) with
the ASE calculator. This example enables the staged pipeline used in the SrTiO₃
benchmarks.

```python
from ase.spacegroup import crystal
from symmetrix import Symmetrix

a = 3.905
atoms = crystal(
    symbols=["Sr", "Ti", "O"],
    basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
    spacegroup=221,
    cellpar=[a, a, a, 90, 90, 90],
)
atoms.calc = Symmetrix("mace-omat-0-medium.json", execution_pipeline="staged")
print(atoms.get_potential_energy())
print(atoms.get_forces())
print(atoms.get_stress())
```

Whole-module execution remains the calculator default. For full NVE, NVT, NPT,
and `tile-v4` large-cell Python workflows, see the
[ASE MD guide](docs/user/ase_md.md).

### Batched calculations (TorchSim & AtomBatch)

Small periodic cells rarely saturate a GPU when evaluated one at a time.
Symmetrix-XL supports multi-structure batching across all five model families
(`Symmetrix.evaluate_batch`, `JoinedBatchEvaluator`, `SimulationBatch`) and
integrates directly with **TorchSim** and **AtomBatch**:

- **TorchSim (`symmetrix.torchsim`)**: Provides `TorchSimModel` and in-flight
  fixed-cell `relax` (with `--max-active` and `--max-atoms`), plus direct use
  with TorchSim's `nve_init`/`nve_step` and `nvt_langevin_init`/`nvt_langevin_step`
  integrators. Standard staged FP32 MH-0 on CPU or CUDA uses a zero-copy
  **native DLPack tensor bridge**; all other admitted families (including
  grouped `MACE_Polar` PME) run via the host bridge.
- **AtomBatch (`atombatch`)**: Schedules independent ASE MD (`VelocityVerlet`,
  `Langevin`, `Bussi`, variable-cell `IsotropicMTKNPT`) and geometry
  optimization (including variable-cell `FrechetCellFilter` relaxation) over
  `JoinedBatchEvaluator`.

See [Batched Small-Cell MD](docs/user/batch_md.md) and
[High-Throughput Geometry Optimization](docs/user/batch_relaxation.md) for
runnable examples and downloadable CLI drivers.

### Multi-card LAMMPS and MPI

`pair_symmetrix` provides Kokkos LAMMPS pair styles (`symmetrix/mace[/float32]/kk`
for MH-0, MH-1, and `MACEField`; `symmetrix/mace/polar[/float32]/kk` for
`MACE_Polar` S/M/L) supporting both single-GPU and multi-GPU / multi-node MPI
domain decomposition:

- **Hidden-state MPI (`mpi_message_passing`)**: Exchanges `H1` / projected
  features across ranks for MH-0 and MH-1.
- **Zero-hidden-exchange MPI (`tile_mode tile-v4`)**: Uses $T$-hop LAMMPS
  coordinate ghosts with zero inter-layer `H1`/`H2` MPI exchanges and $O(B)$
  device workspace across MH-0, MH-1, `MACEField`, and `MACE_Polar`.
- **Distributed Polar PME**: Scales `MACE_Polar` S/M/L across multiple CPU
  ranks or CUDA GPUs with explicit `polar_electrostatics pme`.
- **Transport & profiling**: MH-1 halo exchange and distributed Polar PME share
  `SYMMETRIX_MPI_TRANSPORT=auto|nccl|gpu-aware-mpi|host-staged-mpi` (preferring
  NCCL on distinct CUDA GPUs), and `compute symmetrix/timing` separates
  communication (`SxH1Comm`, `SxH1Imbal`) from compute (`SxNonComm`).

See [LAMMPS MD and Multi-Rank MPI](docs/user/lammps_md.md) for runnable input
decks, [LAMMPS Integration](docs/user/lammps.md) for building LAMMPS, and
`pair_symmetrix` [README](pair_symmetrix/README.md) for detailed runtime rules.

### Convert a checkpoint

Install the optional converter extra (or `mace-torch` in an isolated
environment) to export a MACE checkpoint (MH-0, MH-1, Polar, MACEField, or
MACELES) to compact JSON. Evaluation uses the exported file and does not
require PyTorch.

```bash
python -m pip install "symmetrix-xl[mace]"
symmetrix_extract_mace \
    --model mace-omat-0-medium.model \
    --output mace-omat-0-medium.json
```

The default export keeps all elements supported by the checkpoint. Compact
exports store the shared radial model once and can be reused across
compositions. Metatrain `.ckpt` and exported metatomic `.pt` checkpoints are
also supported via `symmetrix-xl[metatrain]`. See the
[model guide](docs/user/models.md) for conversion options and legacy JSON
compatibility.

### Source and custom builds

Build from source for a custom CPU target, an unavailable wheel target, or
native development.

Source builds require Python 3.10 or newer, CMake 3.27 or newer, a C++20
compiler, OpenBLAS or another compatible optimized BLAS, and a recursive
checkout. CPU builds also require a Fortran compiler. For CUDA builds, install
a matching CUDA toolkit and `nvcc`. For HIP, install a matching ROCm toolkit
and `hipcc`.
Install the CPU frontend and any matching accelerator add-on in the same
Python environment. Use a separate native build directory for each backend.

```bash
git clone --recursive https://github.com/bonan-group/symmetrix-xl.git
cd symmetrix-xl
uv venv
source .venv/bin/activate
python tools/symmetrix_build.py install --backend cpu --cpu-target native
```

For example, detect the visible NVIDIA GPU architecture and install the
matching CUDA 13.3 backend:

```bash
python tools/symmetrix_build.py install --backend cuda \
    --cuda-root /usr/local/cuda-13.3
```

Detection requires exactly one visible CUDA architecture. If no GPU is visible
on the build host, or visible GPUs have different architectures, specify the
deployment target explicitly, for example `--arch sm120`.

On Apple silicon, a source install builds an FP32 GPU backend. See
[Apple Metal](docs/user/metal.md).

Inspect the installed backends and test the one selected for the current
machine:

```bash
symmetrix backend list
symmetrix doctor
```

### Development

Use the fingerprinted Python 3.12 editable route in the
[build and test guide](docs/developer/build_and_test.md). It creates the
worktree-local environment, installs test dependencies, and reuses the shared
CPU build directory for source iterations.

Run Python formatting and lint checks with `uvx pre-commit run --all-files`.

## Algorithm

Symmetrix-XL preserves the MACE checkpoint architecture and learned weights.
It changes how equivariant operations are scheduled, stored, and compiled.

1. **Streamed-edge execution (a).** Compute radial and tensor-product
   contributions as each edge is visited. Accumulate into the receiver and
   discard the edge intermediates after use.
2. **Model-specialized execution (b).** Lower fixed coupling instructions and
   tensor layouts into generated CPU, CUDA, or HIP kernels. Learned parameters
   and geometry remain runtime inputs. Staged execution prepares and caches
   separate artifacts for each stage and can load precompiled artifacts
   when the model contract and backend match.
3. **Tiled execution (c).** Bound workspace independent of system size via
   either row-tiled three-sweep plans (`tile-v3` / whole-module tiled) or
   Morton-ordered $T$-shell spatial-tile streaming (`tile-v4`, adapting
   ERStream's halo and barrier-partitioned rematerialization strategy across
   MH-0, MH-1, Polar, MACEField, and MACELES).

![Symmetrix-XL execution overview](docs/figures/symmetrix-xl-overview.png)

Symmetrix-XL v0.3.0 ports selected MACE foundation optimizations from
upstream Symmetrix v0.3.0 into its staged pipeline. See the
[model guide](docs/user/models.md), [execution support matrix](docs/reference/execution_support_matrix.md),
and [changelog](CHANGELOG.md) for model and backend coverage and release changes.

## Acknowledgments

Symmetrix-XL is based on [Symmetrix](https://github.com/wcwitt/symmetrix),
developed by William C. Witt.

The FourierD3 reciprocal-space DFT-D3 work builds on the method introduced by
V. Valeeva, C. H. Ho, M. Geiger, F. Pellegrini, G. Csányi, E. Kucukbenli, and
C. Ortner, "A fast summation method for the DFT-D3 dispersion correction,"
arXiv:2607.15103 (2026). [[arXiv]](https://arxiv.org/abs/2607.15103)

The `tile-v4` spatial-tile streaming strategy adapts the Morton-ordered
$T$-shell halo and barrier-partitioned rematerialization algorithm of
X. Yu, Y. Chen, and P. Zhong, "Scaling charge-aware machine learning molecular
dynamics through memory-bounded GPU streaming," arXiv:2611.37665 (2026).
[[arXiv]](https://arxiv.org/abs/2611.37665)

The original Symmetrix project also has the following acknowledgement statement:

An early phase of this project, leading to the Kokkos-based MACE implementation, was supported by the Schmidt Sciences Virtual Institute for Scientific Software (VISS). This engagement involved key contributions from Dave Brownell and Ketan Bhardwaj of the Center for Scientific and Software Engineering at Georgia Tech.

### Citing Symmetrix-XL

If you use Symmetrix-XL, please cite:

* L. Fu, Z. Feng, Y. Li, H. Du, X. He, J. Wu, K. Bao, Y. Zhang, Z. Deng, Z. Lu, and B. Zhu, "Train for Accuracy, Execute at Scale: Architecture-Preserving Inference for Equivariant Atomistic Foundation Models," arXiv:2610.01036 (2026). [[arXiv]](https://arxiv.org/abs/2610.01036)

Also cite the method implemented by the model or correction and the publication
for the checkpoint used. The [publication and software citation
guide](docs/reference/publications.md) covers MACE, MACE-MH-1, MACELES,
MACE-POLAR-1, MACEField, DFT-D2/D3 damping variants, FourierD3,
and the open-source numerical reference implementations used during
development. Follow the model package or model card when it requests further
model-specific citations.

```bibtex
@article{fu2026symmetrixxl,
  title   = {Train for Accuracy, Execute at Scale: Architecture-Preserving Inference for Equivariant Atomistic Foundation Models},
  author  = {Fu, Lei and Feng, Zihui and Li, Yongheng and Du, Hongwei and He, Xin and Wu, Junyi and Bao, Kejie and Zhang, Yueyu and Deng, Zeyu and Lu, Ziheng and Zhu, Bonan},
  journal = {arXiv preprint arXiv:2610.01036},
  year    = {2026}
}
```

Symmetrix-XL builds on the original Symmetrix project. The earliest `symmetrix`
results are reported in:
* D. P. Kovács, J. H. Moore, N. J. Browning, I. Batatia, J. T. Horton, Y. Pu, V. Kapil, W. C. Witt, I.-B. Magdău, D. J. Cole, G. Csányi, "MACE-OFF: Short-Range Transferable Machine Learning Force Fields for Organic Molecules", _Journal of the American Chemical Society_ **147**, 17598 (2025). [[arxiv]](https://arxiv.org/abs/2312.15211) [[journal]](https://doi.org/10.1021/jacs.4c07099)

MACE foundation models and implementations are described in:
* I. Batatia, P. Benner, Y. Chiang, A. M. Elena, D. P. Kovács, J. Riebesell, ...+78 others..., W. C. Witt, T. Wolf, F. Zills, G. Csányi, "A foundation model for atomistic materials chemistry," _Journal of Chemical Physics_ **163**, 184110 (2025). [[arxiv]](https://arxiv.org/abs/2401.00096) [[journal]](https://doi.org/10.1063/5.0297006)

Please also cite the model-specific references appropriate to the MACE checkpoint
you use.

### Licensing

The default license for this project is the [MIT License](./LICENSE).

The `pair_symmetrix` subdirectory, which enables integration with LAMMPS,
is licensed under the [GNU General Public License (GPLv2)](pair_symmetrix/LICENSE)
to maintain consistency with LAMMPS.
