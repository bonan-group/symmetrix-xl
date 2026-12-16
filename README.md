# Symmetrix-XL

[![CI](https://github.com/bonan-group/symmetrix-xl/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/bonan-group/symmetrix-xl/actions/workflows/ci.yaml?query=branch%3Amain)
[![Documentation](https://github.com/bonan-group/symmetrix-xl/actions/workflows/docs-pages.yaml/badge.svg)](https://bonan-group.github.io/symmetrix-xl/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.01036-b31b1b.svg)](https://arxiv.org/abs/2610.01036)

In Symmetrix-XL, **XL** stands for **eXtreme scale, Low latency**.

Symmetrix-XL builds on [Symmetrix](https://github.com/wcwitt/symmetrix), a cross-platform evaluator for MACE models,
and extends it with scalable, low-latency native execution paths for CPUs and
GPUs. The Python distribution is named `symmetrix-xl`; the import namespace and
command-line interface remain `symmetrix`.

The methods, validation, and benchmark protocol are described in the preprint
[Train for Accuracy, Execute at Scale: Architecture-Preserving Inference for Equivariant Atomistic Foundation Models](https://arxiv.org/abs/2610.01036).

Symmetrix-XL preserves the MACE checkpoint's architecture and learned weights
while changing how its equivariant operations are scheduled, stored, and
compiled. Its execution strategy has three main components:

1. **Memory-bounded direct execution (a).** Streamed-edge execution avoids
   retaining broad graph-wide radial and tensor-product edge state by generating
   each contribution near its point of use, accumulating it into the
   corresponding receiver, and discarding kernel-local products.

2. **Model-specialized execution with runtime compilation (b).** Symmetrix-XL
   lowers the checkpoint's fixed sparse coupling structure, coefficients, and
   tensor layouts into generated CPU, CUDA, or HIP kernels and caches the
   resulting artifact. Learned model parameters and per-system graph and
   geometry data remain runtime inputs.

3. **Tiled execution with workspace reuse (c).** For capacity-limited
   calculations, optional tiled execution partitions receivers and their
   incident edges into bounded tiles and reuses a tile-local workspace across
   three sweeps. Inter-layer state remains graph-wide, while larger temporary
   intermediates are bounded by the active tile. Persistent outputs and
   inter-layer updates are committed before the workspace is reused.

![Symmetrix-XL execution overview](docs/figures/symmetrix-xl-overview.png)

See the [documentation](https://bonan-group.github.io/symmetrix-xl/) for
installation, supported workflows, and developer references.

The **frontend** is the Python package, ASE calculator, model-conversion tools,
and CLI that users interact with. A **backend** is the native CPU/OpenMP, CUDA,
or HIP extension that performs graph construction and model evaluation. The
frontend API is shared across backends, while accelerator packages are built for
specific device architectures. Pre-compiled pip packages are usually the
simplest choice: they avoid a local C++/Kokkos/CUDA or HIP toolchain build,
install a tested architecture-matched extension, and make environments easier
to reproduce. Build from source when no suitable wheel exists or when developing
the native implementation.

Official CPU and CUDA wheels also carry generated artifacts for the known MACE
contracts. Lookup compares the exported model's ordered layer count,
channel/irrep widths, angular orders, tensor-product instructions and masks,
and radial-table dimensions with the catalog entry.
It does not select by model path or learned-weight hash. A custom architecture
that has no exact catalog match is generated at runtime when the matching
compiler is available.

Version 0.3.0 adds staged execution, which prepares and caches separate
artifacts for the model's stages. Use `execution_pipeline="staged"` in the ASE
calculator where the route is supported. Whole-module execution is the default.
See the [model guide](docs/user/models.md),
[dispersion guide](docs/user/dispersion_corrections.md), and
[execution support matrix](docs/reference/execution_support_matrix.md) for
model, property, and backend boundaries. The [changelog](CHANGELOG.md) records
implemented changes and pending release qualification.

### v0.2.0 support contract

The public contract separates implementation availability, artifact
availability, runtime qualification, wheel inclusion, and published support.
HIP, multi-GPU, and LAMMPS/MPI are unsupported where not stated below;
repaired-wheel inclusion remains an open gate. Ordinary MACE HIP does not imply
Polar HIP support.

Released Polar-M CPU/CUDA FP32/FP64 remains qualified. Polar S/M/L HIP
`gfx1151` source-build/runtime evidence covers FP32/FP64, `reference` and
`direct`, single-GPU molecule, slab, and bulk energy/forces/stress. HIP wheels,
other HIP architectures, multi-GPU/distributed execution, PME publication,
and distributed Polar LAMMPS remain outside this support contract.

MACELES is implemented for one fully periodic or nonperiodic ASE structure on
CPU/OpenMP, CUDA, and HIP in FP32/FP64. The checkpoint-free qualification
packet has passed on CPU/OpenMP and HIP `gfx1151` for FP32/FP64, both
`reference` and `direct` routing, periodic and nonperiodic structures, and
energy, forces, stress, and latent charges. Mixed periodicity, batches, fixed
workspace, alchemical mixing, Metal, multi-GPU/distributed execution, and
LAMMPS are excluded. HIP remains experimental and source-build/runtime only;
HIP wheels and other HIP architectures are outside the v0.2.0 contract.

### Demonstrated scale

The paper's FP32 single-GPU LAMMPS capacity benchmark uses the MACE-OMAT-0
medium checkpoint on cubic SrTiO3, with a 6.0 A model cutoff and a 0.5 A
neighbor-list skin:

| Execution | A100 80 GB atoms | RTX 5090 32 GB atoms |
|---|---:|---:|
| ML-IAP + cuEquivariance | 24,565 | 8,640 |
| Symmetrix-XL standard streaming | 1,250,235 | 486,680 |
| Symmetrix-XL tiled streaming | 11,240,455 | 4,152,920 |

Tiled streaming is an explicitly enabled capacity mode; standard streaming
remains the default. These values are the largest successful capacity-boundary
probes under the stated protocol, not general capacity guarantees or sustained
20-step molecular-dynamics results. On 64 A800 GPUs, tiled streaming weak-scaled
to 703.04 million atoms at 93.81% efficiency.

### Demonstrated speed

The previous column gives the published v0.2.0 direct-execution timings. The
current column gives v0.3.0 staged timings for complete warm ASE energy,
forces, and stress calls. The workload is 5,000 atoms of cubic SrTiO3 with
MACE-OMAT-0 medium in FP32. The v0.3.0 runs use the `capacity` profile, a
6.0 Å cutoff, a 0.5 Å neighbor skin, and a 0.01 Å positional perturbation
with seed 17. Each v0.3.0 median uses 30 calls across three processes, with
one physical core and one thread for the CPU measurements. External timing
records feed `tools/update_readme_speed_table.py`.

<!-- BEGIN GENERATED SPEED TABLE -->
<!-- Generated by tools/update_readme_speed_table.py. -->
<!-- Records are external benchmark outputs and are not committed. -->

| Backend | Model | Hardware | Current route | Symmetrix v0.2.0 (µs/atom) | Current µs/atom | Speedup |
|---|---|---|---|---:|---:|---:|
| cpu | MACE-OMAT-0 medium | AMD Ryzen 9 9950X3D2 (1 core) | staged | 164.532 | 120.828 | 1.36× |
| cuda | MACE-OMAT-0 medium | NVIDIA GeForce RTX 5090 | staged | 1.869 | 0.769 | 2.43× |

Speedup is the previous median divided by the current median.
<!-- END GENERATED SPEED TABLE -->

#### Release throughput on GPUs

![Symmetrix-XL and upstream Symmetrix throughput in million atom-steps per second on RTX 5090 and A100](docs/figures/symmetrix-xl-release-performance.png)

Symmetrix-XL v0.3.0 ports selected MACE foundation optimizations from
upstream Symmetrix v0.3.0 into its staged pipeline.

On December 16, 2026, Symmetrix-XL v0.3.0 staged (build `ea530d31`)
reached 2.225 million atom-steps/s on the RTX 5090 and 0.894 on the A100.
Upstream Symmetrix v0.3.0 reached 1.437 and 0.867, respectively. Both
series measure complete FP32 ASE energy, forces, and stress calls for
MACE-OMAT-0 medium on 40,000 cubic SrTiO₃ atoms. [Upstream release](https://github.com/wcwitt/symmetrix/releases/tag/v0.3.0)

The `mace-torch` + cuEquivariance reference is from a separate 5,000-atom
RTX 5090 benchmark. [Fu et al., Fig. 2a](https://arxiv.org/html/2610.01036v1#S7.F2)

#### Molecular water timing

The v0.2.0 molecular-water timings cover 1,000 water molecules and request
energy, forces, and stress. All rows use float32, 3,000 atoms, the same
161,948 directed edges, and the direct execution path.

<!-- BEGIN GENERATED WATER SPEED TABLE -->
<!-- Generated by tools/update_readme_speed_table.py. -->
<!-- Records are external benchmark outputs and are not committed. -->

| Backend | Model | Hardware | Timing boundary | Median µs/atom | Median atoms/s |
|---|---|---|---|---:|---:|
| cpu | MACE-OFF23 | CPU · AMD Ryzen 9 9950X3D2 | complete EFS call | 183.642 | 5,445 |
| cpu | MACELES-OFF | CPU · AMD Ryzen 9 9950X3D2 | complete EFS call after one setup call and one warmup; median of three repeats | 244.655 | 4,087 |
| cuda | MACE-OFF23 | CUDA · RTX 5090 | complete EFS call after one setup call and one warmup; median of three repeats | 1.398 | 715,285 |
| cuda | MACE-POLAR-1-M | CUDA · RTX 5090 | complete EFS call after one setup call and one warmup; median of three repeats | 26.130 | 38,270 |
| cuda | MACELES-OFF | CUDA · RTX 5090 | complete EFS call after one setup call and one warmup; median of three repeats | 3.058 | 327,007 |

These rows use the deterministic periodic 1,000-water cell (3,000 atoms); timing boundaries are stated per row.
<!-- END GENERATED WATER SPEED TABLE -->

### Release qualification scope

Public documentation states approved release behavior only. Before final wheel
builds, an internal pre-release verification plan runs the selected
CPU/CUDA/HIP correctness cases and OpenMP scaling/throughput/tile/speedup cases
exactly once to detect regressions; results remain private unless explicitly
approved for publication. Correctness must pass with no unacceptable regression;
wheel evidence requires archive/install
integrity, source/Python/catalog identity, a strict native-first doctor with
one compatible OpenMP runtime and OpenBLAS, no native issues, and applicable
numerical smoke/E-F/S checks.

-----

### Quick Start

Symmetrix-XL supports CPU/OpenMP, CUDA, and HIP through separately packaged
backends. For a normal installation, use the published wheels:

```bash
python -m pip install symmetrix-xl
```

The base `symmetrix-xl` package provides the Python frontend and an x86-64-v3
CPU/OpenMP backend. It is the required fallback package and needs AVX2, FMA,
and the other x86-64-v3 CPU features. A CPU-only machine needs no additional
backend package.

GPU packages are architecture-qualified and can be installed alongside the
base package. The selector contains the CUDA or ROCm major version and the
device target:

```bash
python -m pip install symmetrix-xl-cuda12-sm80   # NVIDIA, compute capability 8.0
python -m pip install symmetrix-xl-cuda13-sm120  # NVIDIA, compute capability 12.0
```

Only install a GPU package whose target matches the deployment device. GPU
packages depend on the matching `symmetrix-xl` frontend and retain the CPU
fallback; they do not overwrite another installed architecture. NVIDIA
packages provide the CUDA runtime dependencies through Python packages, but a
compatible NVIDIA driver is still required. Use `symmetrix backend list` and
`symmetrix doctor` to inspect and verify the selected backend.

The CLI can resolve and install a published matching GPU wheel automatically:

```bash
symmetrix backend install --arch auto
```

Use an explicit selector such as `--arch cuda13-sm120` on a headless or
multi-GPU host. Automatic selection reports its architecture and toolkit
resolution, and falls back from a missing CUDA 13 wheel to CUDA 12 when that
wheel is published. If no published wheel exists, the CLI prints a source-build
command.

### Source and custom builds

Start from a source checkout to build the CPU backend for the local machine or
to build a CUDA/HIP target that does not have a published wheel:

Source builds require Python 3.10 or newer, CMake 3.27 or newer, a C++20
compiler, OpenBLAS or another compatible optimized BLAS, and a recursive
checkout. CPU builds also require a Fortran compiler. CUDA builds additionally
require a matching CUDA toolkit and `nvcc`; HIP builds require a matching ROCm
toolkit and `hipcc`.
Keep CPU, CUDA, and HIP builds in separate environments and build directories.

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

On Apple silicon Macs, a source install builds an FP32 Apple GPU backend;
see [Apple Metal](docs/user/metal.md).

Inspect the installed backends and test the one selected for the current
machine:

```bash
symmetrix backend list
symmetrix doctor
```

### ASE calculator

After obtaining a compact JSON model, `Symmetrix` is a drop-in replacement for
the usual MACECalculator in ASE workflows:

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
atoms.calc = Symmetrix("mace-omat-0-medium.json")
print(atoms.get_potential_energy())
print(atoms.get_forces())
print(atoms.get_stress())
```

The calculator defaults to FP32 model evaluation with generated direct,
capacity-aware execution. Pass `dtype="float64"` explicitly for high-precision
calculations.

Convert a MACE checkpoint to the compact JSON format used by Symmetrix-XL. The
converter is optional; JSON-only evaluation does not require `mace-torch`.

```bash
uv pip install mace-torch
symmetrix_extract_mace \
    --model mace-omat-0-medium.model \
    --output mace-omat-0-medium.json
```

The default is the preferred universal compact export, retaining every element
supported by the checkpoint. The compact radial representation stores the
shared radial model once instead of generating pair-specific spline tables, and
nonlinear MACE exports also retain the complete checkpoint domain. Universal
compact files therefore avoid quadratic pair-table growth and can be reused
across compositions; they still include the checkpoint's element-indexed
learned parameters. Element selectors are intended only for deliberately
restricted deployments; nonlinear MACE models reject subsets. Exports use
format version 4 (no inverse of `linear_up`). Format-1 JSON is rejected and
must be re-exported with `symmetrix_extract_mace`; format-2 compact JSON is
converted with
`symmetrix_recompose_mace_json --input old.json --output new.json`.

CUDA and HIP backends are installed separately for a matching GPU architecture;
see the [installation guide](docs/user/installation.md) and [Symmetrix-XL
package README](symmetrix/README.md) for backend-specific builds.

### LAMMPS integration

See the `pair_symmetrix` [README](pair_symmetrix/README.md) for use from LAMMPS.

### Development Setup

Use the fingerprinted Python 3.12 editable route in the
[build and test guide](docs/developer/build_and_test.md). It creates the
worktree-local environment, installs test dependencies, and reuses the shared
CPU build directory for source iterations.

Run Python formatting and lint checks with `uvx pre-commit run --all-files`.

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

### Acknowledgements

Symmetrix-XL is based on [Symmetrix](https://github.com/wcwitt/symmetrix),
developed by William C. Witt.

The FourierD3 reciprocal-space DFT-D3 work builds on the method introduced by
V. Valeeva, C. H. Ho, M. Geiger, F. Pellegrini, G. Csányi, E. Kucukbenli, and
C. Ortner, "A fast summation method for the DFT-D3 dispersion correction,"
arXiv:2607.15103 (2026). [[arXiv]](https://arxiv.org/abs/2607.15103)

The original Symmetrix project also has the following acknowledgement statement:

An early phase of this project, leading to the Kokkos-based MACE implementation, was supported by the Schmidt Sciences Virtual Institute for Scientific Software (VISS). This engagement involved key contributions from Dave Brownell and Ketan Bhardwaj of the Center for Scientific and Software Engineering at Georgia Tech.
