# Symmetrix-XL

In Symmetrix-XL, **XL** stands for **eXtreme scale, Low latency**.

Symmetrix-XL provides native CPU and GPU inference for standard MACE (MH-0),
MACE-MH-1 (`MACE_Nonlinear`), MACEField, MACELES, and MACE-POLAR-1
(`MACE_Polar`) models, along with native DFT-D2, DFT-D3, and FourierD3
dispersion corrections. The published distribution is named `symmetrix-xl`; the
Python import namespace and command-line interface remain `symmetrix`.

Contributors should read the
[repository guidance](https://github.com/bonan-group/symmetrix-xl/blob/main/AGENTS.md)
and
[package-local guidance](https://github.com/bonan-group/symmetrix-xl/blob/main/symmetrix/AGENTS.md)
before changing the distribution, sources, or tests.

The methods and benchmark protocol are described in
[Train for Accuracy, Execute at Scale: Architecture-Preserving Inference for Equivariant Atomistic Foundation Models](https://arxiv.org/abs/2610.01036).

This package is a fork of the original
[`symmetrix`](https://github.com/wcwitt/symmetrix) project. Symmetrix-XL adds
two execution strategies:

1. **Edge streaming.** Edge messages are consumed immediately instead of being
   fully materialized in DRAM.
2. **Specialized code generation.** Source for critical operations is generated
   from the model architecture and parameters, enabling compiler specialization
   and vectorization.

The base distribution contains the Python frontend and an x86-64-v3
CPU/OpenMP backend, which requires AVX2, FMA, and the other x86-64-v3 features.
CUDA and HIP backends are installed as separate, architecture-qualified
packages so that they can coexist without overwriting the frontend or CPU
extension.

The **frontend** is the Python API, ASE calculator, model-conversion tools, and
CLI. The **backend** is the native CPU/OpenMP, CUDA, or HIP extension that
constructs graphs and evaluates the model. Pre-compiled pip packages are the
recommended path when available because they provide tested, architecture-
matched native code without requiring a local C++/Kokkos/CUDA or HIP toolchain;
build from source when no suitable wheel exists or when developing the backend.

## Demonstrated scale

The paper's FP32 single-GPU LAMMPS capacity benchmark uses the MACE-OMAT-0
medium checkpoint on cubic SrTiO3, with a 6.0 A model cutoff and a 0.5 A
neighbor-list skin:

| Execution | A100 80 GB atoms | RTX 5090 32 GB atoms |
|---|---:|---:|
| ML-IAP + cuEquivariance | 24,565 | 8,640 |
| Symmetrix-XL standard streaming | 1,250,235 | 486,680 |
| Symmetrix-XL tiled streaming | 11,240,455 | 4,152,920 |

Tiled streaming is an explicitly enabled capacity mode; standard streaming
remains the default. These values are capacity-boundary probes under the stated
protocol, not general capacity guarantees or sustained 20-step MD results. On
64 A800 GPUs, tiled streaming weak-scaled to 703.04 million atoms at 93.81%
efficiency.

## Demonstrated speed

Symmetrix-XL v0.3.0 staged execution reached 2.225 million atom-steps/s on an
RTX 5090 and 0.894 million atom-steps/s on an A100 for 40,000-atom cubic
SrTiO₃ with MACE-OMAT-0 medium (FP32, energy/forces/stress). See the
[project README](https://github.com/bonan-group/symmetrix-xl#demonstrated-speed)
for full v0.2.0-vs-v0.3.0 staged benchmarks and the
[Symmetrix-XL paper](https://arxiv.org/abs/2610.01036) for matched
comparison-package studies.

## Installation

Pre-built wheels support CPython 3.10 through 3.14 on Linux x86-64. Source
builds also support custom CPU targets, AMD HIP, and Apple Silicon Macs
([Apple Metal guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/metal.md)).

```bash
python -m pip install symmetrix-xl
```

Install a GPU package whose architecture exactly matches the target device.
For example:

```bash
python -m pip install symmetrix-xl-cuda12-sm80
python -m pip install symmetrix-xl-cuda13-sm120
```

GPU packages depend on the matching version of `symmetrix-xl`, so installing a
GPU backend also installs the frontend and CPU fallback. CUDA runtime, cuBLAS,
and NVRTC libraries are supplied by declared NVIDIA Python packages. A
compatible NVIDIA driver remains a host requirement.

Inspect the installed backends and verify the selected runtime in a fresh
process:

```bash
symmetrix backend list
symmetrix backend show
symmetrix doctor
```

Published accelerator wheels can also be installed from the CLI:

```bash
symmetrix backend install
symmetrix backend install --arch cuda13-sm120
```

The default `--arch auto` detects one visible GPU architecture. The command
uses `uv` when available and otherwise invokes `python -m pip`; it reports the
detected architecture, toolkit version and source, selected package, and
Python environment before installing. If the detected CUDA-major wheel is not
published, automatic selection probes the lower CUDA 12 wheel for the same
architecture.
On CPU-only hosts, the bundled CPU backend needs no download. If no pre-built
wheel is available, the CLI reports a source-build command.

The frontend loads exactly one native backend per process. Without an explicit
selection, it chooses an installed accelerator backend only when its
architecture exactly matches a visible device; otherwise it uses CPU. Select a
backend before importing a calculator when more than one usable backend is
installed:

```bash
SYMMETRIX_BACKEND=cuda13-sm120 python calculation.py
```

An extension compiled for one GPU architecture must not be used on another
architecture. NVRTC specializes model kernels at runtime, but Kokkos and
SpheriCart device code is compiled ahead of time into the backend extension.

## Source installation

Clone the repository with its submodules, create an environment, and use the
build frontend from the repository root:

```bash
git clone --recursive https://github.com/bonan-group/symmetrix-xl.git
cd symmetrix-xl
uv venv
source .venv/bin/activate
python tools/symmetrix_build.py install --backend cpu --cpu-target native
```

Use `--cpu-target x86-64-v3` for a portable x86-64-v3 CPU build. A native build
is optimized for the build host and should not be copied to heterogeneous
machines.

Build an exact CUDA backend with a matching development toolkit:

```bash
python tools/symmetrix_build.py install \
    --backend cuda --arch sm120 --cuda-root /usr/local/cuda-13.3
```

Build HIP in a separate environment and build directory:

```bash
python tools/symmetrix_build.py install \
    --backend hip --arch gfx1151 --rocm-root /opt/rocm
```

Source builds require Python 3.10 or newer, CMake 3.27 or newer, a C++20
compiler, OpenBLAS or another compatible optimized BLAS, and a recursive
checkout. CPU builds also require a Fortran compiler. CUDA builds additionally
require a matching CUDA toolkit and `nvcc`; HIP builds require a matching ROCm
toolkit and `hipcc`.
Do not reuse a build directory across CPU, CUDA, and HIP backends.

The maintained build and cluster instructions are in the
[installation guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/installation.md)
and
[developer build guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/developer/build_and_test.md).

## Model conversion

Compact Symmetrix-XL JSON is the preferred deployment format and can be
evaluated without PyTorch. Loading or converting an upstream checkpoint
requires the optional MACE dependencies. Use PyTorch 2.5 through 2.15 with
these dependencies because e3nn 0.4.4 uses TorchScript.

Install the optional converter dependencies and export a checkpoint:

```bash
python -m pip install "symmetrix-xl[mace]"
symmetrix_extract_mace \
    --model mace-omat-0-medium.model \
    --output srtio3-mace.json
```

Universal compact exports are preferred. By omitting `--chemical-symbols` and
`--atomic-numbers`, the compact export retains the checkpoint's complete
element domain without generating per-element-pair spline tables. Nonlinear
MACE exports likewise retain the complete domain and do not support element
subsets. Universal files still contain the checkpoint's element-indexed
learned parameters. Use a subset only for an intentionally restricted
deployment. Exports use format version 4 (no inverse of `linear_up`);
format-1 JSON is rejected and must be re-exported with
`symmetrix_extract_mace`; format-2 compact JSON is converted with
`symmetrix_recompose_mace_json --input old.json --output new.json`.

The converter retains all compatible prediction heads. Use `--head` to select
the default head without discarding the others:

```bash
symmetrix_extract_mace \
    --model MACEField-MH-0-omat-dielectric.model \
    --head mp-dielectric \
    --output srtio3-macefield.json
```

MACEField checkpoints must be converted before use. Passing an original
MACEField checkpoint directly to the calculator is rejected rather than
silently delegating evaluation to PyTorch.

## ASE calculator

Use the compact model as a drop-in replacement for the usual MACECalculator in
ASE workflows:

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
atoms.calc = Symmetrix("srtio3-mace.json")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()
```

Model evaluation defaults to FP32. Request FP64 explicitly when needed:

```python
atoms.calc = Symmetrix("srtio3-mace.json", dtype="float64")
```

Native DFT-D2, two-body DFT-D3, and reciprocal-space FourierD3 corrections can
be added without PyTorch or `torch-dftd`:

```python
from symmetrix import D3Correction, Symmetrix

atoms.calc = Symmetrix(
    "srtio3-mace.json",
    corrections=[D3Correction(functional="pbe", damping="bj")],
)
```

The correction runs through the loaded Kokkos CPU, CUDA, or HIP backend and
owns a neighbor graph independent of the model graph. See the
[dispersion guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/dispersion_corrections.md)
for D2, damping choices, cutoffs and skin, diagnostics, and limitations. The
deprecated `symmetrix-xl[dispersion]` extra remains an empty compatibility
extra; ordinary `symmetrix-xl` already contains the native implementation.

Direct execution is the default for supported compact models. Two-interaction
models compile or reuse a precision- and backend-specific artifact and fail
clearly when it cannot be produced or loaded. Admitted single-layer models use
built-in direct execution without an R1 artifact; capacity planning may still
compile or load specialized M0/R0 operator modules. Use mace-torch when a
reference implementation is needed.

A cold CPU specialization requires a C++20 compiler at runtime. CUDA
specialization uses NVRTC from the backend package's declared NVIDIA
dependencies and still requires a compatible host driver.

Runtime artifacts are stored in a private per-user cache. Set
`SYMMETRIX_JIT_CACHE` before starting Python to choose an explicit location:

```bash
export SYMMETRIX_JIT_CACHE=/path/to/private/symmetrix-jit-cache
symmetrix_prepare_jit_host_artifact \
    --model srtio3-mace.json --precision float32
```

The cache contains executable code and must not be writable by other users.
Generated artifacts are specific to the model contract, precision, backend,
compiler/runtime identity, and host or GPU target. On Linux, the cache
filesystem must support `renameat2(..., RENAME_NOREPLACE)` (local ext4 and
tmpfs do). Some network filesystems, including parastor and Lustre deployments
on older kernels, do not. Prefer node-local storage such as `/dev/shm`; when
that is not available, `SYMMETRIX_JIT_PUBLISH=lock-fallback` opts into a weaker
lock-file publication path with a small cross-process race window.

## Staged execution

Staged execution is an opt-in for supported compact models. For a host run
with `srtio3-mace.json`, preview the bundle and optionally warm the cache:

```bash
symmetrix prepare srtio3-mace.json --stages --backend host --precision float32 --dry-run
symmetrix prepare srtio3-mace.json --stages --backend host --precision float32
```

```python
from symmetrix import Symmetrix

calc = Symmetrix(
    "srtio3-mace.json", dtype="float32", execution_pipeline="staged"
)
print(calc.staged_mechanism, calc.staged_recipe, calc.staged_target)
```

Attach `calc` to an ASE structure, or pass independent structures to
`calc.evaluate_batch` (supported across all five model families on admitted
whole-module and staged routes). For repeated trajectory batches, see
`symmetrix.JoinedBatchEvaluator`. Staged device targets follow the loaded
device on implemented routes. See the
[staged ASE quickstart](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/getting_started.md#3-opt-in-to-staged-execution)
and [CLI reference](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/reference/cli.md#symmetrix-prepare)
for family, precision, and cache options.

## MACEField

MACEField models expose energy, forces, stress, polarization, Born effective
charges, and polarizability. Set the electric field on the calculator or in the
ASE structure:

```python
import numpy as np
from symmetrix import Symmetrix

atoms.info["electric_field"] = np.array([0.01, -0.02, 0.03])
atoms.calc = Symmetrix("srtio3-macefield.json", dtype="float64")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
polarization = atoms.calc.get_property("polarization", atoms)
becs = atoms.calc.get_property("becs", atoms)
polarizability = atoms.calc.get_property("polarizability", atoms)
```

Response properties are computed only when requested. Calculator instances are
stateful and should not be called concurrently from multiple host threads.

## Model ensembles

`SymmetrixEnsemble` evaluates compatible models sequentially in one process and
returns the member mean through ordinary ASE properties. Member values use the
`_comm` suffix and population variances use `_var`:

```python
from symmetrix import SymmetrixEnsemble

atoms.calc = SymmetrixEnsemble(["model-1.json", "model-2.json"])
mean_energy = atoms.get_potential_energy()
member_forces = atoms.calc.get_property("forces_comm", atoms)
force_variance = atoms.calc.get_property("forces_var", atoms)
```

Ensemble members must agree on model type, species, cutoff, precision, backend,
and execution mode.

## LAMMPS

LAMMPS integration is provided by `pair_symmetrix`. Whole-module recipes may
require prebuilt host or device artifacts. The staged pair style can compile
missing stages in the private user cache when its policy allows it. See the
[LAMMPS guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/lammps.md)
for installation, artifact preparation, precision, and MPI requirements.

## Troubleshooting

Always diagnose the exact environment used for evaluation:

```bash
symmetrix backend list
symmetrix backend show --probe
symmetrix doctor --json
```

For CPU deployments, `doctor` checks OpenMP runtime identity and worker
participation. For CUDA and HIP, it checks device compatibility and launches a
sentinel kernel. Set `SYMMETRIX_OPENMP_RUNTIME_CHECK=strict` for production CPU
qualification.

When reporting a failure, include the backend selector, model hash, precision,
compiler or toolkit version, and the JSON output from `symmetrix doctor`.
Detailed diagnostic guidance is available in the
[troubleshooting guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/troubleshooting.md).

## Documentation

- [User guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/index.md)
- [Python API](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/reference/python_api.md)
- [Backend and diagnostics guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/backends.md)
- [Execution modes and artifacts](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/user/execution.md)
- [Developer guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/developer/index.md)

## Development

Use the fingerprinted Python 3.12 editable route in the
[developer build guide](https://github.com/bonan-group/symmetrix-xl/blob/main/docs/developer/build_and_test.md),
then run the desired test profile:

```bash
# Default internal verification profile (excluding matrix-expanded extended cases).
pytest -m "not extended" symmetrix/test
# Matrix-expanded coverage only, when needed.
pytest -m extended symmetrix/test
# Full compact plus extended suite.
# pytest symmetrix/test
uvx pre-commit run --all-files
```

Keep CPU, CUDA, HIP, and LAMMPS builds in separate build directories. The CPU
frontend and architecture-qualified accelerator add-ons may coexist in one
virtual environment; select the backend with `SYMMETRIX_BACKEND` before import
and use a fresh process for each backend. Use separate environments for
comparison packages or conflicting toolchains.

## License

Symmetrix-XL is distributed under the
[MIT License](https://github.com/bonan-group/symmetrix-xl/blob/main/LICENSE).
`pair_symmetrix` is GPLv2 to remain compatible with LAMMPS.
