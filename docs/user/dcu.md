# Hygon DCU (DTK)

Symmetrix-XL supports Hygon DCU accelerators through its HIP backend using the
Hygon DCU Toolkit (DTK). DCU builds are packaged as DTK-versioned add-on
backends (`symmetrix-xl-dtk<major>-<arch>`, selector `dtk<major>-<arch>`)
installed alongside the `symmetrix-xl` CPU frontend.

For Sugon and other offline Slurm clusters, see {doc}`/developer/dcu_wheels`.
It covers building all three architectures, preparing a local wheel directory
and checking the selected backend inside a DCU allocation.

## Supported DCU targets

| Target ISA | Accelerator | FP64 / atomic hardware | L1 data cache | R1 radial table (`auto`) |
| --- | --- | --- | --- | --- |
| `gfx906` | Hygon Z100 / Z200 | Native FP64; no native FP32/FP64 global atomics (auto zero-atomic + pipelined CAS) | 16 KB | 8-byte packed (`bp8`) when per-edge table exceeds 16 KB L1 |
| `gfx928` | Hygon K100 AI | Emulated FP64 (`-fsoftfloat-f64`, set automatically); native FP32 atomics | 16 KB | 8-byte packed (`bp8`) when per-edge table exceeds 16 KB L1 |
| `gfx936` | Hygon BW | Native hardware FP64 and native FP32/FP64 atomics | 32 KB | Uncompressed `float4` when <= 32 KB L1; `bp8` for larger models |

All three targets use wave64 execution and map to the pinned Kokkos
`AMD_GFX908` / `AMD_GFX906` compatibility traits while compiling, linking, and
JIT-compiling directly for the exact target ISA (`--offload-arch=gfx906`,
`--offload-arch=gfx928`, or `--offload-arch=gfx936`).

Because DTK does not guarantee binary ABI compatibility across major releases
(for example DTK `25.x` vs `26.x`), DCU backend selectors and wheel names
encode the 2-digit DTK major version (such as `dtk26-gfx928` and
`dtk26-gfx936`, matching `cuda12-*` and `rocm6-*`). At import time, Symmetrix
enforces only the host DTK major version (so `26.04`, `26.04.1`, and `26.10`
all match `dtk26-*`) and fails fast on a major mismatch.

## Prerequisites

- A Hygon DCU host or container with DTK installed (typically `/opt/dtk`,
  symlinked to `/opt/dtk-26.04` or similar) and the `rock` kernel driver.
- Python 3.10 or newer and [`uv`](https://docs.astral.sh/uv/) (or `pip`).
- CMake 3.27 or newer, `git`, a C++20 host compiler (`g++`), `gfortran`, and
  OpenBLAS (required for the `symmetrix-xl` CPU frontend).
- A recursive Git checkout of Symmetrix-XL (`git clone --recursive`).

Activate the DTK environment and verify the visible DCU and toolchain before
building:

```bash
source /opt/dtk/env.sh              # or export ROCM_PATH=/opt/dtk
export PATH="/opt/dtk/bin:/opt/dtk/dcc/bin:$PATH"

hy-smi                              # verify visible DCU and driver
rocminfo | grep -E "Name:\s*gfx"    # confirm exact ISA (gfx906, gfx928 or gfx936)
hipconfig --version                 # HIP API version (e.g. 6.3.x)
dcc --version                       # DTK compiler identity
```

## Compile and install from source

Create a fresh virtual environment, install the base CPU frontend first, and
then build the DCU HIP backend in a **separate** build root:

```bash
git clone --recursive https://github.com/bonan-group/symmetrix-xl.git
cd symmetrix-xl
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip uv

# 1. Inspect detected DTK toolchain and visible DCU target
python tools/symmetrix_build.py detect --backend hip --rocm-root /opt/dtk

# 2. Build and install the required base CPU frontend
python tools/symmetrix_build.py install \
  --backend cpu \
  --build-root /tmp/symmetrix-build/cpu \
  --jobs 16

# 3. Build and install the DCU add-on backend (gfx906 for Z100/Z200, gfx928 for K100 AI, gfx936 for BW)
python tools/symmetrix_build.py install \
  --backend hip \
  --arch gfx936 \
  --rocm-root /opt/dtk \
  --build-root /tmp/symmetrix-build/dcu-gfx936 \
  --jobs 16
```

Do not reuse a CPU or CUDA build root for a HIP/DCU build. On hosts with many
CPU cores and ample RAM, raise `--jobs` (for example `--jobs 32`) to shorten
the Kokkos/KokkosKernels compile.

Source builds default to `--prebuilt-operator-artifacts r0` (6 precompiled R0
`.hsaco` operator artifacts). Pass `--prebuilt-operator-artifacts off` to skip
precompiled operators or `full` to precompile the full foundation catalog.

## Common DCU container and cluster build notes

### Pip-installed `cmake` wrapper scripts

Some DTK container images install `/usr/local/bin/cmake` as a small Python
wrapper that executes `<site-packages>/cmake/data/bin/cmake`. Because
`tools/symmetrix_build.py` records and verifies the exact CMake executable path,
prepend the real CMake binary directory to `PATH` when `cmake` is a pip shim:

```bash
REAL_CMAKE_BIN=$(python3 -c '
import shutil
from pathlib import Path
p = shutil.which("cmake")
if p and Path(p).read_bytes().startswith(b"#!"):
    for base in (Path("/usr/local/lib"), Path("/usr/lib")):
        for c in sorted(base.glob("python*/site-packages/cmake/data/bin/cmake")):
            if c.is_file():
                print(c.parent)
                raise SystemExit(0)
')
[ -n "$REAL_CMAKE_BIN" ] && export PATH="$REAL_CMAKE_BIN:$PATH"
```

`tools/build_dcu_manylinux_wheels.sh` performs this resolution automatically.

### Air-gapped or restricted-network DCU clusters

During CMake configuration, the pinned SpheriCart submodule fetches
`https://github.com/bonan-group/gpu-lite.git`. On DCU clusters that cannot
reach GitHub directly, clone a bare mirror of `gpu-lite.git` onto the node once
and redirect Git before building:

```bash
git config --global \
  url."/path/to/local/gpu-lite.git".insteadOf \
  "https://github.com/bonan-group/gpu-lite.git"
```

If using a regional PyPI mirror, set `UV_INDEX_URL` (for `uv`) or configure
`/etc/pip.conf` before running `tools/symmetrix_build.py install`.

### Host DTK library discovery without `LD_LIBRARY_PATH`

Symmetrix locates the host DTK installation via `DTK_ROOT`, `DTKROOT`,
`ROCM_PATH`, `HIP_PATH`, `hipcc` on `PATH`, or `/opt/dtk`, and preloads the
required DTK runtime libraries (`libhsa-runtime64.so`,
`libgalaxyhip.so`/`libamdhip64.so`, `librocblas.so`, `libhipfft.so`,
`libhiprtc.so`) with `RTLD_LOCAL` — also searching `$HYHAL_PATH/lib` and
`/opt/hyhal/lib` — before importing `_native_dtk*`. This allows installed DCU
wheels and source builds to load even when `/opt/dtk/env.sh` has not exported
`LD_LIBRARY_PATH`.

## Slurm and CentOS 7 module-based clusters

Publishable PyPI wheels (`symmetrix-xl` and `symmetrix-xl-dtk<major>-<arch>`)
target `manylinux_2_28_x86_64` (glibc >= 2.28). Older HPC clusters running
CentOS 7 (glibc 2.17) cannot install `manylinux_2_28_x86_64` wheels directly on
bare metal. On such clusters, choose one of three options:

### Option 1: Source build with environment modules

Load a C++20-capable GCC (`>= 10.4.0`, for example `gcc/12.2.0`) and DTK via
`module load`, then point `--rocm-root` at `"$ROCM_PATH"` (or `"$DTKROOT"`):

```bash
module purge
module load compiler/gcc/12.2.0 compiler/dtk/26.04

python tools/symmetrix_build.py install \
  --backend cpu \
  --build-root /tmp/symmetrix-build/cpu \
  --jobs 16

python tools/symmetrix_build.py install \
  --backend hip \
  --arch gfx906 \
  --rocm-root "$ROCM_PATH" \
  --build-root /tmp/symmetrix-build/dcu-gfx906 \
  --jobs 16
```

### Option 2: Install cluster wheels

Follow {doc}`/developer/dcu_wheels` to produce a matching frontend and DCU
add-ons. If the matching GitHub Release includes Sugon wheels, download
the frontend, the add-on for your DCU and the DTK checksum file. Verify the
downloaded files with `sha256sum -c --ignore-missing SHA256SUMS-dtk26-cp312`.
The example below uses a complete wheel directory including dependencies.

```bash
module load compiler/gcc/12.2.0 compiler/dtk/26.04
python3.12 -m venv "$HOME/venvs/symmetrix-dtk26"
source "$HOME/venvs/symmetrix-dtk26/bin/activate"
python -m pip install --no-index --find-links /shared/wheels/symmetrix \
  symmetrix-xl symmetrix-xl-dtk26-gfx906
python -m pip check
```

Use `gfx928` for K100 AI or `gfx936` for BW. If your directory contains only
the Symmetrix wheels, omit `--no-index` to resolve Python dependencies from
your configured package index. Load the same modules and make the site's
OpenBLAS available at runtime in each job.

### Option 3: Apptainer / Singularity container with manylinux wheels

If Apptainer or Singularity is available on the cluster, run a Rocky Linux 8+
or Ubuntu 22.04+ container (glibc >= 2.28), bind-mount the host DTK tree,
`/opt/hyhal`, `/dev/kfd`, and `/dev/dri`, set `DTK_ROOT` / `HYHAL_PATH`, and
install matching `manylinux_2_28_x86_64` wheels from your wheel directory.

## Build cluster wheels on a connected host

On a build node with network access, a recursive checkout, `uv`, and the
compiler and DTK modules loaded, run the following from the repository root.
The output directory contains one frontend and three add-ons. To build only
one add-on, keep just its ISA in the loop.

```bash
set -e
work=$(mktemp -d)
out="$HOME/wheels/dtk26/raw"
mkdir -p "$out" "$HOME/wheels/dtk26/wheels"
git rev-parse HEAD > "$HOME/wheels/dtk26/COMMIT"
python3.12 -m venv "$work/env"
source "$work/env/bin/activate"
python tools/symmetrix_build.py wheel --backend cpu --cpu-target x86-64-v3 \
    --build-root "$work/cpu" --wheel-dir "$out/cpu" --jobs 16
for isa in gfx906 gfx928 gfx936; do
    python tools/symmetrix_build.py wheel --backend hip --arch "$isa" \
        --rocm-root "$ROCM_PATH" --prebuilt-operator-artifacts r0 \
        --build-root "$work/$isa" --wheel-dir "$out/$isa" --jobs 16
done
```

These raw wheels can reference the build node's library directories. For
distribution to other nodes, use `STAGE="$HOME/wheels/dtk26"` and follow the
repair and audit steps in {doc}`/developer/dcu_wheels`. On a connected host
you can install `wheel` and `patchelf` directly from your package index.

## Build a manylinux DCU wheel

To compile, repair with `auditwheel` (excluding host DTK shared libraries so
they are never vendored into the wheel), and audit a portable DCU add-on wheel:

```bash
DTK_MAJOR=26 \
DCU_TARGET=gfx936 \
BUILD_ROOT=/tmp/symmetrix-dcu-wheel-gfx936 \
WHEEL_DIR=dist-dcu/gfx936 \
JOBS=16 \
bash tools/build_dcu_manylinux_wheels.sh
```

Use `DCU_TARGET=gfx906` for Z100/Z200 or `DCU_TARGET=gfx928` for K100 AI.
Give each target its own `BUILD_ROOT` and repository-relative `WHEEL_DIR`.
Run the script inside a `manylinux_2_28`-compatible container with DTK mounted.
The script automatically runs `twine check` and `tools/audit_dcu_release_wheel.py`
to verify that no DTK libraries are bundled and that `RUNPATH` contains only
`$ORIGIN`.

## Verify the installation

```bash
export OMP_NUM_THREADS=2 KOKKOS_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

symmetrix backend list
symmetrix doctor --json
pytest -n 0 \
  symmetrix/test/test_hip_runtime.py \
  symmetrix/test/test_hip_jit.py \
  symmetrix/test/test_staged_alchemical_native.py
```

`symmetrix doctor` must report all checks `[OK]`, including the exact DCU ISA
(`gfx906`, `gfx928` or `gfx936`), the HIP device sentinel, `KokkosFFT` via `hipfft`, and
matching prebuilt operator provenance.

## Running and runtime controls

To split one simulation across DCUs on a single host, choose the launch
method that matches your MD driver.

- {ref}`ase-multi-gpu` uses one Python task with all DCUs visible and RCCL
  for the experimental distributed FP32 MACE calculator.
- {ref}`lammps-multi-gpu` uses one MPI rank per DCU. Symmetrix can exchange
  features through RCCL with a standard Kokkos HIP LAMMPS build.

### Single-DCU ASE

For highest throughput on MACE foundation models, use the FP32 staged pipeline
with the `speed` profile:

```python
from symmetrix import Symmetrix

calc = Symmetrix(
    "mace-omat-0-medium.json",
    dtype="float32",
    execution_pipeline="staged",
    execution_profile="speed",
    neighbor_skin=0.5,
)
```

On native-FP64 DCUs such as Hygon BW (`gfx936`), FP64 evaluation is available
through `dtype="float64", execution_pipeline="whole-module"` (the HIP staged
foundation bundle is FP32-only).

Relevant environment variables for DCU execution:

| Variable | Values | Purpose |
| --- | --- | --- |
| `SYMMETRIX_BACKEND` | `dtk26-gfx906`, `dtk26-gfx928`, `dtk26-gfx936`, `cpu` | Force an explicit backend before Python startup. |
| `SYMMETRIX_DTK_VERSION` | `26` or `26.04` | Override host DTK major-version detection when metadata files are absent. |
| `SYMMETRIX_JIT_CACHE` | mode-`0700` directory path | Override the per-user hipRTC stage artifact cache directory. |
| `SYMMETRIX_R1_PACKED_BP8` | `auto` (default), `0`, `1` | Control 8-byte bit-packed `r1_coefficients`. `auto` enables `bp8` when `r1_paths * channels * 16` exceeds the target L1 data cache size (`16 KB` on `gfx906` and `gfx928`, `32 KB` on `gfx936`). |
| `SYMMETRIX_HIPRTC_RELAX_SPILLS` | `1` (default), `0` | Automatically relax `__launch_bounds__(T, B)` to `__launch_bounds__(T)` when a hipRTC-compiled kernel exhibits VGPR or private-segment spilling and relaxing reduces spills. |

## Validate against uncompressed R1 coefficients

Keep `SYMMETRIX_R1_PACKED_BP8=auto` for throughput-oriented MD. For
precision-sensitive finite differences, including phonon force constants,
set `SYMMETRIX_R1_PACKED_BP8=0` before preparing the staged bundle. This
keeps the spline coefficients in full FP32. To compare against the
whole-module evaluator, start a fresh process with these settings.

```bash
export SYMMETRIX_R1_PACKED_BP8=0
export ROCBLAS_DEFAULT_ATOMICS_MODE=0
python -m pytest -n 0 symmetrix/test/test_foundation_pipeline_width_matrix.py \
  symmetrix/test/test_staged_observer.py
```

The second setting disables atomic reductions in rocBLAS for repeatability checks.
The width matrix also runs a separate HIP check that explicitly enables BP8.
Its force error limit is `5e-4 eV/Å + 2e-4 * max(abs(F_reference))` per
structure. This accounts for cancellation in small components. The unpacked
check applies the same relative tolerance to each component individually.
Both checks use the original pointwise tolerances for energy and stress.
Unset both variables before benchmarking the default configuration.

### BP8 throughput and force accuracy on Z200

On a single Z200 (`gfx906`, DTK 26.04), the staged ASE calculator evaluated
40,000 SrTiO₃ atoms with MACE-OMAT-0 medium in FP32. The table reports the
median of 20 energy, force and stress evaluations after five warmups at fixed
coordinates. Both runs disabled rocBLAS atomic reductions to isolate packing.

For this model, one element-pair and spline-interval block has 10 paths and
128 channels. Unpacked coefficients take 20,480 bytes, more than the Z200's
16 KiB L1 data cache per compute unit. BP8 reduces the block to 10,432 bytes
including scales and alignment. With packing enabled, measured throughput
rose by 26% for the crystal and 29% for the rattled structure.

BP8 rounds the four FP32 coefficients of each cubic spline to signed integers
of 21, 21, 13 and 9 bits, respectively. Each group of channels shares a scale
for each coefficient. These rounding differences can exceed tight tolerances
when comparing forces or derivatives.

| Structure | Packed R1 (µs/atom) | Full FP32 R1 (µs/atom) | Absolute energy change (µeV/atom) | RMS force change (eV/Å) | Max force change (eV/Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crystal | 3.30 | 4.16 | 0.846 | 3.28 × 10⁻⁷ | 1.89 × 10⁻⁶ |
| Rattled | 3.37 | 4.35 | 0.023 | 7.28 × 10⁻⁶ | 4.09 × 10⁻⁵ |

Force differences are computed over all 120,000 Cartesian components.
These measurements compare packed and unpacked FP32 on the same device.
They only describe the two structures tested.

A separate stress test used all 25 synthetic two-layer models from
`test_foundation_pipeline_width_matrix.py`. With rocBLAS atomics disabled,
17 of 25 packed runs and all 25 unpacked runs met the whole-module force
tolerance (`rtol=2e-4`, `atol=5e-4`). The largest component change between
packed and unpacked FP32 was 0.0979 eV/Å for the 256/128 model, where the
largest reference force component was 3,533 eV/Å. Check the effect on
representative structures before relying on a particular accuracy threshold.

### BP8 and phonon accuracy on Z200

For MACE-OMAT-0 medium on Z200 (`gfx906`, DTK 26.04), `auto` selects BP8.
We tested five cubic crystals from the Matbench Discovery PhononDB benchmark
at 300 K using 0.03 Å displacements and a 19 × 19 × 19 q-point mesh.
Each method relaxed its own cell. The table gives lattice thermal conductivity
in W/(m·K). The last column compares BP8 with unpacked Z200 FP32.

| Crystal | PhononDB PBE | PyTorch MACE FP64 | Z200 FP32 | Z200 BP8 | BP8 change |
| --- | ---: | ---: | ---: | ---: | ---: |
| PbTe | 0.98410 | 0.94336 | 0.94339 | 0.94433 | +0.099% |
| MgO | 47.93114 | 51.73362 | 51.73179 | 51.69929 | −0.063% |
| NaCl | 7.21352 | 6.73473 | 6.73934 | 6.74557 | +0.092% |
| SiC | 367.87294 | 392.55548 | 392.38248 | 392.06733 | −0.080% |
| GaAs | 32.14481 | 33.49504 | 33.46492 | 33.46082 | −0.012% |

Mean κ-SRME, the mode-resolved error against the PBE reference, was
0.15773 for PyTorch MACE FP64, 0.15710 for unpacked Z200 FP32 and 0.15697
for BP8. None of the five crystals developed imaginary modes under the
benchmark check.

To isolate packing from relaxation, we also evaluated the same 892 displaced
supercells on one Z200. BP8 changed individual force components by up to
2.51 × 10⁻⁵ eV/Å, compared with 1.09 × 10⁻⁶ eV/Å between two unpacked runs.
The largest phonon frequency shift was 0.90 GHz and the largest conductivity
change was 0.117% (NaCl). These five crystals do not establish an error
bound for other materials, models or smaller displacements.
