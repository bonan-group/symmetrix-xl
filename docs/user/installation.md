# Installation

This guide covers installing Symmetrix-XL from pre-built wheels or from source,
selecting optional extras, and tuning CPU BLAS linkage.

## Pre-built wheels (recommended on Linux x86-64)

Install the base package (Python frontend and portable `x86-64-v3` CPU/OpenMP
backend):

```bash
python -m pip install symmetrix-xl
```

The base wheel requires AVX2, FMA, and the other `x86-64-v3` CPU features, and
also serves as the required frontend for GPU add-on wheels.

### GPU add-on wheels

Install a CUDA add-on wheel matching your GPU compute capability and CUDA major
version, or let the CLI resolve one automatically:

```bash
symmetrix backend install --arch auto
```

Or install an explicit architecture package alongside `symmetrix-xl`:

```bash
python -m pip install symmetrix-xl-cuda12-sm80   # NVIDIA compute capability 8.0
python -m pip install symmetrix-xl-cuda13-sm120  # NVIDIA compute capability 12.0
```

CUDA wheels install their NVIDIA runtime libraries (including cuFFT) as
separate Python dependencies and require a compatible NVIDIA driver. Keep
default dependency resolution enabled for a complete installation; if you pass
`--no-deps`, supply the matching runtime libraries yourself before using
particle-mesh features. Removing a Symmetrix backend does not automatically
remove shared NVIDIA dependencies. See {doc}`backends` for runtime discovery,
overrides, and diagnostics.

For Hygon DCUs, follow the {doc}`dcu` guide to build from source or install
a wheel provided by your cluster. The add-on wheel
(`symmetrix-xl-dtk<major>-<arch>`) requires a matching DTK major version
on the host or in the container. For example, `dtk26-gfx928` targets
K100 AI with DTK 26.x. To build a complete offline wheel directory for
a cluster, follow {doc}`/developer/dcu_wheels`.

### Optional Python extras

| Extra | Install command | Purpose |
|---|---|---|
| `neighbors` | `pip install "symmetrix-xl[neighbors]"` | Installs `matscipy` for substantially faster host neighbor-list construction. |
| `mace` | `pip install "symmetrix-xl[mace]"` | Installs PyTorch and `mace-field-torch` for exporting MACE / MACEField checkpoints to JSON. |
| `metatrain` | `pip install "symmetrix-xl[metatrain]"` | Adds `metatrain` / `metatomic` dependencies for exporting metatrain `.ckpt` and `.pt` MACE models. |

Verify the selected backend before running calculations:

```bash
symmetrix backend list
symmetrix doctor
```

## Source builds

Build from source for a native CPU target, an unavailable wheel target, Apple
Silicon Metal ({doc}`metal`), Hygon DCU with DTK ({doc}`dcu`), AMD HIP, or
native development.

Source builds require Python 3.10+, CMake 3.27+, a C++20 compiler, OpenBLAS (or
another compatible optimized BLAS), a Fortran compiler (for CPU builds), and a
recursive Git checkout. Create and activate a virtual environment (with `uv
venv` or `python -m venv`), then run `tools/symmetrix_build.py`:

```bash
git clone --recursive https://github.com/bonan-group/symmetrix-xl.git
cd symmetrix-xl
uv venv
source .venv/bin/activate
python tools/symmetrix_build.py install --backend cpu --cpu-target native
```

Activating the virtual environment is required: the helper intentionally
installs into the Python interpreter that invoked it. CUDA and HIP backends are
built in separate build roots and installed into the same environment as
architecture-qualified add-ons; see {doc}`backends` and
{doc}`/reference/build_frontend`.

### Prebuilt operator and stage payloads

Source builds default to `--prebuilt-operator-artifacts r0` (6 verified R0
artifacts). Pass `off` to omit prebuilt operators or `full` to build the full
32-artifact foundation R1/R0/M0/M1 catalog. Portable CPU (`x86-64-v3`) and
CUDA 13 `sm_120` release wheels are built with `full` and also bundle nine FP32
MH0 stage artifacts for compatible contracts; other CUDA release wheels use
`r0`. Custom model layouts compile into the per-user JIT cache on first use
when a matching compiler is available.

Verify the installed build:

```bash
symmetrix backend list
symmetrix doctor
```

## CPU BLAS selection

The CPU build looks for an OpenBLAS installation under `/usr/local`, `/usr`,
`/opt/OpenBLAS`, and `/opt/openblas`, and pins a shared-library directory in the
extension's runtime search path when the installation it finds is
OpenMP-threaded. A pthread-threaded OpenBLAS serializes inside this project's
OpenMP regions, which costs roughly 8–13% on the direct CPU path depending on
the library build (measured 34.1 -> 29.5 us/atom for a distro OpenMP variant,
and 25.9 us/atom for a locally built OpenBLAS with native kernels), so the
OpenMP variant is preferred automatically. Debian-family prefixes that ship both
variants under `lib/<triplet>/openblas-{openmp,pthread}` resolve to the OpenMP
one.

Select a prefix explicitly when OpenBLAS lives elsewhere:

```bash
python tools/symmetrix_build.py install --backend cpu --cpu-target native \
    --blas openblas --openblas-root /path/to/openblas
```

The prefix must contain a shared `libopenblas.so` and `cblas.h`. Verify the
deployment with `symmetrix doctor --json`; it should report OpenBLAS threading
as `openmp`, a compatible single OpenMP runtime, and the resolved
`threading_library_path`. A pthread-only (or otherwise non-OpenMP) installation
is left on the system default instead of being pinned, so linking changes only
when an OpenMP build is available.

A pinned prefix is recorded in the build manifest and its library directory in
the extension's `RUNPATH`. Rebuilding from that manifest reuses the recorded
prefix and resolves its variant on the rebuilding host, so a manifest is not a
cross-machine pin. For a wheel meant for redistribution, pass an explicit
prefix (or use the container build flow) so the BLAS that gets vendored is
intentional rather than whatever the build host happened to have under `/usr`.

To force the pthread variant when both are installed — for example to keep the
linkage identical to an existing deployment — point the explicit root at a
prefix whose `lib` directory resolves to that variant. Setting the system-wide
`libopenblas.so.0` alternative is *not* enough: the variant search prefers a
directory named `openmp` inside the prefix, so the alternative link is not
consulted once an OpenMP variant is installed. The variant directories shipped
by Debian-family packages carry the library but not the headers, so an explicit
pthread pin needs a small prefix of symlinks:

```bash
mkdir -p /tmp/openblas-pthread/{lib,include}
ln -s /usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so /tmp/openblas-pthread/lib/
ln -s /usr/include/x86_64-linux-gnu/openblas-pthread/cblas.h /tmp/openblas-pthread/include/
python tools/symmetrix_build.py install --backend cpu --cpu-target native \
    --blas openblas --openblas-root /tmp/openblas-pthread
```

### Build OpenBLAS for the deployment host

Distribution packages are compiled with `DYNAMIC_ARCH` for a generic target and
a high thread ceiling, so they are slower than a library built for the CPU that
runs the calculation. On the direct CPU path (OMAT-medium, FP32,
`direct`/capacity execution, 320-atom SrTiO₃ supercell, 8 physical cores on one
workstation) that ordering is:

| BLAS | us/atom |
| --- | ---: |
| distribution OpenBLAS, pthread | 34.1 |
| distribution OpenBLAS, OpenMP (auto-selected) | 29.5 |
| OpenBLAS built for the host, OpenMP | 25.9 |

Absolute values are machine-specific; the ranking — host-built OpenMP, then
distribution OpenMP, then pthread — is what to expect.

```bash
curl -LO https://github.com/OpenMathLib/OpenBLAS/archive/refs/tags/v0.3.30.tar.gz
tar xf v0.3.30.tar.gz && cd OpenBLAS-0.3.30
make -j"$(nproc)" USE_OPENMP=1 DYNAMIC_ARCH=0 TARGET=ZEN NO_LAPACKE=1 NO_FORTRAN=1 \
    NUM_THREADS=32
make install PREFIX=/opt/openblas-openmp
python tools/symmetrix_build.py install --backend cpu --cpu-target native \
    --blas openblas --openblas-root /opt/openblas-openmp
```

Run this in a fresh tree or delete `Makefile.conf` before reconfiguring:
OpenBLAS retains its previous configuration file and can silently ignore new
flags. Choose `TARGET` for your CPU (`ZEN`, `HASWELL`, `SKYLAKEX`, `ARMV8`,
`CORTEXA72`, etc.; see `TargetList.txt` in the OpenBLAS source) and keep one
prefix per architecture, or set `DYNAMIC_ARCH=1` for heterogeneous hosts.

The host integration requires one OpenMP runtime and no nested teams:
`symmetrix doctor` reports an error when OpenBLAS and the host workers would
nest teams (set `OMP_MAX_ACTIVE_LEVELS=1`). Its `runtime.host_blas` block shows
the loaded library and its `openblas_config` build string.
