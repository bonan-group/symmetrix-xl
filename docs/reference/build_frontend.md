# Build Frontend

`tools/symmetrix_build.py` is the maintained entry point for isolated backend
builds and release artifacts. It resolves a target, validates its toolchain,
and records the selected package and backend configuration in the build
manifest. Run commands from the repository root with the Python interpreter
for the target environment.

| Command | Purpose |
|---|---|
| `detect` | Resolve a CPU, CUDA, or HIP target and print or write its manifest (`--json`, `--output`). |
| `preflight` | Validate the requested target and toolchain without compiling (`--json`, `--output`). |
| `verify` | Check that the active environment is bound to this worktree's source (`--worktree`, `--backend`, `--json`); exits non-zero on drift or foreign checkout. |
| `install` | Build and install the selected frontend/backend into the active Python environment (`--jobs`, `--dry-run`). |
| `develop` | Incrementally rebuild and replace only an already installed native runtime (`--jobs`, `--dry-run`). |
| `wheel` | Build one backend-specific wheel into a required `--wheel-dir` (`--jobs`, `--dry-run`). |
| `wheel-matrix` | Build repeated `--target` release specifications in isolated child processes. |
| `sdist` | Stage a self-contained source distribution at the pinned submodule commits (`--output-dir`, `--staging-root`, `--allow-dirty`, `--dry-run`). |
| `stage-package` | Prepare a standalone source-free stage package after a native build, optionally injecting it into a wheel (requires `--build-root` or `--prepare-executable`; plus `--model`, `--pipeline {mh0,mh1}`, `--target` (see below), `--precision`, `--output-root`, `--cache-root`, `--stage-jobs`, `--host-target`, `--host-flags`, `--abi-header`, `--wheel`, `--output-wheel`, `--dry-run`). |
| `plan-artifacts` | Emit the deterministic prebuilt operator-artifact plan for a target manifest (`--manifest`, `--mode {off,r0,full}`, `--backend {host,cuda,hip}`, `--target`, `--source-content-sha256`, `--floating-point-policy`). |
| `lammps` | Integrate `pair_symmetrix` with a local LAMMPS source checkout and install prefix (`--source`, `--prefix`, `--mpi {auto,on,off}`, `--mpi-cxx`, `--lammps-package`, `--lammps-cmake-define`, `--require-gpu-aware-mpi`, `--install-python-module`, `--dry-run`). |

`stage-package --target` accepts `host`, `sm_120`, or a HIP build target
(`gfx906`, `gfx908`, `gfx90a`, `gfx940`, `gfx942`, `gfx1030`, `gfx1100`,
`gfx1103`, `gfx1151`, `gfx1201`). See {doc}`execution_support_matrix` for
runtime qualification by model family.

## Common target and build flags

| Flag | Values / Notes |
|---|---|
| `--backend` | `auto`, `cpu`, `cuda`, `hip` |
| `--arch` | Explicit GPU target (e.g., `sm80`, `sm120`, `gfx1151`) |
| `--cpu-target` | `native`, `x86-64-v3`, `x86-64-v4`, `none` |
| `--cuda-root` / `--rocm-root` | Explicit CUDA or ROCm toolkit root (auto-probe checks `PATH` and `/usr/local/cuda/bin/nvcc`) |
| `--cxx` / `--host-cxx` / `--generator` | Explicit C++ compiler, CUDA host compiler, and CMake generator |
| `--blas` | `auto`, `openblas`, `mkl`, `mkl-sequential` (with `--openblas-root`, `--mkl-root`, `--accelerator-blas-root`) |
| `--cufft-linkage` | `runtime` (default) or `direct` for CUDA source builds |
| `--particle-mesh` | `auto`, `on`, `off` (replaces deprecated `--fourier-d3`) |
| `--prebuilt-operator-artifacts` | `off`, `r0` (default), `full` |
| `--target-manifest` | Replay a saved JSON target manifest from `detect --output` |

Relevant environment variables include `SYMMETRIX_BACKEND` (used by `verify`),
`SYMMETRIX_RELEASE_SOURCE_COMMIT`, and `MKLROOT`.

For accelerator LAMMPS builds, `--require-gpu-aware-mpi` implies `--mpi on` and
requires the selected wrapper to pass the CUDA or ROCm `MPIX` provider query
before configuration. The evidence becomes part of the fingerprinted build
provenance. See {doc}`/user/lammps` for the complete build and runtime
qualification workflow.

The `lammps` command accepts repeatable `--lammps-package NAME` arguments and
repeatable `--lammps-cmake-define NAME=VALUE` arguments. Package selections are
validated against the supplied source tree and installed executable. Both forms
are recorded in the build provenance and therefore select a distinct build
directory. The frontend rejects extra definitions in its managed `PKG_*`,
`Kokkos_*`, and `SYMMETRIX_*` namespaces. `lammps --dry-run` performs preflight
without creating the selected build directory and emits one JSON document with
the resolved invocation and provenance.

The command help is the authoritative option reference:

```bash
python tools/symmetrix_build.py --help
python tools/symmetrix_build.py <command> --help
```

For release qualification, use a fresh virtual environment and a separate
`--build-root` for every backend and architecture. For ordinary development,
the CPU frontend and architecture-qualified accelerator add-ons may share one
task environment as long as their build roots remain separate. Before
diagnosing CUDA as unavailable, check `PATH`, `/usr/local/cuda/bin/nvcc`, and
any versioned toolkit install (passing `--cuda-root` for versioned prefixes),
and run `nvidia-smi` from an unsandboxed shell. A failed sandboxed GPU probe is
not evidence that the host has no CUDA device. `wheel-matrix` target specifications include forms
such as `cpu:x86-64-v3`, `cuda:13:sm120`, and `hip:7:gfx1151`. Direct CMake
configuration remains a diagnostic path; the supported installation workflow
is described in {doc}`/user/installation`, with backend-specific requirements
in {doc}`/user/backends`.

CUDA targets default to `--cufft-linkage runtime`: a staged, fingerprinted patch
of the pinned KokkosFFT provider dispatches cuFFT calls through a private lazy
loader. The source submodule is not modified. The build still requires CUDA
development headers. `--cufft-linkage direct` retains upstream linking for
source-build comparisons; it is not allowed in CUDA release wheels. The policy
is recorded in the manifest and selects a distinct build fingerprint. Legacy
manifests without this field retain direct linking when replayed. Use separate
build roots for the two policies.

The CUDA release matrix pins runtime linkage. Raw and repaired wheel audits
reject cuFFT/cuFFTW payloads, direct ELF dependencies, and direct vendor symbol
imports. The repair exclusion is a safeguard, not a replacement for removing
the link dependency. cuFFT remains a required external NVIDIA dependency with
an ABI-specific version range.

Within one fixed backend/toolchain configuration, repeated `install` commands
are incremental and should reuse the same build root. The command installs
`scikit-build-core`, `pybind11`, and `ninja` into the target environment once,
then uses no-build-isolation and a forced reinstall of the selected
distribution. It records the current source content fingerprint and passes
that fingerprint into the native build metadata. Use a fresh process to verify
the installed extension after each rebuild. Source changes require new
fingerprinted JIT artifact keys, not a new package build root or cache
directory.

## Fast native edit loop

After one ordinary `install` has installed the frontend and selected backend
distribution, `develop` bypasses Python package and wheel construction:

```bash
python tools/symmetrix_build.py develop \
  --backend cpu --cpu-target native \
  --build-root "$HOME/tmp/symmetrix-cpu" --generator "Unix Makefiles"
```

Use exactly the same target arguments and build root as the initial install.
The command resolves and preflights the normal target manifest, configures the
fingerprinted CMake directory with current source provenance, builds only
`symmetrix_bindings`, and installs the dedicated runtime component into the
selected interpreter's platform-library directory. That component contains
only the native extension and matching backend descriptor. Accelerator use
requires its architecture-qualified distribution to have been installed once
so its entry point already exists.

Every invocation validates the replacement in a fresh process, rejects legacy
fallback loading or provenance drift, and prints JSON with
`development_only: true`, the target identity, build directory, installed
paths, source provenance, and validation result. `--dry-run` prints the three
direct CMake commands without compiling or installing. Repeating `develop`
without source changes reuses CMake's dependency graph; the build step should
be a no-op apart from configuration, runtime-component installation, and
fresh-process validation.

`develop` is an iteration aid, not release evidence. Final CPU, CUDA, or HIP
qualification must use the ordinary `install` command from a fresh exact build
environment and follow the repository qualification requirements.

`source_dirty` has one policy for the packaged descriptor and native build
report: it covers superproject tracked/untracked changes and recursive
submodule state, including a checked-out submodule at the wrong commit and
local tracked or untracked submodule changes. The frontend passes that single
value to CMake, and backend loading rejects descriptor/native disagreement.

## Prebuilt generated operators

Every `detect`, `preflight`, `install`, `develop`, `wheel`, `wheel-matrix`,
and `lammps` target manifest records `prebuilt_operator_artifacts`.
Select the MACE bundle with `--prebuilt-operator-artifacts`:

- `off` installs no generated operator catalog;
- `r0` installs six deduplicated verified R0 artifacts for the exact backend
  target and remains the default for source and development builds.
- `full` installs the 32-artifact verified R1/R0/M0/M1 foundation bundle.

The mode is part of the build-manifest fingerprint. Do not reuse a build root
across modes. Accelerator artifacts are compiled only for the manifest's exact
`smNN` or `gfxNNNN` target; CPU artifacts use the package CPU target and
OpenMP policy.

```bash
python tools/symmetrix_build.py wheel \
    --backend cpu --cpu-target x86-64-v3 \
    --prebuilt-operator-artifacts r0 \
    --build-root "$HOME/tmp/symmetrix-cpu-r0" --wheel-dir dist
```

The portable CPU and CUDA 13 `sm120` release jobs set
`MH0_AOT_MODEL=canonical-model-json/mace-mpa-0-medium.json`. This selects
`full` and runs `stage-package` after the native build. The publisher is
the manifest-pinned MPA-0 medium export. Only nine FP32 MH0 stage binaries
and their manifests enter the stage directory. The CPU job injects portable
stages after runtime repair. Other CUDA release targets keep `r0`.
See {doc}`/developer/jit_and_artifacts` for operator identity and cache policy.

### CUDA 13 sm120 offline build and device check

From a checkout with initialized submodules and the verified release input,
build one representative wheel with

```bash
CUDA_MAJOR=13 CUDA_TARGET=sm120 PYTHON_ABIS=cp312-cp312 JOBS=2 \
MH0_AOT_MODEL=canonical-model-json/mace-mpa-0-medium.json \
tools/build_cuda_manylinux_wheels.sh
```

The standalone helper targets `sm_120` explicitly and compiles with NVRTC.
It links against the CUDA driver SONAME even on a builder with no device.
The container requires the toolkit's `lib64/stubs/libcuda.so`, creates a
private `libcuda.so.1` link, and adds that directory to the loader path only
for stage production. Missing stubs or failed preparation stop the build.
Keep the stub out of the wheel and runtime library path. The release job
compares the repaired payload with the original operator files and stage
directory, then independently checks the per-ABI inventory against the
checkout. This build step requires no GPU.

Qualify separately on Linux x86-64 with a real compute capability 12.0
device, its driver, `nvidia-smi`, `strace` and `libseccomp.so.2`. Install
the matching portable frontend and CUDA add-on wheels plus ASE in a fresh
environment. Use the independent A/B and incompatible-grid inputs from
`tools/mh0_aot_fixtures.py`. Build the glibc audit library before running
the cold processes. For example, set `CUDA_WHEEL` to the repaired add-on
wheel path and run

```bash
work=$(mktemp -d)
cc -shared -fPIC tools/nvrtc_compile_guard.c -o "$work/guard.so"
python -I tools/check_mh0_aot.py --wheel "$CUDA_WHEEL" --fixtures mh0-fixtures \
    --cuda-guard "$work/guard.so" --output "$work/automatic"
python -I tools/check_mh0_aot.py --wheel "$CUDA_WHEEL" --fixtures mh0-fixtures \
    --cuda-guard "$work/guard.so" --package-only --output "$work/package-only"
```

These checks explicitly select staged execution. The guard blocks NVRTC
compilation while leaving the real CUDA runtime available. The compiler-free
result covers models whose stage keys and required operator identities match.
A different R1 spline grid can miss both R1 stages. Normal preparation may
compile missing entries, and package-only lookup reports the missing names
when the private cache is empty.
