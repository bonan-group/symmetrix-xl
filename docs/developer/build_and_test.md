# Build and Test

This guide owns the executable worktree-development and isolated-qualification
commands. Read the repository root `AGENTS.md` for universal policy and the
nearest directory-local `AGENTS.md` for subsystem rules; other contributor
guides link here instead of prescribing competing installation routes.

## Editable worktree development (quickstart)

In a Git worktree, initialize submodules (`git submodule update --init
--recursive`) before your first build, and check imports rather than assuming
`.venv` is populated. The default CPU developer loop uses the worktree-local
`.venv` (Python 3.12) and shared `symmetrix/build`; pass the current source
fingerprint as `cmake.define.SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256` and force
reinstall `symmetrix-xl` on every source iteration:

```bash
test -x .venv/bin/python || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install scikit-build-core pybind11 ninja
source_fingerprint=$(python -c 'from pathlib import Path; from tools._symmetrix_build.source_provenance import symmetrix_source_fingerprint; print(symmetrix_source_fingerprint(Path.cwd()))')
uv pip install --no-build-isolation --reinstall-package symmetrix-xl -e './symmetrix[test]' \
  --config-setting="cmake.define.SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256=$source_fingerprint"
```

Use `./symmetrix[test,docs]` when documentation dependencies are needed.
Isolated qualification uses `tools/symmetrix_build.py install` in a separate
task environment instead; do not alternate installation routes within one
result series.

## Parallel default test profile

The default profile runs test files in parallel with `pytest-xdist` (included
in the `test` extra). Cap host thread pools first so `KOKKOS_NUM_THREADS` /
`OMP_NUM_THREADS` stay within the machine, and pass `--dist loadscope` to keep
module- and session-scoped fixtures on one worker:

```bash
source .venv/bin/activate
OMP_NUM_THREADS=2 KOKKOS_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
pytest -m "not extended" -n "$(( $(nproc) / 2 ))" --dist loadscope symmetrix/test
```

Each worker holds roughly 1–3 GB of resident memory, so lower `-n` when RAM is
tight. Workers safely share one JIT cache root (`flock`-protected). Run
sequentially (`-n 0`) for `SYMMETRIX_REQUIRED_TEST_MANIFEST` qualification
(pass accounting is verified only in a single process) and on accelerator
backends (where each `pytest-xdist` worker creates its own GPU context) until
concurrent execution is qualified on that target.

## Environment preflight (`verify`)

`install` copies the frontend and `develop` replaces only the extension, so
`git merge`, `git checkout`, a rebase, and any edit under a hashed root can
leave an environment that still imports and reports plausible numbers. Run the
binding check before citing a result or attributing a failure to code:

```bash
python tools/symmetrix_build.py verify         # exit 0 when bound to this tree
python tools/symmetrix_build.py verify --json  # same check, machine-readable
```

| Verdict | Meaning | Action |
|---|---|---|
| `ok` | Imported package was built from this tree on the selected backend. | Proceed. |
| `stale`, source mismatch | Packaged Python, or `tools/_symmetrix_build` (hashed), changed since the install. | Rerun `install`; `develop` cannot fix it. |
| `stale`, native mismatch only | Native sources changed since the extension was built. | Rerun `develop` against the same build root. |
| `unbound`, foreign worktree | The interpreter imports another checkout's copy. | Use that checkout's interpreter, or install this tree into it. |
| `unbound`, no provenance | The install records no source hash, so it cannot be bound. | Reinstall with `install`. |
| Uninitialized-submodule warning | Nested submodules are absent, so this worktree's fingerprint is not comparable with another's. | `git submodule update --init --recursive`, then recompute. |

Do not reinstall an environment another live session is using; build
qualification evidence in a fresh task environment under `$HOME/tmp`.

## Isolated builds and incremental native edits

Keep CPU, CUDA, HIP, and LAMMPS configurations in separate build roots. Do not
reconfigure an editable installation to qualify a different backend. For
ordinary development, one task virtual environment may hold the CPU frontend
and one or more architecture-qualified accelerator add-ons; set
`SYMMETRIX_BACKEND` before import and start a fresh Python process for each
backend. Reserve separate environments for release qualification, comparison
packages, or conflicting toolchains. See {doc}`/reference/build_frontend` for
the full command surface.

For an isolated OpenMP build:

```bash
mkdir -p "$HOME/tmp"
build_root=$(mktemp -d "$HOME/tmp/symmetrix-openmp.XXXXXX")
uv venv "$build_root/venv"
source "$build_root/venv/bin/activate"
uv pip install scikit-build-core pybind11 ninja
python tools/symmetrix_build.py install \
  --backend cpu --cpu-target native \
  --build-root "$build_root/build" --generator "Unix Makefiles"
symmetrix doctor --json
```

For the shortest native-only edit loop after one ordinary `install`, stop any
processes that imported Symmetrix and rerun the same target with `develop`:

```bash
python tools/symmetrix_build.py develop \
  --backend cpu --cpu-target native \
  --build-root "$build_root/build" --generator "Unix Makefiles"
```

`develop` reconfigures CMake with current source hashes, rebuilds only
`symmetrix_bindings`, replaces only the extension and backend descriptor, and
validates provenance in a fresh process. Its result is marked
`development_only` and must not be used as final qualification — use a full
`install` in a fresh environment for release or performance evidence.

Direct CMake configuration is a diagnostic path. If needed, use a fresh build
directory and pin both `Python_EXECUTABLE` and `PYTHON_EXECUTABLE` on first
configure so bundled pybind11 selects the intended interpreter.

## Check CUDA before declaring it unavailable

CUDA checks have two independent parts: the compiler/toolkit and the runtime
GPU. Run device checks from an unsandboxed shell (do not inherit an empty
`CUDA_VISIBLE_DEVICES`), and check configured toolkit locations explicitly
before concluding CUDA is unavailable:

```bash
nvidia-smi
for cuda_root in /usr/local/cuda /usr/local/cuda-*; do
  if test -x "$cuda_root/bin/nvcc"; then
    echo "CUDA toolkit: $cuda_root"
    "$cuda_root/bin/nvcc" --version
  fi
done
```

Report the probe result as one of:

- toolkit and GPU available;
- toolkit available, GPU unavailable (compile-only CUDA work is possible);
- GPU available, toolkit unavailable (runtime probing is possible, native CUDA
  builds cannot start).

Do not report "CUDA is not installed" solely because `nvcc` is absent from
`PATH` or because a sandboxed `nvidia-smi` call failed.


## Hygon DCU with DTK

See {doc}`/user/dcu` for the complete Hygon DCU user and source-compilation
guide (prerequisites, pip-`cmake` wrapper handling, offline `gpu-lite` mirror
setup, wheel packaging, and runtime environment variables).

For a Slurm cluster with offline compute nodes, follow {doc}`dcu_wheels`
to build, repair and verify the CPU frontend and all three DTK add-ons.

Hygon DCUs (Z100/Z200 `gfx906`, K100 AI `gfx928`, BW `gfx936`) use HIP with
a DTK major-versioned backend selector (`dtk<major>-<arch>`, for example
`dtk26-gfx928` or `dtk26-gfx936`, enforcing the DTK major version `26.x` while
allowing minor/patch releases such as `26.04` and `26.10`). With DTK 26.04
installed at `/opt/dtk`, put its `bin` and `dcc/bin` directories on `PATH` and
set `ROCM_PATH=/opt/dtk`. Check the visible device with `rocminfo` and the HIP
version with `hipconfig --version`. DTK's `hipcc` resolves to `dcc`, whose own
version is the compiler release.

In a fresh environment with the matching CPU frontend installed, run:

```bash
python tools/symmetrix_build.py install --backend hip --arch gfx928 \
  --rocm-root /opt/dtk --build-root "$build_root/dcu"
export SYMMETRIX_BACKEND=dtk26-gfx928   # or dtk26-gfx936 on BW
symmetrix doctor --json
pytest -n 0 symmetrix/test/test_hip_runtime.py
```

To build a `manylinux` add-on in a compatible container, select one ISA per run.

```bash
DTK_MAJOR=26 DCU_TARGET=gfx928 bash tools/build_dcu_manylinux_wheels.sh
```

Device compilation, linking and runtime kernel generation target the exact
DCU ISA. All three targets set `SYMMETRIX_DTK_HIP=1`. The `gfx928` build sets
`-fsoftfloat-f64` and `SYMMETRIX_HIP_SOFTFLOAT_F64=1`, while `gfx906` and
`gfx936` use native FP64. Runtime hipRTC compilation
automatically selects 8-byte `bp8` vs `float4` R1 tables based on target L1
cache size (`SYMMETRIX_R1_PACKED_BP8=auto|0|1`) and relaxes `__launch_bounds__`
when register spilling is detected (`SYMMETRIX_HIPRTC_RELAX_SPILLS=1|0`). Check
the device sentinel and numerical tests on the actual DCU before relying on a
build.

## HIP staged-pipeline qualification

Use a fresh task environment and a HIP-only build root for qualification. Build
one explicit AMD target through the maintained frontend; do not reconfigure a
CPU or CUDA build root:

```bash
python tools/symmetrix_build.py install \
  --backend hip --arch gfx1151 --build-root "$build_root/hip"
```

Select `SYMMETRIX_BACKEND=rocm7-gfx1151` before importing Symmetrix and use a
fresh process for every backend. `Pipeline(target="gfx1151")` must match the
loaded architecture. Development and qualification happen on `gfx1151`, which
is recorded evidence rather than an admission list; any other HIP architecture
derives its stage target from the loaded device and surfaces any build or run
failure. Malformed `gfx<arch>` targets, backend mismatches, and unavailable
rocBLAS kind-2/3 stages fail by name; no staged request falls back to host,
whole-module, or another device. The staged HIP routes cover the MH0 foundation
bundle (`MACE` and `MACEField`), the MACELES monopole bundle, MH1
(`MACE_Nonlinear`), Polar S/M/L and LAMMPS staged pair styles.
The foundation and LES bundles refuse FP64 on HIP before compilation.
The calculator owns LES geometry, so a pipeline session refuses MACELES
by name. MH1 runs FP32 and FP64 with unfactored R0. A factored R0 request
records the HIP refusal in the cursor report and uses the unfactored
staged entry.

The HIP executor's kind-2/3 GEMM dispatch follows upstream Symmetrix v0.3.x:
at or below a tile-count threshold one call's descriptors run as one custom
batched kernel launch per <= 32 descriptors; above it they run as
per-descriptor rocBLAS calls. The threshold is measured on gfx1151 and frozen
per executor at construction. `SYMMETRIX_MH1_GEMM_TILE_THRESHOLD` (a nonnegative integer
tile count) forces an arm for measurement and forced-arm correctness runs:
`0` selects the rocBLAS arm, a huge value the batched kernel; an invalid
value refuses by name. There is no other selector: concurrent batched
launches require the wave's disjoint per-level slab regions, and a launch
failure throws rather than degrading to the library.

Set `SYMMETRIX_JIT_CACHE` to a private mode-0700 task cache, then run the HIP
required manifest sequentially and the real lockstep driver:

```bash
SYMMETRIX_REQUIRED_TEST_MANIFEST=symmetrix/test/hip_required_tests.json \
  pytest -n 0 symmetrix/test
pytest -n 0 benchmarks/tests/test_pipeline_lockstep.py
```

The manifest covers MH1 forward/reverse/cursor/device execution, node-program
parity, two-layer Polar energy, forces, stress and dipole on periodic graphs,
foundation, MACEField, and MACELES stages (staged/whole-module parity
including the LES particle-mesh arm, frozen monopole-oracle agreement, both
affine bases of the staged LES H2 reconstruction (legacy and format-4
`m0_composite`), and the KokkosFFT provider probe), and reference/reference
lockstep over every route.
Assert zero backend fallbacks. Lockstep reports correctness only; use separate
single-pipeline `us/atom` benchmarks for timing and keep every benchmark
command within 60 seconds of wall time.

## Generated-operator release qualification

Qualify `off`, `r0`, and `full` in separate build roots. For each packaged
mode, audit the wheel, install it into a fresh environment, relocate that
environment, and run `symmetrix version --probe --json` plus
`symmetrix doctor --json`. Confirm the catalog mode, exact target, artifact
count, installed bytes, catalog/source hashes, and one OpenMP runtime. An sdist
must contain generator inputs but no generated source, object, shared library,
cubin, code object, catalog, cache, or private model. Its audit requires every
archive member path to be unique and records both raw and unique counts.

The focused Python qualification covers canonical one-field identity
mismatches, manifest normalization and alias deduplication, package relocation,
catalog/binary tampering and symlinks, normal installed/cache/runtime precedence
plus the explicitly frozen builtin exception,
unavailable compilers, policy behavior, and real host/CUDA/HIP compiler
fixtures. Runtime qualification still requires a fresh exact CPU build and an
exact accelerator build on matching hardware. Compiler/package fixtures do not
substitute for CUDA or HIP execution. Portable CPU (`x86-64-v3`) and CUDA 13
`sm120` release workflows set `MH0_AOT_MODEL`, which builds with
`--prebuilt-operator-artifacts full` and bundles nine FP32 MH0 stage
artifacts; other release wheel targets (`cpu-avx512`, non-`cuda13-sm120` CUDA
wheels) and default source builds pin `r0`. See
{doc}`/developer/jit_and_artifacts` for operator identity and retirement
status.

## Dispersion reference and backend qualification

Native D2/D3 is part of the base package. `torch-dftd==0.5.3` is an offline
reference input only: use an isolated environment and the provenance-checking
generators under `tools/` when intentionally regenerating parameter tables or
fixtures. Ordinary builds and installed ASE calculations must not import
PyTorch or torch-dftd. The `dispersion` extra is an empty, deprecated
compatibility spelling.

Run the real-space D2/D3 CPU correctness, finite-difference, integration,
metadata, and device contract tests (plus `symmetrix/test/test_fourier_d3*.py`
for reciprocal FourierD3) with:

```bash
pytest symmetrix/test/test_dispersion_parameters.py \
  symmetrix/test/test_dispersion_graph.py \
  symmetrix/test/test_d2_kokkos.py \
  symmetrix/test/test_d3_kokkos.py \
  symmetrix/test/test_corrections.py \
  symmetrix/test/test_dispersion_device.py \
  symmetrix/test/test_dispersion_documentation.py
```

CUDA and HIP runtime cases skip when the matching extension or device is not
available. A release or deployment qualification must run the backend's
required-test manifest in a fresh architecture-qualified environment and
verify device graph construction, graph generation reuse inside half the skin,
zero backend fallbacks, and float32/float64 parity. Compile-only evidence
does not establish runtime correctness or performance.

The large-cell driver is `benchmarks/dispersion_kokkos_timing.py`. Record
`us/atom`, method, precision, backend, atom count, pair and coordination
cutoffs, skin/effective graph cutoff, directed edges, graph-build and reuse
time, peak memory, and provenance hashes. Exclude compilation, first graph
construction, and warmup from steady-state timing. For CPU scaling, use
`--cpu <first-logical-cpu> --cpu-count <physical-cores>`; the driver selects
that many distinct package/core topology keys from its inherited affinity mask
before importing NumPy or native modules and sets Kokkos, OpenMP, OpenBLAS,
MKL, BLIS, and NumExpr thread counts to the same value. Schema version 4
records the requested count, selected affinity, and each thread setting (for
D2, D3, and FourierD3), and rejects a mismatch when reparsing the output. Use
`OMP_PROC_BIND=close` and `OMP_PLACES=cores` so the OpenMP runtime keeps
workers on the selected cores.

Current D3 diagnostics report grow-only workspace capacity. The reference
weight and derivative capacity is `2 * atom_capacity * 5 * sizeof(Precision)`;
the cached coordination switch and radial-derivative capacity is
`2 * edge_capacity * sizeof(Precision)`. Treat the corresponding byte fields
as capacity allocation, not active bytes, and record both active and capacity
counts when investigating graph-size changes.
