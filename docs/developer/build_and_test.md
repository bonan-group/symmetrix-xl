# Build and Test

This guide owns the executable worktree-development and isolated-qualification
commands. Read the repository root `AGENTS.md` for universal policy and the
nearest directory-local `AGENTS.md` for subsystem rules; other contributor
guides link here instead of prescribing competing installation routes.

## Check CUDA before declaring it unavailable

CUDA checks have two independent parts: the compiler/toolkit and the runtime
GPU. Run device checks from an unsandboxed shell; a restricted shell can hide a
working GPU from both `nvidia-smi` and PyTorch. Check the toolkit explicitly
before concluding that a CUDA build cannot start:

```bash
nvidia-smi
for cuda_root in /usr/local/cuda-13.3 /usr/local/cuda-12.9 /usr/local/cuda; do
  if test -x "$cuda_root/bin/nvcc"; then
    echo "CUDA toolkit: $cuda_root"
    "$cuda_root/bin/nvcc" --version
  fi
done
```

Report the result as one of these states:

- toolkit and GPU available;
- toolkit available, GPU unavailable (compile-only CUDA work is still possible);
- GPU available, toolkit unavailable (runtime probing is possible, but a native
  CUDA build cannot start).

Do not report “CUDA is not installed” solely because `nvcc` is absent from
`PATH`, or because a sandboxed `nvidia-smi` call failed. On the standard local
host, check `/usr/local/cuda-13.3/bin/nvcc` before using a generic PATH lookup.

Keep CPU, CUDA, HIP, and LAMMPS configurations in separate fresh build
directories. The CPU frontend and architecture-qualified accelerator add-ons
may coexist in one virtual environment because they are separate distributions.
Do not reconfigure an editable installation to qualify a different backend.
Set `SYMMETRIX_BACKEND` before import and use a fresh process for each backend.
Reserve separate environments for comparison packages or conflicting
toolchains. The maintained build frontend records the resolved toolchain and
package identity; `AGENTS.md` records the backend selection rules. See
{doc}`/reference/build_frontend` for its command surface.

For ordinary development, one task virtual environment may contain the CPU
frontend and one or more architecture-qualified accelerator add-ons. Build each
backend in its own build root and start a fresh Python process after switching
`SYMMETRIX_BACKEND`. Reserve separate environments for release qualification,
comparison packages, or experiments that require conflicting toolchains.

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

Run focused tests while iterating, then the full applicable suite. Accelerator
tests must use an isolated backend build and matching hardware. LAMMPS requires
a rebuild after changes to the native library.

## Incremental source experiments

Create one task virtual environment with `uv venv`, install the CPU frontend
into it, and add an accelerator backend only when required. Reuse one build
root per fixed Python/backend/toolchain configuration during source iteration.
The maintained installer bootstraps its build backend and Ninja once, then uses
no-build-isolation and a forced reinstall of the selected distribution,
records a content hash of the source inputs in `invocation.json` and
`qualification.json`, and embeds that hash in the native extension. This keeps
incremental compilation fast while making a same-version rebuild observable.

For the shortest native-only edit loop, perform the ordinary install once,
then rerun the same target with `develop`:

```bash
python tools/symmetrix_build.py develop \
  --backend cpu --cpu-target native \
  --build-root "$build_root/build" --generator "Unix Makefiles"
```

This directly reconfigures CMake with the current source hashes, builds only
`symmetrix_bindings`, replaces only the extension and backend descriptor, and
validates exact provenance from a fresh process. It intentionally does not
install Python sources, dependencies, distribution metadata, or entry points,
so the matching frontend and accelerator distribution (when applicable) must
already be normally installed in the selected interpreter.

After a relevant edit, stop processes that imported Symmetrix, rerun `develop`
against the same build root, and let its fresh-process validation verify the
new extension.
The `source_content_sha256` in `_backend_build_info()` must match the current
`symmetrix_source_fingerprint(...)`. JIT artifact keys, manifests, and basenames
include that content hash, so one task/backend cache root can be reused safely
across source edits as described in {doc}`/developer/jit_and_artifacts`.

### Environment preflight

`install` copies the frontend and `develop` replaces only the extension, so
`git merge`, `git checkout`, a rebase, and any edit under a hashed root all
leave an environment that still imports and still reports plausible numbers.
Run the binding check before citing a result and before blaming code:

```bash
python tools/symmetrix_build.py verify         # exit 0 when bound to this tree
python tools/symmetrix_build.py verify --json  # same check, machine-readable
```

It reports `ok`, `stale`, or `unbound`, and names the remedy:

| Verdict | Meaning | Action |
|---|---|---|
| `ok` | Imported package was built from this tree on the selected backend. | Proceed. |
| `stale`, source mismatch | Packaged Python, or `tools/_symmetrix_build` (hashed), changed since the install. | Rerun `install`; `develop` cannot fix it. |
| `stale`, native mismatch only | Native sources changed since the extension was built. | Rerun `develop` against the same build root. |
| `unbound`, foreign worktree | The interpreter imports another checkout's copy. | Use that checkout's interpreter, or install this tree into it. |
| `unbound`, no provenance | The install records no source hash, so it cannot be bound. | Reinstall with `install`. |
| Uninitialized-submodule warning | Nested submodules are absent, so this worktree's fingerprint is not comparable with another's. | `git submodule update --init --recursive`, then recompute. |

Do not reinstall an environment another live session is using; build the
evidence in a task environment under `$HOME/tmp` instead.

### Editable worktree development

In a Git worktree, a `.venv` directory can contain only the interpreter. Check
imports rather than directory existence. The default CPU developer loop uses
the worktree-local `.venv` and editable `symmetrix/build`; pass the current
source fingerprint as `cmake.define.SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256` and
force reinstall of `symmetrix-xl` on every source iteration:

```bash
test -x .venv/bin/python || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install scikit-build-core pybind11 ninja
source_fingerprint=$(python -c 'from pathlib import Path; from tools._symmetrix_build.source_provenance import symmetrix_source_fingerprint; print(symmetrix_source_fingerprint(Path.cwd()))')
uv pip install --no-build-isolation --reinstall-package symmetrix-xl -e './symmetrix[test]' \
  --config-setting="cmake.define.SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256=$source_fingerprint"
```

Use `./symmetrix[test,docs]` instead when documentation dependencies are
needed. Isolated qualification uses the maintained build frontend and its
separate task environment instead. Do not alternate between these installation
routes within one result series.

The `develop` result is marked `development_only` and must not be used as final
qualification. Before reporting release or performance evidence, build with
the ordinary full `install` workflow in a fresh exact build environment.

Direct CMake configuration is a diagnostic path. If it is needed, use a fresh
build directory and pin both `Python_EXECUTABLE` and `PYTHON_EXECUTABLE` during
the first configure so bundled pybind11 cannot select another interpreter.

### Parallel default test profile

The default profile runs its test files as independent worker processes with
`pytest-xdist`, which the `test` extra installs. Cap the host thread pools
first: Kokkos sizes itself from `KOKKOS_NUM_THREADS`/`OMP_NUM_THREADS`, so two
threads per worker times half the logical cores stays within the machine, and
`--dist loadscope` keeps module- and session-scoped fixtures on one worker.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=2 KOKKOS_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
pytest -m "not extended" -n "$(( $(nproc) / 2 ))" --dist loadscope symmetrix/test
```

Each worker loads its own native backend and holds roughly 1-3 GB of resident
memory, so lower `-n` when memory rather than cores is the limit. Workers can
share one JIT cache root because its writes are `flock`-protected, and test
model downloads publish atomically into the model cache. On a 32-core host
the default profile finishes in minutes instead of about half an hour.

Run with `-n 0` for `SYMMETRIX_REQUIRED_TEST_MANIFEST` qualification, whose
pass accounting is verified only in a single process. Accelerator backends
additionally bound `-n` by device memory because every worker owns a CUDA
context; qualify that route on the target GPU before relying on it.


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
(`MACE_Nonlinear`), two-layer Polar and LAMMPS staged pair styles.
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
substitute for CUDA or HIP execution. Publication scripts pin `r0`; see
{doc}`/developer/jit_and_artifacts` for the recorded full-mode tradeoff and the
currently unmet frozen-R0 retirement gates.

## Dispersion reference and backend qualification

Native D2/D3 is part of the base package. `torch-dftd==0.5.3` is an offline
reference input only: use an isolated environment and the provenance-checking
generators under `tools/` when intentionally regenerating parameter tables or
fixtures. Ordinary builds and installed ASE calculations must not import
PyTorch or torch-dftd. The `dispersion` extra is an empty, deprecated
compatibility spelling.

Run the CPU correctness, finite-difference, integration, metadata, and device
contract tests with:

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
MKL, BLIS, and NumExpr thread counts to the same value. Schema version 3 records
the requested count, selected affinity, and each thread setting, and rejects a
mismatch when it reparses the output. Use `OMP_PROC_BIND=close` and
`OMP_PLACES=cores` so the OpenMP runtime keeps workers on the selected cores.

Current D3 diagnostics report grow-only workspace capacity. The reference
weight and derivative capacity is `2 * atom_capacity * 5 * sizeof(Precision)`;
the cached coordination switch and radial-derivative capacity is
`2 * edge_capacity * sizeof(Precision)`. Treat the corresponding byte fields
as capacity allocation, not active bytes, and record both active and capacity
counts when investigating graph-size changes.
