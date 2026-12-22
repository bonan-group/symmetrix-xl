# Repository Guidelines

## Layout and local guidance

Read this root file and the nearest directory-local `AGENTS.md` before working
in a subsystem. A deeper file may refine, but never contradict, this root; do
not rely on a harness auto-loading nested guidance.

| Area | Local guidance | Scope |
|---|---|---|
| `libsymmetrix/` | [`libsymmetrix/AGENTS.md`](libsymmetrix/AGENTS.md) | C++20/Kokkos/Metal native library and CMake |
| `symmetrix/` | [`symmetrix/AGENTS.md`](symmetrix/AGENTS.md) | Distribution metadata and package build |
| `symmetrix/source/` | [`symmetrix/source/AGENTS.md`](symmetrix/source/AGENTS.md) | Python frontend and pybind11 bindings |
| `symmetrix/test/` | [`symmetrix/test/AGENTS.md`](symmetrix/test/AGENTS.md) | Python/native tests, fixtures, and manifests |
| `pair_symmetrix/` | [`pair_symmetrix/AGENTS.md`](pair_symmetrix/AGENTS.md) | LAMMPS pair styles and real MPI tests |
| `benchmarks/` | [`benchmarks/AGENTS.md`](benchmarks/AGENTS.md) | Reproducible performance drivers and tests |
| `tools/` | [`tools/AGENTS.md`](tools/AGENTS.md) | Build, release, audit, and generator tooling |
| `docs/` | [`docs/AGENTS.md`](docs/AGENTS.md) | Maintained, generated, and archival documentation |

Third-party code is kept in Git submodules under `libsymmetrix/external/` and
`symmetrix/external/`; do not edit it directly.

## Development and tests

Use Python 3.12 for development, testing, and qualification. Source builds
require CMake 3.27 or newer, a C++20 compiler, and OpenBLAS or another
compatible optimized BLAS; CPU builds also require a Fortran compiler.
Initialize submodules before building.

Use the editable worktree route and shared CPU `symmetrix/build/` for ordinary
development. Use `python tools/symmetrix_build.py install` in a fresh task
environment for qualification and release evidence. The executable setup and
build commands are maintained in `docs/developer/build_and_test.md`; do not
alternate installation routes within one result series.

The default Python test profile and universal formatting gate are:

```bash
OMP_NUM_THREADS=2 KOKKOS_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
pytest -m "not extended" -n "$(( $(nproc) / 2 ))" --dist loadscope symmetrix/test
uvx pre-commit run --all-files
```

`pytest-xdist` ships in the `test` extra; two threads per worker keeps the
Kokkos/BLAS pools within the machine and `--dist loadscope` keeps module- and
session-scoped fixtures on one worker. Run sequentially (`-n 0`) for
`SYMMETRIX_REQUIRED_TEST_MANIFEST` qualification and for accelerator backends
until that route is qualified on the target device; see
`docs/developer/build_and_test.md`.
Run `pytest -m extended symmetrix/test` separately for matrix-expanded coverage.
Do not assume an existing `.venv` is complete: install the package extension,
verify imports, and confirm the environment is bound to this tree with
`python tools/symmetrix_build.py verify` (see *Environment binding* below).

Add focused tests beside changed code and parametrize backend/precision cases.
Tests requiring unavailable hardware, toolchains, LAMMPS, or checkpoints should
skip with a clear reason. Run focused tests first, then the applicable full
suite and pre-commit. In a dirty worktree, run pre-commit only on intended
files before using `--all-files`; never restore unrelated formatter changes.
For shared native, cache, or loader changes, focused and `-k` selections are
smoke tests only: run the full affected test file on CPU and each available
qualification backend. Once an arm is selected, a preparation or execution
failure must fail the test, never skip it; skips are only for unavailable
hardware, toolchains, or external prerequisites. Assert every numerical
property required by the route, including forces and stress where applicable,
rather than accepting energy-only parity.

Direct-execution tests that build prepared calculators generate execution JIT
artifacts on demand into the JIT cache root (`SYMMETRIX_JIT_CACHE` when set,
otherwise `$XDG_CACHE_HOME/symmetrix/execution-jit` when `XDG_CACHE_HOME` is
set, falling back to `~/.cache/symmetrix/execution-jit`). That root must not
be writable by other users, because the cached artifacts are compiled modules
loaded into the test process; reusing a root owned by another user additionally
requires `SYMMETRIX_JIT_TRUST_SHARED_CACHE=1`.

## Model implementation routes

Which file implements which route. File names mislead; trust this table. The
per-file native inventory is in [`libsymmetrix/AGENTS.md`](libsymmetrix/AGENTS.md)
and the Python dispatch chain in
[`symmetrix/source/AGENTS.md`](symmetrix/source/AGENTS.md).

| Family / surface | Python entry | Native owner | Mode |
|---|---|---|---|
| MH0 whole-module `direct` (ASE default) | `Symmetrix` → `MACEKokkos` | `mace_kokkos_{evaluate,first_interaction,h1_phi1,second_interaction,model,runtime,factorized_*}.cpp` | build-time monolithic; optional R1/M0/M1 JIT modules and Metal |
| MH0 staged foundation | `Symmetrix(execution_pipeline="staged")` or `Pipeline` → `FoundationPipelineCursor` over `MACEKokkos<Precision>` | `mace_kokkos_foundation_pipeline.cpp` (admission/loaders/transitions, not stage bodies), `foundation_pipeline_*`, `jit_stage_render_{m,r0,r1,readout}.cpp` | rendered FP32 stages on host, CUDA and qualified HIP targets, plus FP64 for standard MACE on host and CUDA. A failed native bundle load records `foundation_pipeline_report["rejection_reason"]` on the evaluator. Explicit staged calculator construction raises on refusal |
| MH1 whole-module (calculator default) | `execution_pipeline='whole-module'` → `MaceNonlinearKokkosT` | `mace_nonlinear_kokkos_impl.tpp` and `mace_nonlinear_*` split TUs | monolithic plus rendered whole-module plugins (host v7 / CUDA v5 from `mace_nonlinear_jit_codegen.py`) |
| MH1 staged via `pipeline.py` | route `mh1` → `_Mh1PipelineCursor` over `MaceBackboneKokkosT::execute_mh1_pipeline_forward` | `mh1_pipeline_*`, `jit_stage_render_mh1_{r,h,m,c,readout}.cpp` | 17 rendered stages (host `.so` / `sm_120` NVRTC); lockstep/qualification/benchmark surface |
| MH1 staged via calculator | `execution_pipeline='staged'` | same native machinery | 9, 17, or 25 stages for one, two, or three interactions on the native walk. The Python reference walk requires two interactions |
| Polar | `extract_mace_polar` → `MacePolarKokkosT`; `execution_pipeline='staged'` → the same class driven by the polar whole-model transaction | `mace_polar_*`; the MH1 stage set for the staged route | whole-module default; staged route on host, CUDA and HIP mounting the MH1 stage set (`polar-mh1-backbone-bundle`) with the target following the loaded device. Polar S, M, and L use 9, 17, and 25 stages respectively and require a `native_tree_stage` block per interaction |
| LES | `MACELESKokkos : MACEKokkos` | `mace_les_*` | whole-module default; `execution_pipeline='staged'` installs the MH0 foundation bundle while the LES terms stay native and read the row-sorted staged slabs through `node_to_row` |

Declared direction (2026-12-03): staged execution is the intended production
path for MH1 and the intended successor to `streamed_edges="direct"` for MH0.
`whole-module` stays the default until promotion and remains the documented
escape hatch afterwards. Promotion requires host and `sm_120` parity for every
supported family against the whole-module route, a performance record showing
staged no worse than whole-module on the same workload, agreement between the
`Pipeline`/LAMMPS staged routes and the calculator, and a single reviewed
policy change for the flip. Target new numerical work at the staged route
rather than extending the whole-module monolith.

Name traps:

- `MaceBackboneKokkosT` lives in `mace_nonlinear_kokkos.hpp` and `impl.tpp` but is the shared MH1+polar whole-module base; MH0's `MACEKokkos` is standalone and unrelated.
- `mace_kokkos_foundation_pipeline.cpp` is MH0 staged member code of `MACEKokkos`; it never references the backbone class.
- C++ `jit_stage_render_mh1_*` render the staged bundle; Python `mace_nonlinear_jit_codegen.py` renders the whole-module plugins. Opposite layers, similar names.
- `mh1_pipeline_executor.cpp` is a test harness, not production.
- The generated host spline branch is structurally dead: `generated_spline_r_program` is `false` and never assigned.
- `pair_spline_v1_staged_device_v5` and siblings are runtime backend labels from `execution_mh1_execution_backend()`, not routes.
- "Upstream v0.3.0" comparisons use an external task-scoped checkout, not a tag in this repo; record the checkout path per task.

## Stateful pipeline development

Read `docs/developer/pipeline_lockstep.md` before changing staged pipelines,
native cursors, source overrides, live swaps, or lockstep comparison. It covers
supported routes, session lifetimes, transition integrity, numerical policies,
qualification, and an end-to-end example. Public API contracts are summarized
in `docs/reference/python_api.md`.

### Custom-kernel development loop

Use lockstep to localize a kernel regression to its first failing checkpoint
instead of debugging only final energies or forces. Create reference and
development `Pipeline` instances with the same model, atoms, precision, backend,
and graph policy; override only the candidate stage, then advance both sessions
together:

```python
from symmetrix.pipeline_compare import LockstepComparison

development_pipeline.override_stage("r0_reverse", source_text=candidate_source)
with (
    reference_pipeline.prepare(atoms) as reference,
    development_pipeline.prepare(atoms) as development,
    LockstepComparison(reference, development) as run,
):
    report = run.run()
print(report.to_dict()["first_failure"])
```

Run a reference/reference control first, then repeat the candidate comparison
after each focused kernel edit. The report identifies the checkpoint and output
that first diverged, shortening the edit–compile–debug loop. The full example
in `docs/developer/pipeline_lockstep.md` shows how to read the selected stage's
generated source and construct `candidate_source`.

Lockstep reports are correctness evidence, not performance measurements. Use
separate single-pipeline benchmarks for timing, and do not reintroduce stage
capture/replay around the live native comparison path.

## Builds, provenance, and profiling

Keep CPU, CUDA, HIP, and LAMMPS builds in separate task-specific build roots.
CPU and architecture-qualified accelerator add-ons may coexist in one task
environment; use separate environments for comparison packages or conflicting
toolchains. Set `SYMMETRIX_BACKEND` before import and use a fresh Python process
for each backend; a loaded native backend cannot be switched in that process.

CUDA compiler/toolkit and runtime-device availability are independent. GPU
probes require an unsandboxed shell; do not inherit an empty
`CUDA_VISIBLE_DEVICES` for runtime qualification. Use the probe and reporting
procedure in `docs/developer/build_and_test.md` rather than declaring CUDA
unavailable from `PATH` or a sandboxed `nvidia-smi` failure.

For portable deployment use `--cpu-target x86-64-v3`; do not copy a native
extension to a heterogeneous host. OpenMP qualification must use the exact
interpreter and module stack, report one loaded OpenMP runtime, and finish with
`status: ok`; do not statically link libgomp. HIP requires a fresh build,
`hipcc`, Kokkos Serial, and one explicit AMD target. Frontend modes, direct
CMake constraints, and rebuild checks are owned by `tools/AGENTS.md`.

Do not compare a result from a process that survived a rebuild. Record source
fingerprint, extension/model hashes, JIT cache and artifact path, and the exact
benchmark command for every baseline/candidate result. Follow the full
fresh-process rebuild and provenance procedure in `tools/AGENTS.md`.

Run `nvidia-smi` first from an unsandboxed shell and record GPU model, driver,
compute capability, memory, and competing processes. Before diagnosing a
comparison failure, probe `torch.cuda.is_available()` and device count using
the exact benchmark interpreter. For a baseline using another CUDA major
version, verify imports/device execution, inspect dependencies with `ldd`, keep
matching runtime/NVRTC libraries inside that isolated environment, and label
the result as cross-major; never prepend those libraries to the Symmetrix
process. Record Python, PyTorch, MACE, cuEquivariance, and CUDA runtime versions
for compiled comparison packages.

Use Nsight Systems first for timelines and kernel families, then narrowly
filtered Nsight Compute runs. Nsight Compute replays kernels and must not be
used for end-to-end timing. Use built-in timers, `/usr/bin/time -v`, or
`strace -c` when `perf` is unavailable; use `rocprofv3 --kernel-trace --stats`
for AMD after warming hipRTC. Report missing counter permissions instead of
substituting unsupported estimates.

### Memory measurement

Measure allocated bytes, not a proxy. On CUDA profile with
`nsys profile --trace=cuda --cuda-memory-usage=true`, read
`nsys stats --report cuda_gpu_mem_size_sum` for the size distribution, and for a
true peak rebuild live bytes from the exported SQLite's
`CUDA_GPU_MEMORY_USAGE_EVENTS`: add `bytes` on `ALLOCATION`, subtract on
`DEALLOCATION`, keyed by `address`. CUPTI records every event, so it also
catches short high-waters a poller misses.

These are not memory measurements:

- `nvidia-smi --query-compute-apps=pid,used_memory`: it includes the CUDA
  context and driver overhead (0.5–0.6 GiB observed) and samples at 20–35 ms.
  Use it for contention, never for allocated bytes.
- A Python sampler thread: a native walk holds the GIL, so it only samples the
  gaps between Python statements. Sample from an independent process.
- An `LD_PRELOAD` allocation interposer: it segfaults when the extension links
  cudart statically, because `dlsym(RTLD_NEXT, "cudaMalloc")` returns NULL.
- Native byte counters such as `bytes()` and `carrier_bytes()`: they report
  reserved capacity and omit arenas they do not size (reverse scratch, proof
  arenas, stage-local allocations). Cross-check them against allocation events
  before building a capacity model on them.

Kokkos' `set_allocate_data_callback` gives labelled allocations, but this
build's Kokkos is static (`libkokkoscore.a`), so a tools plugin must not link
its own copy.

### Environment binding

An installed environment is bound to the source state it was built from, and a
stale one is invisible: it imports, runs, and reports plausible numbers. Run
`python tools/symmetrix_build.py verify` before citing a test or benchmark
result and before attributing a failure to code; require exit 0. It compares
the imported package's recorded `source_content_sha256` and
`native_source_content_sha256` with `symmetrix_source_fingerprint` and
`symmetrix_native_source_fingerprint` for the worktree, and the recorded
install URL with that worktree. A source mismatch means reinstall - any edit
under a hashed root counts, including `tools/_symmetrix_build`; a native-only
mismatch means `develop`; a foreign worktree means the interpreter is importing
another checkout's copy. Never re-run a check to explain a mismatch.

A fresh worktree needs `git submodule update --init --recursive` before its
first build: uninitialized nested submodules are hashed as unavailable, so two
worktrees at the same commit disagree and cross-worktree comparisons are void.
Do not reinstall an environment another live session is using; qualification
evidence comes from a task environment under `$HOME/tmp` built at one commit.

## Coding and benchmark standards

Use four-space Python, Ruff formatting/linting (`E741` is intentionally
ignored), `snake_case` functions/modules, `PascalCase` classes, and
`test_<behavior>` tests. Comments should explain only non-obvious numerical,
ownership, or backend constraints. Native C++, indexing, SIMD, and Kokkos
rules are owned by `libsymmetrix/AGENTS.md`.

Each benchmark command must complete within 60 seconds of total wall time,
including setup and teardown. Use a smaller case, fewer timing samples, or a
separate persistent/preparation step; never launch an unbounded benchmark.
If the route cannot complete within that limit, stop and report the blocker
instead of leaving a long-running process.

Benchmark records use `us/atom` (MPI: `us/atom/step`) as the primary metric.
After every run, parse the record and verify that it describes the requested
workload; filenames are not evidence. Record schema, timing hygiene, artifact
retention, and OpenMP qualification are owned by `benchmarks/AGENTS.md`, with
LAMMPS metric specialization in `pair_symmetrix/AGENTS.md`.

## Release metadata

Keep the release version synchronized across `symmetrix/pyproject.toml`,
`symmetrix/CMakeLists.txt`, `symmetrix/source/symmetrix/__init__.py`,
`docs/conf.py`, and `CHANGELOG.md`. Run `python tools/check_release_metadata.py`
for every version change; local guidance identifies each file's owner.

## Agent turn economy

Measured over 2026-11-09→29 (887 transcripts, 139,994 turns): 83% of assistant
turns carried exactly one tool call, model round trips were 897 seat-hours, and
`wait` polling was 78% of all non-model tool time. The following are working
requirements, not suggestions.

- Batch independent evidence gathering into one turn. Before emitting a turn,
  enumerate the paths, patterns, and commands the task needs and issue them
  together: `read`, `grep`, `glob`, and independent `git show`/`wc` calls cost
  0.1–0.5 s each, so batching them is free. Never spend one turn per file when
  the paths are already known.
- Batch only calls that do not depend on each other. A grep that decides which
  file to read next is sequential; the list of files named in a brief is not.
- Treat a repeated read as a defect. A second read of a file already read in
  the same seat is a defect unless an edit landed or a test failed in between.
- Do not poll an unchanged target. Issue one `wait` per outstanding seat or
  job, then act on its result or on completion notification. Re-issuing an
  identical `wait` is a defect; 4,964 such duplicates were measured.
- Keep the transcript small. Prefer ranged `read` and targeted `grep` over
  whole-file dumps, and redirect long command output to a file, then read the
  lines that decide the next action.

## Commits

Use short, imperative, sentence-case subjects and cohesive commits. PRs should
describe behavior/backend impact, list commands run, state CPU/CUDA and
precision coverage, and include benchmark evidence for performance changes.
Do not commit transient agent plans, scratch notes, task-state files, generated
binaries, caches, private models, machine names, or unpublished benchmark
records.
