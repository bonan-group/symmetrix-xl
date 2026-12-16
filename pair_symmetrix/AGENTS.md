# LAMMPS Integration Guidance

## Purpose

`pair_symmetrix/` owns the Kokkos LAMMPS pair styles, installation integration,
and real `lmp`/MPI tests. Native kernels belong to `libsymmetrix/`; the build
frontend implementation belongs to `tools/`.

The [pair-style README](README.md) and
[LAMMPS integration guide](../docs/user/lammps.md) are the detailed runtime and
build references. Universal test and benchmark policy remains in
[the root guidance](../AGENTS.md).

## Working here

- Prefer `python tools/symmetrix_build.py lammps --source ... --prefix ...`
  from the repository root. It installs the pair style, configures, builds,
  installs, and verifies LAMMPS. Use `install.sh` or manual CMake only for
  low-level debugging or custom integrations.
- After a native-library change, rerun the maintained frontend or reconfigure
  and relink `lmp`, then record its hash. Relinking `lmp` does not rebuild the
  separate stage-preparation executable used by `symmetrix/test`. For a manual
  incremental build, rebuild both targets explicitly:

  ```bash
  cmake --build "$build" --parallel 8 \
    --target lmp symmetrix_stage_bundle_prepare
  ```

- Run `pytest pair_symmetrix/test` in the compatible LAMMPS environment. Test
  selection is environment- and skip-condition-based; do not invent the Python
  package's marker convention here.

## Local rules

- MPI tests need working OpenMPI/PMIx sockets and shared memory. Normally use
  one rank per GPU and report the rank grid, GPU visibility, and whether MPI is
  host-staged or CUDA-aware.
- Many concurrent `lmp` or JIT processes can exhaust inotify watches. If a run
  reports `No space left on device` despite free disk, check
  `fs.inotify.max_user_watches` and active watchers before treating it as a
  numerical failure or disk-capacity problem.
- Positive CUDA-aware evidence requires the provider capability query and no
  `Turning off GPU-aware MPI` warning. A build-time query alone does not qualify
  cross-node transport.
- Report LAMMPS `Pair` and ordinary `Comm` separately from `SxPair`,
  `SxNonComm`, and `SxH1Comm`, using `us/atom/pair-evaluation` for Symmetrix
  metrics (`us/atom/step` only when the pair is evaluated once per timestep).
- Qualify ownership migration and multi-step graph reuse, not only `run 0`.
- Prepare precision-matched host or device JIT artifacts before direct LAMMPS
  qualification; cover both FP32 and FP64 artifacts when the route requires
  both precisions.
- `pair_symmetrix/test/conftest.py` imports compact-R1 helpers and an execution
  contract fixture from `symmetrix/test/`; keep those cross-suite paths valid.
- Its successful `pytest_sessionfinish` calls `os._exit(0)` to avoid unrelated
  native teardown failures. A clean exit is therefore not evidence of normal
  interpreter teardown; inspect test counts and native runtime logs.

## Verification

Run focused pair-style tests first, then `pytest pair_symmetrix/test` in the
compatible environment. For MPI changes, run the real multi-rank route and
record provider, rank grid, precision, backend, timing categories, and repeated
topology/graph-reuse evidence. Import success or a serial `run 0` is not MPI
qualification.
