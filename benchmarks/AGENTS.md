# Benchmark Guidance

## Purpose

`benchmarks/` owns reproducible performance, capacity, comparison, and
qualification drivers plus their focused tests. It does not store raw results,
profiler captures, generated kernels, model files, machine-specific output, or
historical qualification reports.

The [benchmark README](README.md) documents maintained drivers and protocols.
The root [benchmark wall-time budget](../AGENTS.md) applies to standalone
drivers and `performance`-marked tests alike.

## Working here

- Read the driver help and the relevant comparison protocol before constructing
  a result. Use fresh processes for backend or implementation comparisons.
- Put raw output under `benchmarks/.artifacts/<descriptive-run-name>/`; do not
  commit it. Stable test fixtures belong beside the consuming test instead.
- `benchmarks/tests/` contains `test_pipeline_lockstep.py` and
  `test_readme_srtio3_speed.py`. It is not the default Python test suite; run
  it explicitly when changing the lockstep driver, README speed updater, or
  their documented semantics.

## Local rules

- Use `us/atom` as the primary metric (`us/atom/step` for the MPI convention),
  and record model, precision, backend, atom count, cutoff, skin, effective
  cutoff, directed edges, timing, and memory. LAMMPS metric specialization is
  owned by [`pair_symmetrix/AGENTS.md`](../pair_symmetrix/AGENTS.md).
- After every run, parse the result record and verify atoms/repeat, cutoff,
  skin, precision, properties, and edges against the command. Inspect the actual
  schema before reading status: qualification success may be nested, such as
  `final.ok`, rather than a top-level `ok`. Filenames are not evidence that the
  requested case ran.
- For primary CPU optimization results, apply affinity before importing
  NumPy/Kokkos/BLAS, use one physical core excluding its SMT sibling, and set
  Kokkos, OpenMP, BLAS, MKL, BLIS, and NumExpr thread counts to one. Scaling
  records must state physical cores and all thread counts.
- Exclude compilation, graph creation, neighbor-list construction, and JIT
  warmup unless they are the benchmark subject. Record source fingerprint,
  extension/model hashes, JIT cache and artifact path, and the exact command.
- For staged MH1 on a host-bound device configuration (e.g. `sm_120`, where
  host-side `session.update_geometry()` can take ~10.4 ms at turbo and jump by
  ~6 ms under CPU frequency scaling while waiting on the GPU), report GPU
  `session.run_until("finished")` timing as the primary device metric when the
  host step exceeds the GPU delta, or pin the CPU governor for the timed
  window. Always state which protocol was used and report both `update_geometry`
  and `run_until` alongside end-to-end `us/atom` so host frequency shifts are
  never misread as kernel variance.
- OpenMP deployment qualification uses
  `benchmarks/openmp_full_property_qualification.py` with fresh 1/2/4/8-thread
  MACEField processes for energy, forces, stress, polarization, BEC, and
  polarizability on the direct route. Prove worker participation,
  tile-width 1/4/8/16 parity, and nontrivial speedup.

## Verification

Run `pytest benchmarks/tests` for changes covered by those contracts. Parse
and validate every emitted record. Lockstep reports are correctness evidence,
not performance measurements; use separate single-pipeline benchmarks for
timing and do not add stage capture/replay around the live comparison path.
