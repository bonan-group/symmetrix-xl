# Benchmarks

This directory contains reproducible performance drivers. It does not serve as
storage for benchmark results, raw profiler captures, generated kernels, model
files, machine-specific run output, or historical qualification reports.

Contributors should read the [repository guidance](../AGENTS.md) and
[benchmark guidance](AGENTS.md) before changing drivers, records, or tests.

## Maintained drivers

Current Python files directly under this directory are the maintained entry
points. Follow the
[MACE-Torch comparison protocol](mace_torch_comparison_protocol.md) for matched
MACE-Torch/cuEquivariance and Symmetrix-XL results intended for the project
README. Names identify the workload or comparison they run. In particular:

- `standard_mace_streamed_benchmark.py` exercises standard MACE streamed-edge
  execution.
- `mh1_standard_mace_comparison.py` runs standard MACE and MH-1 on the same
  deterministic cubic SrTiO3 graph for speed, capacity, parity, and profiling
  comparisons.
- `streamed_edge_release_benchmark.py` runs the milestone current/develop/
  PyTorch energy, forces, and stress comparison in isolated processes. The
  paper-aligned README case uses `--structure srtio3-cubic --repeat 10 --seed
  17`, three warm-up calls, and ten measured complete ASE calls. Each
  implementation runs in a fresh process, and each JSON record stores the cell,
  composition, atom count, cutoff/skin, edge counts, outputs, and timings.
- `ase_omat_md_backend_scale.py` measures OMAT backend scaling through ASE.
- `srtio3_capacity_probe.py` probes a fresh-process GPU capacity point on a
  periodic cubic SrTiO3 workload and records the selected plan and sampled
  memory.
- `a100_srtio3_plan_benchmark.py` measures an explicit speed or capacity plan
  on the same workload. These two drivers generated the single-GPU capacity
  measurements used in the paper; use them only with a prepared compact model
  and a matching GPU backend.
- The remaining analysis, profiling, generation, and validation scripts support
  the workload named by each file. One-off machine-specific probes and
  superseded single-layer or experimental backend drivers are intentionally not
  retained here.
- `lammps_kokkos_comm_device_migration.in` is the portable LAMMPS input for
  Kokkos ownership migration and communication-buffer growth. Site-specific
  launchers and machine paths are intentionally kept out of this repository.
- `polar_mace_serial_benchmark.py` measures the PolarMACE family on one pinned
  physical core and, with `--device cuda`, on the accelerator: the whole
  family's `energy`, `energy+forces`, and `energy+forces+stress` cost in
  `us/atom` with the full graph and long-range context (`n_k`, dense-table
  bytes, correction mode, retention bytes), the equal-shape MH-1 backbone on
  the same prepared graph (verified bit-identical), a stage breakdown, and a
  size ladder. It requires the cached `MACE-POLAR-1-{S,M,L}.model` checkpoints
  and the oracle `graph_longrange` checkout for the extraction. Record source/model hashes, backend, graph facts, and fresh-process timings
  with each result. Use `--mh1-dense-policy generated` and
  `--mh1-dense-policy vendor_fp32` for controlled shared-backbone comparisons;
  use `--execution-profile speed` and `--execution-profile capacity` to retain
  the selected node-state and arena policies alongside the provider. Direct
  records validate the speed-mode request and record capacity-mode overrides.
  See the current execution support matrix for release gates.
- `polar_torch_baseline.py` times the frozen torch oracle stack (mace
  `PolarMACE` + `graph_longrange`) on the same fixtures and protocol, on the
  CPU oracle environment or `--device cuda` through the repository
  environment, giving the reference implementation's own speed for the
  symmetrix comparisons. CUDA defaults to the preserved standard PyTorch/e3nn
  backend; `--backend cueq` creates a separate MACE-Torch+cuEquivariance
  record, verifies the accelerated ops runtime, and checks energy/force/stress
  parity against a fresh e3nn calculator outside the timed region.
- `polar_paper_benchmark.py` compares MACE-Torch and Symmetrix in isolated
  processes on deterministic reconstructions of the MACE-POLAR-1 paper's main
  size/boundary regimes. The suite contains an isolated molecule, a 384-atom
  finite-cluster proxy, the published 48-atom X23 benzene cell, and 64- and
  333-water periodic cells. Run the two `run` workers with the same checkpoint,
  dtype, GPU, warmups, and repeats, then use its `compare` command to verify
  fixture hashes, energy/force/stress tolerances, and synchronized E/EF/EFS
  timing ratios. The water boxes reproduce reported counts and cell sizes, not
  unpublished trajectory frames; every record labels exact structures and
  proxies explicitly. CUDA workers reject an occupied GPU unless
  `--allow-busy-gpu` is supplied. Only EFS timing is like-for-like because the
  pinned MACE-Torch calculator computes forces and stress for every request.

## Paper driver map

The headline paper measurements were generated by these reproducible drivers:

| Measurement | Drivers |
|---|---|
| ASE throughput and MACE-Torch comparison | `streamed_edge_release_benchmark.py`, `mace_torch_cuda_benchmark.py` |
| Single-GPU SrTiO3 capacity | `srtio3_capacity_probe.py`, `a100_srtio3_plan_benchmark.py` |
| LAMMPS fixture generation | `generate_lammps_mace_omat0_md.py` and the public `pair_symmetrix` tests |

The drivers emit machine-readable records only when an output path is supplied.
Keep those records under `benchmarks/.artifacts/`; they are not source data for
the repository and should not be committed.

Drivers may require an existing model checkpoint, compiled extension, GPU, or
external profiler. Use their command-line help and the relevant user or build
documentation to establish the environment and invocation.

## Output and retention

Write generated output beneath `benchmarks/.artifacts/<descriptive-run-name>/`.
The entire `.artifacts` tree is ignored by Git. Raw JSON/CSV logs, profiler
sessions, traces, generated source and binaries, downloaded models, and bulk
per-sample output must not be committed.

Keep raw evidence locally only as long as it is useful for analysis or external
archival. User-facing, current performance claims belong in the README or
documentation and must state the workload and hardware context. A raw artifact
may be added to version control only when a focused test consumes it as a stable
fixture; test fixtures belong with that test rather than in `.artifacts`.

## Four-way MH0 molecular dynamics

The example in `mh0_batch_md.py` uses one `JoinedBatchEvaluator` for a fixed
group of unconstrained ASE cells. Run from the repository root with a verified
installation and an exported MH0 model that supports Sr, Ti and O.

```python
from ase import units
from ase.build import bulk
from symmetrix import JoinedBatchEvaluator, Symmetrix
from benchmarks.mh0_batch_md import joined_nve

calc = Symmetrix("model.json", dtype="float32", execution_pipeline="staged",
                 streamed_edges="direct", execution_profile="capacity",
                 neighbor_skin=0.5, joined_neighbor_skin=0.5)
batch = JoinedBatchEvaluator(calc)
cells = [bulk("Ti", "hcp", a=2.95, c=4.68).repeat((2, 2, n)) for n in (2, 3, 4)]
for i, atoms in enumerate(cells):
    atoms.positions[0, 0] += 0.01 * (i + 1)
    atoms.set_velocities(0.001 * atoms.positions)
for step, results in enumerate(joined_nve(batch, cells, steps=5, dt=0.5 * units.fs)):
    print(step + 1, [result["energy"] for result in results])
```

Each step advances the original positions and momenta by velocity Verlet.
Treat returned forces and the cells as read-only until the next step.
Use at least two distinct cells with full-rank lattices for stress.
The helper attaches one `Source` per cell. Copies preserve that token, so
assign a new one when branching into independent replicas. Restore the same
token by trajectory ID after converting a frame through a format that drops
`Atoms.info`. Avoid writing opaque tokens to trajectory files. The underlying
evaluator returns results in input order. Keep order stable for graph reuse.

For the benchmark, initialize the JIT cache separately if necessary. Use
`matscipy`, select the backend before import, choose a free physical core, and
run each arm in a fresh process. The following assumes CPU 4 is free.

```bash
export SYMMETRIX_BACKEND=cpu SYMMETRIX_JIT_CACHE="$PWD/benchmarks/.artifacts/md-jit"
export OMP_NUM_THREADS=1 KOKKOS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_PROC_BIND=false
python tools/symmetrix_build.py verify
for arm in reference joined serial oneshot; do
    timeout -k 1 57 taskset -c 4 python benchmarks/mh0_batch_md.py model.json "$arm" \
        --repeat 2 --steps 24 --rebuild
done
timeout -k 1 57 taskset -c 4 python benchmarks/mh0_batch_md.py model.json joined --check --mixed
```

The reference repeats one displaced periodic SrTiO3 cell 2×2×1, including
momenta. The other arms evaluate four independent copies. Both use host
neighbor lists, matched skins, energy, forces and stress.
Use `--neighbors automatic` to measure the deployment default separately.
A standalone CUDA cell can select Kokkos while joining uses host lists.
Divide the reference mean microseconds by the joined mean separately for position updates and
fixed-cell NVE. A ratio of at least 0.90 passes. Check the per-cell directed
active and candidate counts before comparing. Joined cache reuse counts are
computed from topology requests minus observed builds, including fixed-cell
fast-path reuse. Two warm steps precede each
loop. Rebuilds use alternating displacements of 0.6 times the skin.
Use `--check` separately for three-step independent parity and reordered,
strained, partially periodic and displaced frames. Use `--profile PREFIX`
only for attribution. `--pipeline whole-module` selects a diagnostic control.

The optional `torchsim` arm uses `torch-sim-atomistic==0.7.0` and PyTorch
in a separate dependency environment. It runs the low-level NVE integrator
on a fixed packed state in float64, retaining the requested model precision.
It checks final positions, momenta, energy, forces and stress against the
plain driver. Its synchronized bridge copies positions and trajectory IDs
to the host and returns model results to the state device. The adapter is
only for this example's fixed cells, ordering and composition. The FIRE
example below explicitly rebinds survivors after slicing whole systems.
Arbitrary repacking, cell dynamics, constraints and gradients are outside its scope.

For a dedicated staged MH0 calculator, try `joined_nve(batch, cells, steps=5,
fixed_group=True)` or benchmark with `--fixed-group`. This experiment caches
input validation and calls the internal joined path on subsequent matching
frames. It requires an exclusively owned calculator with immutable configuration
and no `native_atoms` threshold. A change in order, identity, species, cell,
PBC or metadata keys triggers regular admission. Positions always pass
through the evaluator's usual neighbor and graph checks. Keep this option
off for shared or reconfigured calculators.

## Independent FIRE and NVE workflows

`mh0_applications.py` runs fixed-cell periodic SrTiO3 with one staged FP32
MH0 model, including energy, forces and ASE stress at every evaluation.
Use the verified environment, thread limits and free core above, plus
`ase==3.30.0` and `matscipy==1.3.1`. Only the corresponding optional arms
need `atombatch==0.2.3` or `torch-sim-atomistic==0.7.0` with PyTorch.

```bash
export SYMMETRIX_NEIGHBOR_BACKEND=automatic SYMMETRIX_JIT_POLICY=required
out=benchmarks/.artifacts/applications
mkdir -p "$out"
for driver in serial ase atombatch torchsim; do
    timeout -k 1 57 taskset -c 4 python benchmarks/mh0_applications.py model.json \
        "$driver" relax --count 128 --steps 60 --out "$out/$driver-fire"
    timeout -k 1 57 taskset -c 4 python benchmarks/mh0_applications.py model.json \
        "$driver" md --count 10 --steps 12 --out "$out/$driver-md"
done
python benchmarks/mh0_compare.py --reference "$out/serial-fire.json" \
    --candidate "$out/torchsim-fire.json"
python benchmarks/mh0_compare.py --reference "$out/serial-md.json" \
    --candidate "$out/atombatch-md.json"
```

The seed is 75100 plus the trajectory ID. For 1024 relaxations, repeat
128-cell commands with `--start` at multiples of 128 and distinct output
prefixes. Both comparison arguments accept multiple files. The comparator
reports changed stopping steps and maximum absolute differences at the final
FIRE geometries or across every MD frame. It checks membership and metadata.
Inspect these errors and the individual convergence flags before using rates.

* `serial` uses an independent ASE FIRE or VelocityVerlet instance per cell,
  reusing one Symmetrix calculator sequentially. `ase` feeds real FIRE steps
  via SinglePointCalculator or uses the joined Verlet helper above.
* `atombatch` schedules `relax` or ASE VelocityVerlet with a FunctionBackend.
  Snapshots are sorted by trajectory ID for evaluation and results returned
  in request order. This uses the existing joined evaluator. The bundled
  SymmetrixBackend in 0.2.3 failed the staged stress check. Set `--active`
  to bound concurrent FIRE tasks, keeping all MD trajectories active.
  `--workflow` selects uninterrupted `molecular_dynamics` for MD.
* `torchsim` uses `fire_step` with `ase_fire` or `nve_step` on a packed
  float64 state. The model bridge retains ASE cells, validates IDs, and
  reports synchronized conversion times in microseconds per call.

FIRE drops systems below 0.05 eV/Å and sends a singleton tail to the
single calculator. The 5, 10 and 20 atom cells differ in strain and
displacements. MD uses ten independently strained 400-atom cells at
0.5 fs with thermal momenta sampled at 300 K and zero net momentum.
Use even step counts. The default 0.04 Å MD skin stresses rebuilds.
Use `--md-skin 0.5` for normal reuse or add `--fixed` for dedicated MD.
Timings include workflow initialization, initial evaluation, graph changes,
integration and snapshots. Model construction, warmup, validation and
writing the JSON and companion NPZ are outside the workflow timer.
