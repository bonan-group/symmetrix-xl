# Batch evaluation and molecular dynamics

Choose the interface according to what changes from one evaluation to the next.

| Task | Interface |
|---|---|
| Score a collection once | `calc.evaluate_batch` |
| Return detached ASE structures with cached properties | `symmetrix.singlepoint_batch` |
| Advance independent trajectories with a shared calculator | `JoinedBatchEvaluator` |
| Update a fixed set of periodic systems and get detached ASE snapshots | `SimulationBatch` |
| Run batched small-cell NVE, NVT, or NPT MD | {doc}`batch_md` |
| High-throughput fixed-cell or variable-cell relaxation | {doc}`batch_relaxation` |
| Evaluate several models on the same structure | {ref}`model-committees` |

The examples use the `input.extxyz` and `model.json` described in
{doc}`batch_relaxation`. They need ASE and Symmetrix. Installing
`symmetrix-xl[neighbors]` adds matscipy for faster neighbor-list construction.
The optimizer packages are optional.

## Score structures once

Use at least two structures. They may have different atom counts and cells.
The returned dictionaries follow input order. Request stress only for cells
with nonzero volume.

```python
from ase.io import read
from symmetrix import Symmetrix

cells = read("input.extxyz", index=":")
calc = Symmetrix(
    "model.json", dtype="float32", execution_pipeline="staged",
    neighbor_skin=0.5, joined_neighbor_skin=0.5,
)
properties = ("energy", "forces", "stress")
rows = calc.evaluate_batch(cells, properties=properties)
for atoms, row in zip(cells, rows, strict=True):
    print(len(atoms), row["energy"], row["forces"].shape, row["stress"])
```

For one structure, attach `calc` to the ASE object and use
`atoms.get_forces()`. The {doc}`/reference/python_api` lists batch properties
and restrictions for each model family, including field and dipole outputs.

For a benchmark that expects ASE structures, use `singlepoint_batch`. It
accepts one structure, a list or an iterator, and handles a final group of
one. Each output has its own `SinglePointCalculator`, so reading an energy,
force or stress uses the saved result.

```python
from symmetrix import singlepoint_batch

scored = singlepoint_batch(calc, cells, properties=properties, batch_size=32)
print(scored[0].get_potential_energy())
```

## Neighbor construction

For staged two-layer MACE with direct execution and a positive neighbor skin,
the default CUDA and HIP path builds one joined graph with Kokkos. Each
structure has its own cell, periodic axes and spatial bins. The device keeps
the neighbor indices and image shifts. ASE supplies positions and cells from
the host, and the native scheduler reads the receiver counts.

Inspect `calc.neighbor_graph_backend` after a call. Set
`SYMMETRIX_NEIGHBOR_BACKEND=host` to use the host builder. CPU uses that
builder by default. Other model routes retain their own backend rules.

## Reuse neighbors across steps

Continue with the calculator and cells above. Give each trajectory a distinct
source token so its neighbor cache follows it across calls. Keep the same
token when replacing a frame of that trajectory. A copy inherits its parent's
token, so assign a new token when branching a replica.

```python
from symmetrix import JoinedBatchEvaluator
from symmetrix.batch import SOURCE_KEY, Source

batch = JoinedBatchEvaluator(calc)
for atoms in cells:
    atoms.info[SOURCE_KEY] = Source()

before = batch.evaluate(cells, properties)
cells[0].positions[0, 0] += 0.01
after = batch.evaluate(cells, properties)
print(after[0]["energy"] - before[0]["energy"])
```

Atomic motion and lattice deformation spend the same skin. Holding a
strained lattice fixed does not reset the skin. Reusing a neighbor list
aligns each atom to the periodic image selected by the coverage check,
without changing the input coordinates. Only a new list resets the reference.

Keep the order stable when possible. The evaluator checks geometry and
rebuilds topology as needed. On the Kokkos path a change in membership or
an exhausted skin rebuilds the joined graph. Without tokens a changed geometry
needs a new list. Keep `joined_neighbor_skin` at least as large as
`neighbor_skin`. Before serializing a trajectory, remove the opaque token
from a copy. For example, use `frame = cells[0].copy()` followed by
`frame.info.pop(SOURCE_KEY, None)`.

## Batch periodic MACE-POLAR-1 with PME

Explicit PME on a CPU/OpenMP or CUDA backend with an FFT provider can batch
the long-range chain as well as the shared backbone. Supply fully
three-dimensional periodic structures and select the same mesh dimensions
and spline order for the batch. The cells and atom counts may differ.

```python
from symmetrix import Symmetrix

calc = Symmetrix(
    "polar.json",
    dtype="float32",
    execution_pipeline="staged",
    polar_electrostatics="pme",
    polar_pme_mesh=(64, 64, 64),
    polar_pme_order=6,
)
rows = calc.evaluate_batch(cells, properties=("energy", "forces", "stress"))
```

The model must admit the selected backbone route. The implementation
processes up to four structures per FFT batch, using independent grids and
cell geometries. It retains transform plans for the full groups and shorter
tails. Each structure keeps its own charge, spin, electric field and
electrostatic interactions. The automatic solver continues to choose its
long-range route independently for each structure.

For small cells with direct reciprocal or real-space electrostatics, pass
`polar_shared_batches=True` to evaluate compatible structures in shared calls.
This is much faster on GPUs. Results then differ from separate evaluation by
rounding, so the option is off by default.

## Advance fixed-cell NVE trajectories

Download {download}`mh0_batch_md.py <../../benchmarks/mh0_batch_md.py>`
next to your script or use the helper in the checkout's `benchmarks`
directory. Continue with `batch` and at least two unconstrained cells above.
This initializes momenta at a nominal 300 K, then runs ten velocity Verlet
steps of 0.5 fs without a thermostat.

```python
import numpy as np
from ase import units
from mh0_batch_md import joined_nve

rng = np.random.default_rng(42)
for atoms in cells:
    scale = np.sqrt(atoms.get_masses()[:, None] * units.kB * 300)
    atoms.set_momenta(rng.normal(size=atoms.positions.shape) * scale)

for step, rows in enumerate(joined_nve(batch, cells, steps=10, dt=0.5 * units.fs), 1):
    totals = [r["energy"] + a.get_kinetic_energy()
              for a, r in zip(cells, rows, strict=True)]
    print(step, totals)
```

The helper updates positions and momenta in place. Keep the group, atom
ordering and cells fixed. Copy each frame and its results before advancing
if you need trajectory history. Check energy drift for your own timestep
and model.

## Update a fixed group with SimulationBatch

Use `SimulationBatch` for one or more unconstrained, fully periodic systems
with a staged FP32 MH-0 model. An external program supplies the new positions
and cells. The Python interface evaluates those geometries and returns
snapshots. It does not advance an integrator.

```python
from ase.io import read
from symmetrix.simulation import SimulationBatch

systems = read("input.extxyz", index=":")
with SimulationBatch("model.json", systems, skin=0.5) as run:
    initial = run.results()
    systems[0].positions[0, 0] += 0.01
    run.update_geometry(systems)
    updated = run.results()

for row in updated:
    print(row["id"], row["energy"], row["atoms"].get_forces(), row["builds"])
```

Keep the same systems, periodicity, species and atom ordering on every update.
By default IDs are the zero-based input indices. Pass `ids=` with one unique
nonnegative signed 64-bit integer per system to supply your own. The detached
ASE snapshots retain single-point energies, forces and stresses after the
context closes.
