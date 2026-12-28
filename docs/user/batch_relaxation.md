# Batch geometry optimization

Use one Symmetrix calculator with an admitted batch route to relax large
libraries of independent structures (for example screening, defect libraries,
or AIRSS searches) with different numbers of atoms and compositions. Each
structure keeps its own cell, optimizer state, and stopping decision. The
downloadable drivers write the final geometry, energy, and forces for
**every** input frame, including those that reach the step limit.

| Choose | How it runs | Ensembles & filters | How to limit the batch |
|---|---|---|---|
| **ASE** (`symmetrix.relax_batch`) | Independent FIRE or LBFGS optimizers share a joined evaluation at each step. | Fixed-cell and variable-cell relaxation with `FrechetCellFilter`. | Set `batch_size` to process fixed groups sequentially. |
| **TorchSim** (`symmetrix.torchsim`) | In-flight FIRE advances packed device tensors; converged structures leave and pending structures refill immediately. | Fixed-cell relaxation or variable-cell relaxation with the Fréchet filter. | Set `--max-active` and optionally `--max-atoms`. |
| **AtomBatch** (`atombatch` + `JoinedBatchEvaluator`) | Scheduler groups force/stress requests from independent ASE optimizers. | Fixed-cell **and variable-cell** relaxation (any ASE optimizer and `cell_filter`, e.g. `FrechetCellFilter`). | Adjust `max_active` in `ab.Scheduler` (32 by default). |

The TorchSim example uses `symmetrix.torchsim` with the selected Symmetrix
device for unconstrained structures. Standard staged FP32 MH-0
models on CPU or CUDA can use the native DLPack tensor bridge for fully
periodic, positive-volume cells. Other admitted batch routes use the
host-staging bridge. Variable-cell FIRE also uses the host bridge.
The AtomBatch workflow uses the public
`JoinedBatchEvaluator` API through an AtomBatch `FunctionBackend`.
For batched small-cell molecular dynamics on the same drivers, see
{doc}`batch_md`. For single-shot or custom batch evaluation, see
{doc}`batch_evaluation`.

## Relax a collection with ASE

Use the built-in function with a Symmetrix calculator and a collection of
ASE structures. The standard installation includes the optimizer dependencies.

```python
from ase.io import read, write
from symmetrix import Symmetrix, relax_batch

calc = Symmetrix("model.json", dtype="float32", execution_pipeline="staged")
cells = read("input.extxyz", index=":")
relaxed = relax_batch(
    calc, cells, optimizer="lbfgs", variable_cell=True,
    fmax=0.05, steps=200, batch_size=32,
)
write("relaxed.extxyz", relaxed)
```

Use `optimizer="fire"` for the default FIRE optimizer. For molecules, omit
`variable_cell` to keep the cell fixed. Variable-cell relaxation requires
fully periodic three-dimensional cells. It uses the maximum row norm of the
ASE filter gradient, which includes lattice degrees of freedom, for stopping.
Each result has a cached energy and forces, plus stress for variable-cell runs.
Read `converged`, `steps`, `max_force`, and `max_gradient` from `atoms.info`.
The input structures and their attached calculators stay intact.

## Install an optional driver

Start with Python 3.12 and a working Symmetrix installation from
{doc}`installation`. The following versions were used for the CPU example.
Choose one driver. AtomBatch does not need TorchSim.

```bash
python -m pip install "ase==3.30.0" "matscipy==1.3.1"
# TorchSim with CPU PyTorch on Linux
python -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "torch-sim-atomistic==0.7.0"
```

For CUDA, install a CUDA-enabled PyTorch distribution compatible with
your device, and the matching Symmetrix CUDA backend (see {doc}`backends`).
The optimizer selects its device from the loaded backend by default.

For AtomBatch, install the following packages.

```bash
python -m pip install "ase==3.30.0" "matscipy==1.3.1" "atombatch==0.2.3"
```

## Prepare the input

Download {download}`torchsim_relax.py <examples/torchsim_relax.py>` for
TorchSim or {download}`relax_batch.py <examples/relax_batch.py>` for
AtomBatch and the original host-staging example. Both scripts are available
in `docs/user/examples/` in the source tree. They take an extracted model
JSON and a multi-frame ASE file. Both default to staged FP32 evaluation.
The TorchSim example also accepts `--execution-pipeline whole-module` and
`--potential-dtype float64` for routes that admit those choices. See
{doc}`batch_evaluation` for the supported batch routes and {doc}`models` for
conversion, including {ref}`metatrain-export`.

Use your own `input.extxyz` or try two displaced cells with a model that
supports Sr, Ti and O. This example writes fresh inputs in the current directory.

```python
from ase.io import write
from ase.spacegroup import crystal

unit = crystal(
    ["Sr", "Ti", "O"],
    basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
    spacegroup=221,
    cellpar=[3.905, 3.905, 3.905, 90, 90, 90],
)
cells = [unit, unit.repeat((1, 1, 2))]
for i, atoms in enumerate(cells):
    atoms.rattle(stdev=0.03, seed=42 + i)
write("input.extxyz", cells)
```

## Run FIRE

Select the backend before starting Python. Replace `model.json` with your
export. Run the command for your installed driver, or run both with separate
output paths to compare them.

```bash
export SYMMETRIX_BACKEND=cpu
python torchsim_relax.py model.json input.extxyz torchsim.extxyz --fmax 0.05 --steps 200 --max-active 32
python relax_batch.py atombatch model.json input.extxyz atombatch.extxyz --fmax 0.05 --steps 200
```

For example, an RTX 5090 with the `cuda13-sm120` backend can run a queue
of 100-atom structures with up to 100 active systems and 10,000 active atoms:

```bash
SYMMETRIX_BACKEND=cuda13-sm120 python torchsim_relax.py \
    model.json input.extxyz torchsim-cuda.extxyz \
    --fmax 0.05 --steps 200 --max-active 100 --max-atoms 10000
```

Each structure must fit the atom budget on its own. Choose the limits for
your workload and available device memory. The default `--bridge auto`
selects a compatible bridge. Use `--bridge host` to explicitly request
ASE/NumPy staging, or `--bridge native` to require the native tensor bridge.

The example uses the public Python interface:

```python
from ase.io import read, write
from symmetrix.torchsim import TorchSimModel, relax

cells = read("input.extxyz", index=":")
with TorchSimModel("model.json", cells, skin=0.5) as model:
    relaxed = relax(
        model, cells, fmax=0.05, steps=200, max_active=100, max_atoms=10000
    )
write("relaxed.extxyz", relaxed)
```

For family-specific configuration, pass a configured `Symmetrix` calculator
to the adapter. For example, this enables relaxation with a Polar model in a
whole-module batch route:

```python
from symmetrix import Symmetrix

calculator = Symmetrix(
    "polar-model.json", dtype="float32", streamed_edges="direct",
    execution_pipeline="whole-module", polar_electrostatics="direct_reciprocal",
)
with TorchSimModel(calculator, cells) as model:
    relaxed = relax(model, cells, fmax=0.05, steps=200, max_active=32)
```

For fully periodic Polar structures on CPU/OpenMP or CUDA with an FFT
provider, use `polar_electrostatics="pme"` and specify the mesh with
`polar_pme_mesh=(64, 64, 64)` and `polar_pme_order=6` in the same
calculator constructor. The joined evaluator groups up to four structures
per FFT batch, retaining their independent cells and long-range fields.
See {doc}`batch_evaluation` for the PME batch example.

This uses the host-staging bridge with the configured potential, including
its head, precision, field, charge or alchemical settings when applicable.
Shared-index alchemical configurations retain the batch route's equal-atom-count
requirement. Use the calculator exclusively while the adapter owns it.

Each structure stops when its largest atomic force norm is below `--fmax`
in eV/Å or after `--steps` updates. A structure can converge at step zero.
The first call may compile artifacts. A successful run can still contain
unconverged structures.

## Check the results

The output file contains one final frame per input in the original order.
Use a fresh output path for each run. Change the filename below if you ran
AtomBatch.

```python
from ase.io import read, write

frames = read("torchsim.extxyz", index=":")
pending = []
for atoms in frames:
    info = atoms.info
    print(info["input_index"], info["steps"], info["converged"],
          info["max_force"], atoms.get_potential_energy())
    forces = atoms.get_forces()
    if not info["converged"]:
        pending.append(atoms)
if pending:
    write("pending.extxyz", pending)
```

Running again on `pending.extxyz` starts fresh optimizers at the saved
positions. Frame indices are local to each input file. The attached ASE
single-point results describe the saved geometry. Attach a calculator again
after moving atoms. These fixed-cell runs request energy and forces only.

## Relax cells with TorchSim

For fully periodic, positive-volume cells, add `--variable-cell` to
`torchsim_relax.py`, or pass `variable_cell=True` to `TorchSimModel`.

```python
with TorchSimModel("model.json", cells, variable_cell=True) as model:
    relaxed = relax(model, cells, fmax=0.05, steps=200, max_active=32)
```

TorchSim advances the lattice and positions with its Fréchet cell filter.
The host bridge passes the current cells to Symmetrix and returns stress
with energy and forces. Each output includes the final cell and stress.
The `max_gradient` field includes atomic and lattice degrees of freedom
for convergence. The `max_force` field reports the physical atomic forces.

## How the adapters work

### Native tensor bridge

The default optimizer state is FP64. The native bridge uses a standard staged
FP32 MH-0 potential. On CUDA, FIRE and the bulk positions, energies and forces
stay on the device. The DLPack bridge synchronizes PyTorch and Kokkos before returning
independent output tensors. Python handles queue management, trajectory IDs
and per-system convergence data. A packing change rebuilds active neighbor
graphs using the resident evaluator. Unchanged batches reuse their native
neighbor caches. The adapter supplies explicit energies and forces, with
no PyTorch autograd graph. For the tensor and ownership contracts, see
{doc}`/reference/python_api`.

### Host-staging bridge

The in-flight TorchSim driver supports all admitted batch model families and
precision/route combinations through the host bridge. This includes standard
MACE (MH-0), MH-1, MACEField, MACELES, Polar and admitted alchemical routes.
The underlying model still executes on the selected Symmetrix backend. With
CUDA-enabled PyTorch, TorchSim FIRE state remains on CUDA while positions and
energy/force results move through host ASE/NumPy arrays at each evaluation.
The host adapter uses trajectory-specific source tokens to reuse neighbor
caches when systems leave or enter the batch. The geometry must
satisfy the selected batch route's admission, including its PBC rules.

The in-flight host bridge, AtomBatch and the original CPU TorchSim example
pass groups of two or more
structures to `JoinedBatchEvaluator`; singleton requests use the same
calculator's single-structure path.

```{literalinclude} examples/relax_batch.py
:language: python
:pyobject: make_evaluator
```

The original TorchSim example is available with
`python relax_batch.py torchsim ...` for comparison. It keeps the optimizer
on CPU in FP64 and passes positions through ASE. Whole-system trajectory IDs
preserve the original atom order, species and cells.

### AtomBatch

`FunctionBackend` hands a group of snapshots to the shared evaluator.
Return results in request order. The task name restores input order when
tasks finish at different times. Keep the scheduler's source tokens on
snapshots during evaluation and remove them before writing files.
`task.ok` reports successful execution. Check the force criterion separately.

```{literalinclude} examples/relax_batch.py
:language: python
:pyobject: relax_atombatch
```

#### Variable-cell relaxation with AtomBatch

Because `JoinedBatchEvaluator` computes per-structure stress for periodic
cells, AtomBatch's `ab.relax` supports simultaneous atomic-position and
unit-cell relaxation via any ASE cell filter (such as `FrechetCellFilter`).
`ab.relax` automatically requests `("energy", "forces", "stress")` whenever
`cell_filter` is set:

```python
import atombatch as ab
from ase import units
from ase.filters import FrechetCellFilter
from ase.io import read, write
from symmetrix import JoinedBatchEvaluator, Symmetrix
from symmetrix.batch import SOURCE_KEY

cells = read("input.extxyz", index=":")
calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
    joined_neighbor_skin=0.5,
)
joined = JoinedBatchEvaluator(calc)

def evaluate(frames, properties=("energy", "forces", "stress")):
    if len(frames) == 1:
        calc.calculate(frames[0], list(properties))
        return [calc.results]
    return joined.evaluate(frames, properties)

scheduler = ab.Scheduler(max_active=min(32, len(cells)))
scheduler.add_model("symmetrix", ab.FunctionBackend(evaluate))
for i, atoms in enumerate(cells):
    task = ab.relax(
        atoms,
        fmax=0.05,
        steps=200,
        cell_filter=FrechetCellFilter,
        filter_kwargs={"scalar_pressure": 0.0 * units.GPa},
    )
    scheduler.submit(task, "symmetrix", name=str(i))

relaxed = [None] * len(cells)
for task in scheduler.run():
    if not task.ok:
        raise task.error
    frame = task.value["atoms"].copy()
    frame.info.pop(SOURCE_KEY, None)
    frame.info["converged"] = task.value["converged"]
    frame.info["steps"] = task.value["steps"]
    relaxed[int(task.name)] = frame

write("relaxed-cells.extxyz", relaxed)
calc.close()
```

For a comparison with serial ASE FIRE, the source checkout includes
`benchmarks/mh0_applications.py` and `benchmarks/mh0_compare.py`. Those
drivers generate their own SrTiO₃ workloads.
