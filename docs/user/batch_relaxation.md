# Batch relaxation with TorchSim and AtomBatch

Use one staged Symmetrix calculator to relax independent structures with
different numbers of atoms. Each structure keeps its own cell, FIRE optimizer
state and stopping decision. The example writes the final geometry, energy and
forces for **every** input frame, including those that reach the step limit.

| Choose | How it runs | How to limit the batch |
|---|---|---|
| TorchSim | Native FIRE advances packed device tensors. Finished systems leave and pending systems refill the batch. | Set `--max-active` and optionally `--max-atoms`. |
| AtomBatch | The scheduler groups force requests from independent ASE FIRE optimizers. | Adjust `max_active` in the example (32 by default). |

Both drivers use the same fixed-cell, unconstrained, fully periodic setup.
The native TorchSim example uses `symmetrix.torchsim` with the selected
Symmetrix device. The AtomBatch example uses the public `JoinedBatchEvaluator`
API through an AtomBatch `FunctionBackend`.
For evaluation without optimization, see {doc}`batch_evaluation`.

## Install one driver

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
The model selects the native device from the loaded backend.

For AtomBatch, install the following packages.

```bash
python -m pip install "ase==3.30.0" "matscipy==1.3.1" "atombatch==0.2.3"
```

## Prepare the input

Download {download}`torchsim_relax.py <examples/torchsim_relax.py>` for
native TorchSim or {download}`relax_batch.py <examples/relax_batch.py>` for
AtomBatch and the original host-staging example. Both scripts are available
in `docs/user/examples/` in the source tree. They take a compact
two-interaction standard MACE (MH-0) JSON and a multi-frame ASE file. The model must cover all input elements and admit staged FP32 evaluation.
See {doc}`models` for conversion, including {ref}`metatrain-export`.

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
your workload and available device memory. Use `--bridge host` to compare the
ASE/NumPy staging path.

The native example uses the public Python interface:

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

## How the adapters work

### Native TorchSim

The default optimizer state is FP64 and the staged potential is FP32.
On CUDA, FIRE and the bulk positions, energies and forces stay on the
device. The DLPack bridge synchronizes PyTorch and Kokkos before returning
independent output tensors. Python handles queue management, trajectory IDs
and per-system convergence data. A packing change rebuilds active neighbor
graphs using the resident evaluator. Unchanged batches reuse their native
neighbor caches. The adapter supplies explicit energies and forces, with
no PyTorch autograd graph. For the tensor and ownership contracts, see
{doc}`/reference/python_api`.

### Host-staging examples

AtomBatch and the original CPU TorchSim example pass groups of two or more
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

For a comparison with serial ASE FIRE, the source checkout includes
`benchmarks/mh0_applications.py` and `benchmarks/mh0_compare.py`. Those
drivers generate their own SrTiO₃ workloads.
