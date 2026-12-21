# Batch relaxation with TorchSim and AtomBatch

Use one staged Symmetrix calculator to relax independent structures with
different numbers of atoms. Each structure keeps its own cell, FIRE optimizer
state and stopping decision. The example writes the final geometry, energy and
forces for **every** input frame, including those that reach the step limit.

| Choose | How it runs | How to limit the batch |
|---|---|---|
| TorchSim | FIRE advances a packed tensor of positions. Finished systems leave the tensor. | Split a large input file into smaller groups before running. |
| AtomBatch | The scheduler groups force requests from independent ASE FIRE optimizers. | Adjust `max_active` in the example (32 by default). |

Both drivers use the same fixed-cell, unconstrained, fully periodic setup.
The script is a standalone example for this checkout. It uses the public
`JoinedBatchEvaluator` API through a TorchSim model or an AtomBatch
`FunctionBackend`. It does not require a Symmetrix plugin in either package.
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

For AtomBatch, install the following packages.

```bash
python -m pip install "ase==3.30.0" "matscipy==1.3.1" "atombatch==0.2.3"
```

## Prepare the input

Download {download}`relax_batch.py <examples/relax_batch.py>` or use
`docs/user/examples/relax_batch.py` in the source tree. The script takes a
compact two-interaction standard MACE (MH-0) JSON and a multi-frame ASE
file. The model must cover all input elements and admit staged FP32 evaluation.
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
python relax_batch.py torchsim model.json input.extxyz torchsim.extxyz --fmax 0.05 --steps 200
python relax_batch.py atombatch model.json input.extxyz atombatch.extxyz --fmax 0.05 --steps 200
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

Both drivers pass groups of two or more structures to
`JoinedBatchEvaluator`. A single structure can remain after the others
converge, or arrive alone from the scheduler. That request uses the same
calculator's single-structure path.

```{literalinclude} examples/relax_batch.py
:language: python
:pyobject: make_evaluator
```

### TorchSim

The example keeps the TorchSim optimizer on CPU in FP64 and evaluates the
potential in FP32. It passes positions through ASE and supplies explicit
forces. No PyTorch autograd graph connects the energy to the coordinates.
The trajectory IDs in `system_extras` follow whole systems through
`state[keep]`. They map each packed position block back to its original
ASE object and neighbor cache. Slice whole systems only and preserve atom
order, species and cells.

```{literalinclude} examples/relax_batch.py
:language: python
:pyobject: relax_torchsim
```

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
