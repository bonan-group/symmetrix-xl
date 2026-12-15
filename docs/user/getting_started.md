# Getting Started

Install the Python frontend and the default CPU/OpenMP backend from a source
checkout:

```bash
git clone --recursive https://github.com/bonan-group/symmetrix-xl.git
cd symmetrix-xl
uv venv
source .venv/bin/activate
python tools/symmetrix_build.py install --backend cpu --cpu-target native
symmetrix backend list
symmetrix doctor
```

Use `--cpu-target x86-64-v3` for a portable deployment build. The frontend
loads exactly one backend per process; inspect choices with `symmetrix backend
list` or select one explicitly with `SYMMETRIX_BACKEND=cpu` before importing a
calculator.

Run the built-in benchmark on a deterministic, rattled 6x6x6 SrTiO3 supercell
(1,080 atoms) with the MACE-OMAT-0 medium checkpoint:

```bash
uv pip install mace-torch
symmetrix bench
```

The benchmark uses direct execution and the capacity profile, defaults to
FP32, and reports median `us/atom` and atoms per second. `--model` accepts a
local checkpoint or extracted JSON path, as well as a name recognized by
MACE's `mace_mp` downloader. Symmetrix-XL caches a compact extraction restricted
to the benchmark species and reuses it on subsequent runs. This workload-local
benchmark cache is not the recommended deployment export; retain the full
checkpoint species domain as described in {doc}`models`. When the original
checkpoint and MACE-Torch are available, an untimed reference evaluation also
validates energy, forces, and stress; JSON-only inputs report an explicit skip.
Adjust `--dtype`, `--threads`, `--warmups`, and `--repeats` for a qualification run.
For a large cell, use `--skip-validation` to avoid constructing the separate
MACE-Torch reference model:

```bash
symmetrix bench --supercell-repeat 20 --skip-validation
```

Timing is finalized before reference validation begins. If the reference
calculation runs out of memory, Symmetrix-XL retains and reports the benchmark
result and marks validation unavailable.
It fails clearly if the selected direct backend or required JIT artifact is
not available; it does not fall back to a slower path.

```python
from ase.spacegroup import crystal
from symmetrix import Symmetrix

a = 3.905
atoms = crystal(
    symbols=["Sr", "Ti", "O"],
    basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
    spacegroup=221,
    cellpar=[a, a, a, 90, 90, 90],
)
atoms.calc = Symmetrix("srtio3-mace.json")
print(atoms.get_potential_energy())
```

This is the first-class path: FP32, `direct`, and capacity-aware plan selection
are the defaults. Two-interaction models require an admitted contract and a
usable FP32 host or device JIT artifact; prepare one as shown in
{doc}`execution`. Admitted single-layer models use built-in direct execution.
They do not need an R1 artifact, although capacity planning may specialize
their M0/R0 operators.
Request `dtype="float64"` explicitly for high-precision evaluation and prepare
the matching FP64 artifact when specialization is required. mace-torch is the
reference implementation and comparison path.

See {doc}`models` to create `srtio3-mace.json`, {doc}`execution` for direct plans
and capacity, and {doc}`backends` for CUDA/HIP installation.


## Opt in to staged execution in ASE

Use an exported compact `srtio3-mace.json` that admits staged execution. To
warm the host cache before running ASE, use:

```bash
export SYMMETRIX_BACKEND=cpu
export SYMMETRIX_JIT_CACHE="$HOME/.cache/symmetrix/execution-jit"
symmetrix prepare srtio3-mace.json --stages --backend host --precision float32
```

Then evaluate with ASE. This example uses a periodic one-cell SrTiO3 structure.

```python
from ase.spacegroup import crystal
from symmetrix import Symmetrix

atoms = crystal(
    ["Sr", "Ti", "O"],
    basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
    spacegroup=221,
    cellpar=[3.905, 3.905, 3.905, 90, 90, 90],
)
calc = Symmetrix(
    "srtio3-mace.json", dtype="float32", execution_pipeline="staged"
)
atoms.calc = calc
print(atoms.get_potential_energy(), atoms.get_forces())
print(calc.execution_pipeline, calc.staged_mechanism, calc.staged_target)
print(calc.staged_recipe, calc.staged_stage_variants)
```

The cache warm-up is optional when the selected policy permits compilation on
a miss. Keep the model, precision, and target consistent between preparation
and evaluation. For CUDA or HIP, select the installed backend before starting
Python. The staged target follows the loaded device on implemented routes.
See {doc}`/reference/cli` for precision and cache options, and
{doc}`/reference/execution_support_matrix` for family and target qualification.

For independent structures with a standard staged MH0 model, use
`calc.evaluate_batch([atoms, atoms.copy()])`. For repeated trajectory batches,
use `symmetrix.JoinedBatchEvaluator`. See
{doc}`/reference/python_api` for admitted batch routes, properties, and
per-trajectory source tokens. For the staged LAMMPS setup, see {doc}`lammps`.
