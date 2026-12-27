# Getting Started

## 1. Install Symmetrix-XL

Install the base package (Python frontend and CPU/OpenMP backend on Linux
x86-64-v3) from PyPI:

```bash
python -m pip install symmetrix-xl
```

To add a published GPU backend matching your visible hardware:

```bash
symmetrix backend install --arch auto
```

Verify the installed backends and runtime environment:

```bash
symmetrix backend list
symmetrix doctor
```

For custom CPU targets, Apple Silicon (Metal), AMD HIP, or native development,
build from source instead (see {doc}`installation`):

```bash
git clone --recursive https://github.com/bonan-group/symmetrix-xl.git
cd symmetrix-xl
uv venv && source .venv/bin/activate
python tools/symmetrix_build.py install --backend cpu --cpu-target native
```

The frontend loads exactly one backend per process. Inspect choices with
`symmetrix backend list` or select one explicitly with `SYMMETRIX_BACKEND=cpu`
before importing `symmetrix`.

## 2. Evaluate a structure in ASE

Convert a MACE checkpoint to compact JSON once (see {doc}`models`), then load
it with the ASE calculator:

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
atoms.calc = Symmetrix("srtio3-mace.json")  # FP32 whole-module default
print(atoms.get_potential_energy())
print(atoms.get_forces())
print(atoms.get_stress())
```

By default, `Symmetrix` uses FP32, `execution_pipeline="whole-module"`,
`streamed_edges="direct"`, and capacity-aware plan selection. Pass
`dtype="float64"` when higher precision is required. `mace-torch` is the
reference implementation; Symmetrix-XL fails clearly if a required artifact or
contract is missing rather than silently falling back to a slower path.

## 3. Opt in to staged execution

For the staged pipeline used in the v0.3.0 throughput benchmarks, pass
`execution_pipeline="staged"`:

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
    "srtio3-mace.json",
    dtype="float32",
    execution_pipeline="staged",
)
atoms.calc = calc
print(atoms.get_potential_energy(), atoms.get_forces())
print(calc.execution_pipeline, calc.staged_mechanism, calc.staged_target)
print(calc.staged_recipe, calc.staged_stage_variants)
```

Optionally warm the stage cache before running ASE:

```bash
export SYMMETRIX_BACKEND=cpu
export SYMMETRIX_JIT_CACHE="$HOME/.cache/symmetrix/execution-jit"
symmetrix prepare srtio3-mace.json --stages --backend host --precision float32
```

Cache warm-up is optional when compilation on miss is permitted. Keep the
model, precision, and target consistent between preparation and evaluation. On
CUDA or HIP, select the installed backend before starting Python; the staged
target follows the loaded device on supported routes.

## 4. Evaluate multiple structures in a batch

`calc.evaluate_batch([atoms, atoms.copy()])` evaluates multiple independent
structures across all five model families (`MACE`, `MACE_Nonlinear`,
`MACEField`, `MACELES`, and `MACE_Polar`) on admitted whole-module and staged
routes. For repeated trajectory batches, use `symmetrix.JoinedBatchEvaluator`.
Follow {doc}`batch_md` to run multiple small-cell MD trajectories with TorchSim
or AtomBatch, {doc}`batch_relaxation` for high-throughput geometry optimization,
or {doc}`batch_evaluation` for direct batch evaluation APIs. See
{doc}`/reference/python_api` for per-family restrictions.

## 5. Run the built-in benchmark

`symmetrix bench` times a deterministic, rattled 6×6×6 SrTiO₃ supercell (1,080
atoms) with MACE-OMAT-0 medium using whole-module direct execution (FP32,
capacity profile) and reports median `us/atom` and atoms/s:

```bash
python -m pip install "symmetrix-xl[mace]"
symmetrix bench
```

`--model` accepts a local checkpoint, an extracted JSON path, or a `mace_mp`
model name. When both the original checkpoint and `mace-torch` are available,
an untimed reference evaluation validates energy, forces, and stress after
timing completes (JSON-only inputs skip validation). For large cells, pass
`--skip-validation` to avoid building the reference model:

```bash
symmetrix bench --supercell-repeat 20 --skip-validation
```

Adjust `--dtype`, `--threads`, `--warmups`, and `--repeats` as needed. Note
that `symmetrix bench` caches a species-restricted benchmark extraction; for
production deployments, export full-domain JSON as described in {doc}`models`.

## Next steps

- {doc}`ase_md`: single-trajectory NVE, NVT, and NPT molecular dynamics in ASE
- {doc}`lammps_md`: LAMMPS MD and multi-rank MPI deployment (plus {doc}`lammps` for building and pair-style reference)
- {doc}`batch_md` and {doc}`batch_relaxation`: batched small-cell MD and high-throughput geometry optimization via TorchSim and AtomBatch
- {doc}`models`: model families, checkpoint export, multi-head models, and alchemical mixing
- {doc}`execution`: whole-module vs. staged execution, tiling, JIT cache, and fine-tuning
- {doc}`dispersion_corrections`: native D2, D3, and FourierD3 dispersion
- {doc}`backends` and {doc}`metal`: CUDA, HIP, and Apple Metal setup
