# Models and Properties

| Family (`model_type`) | Core properties | Staged execution | Batches | Alchemical mixing | LAMMPS pair style |
|---|---|---|---|---|---|
| **Standard MACE / MH-0** (`MACE`) | Energy, per-atom energies, forces, stress | Yes (1- and 2-layer, FP32/FP64) | Yes (whole-module & staged) | Yes (2-layer, whole-module & staged) | `symmetrix/mace[/float32]/kk` |
| **MACEField** (`MACEField`) | Above + polarization, Born effective charges, polarizability | Yes (2-layer, FP32) | Yes (whole-module & staged) | Yes (2-layer, staged FP32 v4 `pre_linear_up`) | `symmetrix/mace[/float32]/kk` |
| **MACELES** (`MACELES`) | Standard MACE + `les_energy`, `mace_les_energy`, `latent_charges` | Yes (FP32) | Yes (whole-module & staged) | No | No |
| **MACE-MH-1** (`MACE_Nonlinear`) | Energy, per-atom energies, forces, stress | Yes (FP32/FP64) | Yes (whole-module & staged) | No | `symmetrix/mace[/float32]/kk` |
| **MACE-POLAR-1** (`MACE_Polar`) | Energy, forces, stress, total dipole | Yes (S/M/L, 1–3 layers, FP32/FP64) | Yes (whole-module & staged) | No | `symmetrix/mace/polar[/float32]/kk` (one rank by default, MPI with explicit PME) |

See {doc}`/reference/execution_support_matrix` for backend- and
precision-specific qualification details.

- **Standard MACE**, including MACE-MH-0, supports energy, free energy,
  per-atom energies, forces, and stress through both whole-module `direct` and
  `staged` execution.
- **MACEField** adds polarization and qualified analytical response properties,
  plus the `FieldAwareCalculator` and `FieldContributionCalculator` helpers for
  field-dependent workflows.
- **MACELES** combines a two-interaction MACE backbone, learned scalar charge
  readouts, and monopole electrostatics in one fitted model. It supports energy,
  free energy, per-atom energies, forces, stress, `les_energy`,
  `mace_les_energy`, and `latent_charges` on whole-module and staged FP32 routes.
- **MACE-MH-1** supports generated whole-module direct and staged execution for
  admitted nonlinear contracts. Each interaction declares and validates its own
  tied UVU channel multiplicity; the second edge width is not derived from the
  first. A model trained with `apply_cutoff=True` (mace-torch's default) is
  refused: its edge functions do not vanish at `r_max`, so only
  `apply_cutoff=False` models, such as MACE-MH-1, run on the direct route. Use
  `mace-torch` for the reference implementation.

## MACE-POLAR-1

**MACE-Polar** (`MACE_Polar`, the MACE-POLAR-1 checkpoints) adds
polarisable electrostatics on the same neutral backbone engine as MH-1, but
it is a separate public evaluator. Total charge, total spin, Fermi level,
and the external electric field are graph inputs; energy, forces, stress,
and total dipole are public outputs. The family-owned native transaction
performs the backbone forward, Polar recursion and electrostatics, seeded
backbone reverse, and final result composition. Python supplies compact
inputs and receives compact public outputs only.

One solver-neutral JSON serves both boundary conditions. With
`polar_electrostatics="auto"`, a fully non-periodic system uses exact
real-space electrostatics. Periodic inputs use direct-reciprocal electrostatics
unless the backend, FFT provider, multipole order, and fully periodic system
size admit automatic PME selection. OpenMP and CUDA builds
with an FFT provider can select PME at 40 million atom-modes. Select
`polar_electrostatics="direct_reciprocal"` explicitly to reproduce the strict
periodic frozen-oracle configuration. FP32 and FP64 are
qualified on CPU and CUDA for the released M checkpoint, including E, EF,
EFS, and dipole; isolated public stress is exactly zero. HIP `gfx1151` is
runtime-qualified from source builds only for Polar S/M/L in FP32/FP64
direct execution on single-GPU molecule, slab, and bulk energy, forces, and
stress workloads. This HIP qualification excludes wheels, other HIP architectures,
distributed execution, and PME.
CUDA real-space reverse automatically uses the bounded-memory
`pair_atomic` strategy.
`materialized_forward` is only a forced internal experiment.

Strict frozen-oracle comparisons use `num_spline_points=4096` when loading a
checkpoint, or `--num-spline-points 4096` when exporting JSON. This controls the
backbone's radial approximation, not the electrostatic solver. The ordinary
256-point default is unchanged; converge this resolution against the accuracy
required by the calculation rather than assuming it meets the oracle tests'
tight force and stress tolerances.

In recorded CPU FP64 singlet checks for the S/M checkpoints (molecule, slab,
and bulk, with direct-reciprocal electrostatics), the default 256 points gave
force errors up to `7.4e-4 eV/Angstrom` and an M bulk dipole error of
`2.3e-6 e Angstrom`. Direct execution exceeded the corresponding
strict frozen bounds (`5e-6 eV/Angstrom` and `1e-6 e Angstrom`). Explicit
4096-point sampling met those bounds for the measured cases; this is not a
universal convergence guarantee for other models or configurations. Selecting
FP64 alone does not remove radial interpolation error.

Whole-model direct execution uses the artifact-free portable `pair_spline_v1`
backbone by default (and can optionally load a contract-matched generated
backbone artifact) while the Polar electrostatic program remains native;
Polar S, M, and L exports with a `native_tree_stage` block for each interaction support
`execution_pipeline="staged"` in ASE, multi-structure batch evaluation
(`evaluate_batch` / `JoinedBatchEvaluator`), and
`execution_stage_pipeline staged` in LAMMPS. Generated keep-last execution
recognizes the single-layer scalar-only S topology with a linear energy
readout, and the canonical `512x0e+512x1o` final product with a scalar-only
nonlinear energy readout. Unsupported keep-last layouts fail explicitly.
Checkpoint extraction may use Python and PyTorch;
JSON evaluation does not require Python. LAMMPS uses the same native evaluator through
`symmetrix/mace/polar/kk` (and `symmetrix/mace/polar/float32/kk`), with one rank
owning the complete system by default. For distributed PME on OpenMP or CUDA,
see {doc}`lammps`.

The scalar-only, one-interaction S backbone supports specialized generated
`direct` execution, including its linear
energy readout, retained features, and the Polar chain's seeded reverse.
Focused CPU, CUDA sm120, and HIP gfx1151 checks cover FP32/FP64, released-S
frozen comparisons, and synthetic force/stress derivatives. HIP evidence is
limited to single-device source builds without PME.

## MACE model contracts and usage

For MH-1-style backbones, channel equality is required only within one
interaction's tied UVU paths. Different interactions may use different edge
channel counts; admission reports the failing layer and invariant when a layer
is internally inconsistent. Ordinary MH-1 still requires its scalar-final
layout. Polar generated keep-last admission requires consistent hidden,
product, retained-feature, and readout layouts under the scalar-only S policy
or the supported scalar-plus-vector policy. `direct` requires a
contract-matched artifact and refuses a missing, stale, or unrecognized
keep-last schedule instead of falling back to another implementation.

MACE-MH-1 direct execution is compositional. Each non-final layer's symmetric
product uses the canonical M0 operator shared with standard MACE, while the
final scalar layer uses canonical M1. MH-1 retains its model-specific density
normalization, conditioned messages, gates, product linear, skip, readout,
tensor-product work, and reverse stages.

Artifact provenance is per component: the full MH-1 plugin and every product
layer M0/M1 module independently report `prebuilt`, `cache`, or `runtime`
origin. An installed M module can be reused by both model families without
implying that the full MH-1 program was prebuilt. Device composition uses module
ABI v5, plan v7, and JIT generation 20; the host plugin uses ABI v7 (see
{doc}`/developer/jit_and_artifacts`).

Compact Symmetrix-XL JSON is the preferred interchange format. Loading an
ordinary MACE checkpoint can require the optional `mace-torch` dependency.
MACEField checkpoints should be exported to compact JSON because the
field-aware upstream modules are not yet present in upstream MACE.

Convert a local ordinary MACE checkpoint after installing the optional
converter extra (or `mace-torch` in an isolated environment):

```bash
python -m pip install "symmetrix-xl[mace]"
symmetrix_extract_mace \
    --model mace-omat-0-medium.model \
    --output srtio3-mace.json
```

Useful export options include `--num-spline-points` (default `256`; use `512`
for FP64 MACE-OMAT-0 stress or `4096` for strict Polar oracle tolerances),
`--r1-spline-points`, `--spline-grid-min`, `--head`, and `--export-model`. See
{doc}`/reference/cli` for the complete flag reference.

### Original MACE-MP-0 checkpoints and short contacts

The original MACE-MP-0 radial networks can produce large force errors for
short contacts at the default 256 spline points. Symmetrix warns when it
recognizes these networks during conversion or model loading, including in
compact JSON. MACE-MP-0b3 Medium uses an Agnesi distance transform and
density-normalized interactions. It substantially reduced the spline errors
in the short-contact cases tested for issue 99. Changing checkpoints changes
the underlying potential, so validate the new checkpoint on your application.

To examine an existing model, run the diagnostic on representative structures
or a trajectory. Use the same inputs at both resolutions to check how much
the radial deviations shrink.

```bash
symmetrix check-splines model.json initial.xyz trajectory.extxyz
symmetrix check-splines model.json initial.xyz trajectory.extxyz --num-spline-points 1024
```

The neighbor skin controls neighbor-list reuse. Spline spacing depends on
the radial grid and cutoff. See {doc}`/reference/cli` for the diagnostic
and its JSON output.

(metatrain-export)=
### Convert a Metatrain MACE checkpoint or metatomic model

Install `symmetrix-xl[metatrain]` in the conversion environment and choose
the command for the file you have. Only load checkpoints from a trusted
source. The resulting JSON can run without Metatrain.

**Exported metatomic model (`.pt`).** Use the deployment file directly.

```bash
python -m pip install "symmetrix-xl[metatrain]"
symmetrix_extract_mace --model model.pt --output model-from-deployment.json
```

**Training checkpoint (`.ckpt`).** Install the same extra. Import
`metatomic.torch` in the converter process before PyTorch reads the
checkpoint. This registers the types needed by checkpoints containing
`metatomic.ModelMetadata` and avoids a deserialization error in a fresh
process.

```bash
python -c 'import metatomic.torch; from symmetrix.cli.extract_mace import main; main()' \
    --model model.ckpt --output model.json
```

Both paths restore the energy scale and per-element composition baseline
stored outside the MACE backbone. The converter expects a standard scalar
MACE energy head in eV and coordinates in Å. It assumes those units for
empty metadata on imported native MACE models. Exported nonlinear readouts
must use SiLU. Custom heads, extra embedding inputs and additive models
other than composition are unsupported.

#### Check the converted model

If you have the deployment file, compare predictions on a held-out periodic
frame with the same energy head. Run this in the conversion environment
with `SYMMETRIX_BACKEND=cpu`. Keep only the JSON paths you produced.

```python
import numpy as np
from ase.io import read
from metatomic_ase import MetatomicCalculator
from symmetrix import Symmetrix

atoms = read("validation.extxyz", index=0)

def evaluate(calc):
    frame = atoms.copy()
    frame.calc = calc
    return frame.get_potential_energy(), frame.get_forces(), frame.get_stress()

e0, f0, s0 = evaluate(MetatomicCalculator("model.pt", device="cpu"))
for path in ("model.json", "model-from-deployment.json"):
    e, f, s = evaluate(Symmetrix(path, dtype="float64"))
    print(path, abs(e - e0), np.max(abs(f - f0)), np.max(abs(s - s0)))
```

The columns give the absolute energy difference (eV) and the largest
absolute component differences in forces (eV/Å) and stress (eV/Å³).
Check these against your application's tolerances on representative cells.
Then use your JSON with {doc}`getting_started` or, for eligible MH-0 models,
{doc}`batch_relaxation`.

### Choose the element domain and export format

Omitting `--chemical-symbols` and `--atomic-numbers` produces the preferred
universal export and retains the checkpoint's complete element domain. The
compact radial representation stores the shared radial model once with
element-indexed parameters, and nonlinear MACE models use the same full-domain
principle. It does not add a separate radial spline table for every element
pair, avoiding quadratic pair-table growth. A universal file still contains
the checkpoint's element-indexed learned parameters and can therefore be
larger than a deliberately restricted subset, but it can be reused across
compositions. Use an explicit element subset only for an intentionally
restricted deployment; nonlinear MACE models reject subsets.

Every export is written in format version 4: the first readout and the
H1->H2 skip are stored without the inverse of `interactions[1].linear_up`
(`h1_affine_mode` `m0_composite`, or `pre_linear_up` for first-interaction
residual and MACEField models). Format-1 files (the retired pair-spline
format) are rejected and the checkpoint must be re-exported with
`symmetrix_extract_mace`. Format-2 compact files carry that inverse; convert
one without the checkpoint:

```bash
symmetrix_recompose_mace_json --input old.json --output new.json
```


The command retains all compatible prediction heads. It does not download a
model; obtain a checkpoint from its model provider, then use the resulting JSON
in the calculator. For a GPU LAMMPS run, add
`--prepare-jit-device-artifact` during conversion on the deployment GPU.
`mace-torch` and its PyTorch dependencies are optional and can be a large
download; JSON-only evaluation does not require them.

### Export and evaluate MACELES

An upstream `MACELES` or `FoundationMACELES` checkpoint is converted with the
same command. The exported JSON has `model_type: "MACELES"` and an intrinsic
`les` section. Every `Symmetrix` calculation evaluates the complete fitted
model on either the whole-module default (`FP32`/`FP64`) or staged (`FP32`)
route, including multi-structure batches (`evaluate_batch` and
`JoinedBatchEvaluator`):

```python
calculator = Symmetrix("trained-mace-les.json", execution_pipeline="staged")
energy = calculator.get_potential_energy(atoms)
les_energy = calculator.results["les_energy"]
latent_charges = calculator.results["latent_charges"]
```

`mace-torch` is the reference implementation. MACELES requires exactly two
interactions and supports fully periodic or nonperiodic structures. Mixed
periodicity, fixed-workspace plans, alchemical coefficients, distributed
evaluation, Metal, and LAMMPS are outside its supported boundary. See
{doc}`/mace_les` for schema, diagnostics, and qualification details.

### Check standard MACE export restrictions

One-interaction MACE models using the invariant correlation-2 nonlinear
readout are supported with canonical equal-channel hidden irreps. This includes
both the `L_max=1` single-v2 layout and the earlier `L_max=2` single-layer
layout. Their compact JSON contains only the M0 and R0 execution contracts.

The exporter refuses standard-MACE options that the JSON cannot represent and
names the option: a model without `scale_shift` (plain `MACE`),
`embedding_specs`, `use_agnostic_product`, `use_last_readout_only`, a readout
other than MACE's linear and non-linear readout blocks (such as
`NonLinearBiasReadoutBlock`), and a non-linear readout gate other than SiLU.
Each interaction's product may use correlation order 1, 2 or 3, also mixed
per layer (for example `correlation=[3, 2]`); higher orders are refused. A
multi-head model needs the same order in every layer: selecting a head with
MACE's `remove_pt_head` rebuilds every product with the first one's order, so
mixed orders are refused there.

### Reuse generated operators

The installed generated-operator catalog covers the verified foundation-model
contracts, not every valid compact model. Aliases of a verified model share its
canonical artifact identity. A different channel width, angular cutoff,
operator structure, exact backend target, or weighted-edge/alchemical contract
has a different identity and is generated at runtime, then reused from the JIT
cache. The model remains supported when a local compiler is available; absence
from the installed catalog is not a request to load a merely similar binary.

(model-committees)=
### Select a head or evaluate a committee

Multi-head JSON models retain every head. Select one with `head=` and inspect
`calculator.available_heads`. `SymmetrixEnsemble` provides same-process,
sequential committee evaluation; it returns mean values, member values with
the `_comm` suffix, and population variance with the `_var` suffix.

An ordinary ASE calculation can request the standard properties directly:

```python
atoms.calc = Symmetrix("srtio3-mace.json")  # FP32 by default
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()
```

Use `Symmetrix("srtio3-mace.json", dtype="float64")` when higher numerical
precision is required.

To compare predictions from two compatible model files, request the mean
and spread for the same structure. The members must agree on model type,
cutoff, element mapping, precision, neighbor skin and property support.

```python
import numpy as np
from ase.io import read
from symmetrix import SymmetrixEnsemble

atoms = read("input.extxyz", index=0)
committee = SymmetrixEnsemble(
    model_files=["member1.json", "member2.json"], execution_pipeline="staged"
)
committee.calculate(atoms, properties=["energy", "forces"])
print(committee.results["energy_comm"])  # one energy per member
print(committee.results["energy"], np.sqrt(committee.results["energy_var"]))
print(committee.results["forces"].shape)  # (atoms, 3)
```

The square root gives the population standard deviation in eV. Committee
disagreement alone does not establish an error bound.

### Add a finite-field correction to an ASE calculator

Use a field-free ASE calculator for the baseline and a MACEField model
covering the same atoms for the change induced by a field. For additive
properties the combined result is the baseline plus the MACEField prediction
at the requested field minus its zero-field prediction.

```python
from ase.io import read
from symmetrix import FieldAwareCalculator, Symmetrix

atoms = read("input.extxyz", index=0)
base = Symmetrix("model.json")
field = Symmetrix("macefield.json", dtype="float32")
atoms.calc = FieldAwareCalculator(base, field, electric_field=[0.0, 0.0, 0.01])
print(atoms.get_potential_energy(), atoms.get_forces())
```

Use the field units and convention of the exported model. To obtain just
the correction, use `FieldContributionCalculator(field, electric_field=...)`.
Electrical response properties come from the requested-field evaluation.
Neither wrapper accepts alchemical mixing.

### Mix elements without retraining

Standard two-interaction compact MACE models also support training-free
alchemical message mixing. The usual element-wide form keeps the input
structure unchanged and selects every reference atom during evaluation:

```python
calculator = Symmetrix(
    "mace-omat-0.json",
    alchemical={"Sr": {"Sr": 0.5, "Ba": 0.5}},
)
```

`ElementMixture` exposes the normalized request for fraction updates.
To mix only the first site, use a zero-based atom index and the atomic
numbers of the two candidates. Here site 0 is Sr and the model covers
both Sr (38) and Ba (56).

```python
from symmetrix import AlchemicalConfig, AlchemicalPair, Symmetrix

site = AlchemicalConfig(
    groups=[[AlchemicalPair(0, 38)], [AlchemicalPair(0, 56)]],
    weights=[0.5, 0.5],
)
calculator = Symmetrix("mace-omat-0.json", alchemical=site, execution_pipeline="staged")
```

Each group has one weight. Keep the atom ordering fixed and supply the
desired coefficients explicitly. `AlchemicalConfig` does not normalize them.

Foundation parameters and concrete virtual species are unchanged. Global
virtual-copy slots carry finite nonnegative coefficients, with physical-atom
energy/force reduction and stress support. Alchemical mixing runs on:

- whole-module `direct` two-interaction standard `MACE` (requiring weight-aware
  artifacts),
- staged two-layer standard `MACE` (untiled and tiled, FP32 and FP64, including
  joined batches), and
- staged two-layer `MACEField` with the v4 `pre_linear_up` basis (untiled FP32,
  including field responses).

See {doc}`/reference/python_api` (*Alchemical Message Mixing*) for exact
configuration options and unsupported model features.

For host OpenMP/OpenBLAS setup and runtime checks, see
{doc}`/developer/build_and_test`.

The generic edge tensor-product evaluator is retained only as a debug oracle
for contract diagnosis, not as a direct-execution fallback. This is
distinct from the node-local self-connection contraction used on CUDA.
