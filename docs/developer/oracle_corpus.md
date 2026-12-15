# External numeric oracle corpus

## Purpose and non-negotiable rule

The corpus under `symmetrix/test/data/oracle/` is **external numerical truth** for
Symmetrix correctness tests. Values are produced by pinned upstream
`mace-torch` or `mace-field` implementations, never by Symmetrix, a renderer
mirror, or a hand-written expected value. It makes the fast CPU suite independent
of torch while retaining live torch comparisons as slow drift-detection gates.

**An oracle file may change only through regeneration recorded in
`regeneration.json`.** That file is the active record set for the currently
committed cases, not an append-only log; historical generations remain in Git
history. Each active record names the relevant upstream implementation commits,
model SHA-256, generator command, generation date, and generated case payload
digest. Recorded commands use repository-relative paths and an `oracle-work/`
directory for external inputs and outputs. Substitute your local paths when
reproducing a run. A behavior fix must not be absorbed by editing an expected
number. CI loads the corpus without torch and rejects missing, orphaned, or
digest-mismatched active records. Reviewers must reject oracle diffs that do not
update the active record set; re-recording an existing POLAR, alchemical,
replay, or conformance fixture is forbidden.

## External model boundary

Only numerical results and provenance are committed. **No torch checkpoint,
extracted JSON model, or other model weights are committed to this corpus.**

The generation tool constructs a small deterministic `PolarMACE` test model
from upstream classes in `~/appdir/mace`, pinned at
`22f0809735bd4dd1deba80cf8e16f89913a35ff4`, with graph-electrostatics from
`~/appdir/graph_electrostatics` at
`e0eb8945c21e203656f4e0bbece5d1da488b6753`. This is a reproducible test model,
not a pretrained release. It supplies the POLAR/MH1 backbone, charges, dipole,
charged/triplet inputs, and external-field inputs. Every numerical array comes
from a real upstream `MACECalculator(model_type="PolarMACE")` run. The checkpoint
and extracted JSON are development artifacts under `$HOME/tmp`, not package or
test data.

The compact model is constructed with `torch.manual_seed(20261129)` and these
exact `PolarMACE` arguments. `pbc_handling` is then set with the existing
`prepare_checkpoint(...).set_pbc_handling("mixed_periodic")` helper:

```text
r_max=4.0, num_bessel=4, num_polynomial_cutoff=5,
max_ell=2, interaction_cls=RealAgnosticResidualNonLinearInteractionBlock,
interaction_cls_first=RealAgnosticResidualNonLinearInteractionBlock,
num_interactions=2, num_elements=2,
hidden_irreps=o3.Irreps("4x0e+4x1o"), MLP_irreps=o3.Irreps("4x0e"),
atomic_energies=np.zeros((1, 2)), avg_num_neighbors=4.0,
atomic_numbers=[1, 8], correlation=3, gate=torch.nn.functional.silu,
use_agnostic_product=True, edge_irreps=o3.Irreps("2x0e+2x1o"),
use_edge_irreps_first=True, radial_MLP=[],
heads=["test"], readout_cls=NonLinearBiasReadoutBlock, apply_cutoff=False,
atomic_multipoles_max_l=1, atomic_multipoles_smearing_width=1.5,
field_feature_max_l=0, field_feature_widths=[1.5],
num_recursion_steps=1, field_si=False,
include_electrostatic_self_interaction=False,
add_local_electron_energy=True, kspace_cutoff_factor=1.0
```

An existing checkpoint is always reused and never silently reinitialized;
`--initialize-checkpoint` is required only when the requested checkpoint does
not exist. POLAR extraction uses `num_spline_points=4096`, matching the existing
frozen end-to-end gate.

Seven cases use released upstream foundation checkpoints. URLs and expected
SHA-256 values are pinned in `tools/foundation_oracle.py` and copied into each
manifest:

| Family | Release | Head | SHA-256 |
|---|---|---|---|
| `MACE_Nonlinear` | `mace-mh-1.model` | `omat_pbe` | `a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47` |
| `MACE` | `mace-mpa-0-medium.model` | default | `75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638` |
| `MACEField` | `MACEField-MH-0-omat-dielectric.model` (release 1.0.2) | `mp-dielectric` | `f92e043aaf2cd8879919db8452503553fe7b608cb749d8d169dd96d4aa094aa2` |
| `MACE` | `MACE-OFF23_small.model` at `91a78c5a9c300d1104700d9352c8bfe449227737` | default | `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` |

The generator verifies those exact bytes before running upstream. MH-1 uses
`num_spline_points=4096` and a full-species export. The SrTiO3 MH-1 case has its
own compact export and model digest; consumers must not substitute the older
water-case export. MPA-0 uses `species=[1, 8]` and 4096 spline points for both
interaction layers. MACE-OFF uses `species=[1, 8]` and 4096 spline points.
MACEField water uses `species=[1, 8]`, while the SrTiO3 case requires a separate
`species=[8, 22, 38]` export; both use `head="mp-dielectric"` and 4096 spline
points. MACEField generation uses the pristine `mdi-group/mace-field` release
1.0.2 checkout at `136e4ef040d7c51a5b051a7a609ffb1f29307478`, package version
0.3.15, rather than the `mace-torch`-only POLAR checkout. These qualified exports
keep the observed water-cell force errors below the predeclared 2e-4 float64
bound. Checkpoints and extracted JSON remain external development artifacts.

The MACE-OFF checkpoint is distributed under Academic Software Licence v1.0 for
academic, non-commercial use. Only upstream numerical outputs and provenance are
committed here; the checkpoint is downloaded into the private generation root
and is never committed or redistributed with the corpus.

The committed interface only validates and retrieves numerical reference data;
it does not evaluate Symmetrix or compare candidate results. Checkpoint and
compact-model hashes remain generation provenance. Loading and validating a
committed case never requires either external model file.

The POLAR model family's ASE calculator does not expose BEC or polarizability
properties, so those arrays are not part of the POLAR corpus. MACEField supplies
them as analytic autograd results, not finite differences. No existing live
upstream test is removed or weakened.

## Case matrix

POLAR structures are deterministic 48-atom water arrangements with H/O species,
cutoff 4.0 A, and generic fixed rotations. Six neutral closed-shell cases cover
`bulk`, `slab`, and `molecule` in both `float32` and `float64`. Four additional
48-atom molecule cases cover `charged_triplet` (total charge 1, total spin 3) and
`field` (external field `[0.1, -0.04, 0.02]`) in both precisions. Names have the
form `water48_<geometry>_<channel>_<dtype>`:

| Atoms | Geometry | Channel | Dtypes |
|---:|---|---|---|
| 48 | bulk | singlet | float32, float64 |
| 48 | slab | singlet | float32, float64 |
| 48 | molecule | singlet | float32, float64 |
| 48 | molecule | charged_triplet | float32, float64 |
| 48 | molecule | field | float32, float64 |

Seven released-checkpoint cases extend the matrix to 17 total:

| Case | Atoms | Geometry | Family | Field (V/A) |
|---|---:|---|---|---|
| `water48_bulk_omat0_mh1_float64` | 48 | bulk | OMAT-0 MH-1 | — |
| `water48_bulk_mpa0_float64` | 48 | bulk | MPA-0 | — |
| `water48_bulk_macefield_zero_float64` | 48 | bulk | MACEField | `[0, 0, 0]` |
| `water48_bulk_macefield_field0p1_float64` | 48 | bulk | MACEField | `[0.1, 0, 0]` |
| `srtio3_40_rattled_omat0_mh1_float64` | 40 | rattled bulk | OMAT-0 MH-1 | — |
| `srtio3_40_rattled_macefield_field0p1_float64` | 40 | rattled bulk | MACEField | `[0.1, 0, 0]` |
| `water48_bulk_mace_off_float64` | 48 | bulk | MACE-OFF23 small | — |

Both SrTiO3 cases read the committed fixed pre-rattled coordinates in
`srtio3_40_rattled.extxyz`: a 40-atom 2x2x2 supercell with 3.905 A cubic unit
lattice. The generator verifies SHA-256
`edb69f6e5bbb12a256c522d47d4ee04f949a561f66cf1aed7c4b0a07b8e0c981`
before capture and records it in each manifest. It does not invoke an RNG, a
rattle helper, or a seed-based structure builder. The MACE-OFF case instead uses
`benchmarks.polar_paper_systems.water_box((2, 2, 4), (6.2, 6.2, 12.4),
pbc=True)`: 16 waters with exact 0.96 and 0.96046 A intramolecular bonds on a
deterministic oriented grid, also without RNG use. This independent geometry
avoids the non-orthonormal legacy POLAR rotations, which can distort bonds and
drive MACE-OFF into an extreme short-range regime. The exact MACE-OFF positions
and graph identity remain committed in its NPZ and manifest.
The MACEField water pair shares one geometry and graph, isolating the field response.
The SrTiO3 MACEField case uses a separate compact export because its O/Sr/Ti
species are outside the water model's H/O domain. The POLAR matrix supplies both
precisions for every retained geometry; the pretrained cases add independent
released-model truth without duplicating every geometry/precision combination.
The 60-atom cases were removed as redundant by explicit user request; their
historical values remain in Git history.

Bulk is fully periodic, slab is periodic in x/y with z vacuum, and molecule is
non-periodic. Molecule coordinates are centered on the origin to bound the
non-periodic reciprocal evaluation cell without changing translation-invariant
physics. The NPZ records both the structure's `input_cell` and the evaluation
`cell` actually used by the upstream solver. Slab cells follow MACE's
non-periodic extension; molecule cells use the bounded policy below. Consumers
evaluate the latter and never infer one from the other.

## Files and schema

Each case directory contains exactly `manifest.json` and `values.npz`. The
shared root additionally contains `regeneration.json` and the fixed
`srtio3_40_rattled.extxyz` generation input; it deliberately contains no model
file.

### Manifest

`schema` is `symmetrix.external-oracle-case-v1`. Required fields are:

| Field | Meaning |
|---|---|
| `name` | Directory and case name; path traversal is rejected. |
| `family`, `head`, `checkpoint` | Released-model layout, optional head, and release URL/expected digest; an absent family is the v1 POLAR default. |
| `model_sha256` | SHA-256 of the external upstream torch checkpoint file. |
| `compact_model_sha256` | SHA-256 of the external extracted JSON used for comparison. |
| `upstream` | Exact MACE, graph-electrostatics, or MACE-Field commits and runtime versions, as applicable. |
| `generation` | Generation ID, exact command, UTC date, generator schema/version. |
| `dtype` | Upstream evaluation precision: `float32` or `float64`. |
| `atoms`, `directed_edges`, `cutoff` | Identity of the evaluated graph. |
| `structure` | Geometry/channel metadata and array shapes; numeric structure data lives in NPZ. |
| `properties` | Per-property NPZ key, shape, units, and absolute tolerance. |
| `stages` | Named intermediate records: array key or digest-only representation. |
| `values_sha256` | SHA-256 of the exact committed `values.npz` bytes. |

All numeric arrays are little-endian. Public floating values and stored stage
arrays are float64 snapshots even for a float32 upstream evaluation; `dtype`
records the arithmetic used to produce them. The loader checks NPZ identity
scalars against the manifest and regeneration record, recomputes the payload
hash, and validates exact shapes and finite values. Model SHA, dtype, atom
count, or edge-count disagreement is a validation error, not a numerical
mismatch. When evaluation is requested, the external model's byte hash is also
checked before import or calculation.

### Properties and units

Every case contains these common properties:

| Property | Shape | Units |
|---|---|---|
| `energy` | scalar | eV |
| `energies` | `(atoms,)` | eV; upstream per-atom backbone energies |
| `forces` | `(atoms, 3)` | eV/A |
| `stress` | `(3, 3)` | eV/A^3, full tensor |
| `node_energies` | `(atoms,)` | eV; scaled interaction readout without atomic reference |

POLAR cases additionally contain `charges` `(atoms,)` in electron charge units
(spin-summed monopole density) and `total_dipole` `(3,)` in e A. Released
foundation cases do not synthesize or zero-fill unsupported properties.
MACEField cases additionally contain:

| Property | Shape | Units |
|---|---|---|
| `polarization` | `(3,)` | e/A^2, volume-normalized |
| `becs` | `(atoms, 9)` | electron charge; C-order flattening of `(atoms, 3, 3)` |
| `polarizability` | `(9,)` | dimensionless vacuum-permittivity units; C-order `(3, 3)` |

The NPZ additionally stores numbers, positions (A), evaluation `cell` and
original `input_cell` (A), PBC, charge/spin/field/fermi inputs, and identity
values needed for strict loading.

### Intermediate stages

POLAR records `density` (equilibrated spin-charge density), stacked per-layer
`readout_input`, and `readout_output`. MH-1 records its final-layer
`(atoms, feature_width)` readout input; MPA-0 and MACEField omit that unsupported
candidate stage. Every foundation and MACEField case records `readout_output`
and `atomic_reference` (the per-atom reference energies subtracted before the
interaction readout). All stages are float64 snapshots:

| Stage | Meaning |
|---|---|
| `density` | POLAR spin-charge density, `(atoms, 2 * density_width)`. |
| `readout_input` | POLAR per-layer inputs, or MH-1 final-layer input. |
| `readout_output` | Per-node scaled interaction readout, `(atoms,)`. |
| `atomic_reference` | Per-node atomic reference energy, `(atoms,)`. |

Each stage record includes shape, little-endian float64 content SHA-256, minimum,
maximum, mean, and L2 norm. Arrays at or below 50 kB are stored directly in the
NPZ. A larger stage must use `storage: "sha256-summary"`; it is provenance and
summary evidence, not a directly comparable array. POLAR stages are below that
threshold; the released-model readout inputs exceed it and are digest-only.

## Tolerances

Each property/stage has an absolute tolerance fixed in its manifest as `atol`.
This is acceptance metadata for downstream numerical checks; the corpus loader
and CLI do not evaluate or compare candidates. The initial bounds derive from
existing MH1/POLAR upstream gates: 2e-4 for float64 and 2e-3 for float32, with
smaller 2e-5/2e-4 bounds for charge/dipole/density channels. MACEField uses the
common 2e-4 float64 bound for energy/force/stress channels and the existing live
upstream-comparison bounds 1e-5 for polarization, 5e-2 for BECs, and 5e-3 for
polarizability. These response bounds were selected before corpus capture and
were not fitted to Symmetrix results. Any later tolerance change requires the
same regeneration record and review as a value change; it must not hide a
regression.

## Retrieval

```bash
symmetrix oracle list --json
symmetrix oracle show --case water48_bulk_singlet_float64 --json
```

`list --json` emits an array of case summaries. `show --json` emits an object
with `manifest` and `arrays` members. Arrays contain the structure inputs,
properties, identity values, and every array-backed intermediate stage; NumPy
scalars become JSON scalars and other arrays become nested lists. Digest-only
stages remain represented by their manifest records. Without `--json`, the
commands print human-readable summaries and, for `show`, the manifest and NPZ
paths. Exit status is 0 for successful retrieval and 2 for a validation error.

The default corpus root is the source checkout's `symmetrix/test/data/oracle`.
`SYMMETRIX_ORACLE_CORPUS` or `--corpus-root` selects another root explicitly.
An absent case is an error, and corruption is never skipped. Loading a
committed case imports neither torch nor MACE.

For fully non-periodic captures, the generator preserves MACE's exact edge
index, shifts, and unit shifts but replaces its default position-derived
evaluation cell with the declared cell after verifying more than one cutoff of
vacuum on every axis. This bounds the reciprocal mesh without changing the
upstream graph or using a different solver approximation.

## Generation and regeneration

The development-only generator is `tools/generate_oracle_corpus.py`; it is never
imported by the runtime loader or retrieval CLI. It requires pristine pinned
checkouts and a Python 3.12 CPU generation environment. Setup used for the
initial corpus is recorded verbatim in `regeneration.json`; the canonical shape
is:

```bash
uv venv --python 3.12 "$HOME/tmp/oracle-corpus/venv"
uv pip install --python "$HOME/tmp/oracle-corpus/venv/bin/python" \
  torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$HOME/tmp/oracle-corpus/venv/bin/python" \
  "$HOME/tmp/oracle-corpus/mace" \
  "$HOME/tmp/oracle-corpus/graph_electrostatics" ase
"$HOME/tmp/oracle-corpus/venv/bin/python" tools/generate_oracle_corpus.py \
  --oracle-mace "$HOME/tmp/oracle-corpus/mace" \
  --oracle-graph-electrostatics "$HOME/tmp/oracle-corpus/graph_electrostatics" \
  --checkpoint "$HOME/tmp/oracle-corpus/polar-oracle.model" \
  --initialize-checkpoint \
  --model-output "$HOME/tmp/oracle-corpus/model.json" \
  --omat0-mh1-checkpoint "$HOME/tmp/oracle-corpus/mace-mh-1.model" \
  --omat0-mh1-model-output "$HOME/tmp/oracle-corpus/mh1-model.json" \
  --mpa0-checkpoint "$HOME/tmp/oracle-corpus/mace-mpa-0-medium.model" \
  --mpa0-model-output "$HOME/tmp/oracle-corpus/mpa0-model.json" \
  --output-dir symmetrix/test/data/oracle
```

The writer refuses an existing output directory or model output. Regenerate into
new paths, review the upstream diff, then replace the active regeneration record
set with the new generation rather than editing values in place. The live
`MACECalculator` comparisons in `test_mh1.py` and the environment-gated POLAR
tests remain the slow external-drift gate; the committed corpus supplies
immutable reference values for downstream checks.

### Universal MACEField extension

`tools/generate_macefield_oracle.py` writes only the two MACEField cases. It
requires the pristine release 1.0.2 source and refuses a different commit, a
dirty source checkout, a mismatched checkpoint hash, or existing output paths.
The generation environment is the same Python 3.12/torch 2.8.0 CPU environment,
with the MACE-Field checkout first on `PYTHONPATH` and the worktree's installed
Symmetrix package available for extraction:

```bash
PYTHONPATH="$HOME/appdir/mace-field:$PWD/.venv/lib/python3.12/site-packages" \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=1 \
  "$HOME/tmp/oracle-corpus-20261129/venv/bin/python" \
  tools/generate_macefield_oracle.py \
  --oracle-mace-field "$HOME/appdir/mace-field" \
  --checkpoint "$HOME/appdir/mace-field/MACEField-MH-0-omat-dielectric.model" \
  --model-output "$HOME/tmp/oracle-corpus-20261129/macefield-model.json" \
  --output-dir "$HOME/tmp/oracle-corpus-20261129/macefield-corpus"
```

This is a separate generation root so existing cases are not re-recorded. After
strict validation and numerical review, copy only its two case directories and
append their records and model provenance to the committed active set. Existing
case manifest and NPZ bytes must remain unchanged. Each new manifest retains its
own exact MACEField generation command and runtime versions.

### Pinned isolated additional generation

`tools/generate_additional_oracles.py` generates only the two SrTiO3 cases and
the MACE-OFF water case. Unlike the historical entry points above, this script
owns the complete upstream setup. It creates an owner-only work root, clones the
exact detached commits, creates separate Python 3.12 virtual environments,
installs CPU torch 2.8.0, installs each pinned source with its declared Python
dependencies and pinned NumPy/ASE versions, verifies checkpoint SHA-256 values, and executes capture workers
with one CPU thread. The caller does not preinstall torch or supply an upstream
checkout:

```bash
.venv/bin/python tools/generate_additional_oracles.py \
  --work-root "$HOME/tmp/oracle-additional-20261129-v6" \
  --output-dir "$HOME/tmp/oracle-additional-20261129-v6/corpus"
```

The `mace` worker uses commit
`22f0809735bd4dd1deba80cf8e16f89913a35ff4` for OMAT-0 MH-1 and MACE-OFF. The
`mace-field` worker uses commit
`136e4ef040d7c51a5b051a7a609ffb1f29307478`. Their environments cannot leak into
one another. Every install, checkout, download, and worker command is recorded
in `regeneration.json`; each manifest also records the isolated interpreter,
source path, runtime versions, generator/support hashes, and original bootstrap
command. Generated compact models stay under the work root. The writer refuses
existing work, corpus, and model paths. A generator regression test recomputes
the current generator and support-file SHA-256 values against all three committed
manifests, so formatting or editing those sources requires regenerating the
additional-case metadata rather than leaving stale provenance. After strict
validation and numerical review, only the three new case directories and their
active provenance records are merged into the committed corpus; no remaining
case is regenerated.

## Math oracle corpus

`symmetrix/test/data/math_oracle/` is a **second, independent corpus**: the
per-statement upstream MACE intermediates ("taps") of released foundation
checkpoints, captured op-for-op by `symmetrix/test/math_oracle_harness.py`
against pristine `mace-field` 1.1.0. The v1 corpus above stores model outputs
and a few selected stages; this corpus stores the internal tensors a Symmetrix
stage must reproduce, so a kernel regression can be localized to its first
diverging statement instead of only to a final energy. The same
non-negotiable rule applies: a math-oracle file changes only through a
regeneration record, values are upstream truth, never Symmetrix output or a
hand-written expectation, and loading a committed case imports neither torch
nor MACE.

### Case matrix

Four float64 cases, cutoff 6.0 A, built from literal coordinate tables with no
RNG: a 6-atom non-periodic water dimer declaring a 20 A cubic input cell, and a
2-atom periodic NaCl cell (5.64 A cubic) with the Na site displaced 0.05 A along
(1,1,1)/sqrt(3).

| Case | `architecture` | Head | Checkpoint | Atoms / directed edges | Taps | Payload |
|---|---|---|---|---:|---:|---:|
| `water_dimer_off24_float64` | `plain` | none | `mace-off24-medium` | 6 / 30 | 31 | 2,976,133 B |
| `water_dimer_mh1_float64` | `nonlinear` | `omat_pbe` | `mace-mh-1` | 6 / 30 | 58 | 8,891,299 B |
| `nacl2_omat0_float64` | `density` | none | `mace-omat-0-medium` | 2 / 28 | 38 | 1,419,673 B |
| `nacl2_mh1_float64` | `nonlinear` | `omat_pbe` | `mace-mh-1` | 2 / 28 | 58 | 3,072,471 B |

The three checkpoints are pinned by URL and SHA-256 in
`tools/generate_math_oracle.py` and copied into each manifest as
`checkpoint`/`checkpoint_id`/`model_sha256`:

| Model key | `checkpoint_id` | Source | SHA-256 |
|---|---|---|---|
| `omat0` | `mace-omat-0-medium` | `mace-mp` release `mace_omat_0` | `d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a` |
| `off24` | `mace-off24-medium` | `mace-off` at `91a78c5a9c300d1104700d9352c8bfe449227737` | `e5ccf5837f685899811a68754e7c994393bfd1a81720393b03c643b46c70bc69` |
| `mh1` | `mace-mh-1` | `mace-foundations` release `mace_mh_1` | `a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47` |

No checkpoint or extracted model is committed; the four payloads total
16,359,576 B and `test_math_oracle_corpus.py` keeps the committed root under
20 MiB (20,971,520 B).

### Files and schema

Each case directory contains exactly `manifest.json` and `values.npz`; the root
additionally contains `regeneration.json`
(`symmetrix.math-oracle-regeneration-v1`) as the active record set. Case
`schema` is `symmetrix.math-oracle-case-v1`. Manifest keys are `agreement`,
`architecture`, `atoms`, `checkpoint`, `checkpoint_id`, `cutoff`,
`directed_edges`, `dtype`, `generation`, `head`, `model_sha256`, `name`,
`properties`, `schema`, `taps`, `values_sha256`.

The payload carries the v1 identity scalars and structure arrays (`numbers`,
`positions`, `cell`, `input_cell`, `pbc`, `total_charge`, `total_spin`,
`external_field`, `fermi_level`) plus the stored graph, so a consumer rebuilds
the identical graph: `edge_index` int64 `(2, E)`, `shifts` `(E, 3)` and
`unit_shifts` `(E, 3)` float64. `cell` is the batch evaluation cell and
`input_cell` the structure's declared cell.

Properties keep the v1 foundation names, shapes and units — `energy` scalar,
`energies` `(N,)`, `node_energies` `(N,)`, `forces` `(N, 3)`, `stress`
`(3, 3)` — each with `array_key`, `shape`, `units` and `atol`. `atol` is 2e-4
for every property and every tap, v1's float64 bound; it is acceptance metadata
only, and the loader never compares a candidate.

`energies` is the per-atom total energy **including** the atomic reference —
`node_e0` plus the interaction contribution — and `node_energies` is the scaled
interaction readout **without** the atomic reference. Both follow the same
convention as the v1 foundation corpus (the `energies` and `node_energies` rows
of the property table above); on the committed math cases
`energies - node_energies - tap__node_e0` is zero to round-off.

`taps` is an object keyed by tap name. Every tap record carries `array_key`
(`tap__<name>` for array storage), `atol`, `axes`, `dtype`, `sha256`, `shape`,
`storage` and a `summary` (min, max, mean, L2 norm). `storage` is `array` for
every tap in the committed root; `sha256-summary` remains available for
on-demand roots. `agreement` records the measured pin maxima for `energy`,
`forces`, `stress`, `node_energy` and `node_feats` against the unmodified stock
model; all four committed cases record 0.0 for every field. `generation`
records `command`, `generation_date`, `generator`, `generator_sha256`,
`harness_sha256` and `upstream` (mace-field commit and version, Python, torch,
NumPy, ASE versions).

`load_math_oracle_case()` refuses a wrong `schema` or `name`, a `values_sha256`
mismatch, an identity disagreement, a graph array of the wrong shape or dtype, a
non-finite graph value, an `edge_index` outside `[0, atoms)` or a `numbers`
array that is not integer-typed, a property set or `array_key` disagreement, a
tap set that is not exactly `math_required_tap_names(architecture)`, a tap whose
`axes` is not a nonempty string list, a tap whose axis count does not match its
`shape` (a 0-d tap must declare exactly `["scalar"]`), an unknown `storage`, an
`agreement` block that is not five finite nonnegative maxima, a missing
`generation` field, and a regeneration record whose `model_sha256`, `dtype`,
`atoms`, `directed_edges`, `values_sha256` or `manifest_sha256` disagrees.
`validate_math_oracle_corpus()` additionally rejects a missing or orphaned
active record, and a root `generation` block that is absent, incomplete, or
carries a `generator_sha256`/`harness_sha256` that is not 64 lowercase hex
characters.

### Architecture and required taps

`architecture` is the block family of the checkpoint — `plain`, `density` or
`nonlinear` — and it alone determines the required tap set through
`math_required_tap_names()`. A case declaring a different set fails validation.

| `architecture` | Checkpoint | Taps | Set |
|---|---|---:|---|
| `plain` | `mace-off24-medium` | 31 | common + per-layer block taps |
| `density` | `mace-omat-0-medium` | 38 | `plain` + the density taps |
| `nonlinear` | `mace-mh-1` | 58 | `density` with `skip_tp_{i}` renamed `sc_{i}`, + the nonlinear taps |

Model-level taps: `node_attrs` one-hot species, `node_e0`
`atomic_energies_fn(node_attrs)` for the selected head,
`node_feats_embedding` `node_embedding(node_attrs)`, `edge_vectors` and
`edge_lengths` from upstream `prepare_graph`, `radial_cutoff`
`cutoff_fn(lengths)` where upstream returns one, `edge_attrs`
`spherical_harmonics(vectors)`, `edge_feats`
the radial output as the blocks consume it, `node_feats_out`
`cat(node_feats_list)`, and per layer `readout_output_{i}` from `readouts[i]`.
The density family adds `edge_lengths_radial` (lengths fed to the Bessel basis,
after `AgnesiTransform` when present), `zbl_edge_energy` (`ZBLBasis` per-edge
energy before the scatter) and `pair_node_energy` (that energy scattered onto
receivers).

Only the `nonlinear` family records a real `radial_cutoff`. For `plain` and
`density` upstream's radial embedding returns no separate cutoff — it folds the
cutoff into `edge_feats` — so the harness records explicit
`torch.zeros_like(lengths)` for `radial_cutoff`; that is why
`nacl2_omat0_float64` and `water_dimer_off24_float64` carry a `radial_cutoff`
record with min = max = mean = 0.0 and l2_norm = 0.0, while only the two MH-1
cases carry real values.

Per interaction layer, `{i}` in 0 then 1: `linear_up_{i}`, `tp_weights_{i}`
(`conv_tp_weights(edge_feats)`, after the cutoff multiply where one applies),
`mji_{i}` (`conv_tp` on sender features), `message_{i}` (scattered onto
receivers), `linear_message_{i}`, `normalized_message_{i}` (divided by
`density + 1` or by `avg_num_neighbors`), `skip_tp_{i}` (layer 0
`skip_tp(message, node_attrs)`; layer 1 the `sc` taken before `linear_up`),
`interaction_output_{i}` (`reshape_irreps` of the block output),
`contraction_{i}` (`symmetric_contractions`) and `product_output_{i}`
(`products[i]`). The density family adds `edge_density_{i}`
(`tanh(density_fn(edge_feats) ** 2)`) and `density_{i}` (that, scattered).

The nonlinear family replaces `skip_tp_{i}` with `sc_{i}` in both layers and
adds `source_embedding_{i}`, `target_embedding_{i}`, `block_edge_feats_{i}`
(the augmented edge features the block consumes), `node_feats_res_{i}`
(`linear_res(linear_up(node_feats))`), `linear_1_message_{i}`,
`normalized_message_{i}` divided by `density * beta + alpha`, `gate_input_{i}`,
`gate_output_{i}` (`equivariant_nonlin`), `linear_2_message_{i}`, and the
scalar normalization pairs `alpha_{i}` and `beta_{i}`, each stored with shape
`(1,)` and `axes` `["index"]`. For MH-1 `alpha` and `beta` are `nn.Parameter`s
of the block rather than block intermediates, so those taps record checkpoint
scalars, not upstream block outputs.

For the nonlinear family `linear_message_{i}` and `linear_1_message_{i}` name
the same tensor, `linear_1(message)`, so both records are identical (same
per-layer sha256 in both committed MH-1 manifests) and each MH-1 case stores
that float64 tensor twice.

Every tap is float64. Axis widths are model-dependent and declared per record
in `axes` (`atom`, `edge`, `channel`, `cartesian`, `index`); for the committed
MH-1 water dimer that is, for example, `message_0` `(6, 2048)`,
`message_1` `(6, 5120)`, `tp_weights_0` `(30, 512)`, `tp_weights_1`
`(30, 1280)`, `interaction_output_{i}` `(6, 512, 16)` and `block_edge_feats_{i}`
`(30, 1034)`.

### Scope and name collisions

This corpus records **upstream's module-boundary tensors**: every tap is an
upstream module's own output, verified against the unmodified stock model. It is
**not** an oracle for Symmetrix's own stage boundaries, because the staged
routes consume factorization intermediates that upstream never materializes.
A stage-parity test written against this corpus by name matching would be wrong
in several places.

Not covered, by design or by nature:

- **MH0 staged `phi0`** — the `r0_forward` output, per node / neighbour species
  / lm / basis lane, `Σ_edges Y_lm(û)·β_cubic(...)`
  (`libsymmetrix/source/jit_stage_render_r0.cpp:774-791`). Upstream never forms
  it.
- **MH0 staged `phi1`** — the `r1_forward` output, per receiver
  `Σ_edges h1[src] ⊗ harmonics ⊗ R1 path spline` with the R1 paths retained
  (`libsymmetrix/source/jit_stage_render_r1.cpp:2489-2498`).
- **All adjoints** on both routes, plus the per-edge `directed_forces`
  accumulator and, for MH-1, `harmonics_gradients`. Adjoints were a declared
  design non-goal.

Consequence: the entire reverse half of both staged routes has no oracle, and
4 of 9 MH0 and 6 of 11 live MH1 rendered artifacts are uncheckable against this
corpus.

Name collisions that would silently compare the wrong tensor:

- **MH-1 `interaction_output`.** The route field literally named
  `interaction_output` is `linear_2_message_{i}`; the tap
  `interaction_output_{i}` is `reshape_irreps` of the block output. A
  name-matched comparison checks the wrong tensor
  (`libsymmetrix/source/jit_stage_render_mh1_h.cpp:4109-4114`).
- **MH-1 `pre_gate`.** Two different taps under one name: layer 0 retains the
  pre-divide row, layer 1 stores the post-divide row plus the residual
  (`= gate_input_{i}`). The pure `normalized_message_{i}` is never stored.
- **MH0 `m0` / `m1`** are `contraction_{i}`, **not** `product_output_{i}`, which
  has an identical shape — the exporter builds the M-stage payload from
  `symmetric_contractions` only
  (`symmetrix/source/symmetrix/foundation_pipeline_export.py:377-379`).
- **MH0 `a0`** is a fused linear/skip tensor with no single tap; for `density`,
  `a0 = skip_tp_0 · (1 + density_0)`, so a reference must be composed from two
  taps.
- **`node_energies`.** The route's `node_energies` is the unscaled per-node sum
  over layers, whereas the corpus property `node_energies` is `scale_shift(...)`
  without the atomic reference and `energies` includes it.
- **`radial_cutoff`** is `torch.zeros_like(lengths)` for `plain` and `density`
  because upstream folds the cutoff into `edge_feats`, so any comparison against
  that tap passes vacuously.

Not statically decidable from the corpus alone — do not guess:

- whether `phi_paths[l] == 1` (which would let `phi1` coincide with
  `message_1`);
- the `A0_weights` fusion order, hence `a0`'s tap identity;
- the admitted layer-0 product block's `sc`, hence whether
  `h1 == linear_up_1`.

Payload note: a large share of the recorded taps are read by no staged
consumer. That is expected — the corpus is a reference for upstream module
outputs generally — but it means tap coverage is not consumer coverage. In
every nonlinear case `linear_message_{i}` and `linear_1_message_{i}` are
byte-identical duplicates of `linear_1(message)`.

### Head selection for MH-1

MH-1 is multi-head, and upstream `AtomicData.from_config` silently falls back
to the **last** head when the name is unknown — which for MH-1 is `omat_pbe`
itself, so a wrong name would otherwise yield a correct-looking case for the
wrong head. The generator therefore builds the batch with
`Configuration(head=<name>)` plus `AtomicData.from_config(..., heads=model.heads)`
and asserts that the resolved per-graph head index equals
`model.heads.index(name)`; an unknown head raises instead. `--head` defaults to
the checkpoint's pinned head, so `--model mh1` alone selects `omat_pbe`, and
the resolved name is recorded as the manifest's `head`.

### Retrieval

Retrieval is Python-only; there is no `symmetrix oracle` subcommand for this
corpus:

```python
from symmetrix.oracle import (
    default_math_oracle_root,
    load_math_oracle_case,
    validate_math_oracle_corpus,
)

case = load_math_oracle_case("water_dimer_mh1_float64")
cases = validate_math_oracle_corpus(default_math_oracle_root())
```

`default_math_oracle_root()` returns `SYMMETRIX_MATH_ORACLE_CORPUS` when set,
otherwise the module-relative `test/data/math_oracle` under
`Path(__file__).parents[2]` — `symmetrix/test/data/math_oracle` in a source
checkout — falling back to `cwd/symmetrix/test/data/math_oracle` when that
directory does not exist; `load_math_oracle_case` and
`validate_math_oracle_corpus` also accept an explicit `corpus_root`. An absent
case is an error and corruption is never skipped.

### Generation and regeneration

`tools/generate_math_oracle.py` is development-only and never imported by the
loader. It requires the pristine `mace-field` checkout at
`2c4270697483e21bb5ba745bf3302a64e3ecca07` with `mace-field-torch` 1.1.0
installed, verifies the checkpoint bytes against the pin, adopts the harness,
and refuses to write a case whose pins exceed 1e-12 — both the whole-model
comparison against stock `ScaleShiftMACE.forward` and the per-layer block
comparison. Options: `--model {mh1,off24,omat0}`, `--checkpoint` (defaulting to
`SYMMETRIX_MATH_ORACLE_<MODEL>` or the `~/.cache/mace` download),
`--structure {nacl2,water_dimer}` or `--structure-file` (mutually exclusive,
one required), `--output-dir`, `--case-name`, `--head`, `--mace-field` and
`--digest-above`.

Each run rewrites the output root's `regeneration.json` from the case
directories present there, so no case directory may be deleted after
generation: the next run would drop its record and
`validate_math_oracle_corpus()` would reject the root. The root's own
`generation` block describes only the last invocation, even when the root holds
several cases; per-case provenance lives in each case manifest's `generation`
block.

Regenerate in a **fresh process**. The committed cases were written by fresh
CLI invocations; an in-process rerun inherits torch state from earlier work in
the same interpreter and diverges at round-off, far inside the pin tolerance
but not bit-exact. A fresh-process rerun of the recorded command reproduces the
committed payload exactly, which is what
`test_math_oracle_generation.py::test_regeneration_reproduces_the_committed_case_exactly`
asserts.

Larger cells are an on-demand generation into a root outside the repository:

```bash
"$HOME/tmp/math-oracle-env/venv/bin/python" tools/generate_math_oracle.py \
  --model mh1 --head omat_pbe \
  --structure-file "$HOME/tmp/cells/srtio3_2x2x2.extxyz" \
  --case-name srtio3_2x2x2_mh1_float64 \
  --output-dir "$HOME/tmp/math-oracle-ondemand" \
  --mace-field "$HOME/tmp/macefield-probe/mace-field-1.1.0" \
  --digest-above 1048576
```

`--digest-above <bytes>` stores taps larger than that many bytes as
`sha256-summary` records instead of arrays, which keeps a large capture small;
those records are provenance and summary evidence, not comparable arrays. A
`--structure-file` that declares no cell is refused with a message naming the
file, because a case needs an explicit `input_cell` to rebuild the graph from.
An element outside the checkpoint's table is refused, naming the element and the
supported set.

### v1 corpus unchanged

The math oracle adds a second root and a second schema; the v1 corpus, its
`regeneration.json`, its loader behaviour, its tests and its generators are
untouched. At this branch's head,
`git diff --name-only 890e43a1..HEAD -- symmetrix/test/data/oracle
symmetrix/test/test_oracle_corpus.py symmetrix/test/test_oracle_cli.py
symmetrix/test/test_mh1.py symmetrix/test/test_oracle_generator.py
tools/generate_oracle_corpus.py tools/generate_additional_oracles.py
tools/generate_macefield_oracle.py` prints nothing, and
`git status --porcelain symmetrix/test/data/oracle` is empty. The v1 loader
validators were not modified: `oracle.py`'s only v1-side edit is its module
docstring, and the math path reuses the shared primitives while adding
`_validate_math_structure` and `_validate_math_regeneration`.
