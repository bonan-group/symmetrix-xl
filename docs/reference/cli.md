# Command-Line Interface

Symmetrix-XL installs the `symmetrix` umbrella CLI alongside standalone model
conversion, migration, calibration, and legacy artifact-preparation commands.

## `symmetrix version`

```bash
symmetrix version [--json] [--probe] [--metadata-only]
```

Reports the imported frontend location, source commit, source-content SHA-256,
native-source SHA-256, dirty state (covering superproject and recursive
submodules), and prebuilt operator-artifact metadata for installed backends.
By default it probes the selected native backend (`--probe`), verifying
compiled identity, extension path, linked BLAS/OpenMP runtime, and Kokkos
device state; if probing fails, it reports the error and falls back to
metadata-only inspection. Pass `--metadata-only` to skip native loading
directly (useful on hosts where the installed backend cannot initialize). An
`unknown` identity indicates a build without provenance metadata. Probe and
doctor checks report catalog tampering, unsafe symlinks, missing/extra files,
and descriptor/native provenance mismatches.

## `symmetrix backend`

```bash
symmetrix backend list [--json]
symmetrix backend show [SELECTOR] [--json] [--probe]
symmetrix backend install [--arch SELECTOR]
```

- **`list`**: lists installed backend descriptors and usability without loading
  native extensions (`*` marks every backend whose status is `usable` or
  `fallback`).
- **`show`**: resolves automatic or explicit backend selection (failing on an
  incompatible accelerator selector). With `--probe`, loads the extension and
  reports OpenBLAS threading (`USE_OPENMP`), thread counts, and OpenMP runtime
  checks.
- **`install`**: downloads and installs a published GPU backend wheel into the
  active Python environment using `uv` when available, otherwise `python -m
  pip`. `--arch` defaults to `auto` (requires one visible GPU architecture and
  infers the CUDA or ROCm major version; override detection with
  `SYMMETRIX_CUDA_MAJOR` or `SYMMETRIX_ROCM_MAJOR`). Automatic mode falls back
  from CUDA 13 to CUDA 12 for the same architecture when no CUDA 13 wheel is
  published; explicit selectors (e.g., `cuda13-sm120`) remain strict. On
  CPU-only hosts, `auto` reports that the bundled CPU backend needs no
  download.

## `symmetrix doctor`

```bash
symmetrix doctor [--json] [--advisory]
```

Runs an in-process runtime smoke test (invoke the CLI in a fresh process for
deployment verification): verifies a single compatible OpenMP runtime,
OpenBLAS threading, and worker participation on CPU, or device selection,
sentinel kernel, and (on CUDA) cuFFT runtime probe on GPU. Pass `--json` for
machine-readable output and `--advisory` to warn instead of failing when only
the OpenMP runtime hash differs.

## `symmetrix bench`

```bash
symmetrix bench [OPTIONS]
```

Runs the maintained SrTiO₃ MACE-OMAT-0 benchmark (whole-module direct
execution) and reports steady-state median `us/atom` and atoms/s, with
optional untimed `mace-torch` reference validation.

| Option | Default | Description |
|---|---|---|
| `--model` | `mace-omat-0-medium` | Local checkpoint, extracted JSON path, or `mace_mp` name. |
| `--backend` | auto | Backend selector override. |
| `--dtype` | `float32` | Evaluation precision (`float32` or `float64`). |
| `--profile` | `capacity` | Execution profile (`capacity` or `speed`). |
| `--supercell-repeat` | `6` | Cubic SrTiO₃ supercell repeat factor (default 6×6×6 = 1,080 atoms). |
| `--rattle` | `0.02` | Atomic perturbation amplitude in Å. |
| `--seed` | `17` | RNG seed for rattling. |
| `--neighbor-skin` | `0.5` | Neighbor-list skin in Å. |
| `--threads` | `1` | Host OpenMP/Kokkos thread count. |
| `--metal` | off | Run GPU stages on Apple Metal (macOS Apple Silicon). |
| `--warmups` / `--repeats` | `3` / `10` | Warm-up and timed evaluation counts. |
| `--skip-validation` | off | Skip constructing the `mace-torch` reference validator. |
| `--json` | off | Emit machine-readable JSON output. |

## `symmetrix check-splines`

```bash
symmetrix check-splines MODEL STRUCTURE [STRUCTURE ...] \
    [--num-spline-points N] [--r1-spline-points N] \
    [--max-derivative-error LIMIT] [--json]
```

Check the compact MH0 radial tables on one or more ASE-readable structure files.
The command reads every frame, including periodic images within the model cutoff.
Use a compact JSON file or a trusted MACE checkpoint with the `mace` extra.
A checkpoint uses 256 points by default. JSON uses its stored grid, including
interaction-specific overrides. `--num-spline-points` overrides both grids and
`--r1-spline-points` overrides the second interaction. Each count must be at
least four. These options apply only to the diagnostic.

For each occupied unordered species pair, the command compares cubic spline
values and radial derivatives against the analytic network in FP64. It checks
the projected radial weights (`R0`, `R1`) and any density terms (`A0`, `A1`).
The `actual` results use the observed edge distances. The `probes` results
sample 25%, 50%, and 75% of each occupied interval. The report identifies the
worst derivative discrepancy by distance, interval, and channel. Actual
contacts also include the source file, zero-based frame, and atom indices.
The relative error divides the largest absolute derivative discrepancy by
the largest absolute analytic derivative in the same sample set.

The derivatives are in radial-network units per Å. A force tolerance in eV/Å
requires a full model comparison. With `--max-derivative-error`, the command
exits with status 1 if any observed or probed derivative error exceeds the
supplied absolute limit. Without a limit it reports the deviations and exits
with status 0 on success. An empty neighbor graph reports zero edges and no
pairs. Use `--json` for a machine-readable report.

## `symmetrix prepare`

```bash
symmetrix prepare MODEL [--stages] [--backend {host,cuda,hip}] \
    [--precision {float32,float64}] [--execution-profile {capacity,speed}] \
    [--dry-run]
```

Pre-compiles and validates execution artifacts for a compact model JSON,
printing a JSON report.

```bash
symmetrix prepare model.json --stages --backend host --precision float32 --dry-run
symmetrix prepare model.json --stages --backend host --precision float32
```

`--stages` selects the foundation bundle for supported `MACE` (MH0),
`MACEField`, and `MACELES` models. It selects the MH1 stage set for
`MACE_Nonlinear` and the backbone stage set for `MACE_Polar`.
One-layer foundation bundles have five stages, two-layer foundation bundles
have nine, and MH1 backbones have nine, seventeen, or twenty-five prepared
stages for one, two, or three interactions, plus native interludes.
Without `--stages`, the command prepares the selected whole-module
artifact for standard MACE or the MH1 host plugin. Families with retained
routes outside those defaults report the route in the refusal.

- **Defaults**: `--backend host` and `--precision float64`. Pass
  `--precision float32` for `MACEField`, `MACELES`, and HIP staged setup;
  single- and two-layer standard MH-0 bundles also support FP64 on host and
  CUDA. For `--backend cuda` or `--backend hip`, run in a fresh process with
  that backend installed; device targets derive `sm_<arch>` or `gfx<arch>`
  from the loaded device.
- **`--dry-run`**: reports the planned route, recipe, ordered stages, variants,
  and pending slots without compiling or writing to `SYMMETRIX_JIT_CACHE`.
- Set `SYMMETRIX_JIT_CACHE` to select the private user cache and
  `SYMMETRIX_JIT_HOST_TARGET` consistently when preparing and consuming
  targeted host bundles. See {doc}`execution_support_matrix` and
  {doc}`/user/execution`.

Radial-stage autotuning is available through the Python `Symmetrix` and
`Pipeline` interfaces. The calculator also exposes radial table-cache
controls. See {doc}`/reference/python_api` and {doc}`/user/execution` for
configuration and reports. The schedule measurements run during evaluation,
after artifact preparation.

## `symmetrix selection-policy show`

```bash
symmetrix selection-policy show [--json] [--model-type TYPE] \
    [--backend BACKEND] [--precision {float32,float64}] \
    [--property-set NAME] [--size-regime REGIME] \
    [--execution-profile {capacity,speed}] [--atoms N] [--directed-edges E]
```

Inspects the declared execution selection policy tables (default
`--property-set energy_forces_stress`), optionally filtered by model family,
backend, precision, size regime, profile, and graph size.

## `symmetrix oracle`

```bash
symmetrix oracle list [--corpus-root DIR] [--json]
symmetrix oracle show --case NAME [--corpus-root DIR] [--json]
```

Validates and inspects the immutable upstream numerical oracle corpus without
evaluating a model. `oracle list` lists available cases; `oracle show` prints
a human-readable summary by default or emits one JSON object containing
`manifest` and `arrays` when `--json` is passed. Exit status is `0` on success
and `2` on validation or loader errors. See {doc}`/developer/oracle_corpus`.

## Standalone scripts

### `symmetrix_extract_mace`

Exports a PyTorch MACE, MACEField, MACELES, MACE-MH-1, MACE-POLAR-1, or
metatrain (`.ckpt` / `.pt`) checkpoint to compact format-version-4 JSON
(earlier format-3 MH-1/Polar exports remain accepted on read). Native MACE
checkpoints require `symmetrix-xl[mace]`; metatrain inputs require
`symmetrix-xl[metatrain]`, folding metatrain's external energy scaler and
composition baseline into the compact MACE parameters. See
{ref}`metatrain-export` for registering Metatomic types before loading a
training checkpoint and checking the converted predictions.

| Option | Default | Description |
|---|---|---|
| `-m`, `--model` | required | Path to PyTorch checkpoint (`.model`, `.ckpt`, `.pt`). |
| `-o`, `--output` | derived | Output JSON path. |
| `-s`, `--chemical-symbols` / `-Z`, `-z`, `--atomic-numbers` | all | Restrict exported species domain (omit for the recommended universal export; rejected by nonlinear models). |
| `-H`, `--head` | first non-PT head | Select the default head in a multi-head JSON while retaining all compatible heads. |
| `--num-spline-points` | `256` | Compact radial spline table points (use `512` for FP64 OMAT stress, `4096` for strict Polar oracle tolerances). |
| `--r1-spline-points` | same as `--num-spline-points` | Independent spline resolution for R1 (experimental). |
| `--spline-grid-min` | `1e-12` | Minimum radius for radial spline grid. |
| `--export-model` | `None` | Optional path to export a loadable e3nn MACE `.pt` model from a training checkpoint (`export_mace_model`). |
| `--prepare-jit-device-artifact` | off | Also prepare FP32/FP64 device artifacts on the active GPU during export. |
| `--jit-device-backend` | `auto` | Device backend for artifact preparation (`auto`, `cuda`, `hip`). |
| `--jit-device-cache-root` | default cache | Override JIT cache directory during export preparation. |

### `symmetrix_recompose_mace_json`

```bash
symmetrix_recompose_mace_json -i OLD.json -o NEW.json [--receipt PATH]
symmetrix_recompose_mace_json --validate-only FILE...
```

Migrates a format-2 compact JSON (carrying the inverse of `linear_up`) to
format version 4 without needing the original PyTorch checkpoint. Exits with
status `2` if the destination file already exists (no silent overwrite).
Format-1 pair-spline files are rejected and must be re-exported with
`symmetrix_extract_mace`. `--validate-only` validates files and reports the
cancellation estimate for format-2 inputs.

### `symmetrix_calibrate_kernel_launch`

```bash
symmetrix_calibrate_kernel_launch -m MODEL -s STRUCTURE [OPTIONS]
```

Explicitly calibrates bounded GPU kernel launch profiles and writes a
compatible calibration record consumed by `kernel_launch_policy="automatic"`
(normal evaluation never benchmarks). Options: `-m/--model`, `-s/--structure`,
`--index`, `--precision`, `--streamed-edges`, `--properties`, `--warmups`,
`--samples`, `--confirmation-samples`, `--time-budget-seconds`,
`--minimum-improvement`, `--candidates`, `--cache-root` (legacy `--jit` is
deprecated).

### Deprecated whole-module artifact helpers

`symmetrix_prepare_jit_host_artifact` and
`symmetrix_prepare_jit_device_artifact` remain available for LAMMPS
`--lammps-arguments` / `--path-only` workflows and emit `DeprecationWarning`
pointing interactive Python users to `symmetrix prepare`. Options:
`-m/--model`, `--precision` (required, repeatable; `--lammps-arguments`
requires one unique precision), `--cache-root`, `--host-target` (host only),
`--backend` (device only), `--path-only`, and `--lammps-arguments`.
