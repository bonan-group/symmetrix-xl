# Command-Line Interface

`symmetrix version [--json] [--probe] [--metadata-only]` reports the imported frontend location
and the source commit, source-content SHA-256, native-source SHA-256, and dirty state
recorded in every installed backend descriptor. It reads descriptors without
loading a native extension, so it can identify a stale virtual environment even
when the backend cannot initialize on the current host.
An `unknown` identity means that artifact was built without the provenance
metadata; it is not evidence that the artifact matches the current worktree.
`source_dirty` includes both superproject changes and recursive submodule state;
the packaged descriptor and `_backend_build_info()` must agree or probing fails.
The native build report also includes `prebuilt_operator_artifacts`: its
`off`/`r0`/`full` MACE mode, exact backend target, catalog path and SHA-256,
artifact count, installed bytes, compiler identity, source hashes, and measured
artifact build duration. Probe and doctor validation report catalog tampering, unsafe
symlinks, missing or extra files, and provenance mismatches instead of treating
package data as a JIT cache hit.
The command probes the selected native backend by default, including its
compiled code identity, extension path, linked runtime/BLAS libraries, and
Kokkos/device runtime details. If probing fails, it reports the error and falls
back to metadata-only inspection. Use `--metadata-only` to skip native loading;
`--probe` is retained as an explicit spelling of the default behavior.

`symmetrix backend list [--json]` reports installed descriptors and their
usability without loading an extension. `symmetrix backend show [selector]
[--json] [--probe]` resolves the automatic or explicit selection; an
incompatible accelerator selector is an error rather than a usability report.
With `--probe`, the selected extension is loaded and CPU backends report the
same OpenBLAS configuration and threading fields as `symmetrix doctor`.
`symmetrix backend install --arch SELECTOR` downloads and installs a published
backend wheel into the current Python environment. `--arch` defaults to
`auto`, which requires exactly one visible GPU architecture and infers the
CUDA or ROCm major version. If `uv` is available it is used; otherwise the
command invokes `python -m pip`. Use an explicit selector such as
`cuda13-sm120` on headless or multi-GPU systems. The command prints the
resolution details, including detected architecture, toolkit version and
source, selected package, and Python environment.
When the detected CUDA-major wheel is unavailable, automatic mode probes and
falls back to the CUDA 12 wheel for the same architecture. Explicit selectors
remain strict.
On CPU-only hosts, automatic mode reports that the bundled CPU backend needs no
download. If no pre-compiled wheel resolves, it reports the attempted selectors
and a source-build command.
`symmetrix doctor [--json] [--advisory]` prints runtime diagnostics; `--json`
provides the machine-readable variant for deployment checks.

`symmetrix bench` runs the maintained SrTiO3 MACE-OMAT-0 benchmark and reports
steady-state performance in microseconds per atom. Its options select the
model, backend, precision, execution profile, system size, neighbor skin,
thread count, sampling protocol, and optional MACE-Torch correctness check.
On Apple silicon, `--metal` runs the GPU stages on the Metal backend and
reports the device and the stages it executes.

Radial-stage autotuning is available through the Python `Symmetrix` and
`Pipeline` interfaces. The calculator also exposes radial table-cache
controls. See {doc}`/reference/python_api` and {doc}`/user/execution` for
configuration and reports. The schedule measurements run during evaluation,
after artifact preparation.

## Prepare execution artifacts

Use a compact JSON exported for the model you will run. For example, preview
and prepare an FP32 host stage bundle:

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

The CLI defaults to `host` and `float64`. Use `--precision float32` for
MACEField, MACELES, and HIP staged setup. Single-layer and two-layer
standard MH0 bundles also support FP64 on host and CUDA. With `--backend cuda`
or `--backend hip`, load the corresponding installed backend in a fresh
process. Implemented device routes derive `sm_<arch>` or `gfx<arch>` from the
selected device. Admission and qualification depend on the model, precision,
backend, and execution surface. See {doc}`execution_support_matrix`.

Dry-run reports the planned route, artifact recipe, ordered stages, variants,
and pending slots without writing artifacts or probing a compiler. It applies
the same request-level admission as preparation. Actual preparation also
checks the native model contract and the loaded backend, resolves the cache,
and reports artifact paths. Set `SYMMETRIX_JIT_CACHE` to choose the private user
cache. Set `SYMMETRIX_JIT_HOST_TARGET` consistently when preparing and consuming
a specifically targeted host bundle. Use `symmetrix backend show --probe` or
`symmetrix doctor --json` to inspect the selected backend. See {doc}`/user/execution` for cache and package lookup.

The legacy whole-module artifact commands are
`symmetrix_prepare_jit_host_artifact` and
`symmetrix_prepare_jit_device_artifact`. The converter is
`symmetrix_extract_mace --model MODEL [--output PATH]`; it accepts species,
head, and device-artifact preparation options and
requires the optional `symmetrix-xl[mace]` dependencies for native MACE files.
Metatrain MACE training checkpoints (`.ckpt`) and exported metatomic deployment
models (`.pt`) are also accepted with `symmetrix-xl[metatrain]`; their external
energy scaler and composition baseline are folded back into the compact MACE
parameters during conversion. Omitting the species
options creates the preferred universal compact export. Explicit species
selection is limited to restricted exports;
nonlinear models always retain the complete checkpoint domain. Exports use
format version 4. `symmetrix_recompose_mace_json --input OLD --output NEW`
converts a format-2 compact JSON (which carries the inverse of `linear_up`)
to format 4 without the checkpoint; a format-1 pair-spline file is rejected
and must be re-exported with `symmetrix_extract_mace`.
`--validate-only FILE...` checks files and reports the cancellation estimate
of a format-2 one.
`symmetrix_calibrate_kernel_launch` explicitly calibrates bounded GPU launch
profiles for a model and structure; normal `kernel_launch_policy="automatic"`
execution consumes a compatible calibration record but does not benchmark.

`symmetrix oracle list [--corpus-root DIR] [--json]` validates and lists the
active upstream numerical cases. `symmetrix oracle show --case NAME
[--corpus-root DIR] --json` emits one JSON object containing the case `manifest`
and all stored `arrays`, including structure inputs, properties, and array-backed
stages. NumPy scalars become JSON scalars and arrays become nested lists. These
commands only retrieve reference data; they do not evaluate a model or compare
candidates. Exit status is 0 for success and 2 for a loader or validation error.
See `docs/developer/oracle_corpus.md` for the immutable corpus schema,
generation provenance, and slow live-torch boundary.
