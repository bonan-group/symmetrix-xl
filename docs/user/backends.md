# Backends and Diagnostics

The `symmetrix-xl` distribution ships with the CPU/OpenMP backend. Accelerator
backends (CUDA and HIP) are separate architecture-qualified extensions
installed alongside `symmetrix-xl` and bound once at process startup.

## Install a published GPU backend

Install the published wheel matching your visible GPU automatically:

```bash
symmetrix backend install --arch auto
```

Or pass an explicit architecture selector on headless or multi-GPU hosts:

```bash
symmetrix backend install --arch cuda13-sm120
```

Automatic mode requires one visible GPU architecture and infers the CUDA or
ROCm major version (override with `SYMMETRIX_CUDA_MAJOR` or
`SYMMETRIX_ROCM_MAJOR` when needed). The command uses `uv` when available,
otherwise `python -m pip`, and prints the detected architecture, toolkit
version, selected package, and target Python environment before installing.
CUDA 13 hosts automatically fall back to a published CUDA 12 wheel for the same
architecture when no CUDA 13 wheel exists; explicit selectors do not fall back.
On CPU-only hosts, automatic mode notes that the bundled CPU backend needs no
download; if no wheel matches, it prints a source-build command.

## Inspect, select, and verify backends

```bash
symmetrix backend list
symmetrix backend show --probe
symmetrix version --probe
symmetrix doctor --json
```

- **`symmetrix backend list`** prints installed backends. A `*` marks each
  `usable` or `fallback` entry. Several entries can have this mark.
- **`SYMMETRIX_BACKEND=<selector>`** (e.g., `SYMMETRIX_BACKEND=cpu` or
  `SYMMETRIX_BACKEND=cuda13-sm80`) selects an explicit backend before Python
  starts; native backends cannot be switched once loaded in a process.
- **`symmetrix backend show [selector]`** resolves automatic or explicit
  selection and fails clearly on an incompatible GPU. Add `--probe` to load the
  extension and inspect OpenBLAS threading (`USE_OPENMP`), active thread count,
  and OpenMP runtime compatibility.
- **`symmetrix version`** reports package and backend version metadata
  (`--probe`, `--metadata-only`, `--json`).
- **`symmetrix doctor`** runs a smoke test in the CLI process. On CPU it checks
  for a single compatible OpenMP runtime and worker participation. On CUDA
  and HIP it verifies device selection and runs a sentinel kernel. On CUDA
  it also probes the cuFFT runtime.

An OpenMP-enabled OpenBLAS build sharing the same OpenMP runtime as Kokkos is
preferred for CPU deployments. Symmetrix-XL selects compatible OpenMP OpenBLAS
builds automatically and warns when a pthread-threaded OpenBLAS is loaded (see
{doc}`installation`).

### Confirm the backend in a Python job

Use this before creating a calculator. `available_backends()` lists installed
descriptors without loading a native extension. `selected_backend()` returns
`None` until a backend is bound. Call `load_backend()` to resolve the environment
setting or automatic choice, or supply a selector such as `"cpu"` explicitly.

```python
import symmetrix as sx

print("Installed", [item["selector"] for item in sx.available_backends()])
try:
    sx.load_backend()
except sx.BackendError as error:
    raise SystemExit(f"Cannot load Symmetrix backend: {error}") from error
print("Loaded", sx.selected_backend()["selector"])
```

Start a new Python process to change the selection.

## Build a backend from source

When no wheel matches your GPU architecture (or for AMD HIP / Hygon DCU), build
one architecture-specific backend per target from source (see {doc}`dcu` for
Hygon DCU + DTK build instructions):

```bash
python tools/symmetrix_build.py detect --backend auto
python tools/symmetrix_build.py install --backend cuda --arch smNN \
    --cuda-root /path/to/cuda
symmetrix backend list
symmetrix doctor --json
```

Replace `smNN` and `/path/to/cuda` with the target compute capability and
toolkit path. NVRTC/hipRTC compiles model-specialized JIT artifacts at runtime
but cannot replace the ahead-of-time Kokkos and SpheriCart code compiled into
the extension. See {doc}`/reference/build_frontend` for all flags.

## External CUDA FFT runtime

CUDA builds load cuFFT lazily on the first particle-mesh FFT request
(`FourierD3Correction` or Polar PME), not at backend import time. Symmetrix
CUDA wheels do not bundle NVIDIA's cuFFT or cuFFTW libraries; normal dependency
installation supplies `nvidia-cufft-cu12` (ABI 11) for CUDA 12 or
`nvidia-cufft` (ABI 12) for CUDA 13.

The backend registers the matching package's absolute library path without
loading it. `symmetrix doctor --json` probes the runtime and reports its path,
version, or any load failure. A missing FFT runtime blocks particle-mesh
operations without affecting unrelated calculations; no CPU or alternative FFT
fallback is substituted.

For a source or system-toolkit deployment, set `SYMMETRIX_CUFFT_LIBRARY` to the
absolute path of `libcufft.so.11` (CUDA 12) or `libcufft.so.12` (CUDA 13)
before starting the process. An invalid override fails immediately rather than
searching other toolkits, and once cuFFT loads it remains fixed for the process
lifetime. Do not mix CUDA major versions through `LD_LIBRARY_PATH`.
