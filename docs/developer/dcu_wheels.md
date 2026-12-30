# Build offline DCU wheels for Sugon

Build one CPU frontend and one HIP add-on per DCU architecture. This recipe
targets CPython 3.12 on x86-64 Linux with GCC 12.2, DTK 26.04 and glibc 2.17.
Build on a node with the cluster's ABI. The resulting
`cp312-cp312-linux_x86_64` wheels depend on the site's OpenBLAS, GCC and DTK
runtimes. A `manylinux_2_28` wheel requires a newer glibc.

| Build target | Package | Hardware |
| --- | --- | --- |
| `cpu` | `symmetrix-xl` | x86-64-v3 host, required by all add-ons |
| `gfx906` | `symmetrix-xl-dtk26-gfx906` | Z100 / Z200 |
| `gfx928` | `symmetrix-xl-dtk26-gfx928` | K100 AI |
| `gfx936` | `symmetrix-xl-dtk26-gfx936` | BW |

All four wheels can coexist. The default `r0` catalog includes six precompiled
operators per target. Model-specific kernels can still compile on first use.
These wheels provide the Python and ASE interfaces. Build LAMMPS separately.

Use NumPy 2.x for building and running the wheels. On Hygon C86 family 24,
GCC 12.2 can resolve `-march=native` to 32-bit `i386`. When that probe fails
and the CPU supports x86-64-v3, the host JIT tries
`-march=x86-64-v3 -mtune=znver1`. This preserves the verified instruction
set while tuning for Zen. Explicit compiler flags remain unchanged.

## Stage the inputs

Start on a connected machine in a clean recursive checkout at the revision you
want to ship. Use a new staging directory outside the checkout. The example
downloads wheels for a CentOS 7 compute node, even if the staging machine
runs a newer Linux distribution.

```bash
set -eo pipefail
export STAGE="$HOME/dcu-wheel-inputs"
mkdir -p "$STAGE"/{build-deps,wheels}
git submodule update --init --recursive
test -z "$(git status --porcelain --ignore-submodules=none)"
git rev-parse HEAD > "$STAGE/COMMIT"
git submodule status --recursive > "$STAGE/submodules.txt"
tar --exclude=.git --exclude=__pycache__ --exclude=.pytest_cache \
    --exclude=.ruff_cache --exclude=symmetrix/build \
    -czf "$STAGE/src.tgz" .gitmodules LICENSE README.md THIRD_PARTY_LICENSES.md \
    libsymmetrix symmetrix tools pair_symmetrix
(cd "$STAGE" && sha256sum src.tgz > src.sha256)

platform=(--only-binary=:all: --python-version 3.12 --implementation cp --abi cp312
          --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64)
python3.12 -m pip download "${platform[@]}" -d "$STAGE/build-deps" \
    scikit-build-core pybind11 'cmake>=3.27' ninja wheel patchelf
python3.12 -m pip download "${platform[@]}" -d "$STAGE/wheels" "numpy>=2,<3" scipy ase
```

Also stage the `gpu-lite` source tree at `$STAGE/gpu-lite`. Use the commit
specified by the `GIT_TAG` of SpheriCart's `gpu-lite` dependency. The following
commands read that pin from the checkout.

```bash
pin=$(awk '/GIT_REPOSITORY .*gpu-lite.git/ {found=1}
           found && /GIT_TAG/ {print $2; exit}' \
    libsymmetrix/external/sphericart/sphericart/CMakeLists.txt)
test -n "$pin"
git clone https://github.com/bonan-group/gpu-lite.git "$STAGE/gpu-lite"
git -C "$STAGE/gpu-lite" checkout --detach "$pin"
```

Transfer the staging directory to shared storage. Set `STAGE` to its absolute
path on the cluster. Keep the committed revision and source archive together.
The build frontend uses `SYMMETRIX_RELEASE_SOURCE_COMMIT` to record the clean
revision when the archive has no Git metadata.

## Build each wheel on a compute node

Save the following as `build.slurm` in `$STAGE`. Set `OPENBLAS_ROOT` to an LP64
OpenBLAS prefix containing `include/cblas.h`, `lib/libopenblas.so` and
`lib/libopenblas.so.0`. If Python is supplied by a module, export
`PYTHON_BIN` as the absolute path to the CPython 3.12 executable before
submission so it remains available after `module purge`.
The script uses node-local scratch and a separate build root for every job.
It asks the frontend for its pip command and runs it with the offline build
environment, so the compute node needs neither network access nor uv.

```bash
#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=dcu:2
#SBATCH --time=01:00:00
set -eo pipefail
umask 077
target=$1
stage=$SLURM_SUBMIT_DIR
module purge
module load compiler/gcc/12.2.0 compiler/dtk/26.04
export ROCM_PATH="${ROCM_PATH:-${DTKROOT:?Load DTK first}}"
export DTK_ROOT="$ROCM_PATH"
gcc_root=$(dirname "$(dirname "$(command -v g++)")")
blas="${OPENBLAS_ROOT:?Set OPENBLAS_ROOT}/lib"
export LD_LIBRARY_PATH="$gcc_root/lib64:$DTK_ROOT/lib:$blas:${LD_LIBRARY_PATH:-}"
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$stage/build-deps $stage/wheels"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/dcu-wheel.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
out="$stage/raw/$target"
mkdir -p "$out" "$tmp/src"
cd "$stage"
sha256sum -c src.sha256
export SYMMETRIX_RELEASE_SOURCE_COMMIT=$(cat COMMIT)
tar -xzf src.tgz -C "$tmp/src"
cd "$tmp/src"
"${PYTHON_BIN:-python3.12}" -m venv "$tmp/env"
source "$tmp/env/bin/activate"
python -m pip install scikit-build-core pybind11 cmake ninja "numpy>=2,<3"
export PATH="$(python -c 'import cmake; print(cmake.CMAKE_BIN_DIR)'):$PATH"

case "$target" in
  cpu) args=(--backend cpu --cpu-target x86-64-v3) ;;
  gfx906|gfx928|gfx936)
    args=(--backend hip --arch "$target" --rocm-root "$DTK_ROOT")
    export CXXFLAGS="--gcc-toolchain=$gcc_root ${CXXFLAGS:-}" ;;
  *) exit 2 ;;
esac
python tools/symmetrix_build.py wheel "${args[@]}" \
    --generator Ninja --openblas-root "$OPENBLAS_ROOT" \
    --prebuilt-operator-artifacts r0 --jobs "$SLURM_CPUS_PER_TASK" \
    --build-root "$tmp/build" --wheel-dir "$out" --dry-run > "$out/plan.json"

python - "$out/plan.json" "$stage/gpu-lite" "$blas" "$target" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

plan, gpulite, blas, target = sys.argv[1:]
inv = json.loads(Path(plan).read_text())
cmd = inv["command"]
cmd.insert(cmd.index("wheel") + 1, "--no-build-isolation")
settings = dict(FETCHCONTENT_SOURCE_DIR_GPULITE=gpulite,
                LAPACK_LIBRARIES="openblas", LAPACK_LIBRARY_DIRS=blas,
                CMAKE_LIBRARY_PATH=blas)
if target != "cpu":
    settings.update(GPU_TARGETS=target, AMDGPU_TARGETS=target)
cmd.extend(f"--config-settings=cmake.define.{k}={v}" for k, v in settings.items())
subprocess.run(cmd, env={**os.environ, **inv["environment"]}, check=True)
PY
```

Submit from the staging directory. Choose the partition and DCU allocation
according to site policy. DTK can cross-compile for all three targets from one
partition. The frontend applies software FP64 flags for `gfx928` automatically.

```bash
cd "$STAGE"
export OPENBLAS_ROOT=/path/to/openblas
export PYTHON_BIN=$(command -v python3.12)
PARTITION=your_dcu_partition
for target in cpu gfx906 gfx928 gfx936; do
    sbatch -p "$PARTITION" --job-name="wheel-$target" build.slurm "$target"
done
```

## Repair and audit

Wait for all four jobs to succeed. Run the next block from the **same source
revision** on a Linux host with `readelf` and Python 3.12. If using another
host, copy the staging directory back first. Keep the original wheels in
`raw/`. Replace absolute build-host library paths on each native extension,
then repack with `wheel` to regenerate its `RECORD`. The activation environment
must supply the shared libraries. Leave DTK libraries and drivers on the host.

```bash
set -eo pipefail
test "$(git rev-parse HEAD)" = "$(cat "$STAGE/COMMIT")"
python3.12 -m venv "$STAGE/audit-env"
source "$STAGE/audit-env/bin/activate"
python -m pip install --no-index --find-links "$STAGE/build-deps" wheel patchelf
for target in cpu gfx906 gfx928 gfx936; do
    raw=("$STAGE/raw/$target/"*.whl)
    test "${#raw[@]}" -eq 1
    unpack=$(mktemp -d)
    wheel unpack "${raw[0]}" -d "$unpack"
    patchelf --set-rpath '$ORIGIN' "$unpack"/*/*/_native_*.so
    wheel pack "$unpack"/* -d "$STAGE/wheels"
    rm -r -- "$unpack"
done
python tools/check_wheel_contents.py "$STAGE/wheels"/symmetrix_xl-*.whl
for target in gfx906 gfx928 gfx936; do
    python tools/audit_dcu_release_wheel.py \
        "$STAGE/wheels"/symmetrix_xl_dtk26_"${target}"-*.whl \
        --dtk-major 26 --target "$target" --prebuilt-mode r0 \
        --foundation-manifest symmetrix/source/symmetrix/foundation_operator_manifest.json
done
(cd "$STAGE/wheels" && sha256sum *.whl > SHA256SUMS)
```

## Install offline and verify

Copy only the audited `wheels/` directory, including the runtime dependencies
and checksums, to the destination. Set `STAGE` to its parent directory.
Use a fresh environment with the same Python ABI.

```bash
(cd "$STAGE/wheels" && sha256sum -c SHA256SUMS)
python3.12 -m venv "$HOME/venvs/symmetrix-dtk26"
source "$HOME/venvs/symmetrix-dtk26/bin/activate"
python -m pip install --no-index --find-links "$STAGE/wheels" \
    symmetrix-xl symmetrix-xl-dtk26-{gfx906,gfx928,gfx936}
python -m pip check
```

In each job, load the matching modules and set `OPENBLAS_ROOT` again.
On Sugon, Miniconda can load an older C++ library when NumPy imports first.
Preload the compiler's runtime in the job shell to avoid a missing
`GLIBCXX_3.4.30` symbol.

```bash
module load compiler/gcc/12.2.0 compiler/dtk/26.04
source "$HOME/venvs/symmetrix-dtk26/bin/activate"
gcc_lib=$(dirname "$(g++ -print-file-name=libstdc++.so.6)")
export LD_LIBRARY_PATH="$gcc_lib:$OPENBLAS_ROOT/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$gcc_lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
symmetrix backend list
python -c 'import numpy, symmetrix as sx; sx.load_backend(); print(sx.selected_backend()["selector"])'
SYMMETRIX_BACKEND=dtk26-gfx906 symmetrix doctor
```

Change the explicit selector to match the allocated DCU. Check for the expected
ISA, HIP execution space, a successful device sentinel and a matching operator
catalog. Run this check and a representative model on each physical target.
A successful cross-build verifies packaging only.

For repeatability checks on DTK 26.04, set `ROCBLAS_DEFAULT_ATOMICS_MODE=0`
before starting Python or LAMMPS. This disables rocBLAS algorithms that use
atomic reductions. On Z200 it made repeated FP32 MACEField evaluations agree
bit for bit. It can change performance, so record it with benchmark results.
