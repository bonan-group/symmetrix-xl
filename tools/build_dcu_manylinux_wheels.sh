#!/usr/bin/env bash
# Build publishable Hygon DCU (DTK) wheels inside a manylinux-compatible DTK environment.
#
# Run inside a container whose glibc meets MANYLINUX_PLAT (default:
# manylinux_2_28_x86_64, e.g. Rocky Linux 8 / AlmaLinux 8 / compatible SourceFind
# base image) with DTK mounted at DTK_ROOT (default: /opt/dtk).

set -euo pipefail

DTK_MAJOR="${DTK_MAJOR:-${DTK_RELEASE:-26}}"
DCU_TARGET="${DCU_TARGET:-gfx928}"
DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
WHEEL_DIR="${WHEEL_DIR:-wheelhouse/dtk${DTK_MAJOR}-${DCU_TARGET}}"
MANYLINUX_PLAT="${MANYLINUX_PLAT:-manylinux_2_28_x86_64}"
PREBUILT_MODE="${PREBUILT_MODE:-r0}"
JOBS="${JOBS:-8}"

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$WHEEL_DIR" = /* ]] || [[ "$WHEEL_DIR" == *".."* ]]; then
  echo "error: WHEEL_DIR must be a relative path without '..': $WHEEL_DIR" >&2
  exit 1
fi
output_dir="$repo_root/$WHEEL_DIR"
mkdir -p "$output_dir"

export ROCM_PATH="$DTK_ROOT"
export DTK_ROOT="$DTK_ROOT"
export SYMMETRIX_DTK_VERSION="$DTK_MAJOR"
export PATH="$DTK_ROOT/bin:$DTK_ROOT/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$DTK_ROOT/lib:$DTK_ROOT/lib64:${LD_LIBRARY_PATH:-}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

# If cmake on PATH is a pip wrapper script, prepend the real CMake binary dir
# so manifest detection and CMake's recorded CMAKE_COMMAND agree exactly.
if command -v cmake >/dev/null 2>&1; then
  cmake_bin="$(command -v cmake)"
  if head -c 2 "$cmake_bin" 2>/dev/null | grep -q '#!'; then
    cmake_py="$(head -n1 "$cmake_bin" | sed 's/^#!//; s/[[:space:]].*//')"
    real_cmake_dir="$("$cmake_py" -c 'import cmake; print(cmake.CMAKE_BIN_DIR)' 2>/dev/null || true)"
    if [[ -n "$real_cmake_dir" && -x "$real_cmake_dir/cmake" ]]; then
      export PATH="$real_cmake_dir:$PATH"
    fi
  fi
fi

work_root="$(mktemp -d "/tmp/symmetrix-dtk${DTK_MAJOR}-wheel.XXXXXX")"
trap 'rm -rf "$work_root"' EXIT
if [[ -n "${BUILD_ROOT:-}" ]]; then
  build_root="$BUILD_ROOT"
  venv_dir="$build_root/venv"
else
  build_root="$work_root/build"
  venv_dir="$work_root/venv"
fi
mkdir -p "$build_root"
if [[ ! -x "$venv_dir/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$venv_dir"
fi
export PATH="$venv_dir/bin:$PATH"
build_python="$venv_dir/bin/python"
raw_dir="$work_root/raw"
repaired_dir="$work_root/repaired"
mkdir -p "$raw_dir" "$repaired_dir"

"$build_python" -m pip install -q auditwheel twine patchelf

extra_args=()
if [[ -n "${ACCELERATOR_BLAS_ROOT:-}" ]]; then
  extra_args+=(--accelerator-blas-root "$ACCELERATOR_BLAS_ROOT")
fi

"$build_python" "$repo_root/tools/symmetrix_build.py" wheel-matrix \
  --target "dtk:${DTK_MAJOR}:${DCU_TARGET}" \
  --rocm-root "$DTK_ROOT" \
  --prebuilt-operator-artifacts "$PREBUILT_MODE" \
  "${extra_args[@]}" \
  --build-root "$build_root" \
  --wheel-dir "$raw_dir" \
  --jobs "$JOBS"

raw_wheels=("$raw_dir"/*.whl)
if [ "${#raw_wheels[@]}" -ne 1 ] || [ ! -f "${raw_wheels[0]}" ]; then
  echo "error: expected exactly one raw DCU wheel in $raw_dir" >&2
  exit 1
fi

"$build_python" -m auditwheel show "${raw_wheels[0]}"
"$build_python" -m auditwheel repair "${raw_wheels[0]}" \
  --wheel-dir "$repaired_dir" \
  --only-plat \
  --plat "$MANYLINUX_PLAT" \
  --exclude 'libamdhip64.so*' \
  --exclude 'librocblas.so*' \
  --exclude 'libhipblas.so*' \
  --exclude 'libhipfft.so*' \
  --exclude 'libhiprtc.so*' \
  --exclude 'libhsa-runtime64.so*' \
  --exclude 'librocm_smi64.so*' \
  --exclude 'libamd_comgr.so*' \
  --exclude 'libgalaxyhip.so*'

repaired_wheels=("$repaired_dir"/*.whl)
if [ "${#repaired_wheels[@]}" -ne 1 ] || [ ! -f "${repaired_wheels[0]}" ]; then
  echo "error: expected exactly one repaired DCU wheel in $repaired_dir" >&2
  exit 1
fi

"$build_python" -m twine check --strict "${repaired_wheels[0]}"
"$build_python" "$repo_root/tools/audit_dcu_release_wheel.py" "${repaired_wheels[0]}" \
  --dtk-major "$DTK_MAJOR" \
  --target "$DCU_TARGET" \
  --prebuilt-mode "$PREBUILT_MODE" \
  --foundation-manifest "$repo_root/symmetrix/source/symmetrix/foundation_operator_manifest.json"
"$build_python" -m auditwheel show "${repaired_wheels[0]}"

cp "${repaired_wheels[0]}" "$output_dir/"
(
  cd "$output_dir"
  sha256sum ./*.whl > SHA256SUMS
)
cat "$output_dir/SHA256SUMS"
