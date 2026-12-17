#!/usr/bin/env bash
# Run only inside tools/wheel_images/cpu-manylinux_2_28.Dockerfile.

set -euo pipefail

PYTHON_ABI="${PYTHON_ABI:?set PYTHON_ABI, for example cp312-cp312}"
CPU_TARGET="${CPU_TARGET:-x86-64-v3}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR to an absolute mounted path}"
PYTHON_ROOT="/opt/python/${PYTHON_ABI}"

if [ ! -x "${PYTHON_ROOT}/bin/python" ]; then
  echo "error: ${PYTHON_ROOT}/bin/python does not exist" >&2
  exit 1
fi
if [[ "$OUTPUT_DIR" != /io/* ]]; then
  echo "error: OUTPUT_DIR must be below the mounted /io checkout" >&2
  exit 1
fi
mkdir -p "$OUTPUT_DIR"
if find "$OUTPUT_DIR" -maxdepth 1 -name '*.whl' -print -quit | grep -q .; then
  echo "error: OUTPUT_DIR already contains wheels: $OUTPUT_DIR" >&2
  exit 1
fi

export PATH="${PYTHON_ROOT}/bin:/usr/local/bin:${PATH}"
export CMAKE_PREFIX_PATH=/opt/symmetrix-openblas:/opt/symmetrix-fftw
export FFTW_ROOT=/opt/symmetrix-fftw
export LIBRARY_PATH=/opt/symmetrix-openblas/lib:/opt/symmetrix-fftw/lib
export LD_LIBRARY_PATH=/opt/symmetrix-openblas/lib:/opt/symmetrix-fftw/lib
export PIP_DISABLE_PIP_VERSION_CHECK=1

work_root="$(mktemp -d /tmp/symmetrix-cpu-wheel.XXXXXX)"
trap 'rm -rf "$work_root"' EXIT
"${PYTHON_ROOT}/bin/python" -m venv "$work_root/venv"
build_python="$work_root/venv/bin/python"
raw_dir="$work_root/raw"
grafted_dir="$work_root/grafted"
repaired_dir="$work_root/repaired"
mkdir -p "$raw_dir" "$grafted_dir" "$repaired_dir"

"$build_python" -m pip install auditwheel twine
operator_args=(--prebuilt-operator-artifacts r0)
if [[ -n "${MH0_AOT_MODEL:-}" ]]; then
  if [[ "$CPU_TARGET" != x86-64-v3 || "${MH0_AOT_MODEL##*/}" != mace-mpa-0-medium.json ]]; then
    echo "error: CPU MH0 AOT requires the canonical MPA-0 medium export and x86-64-v3" >&2
    exit 1
  fi
  "$build_python" tools/_symmetrix_build/prebuilt_operator_artifacts.py model-inputs \
    --manifest symmetrix/source/symmetrix/foundation_operator_manifest.json \
    --canonical-json-root "$(dirname "$MH0_AOT_MODEL")" --model mace-mpa-0-medium \
    --backend host --target "$CPU_TARGET" --precision float32 --output "$work_root/model.json"
  operator_args=(--prebuilt-operator-artifacts full)
fi

"$build_python" tools/symmetrix_build.py wheel \
  --backend cpu \
  --cpu-target "$CPU_TARGET" \
  --particle-mesh on \
  "${operator_args[@]}" \
  --build-root /tmp/build \
  --wheel-dir "$raw_dir" \
  --jobs "${JOBS:-4}"

raw_wheels=("$raw_dir"/*.whl)
if [ "${#raw_wheels[@]}" -ne 1 ] || [ ! -f "${raw_wheels[0]}" ]; then
  echo "error: expected exactly one raw wheel" >&2
  exit 1
fi

"$build_python" -m auditwheel show "${raw_wheels[0]}"
"$build_python" -m auditwheel repair "${raw_wheels[0]}" \
  --wheel-dir "$grafted_dir" \
  --only-plat \
  --plat manylinux_2_28_x86_64

grafted_wheels=("$grafted_dir"/*.whl)
if [ "${#grafted_wheels[@]}" -ne 1 ] || [ ! -f "${grafted_wheels[0]}" ]; then
  echo "error: expected exactly one auditwheel-repaired wheel" >&2
  exit 1
fi
# Read the actual generated metadata, never guess a host/runtime path or digest.
"$build_python" tools/repair_cpu_wheel_runtime.py \
  --wheel "${grafted_wheels[0]}" \
  --build-root /tmp/build \
  --output-dir "$repaired_dir"

repaired_wheels=("$repaired_dir"/*.whl)
if [ "${#repaired_wheels[@]}" -ne 1 ] || [ ! -f "${repaired_wheels[0]}" ]; then
  echo "error: expected exactly one repaired wheel" >&2
  exit 1
fi
case "${repaired_wheels[0]}" in
  *-manylinux_2_28_x86_64.whl) ;;
  *) echo "error: repaired wheel has the wrong platform tag" >&2; exit 1 ;;
esac

audit_args=(--require-cpu-runtime)
if [[ -n "${MH0_AOT_MODEL:-}" ]]; then
  # Auditwheel rewrites libgomp consumers. Link to the repaired private
  # runtime directly and keep the producer's hashed stage bytes intact.
  build_dirs=(/tmp/build/*/CMakeCache.txt)
  [[ ${#build_dirs[@]} == 1 && -f "${build_dirs[0]}" ]]
  build_dir="${build_dirs[0]%/*}"
  cmake --build "$build_dir" --target symmetrix_stage_bundle_prepare -j "${JOBS:-4}"
  stage_root="$work_root/stages"
  mkdir -m 700 "$stage_root" "$work_root/producer-cache"
  output="$work_root/aot/${repaired_wheels[0]##*/}"
  CXX='c++ -Wl,--as-needed -Wl,--disable-new-dtags,-rpath,$ORIGIN/../../../symmetrix_xl.libs' \
    "$build_python" tools/symmetrix_build.py stage-package \
      --build-root "$build_dir" --model "$MH0_AOT_MODEL" --pipeline mh0 \
      --target host --host-target portable --precision float32 --stage-jobs 2 \
      --output-root "$stage_root" --cache-root "$work_root/producer-cache" \
      --wheel "${repaired_wheels[0]}" --output-wheel "$output"
  repaired_wheels=("$output")
  audit_args+=(--require-stage-package "$stage_root")
fi

"$build_python" - "${repaired_wheels[0]}" "$CPU_TARGET" "${MH0_AOT_MODEL:-}" <<'PY'
import json
import pathlib
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, "tools")
from _symmetrix_build.wheel_audit import verify_cpu_v3_disassembly

wheel = pathlib.Path(sys.argv[1])
cpu_target = sys.argv[2]
dispatch_modules = set()
with tempfile.TemporaryDirectory() as directory:
    root = pathlib.Path(directory)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        modules = [name for name in names if pathlib.PurePosixPath(name).name.startswith("_native_cpu") and name.endswith(".so")]
        assert len(modules) == 1, modules
        descriptors = [name for name in names if name == "symmetrix/_backend_cpu.json"]
        assert len(descriptors) == 1, descriptors
        descriptor = json.loads(archive.read(descriptors[0]))
        assert descriptor["architecture"] == cpu_target, descriptor
        archive.extract(modules[0], root)
        if sys.argv[3]:
            manifests = [n for n in names if n.startswith("symmetrix/_stage_artifacts/") and n.endswith("/manifest.json")]
            expected = {f"{stage}_{direction}" for stage in ("r0", "m0", "r1", "m1") for direction in ("forward", "reverse")} | {"readout"}
            assert len(manifests) == len(expected)
            import hashlib
            model_hash = hashlib.sha256(pathlib.Path(sys.argv[3]).read_bytes()).hexdigest()
            for name in manifests:
                manifest = json.loads(archive.read(name))
                provenance = manifest["provenance"]
                expected.remove(provenance["stage"])
                assert provenance["model_file_sha256"] == model_hash
                for field in ("source_content_sha256", "native_source_content_sha256"):
                    assert provenance[field] == descriptor[field]
                assert manifest["compiler_options"] == ["-std=c++20", "-O3", "-fPIC", "-shared", "-ffast-math", "-march=x86-64-v3", "-fopenmp"]
                assert provenance["host_jit_policy"]["selected"] == "portable"
            catalog = json.loads(archive.read("symmetrix/_operator_artifacts/catalog.json"))
            assert len(catalog["artifacts"]) == 32
            dispatch_modules = {
                "symmetrix/_operator_artifacts/" + entry["installed_relative_path"]
                for entry in catalog["artifacts"]
                if entry["operator"] == "R1"
                and entry["identity"]["backend"] == "host"
                and entry["identity"]["precision"] == "float32"
                and entry["identity"]["target"] == "host-isa-x86-64-v3"
                and entry["build_provenance"]["compiler_id"] == "GNU"
            }
            for name in names:
                if name.startswith(("symmetrix/_stage_artifacts/", "symmetrix/_operator_artifacts/")):
                    data = archive.read(name)
                    assert b"/tmp/" not in data and b"/home/" not in data and b"/io/" not in data, name
                    if name.endswith(".so"):
                        archive.extract(name, root)
                        modules.append(name)
    disassembly = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", *(root / name for name in modules if name not in dispatch_modules)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    verify_cpu_v3_disassembly(disassembly, module=wheel.name)
    for name in sorted(dispatch_modules):
        disassembly = subprocess.run(
            ["objdump", "-d", "-C", "--no-show-raw-insn", root / name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        verify_cpu_v3_disassembly(disassembly, module=name, r1_dispatch=True)
print("CPU wheel layout and x86-64-v3 gates passed:", wheel.name)
PY

"$build_python" -m twine check --strict "${repaired_wheels[0]}"
"$build_python" tools/check_wheel_contents.py "${repaired_wheels[0]}" "${audit_args[@]}"
"$build_python" -m auditwheel show "${repaired_wheels[0]}"
cp "${repaired_wheels[0]}" "$OUTPUT_DIR/"
(
  cd "$OUTPUT_DIR"
  sha256sum ./*.whl > SHA256SUMS
)
cat "$OUTPUT_DIR/SHA256SUMS"
