#!/usr/bin/env bash

# Adapted from https://github.com/mir-group/flare/blob/master/lammps_plugins/install.sh

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 path/to/lammps" >&2
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if ! lammps_dir=$(cd -- "$1" 2>/dev/null && pwd -P); then
    echo "Error: LAMMPS directory does not exist: $1" >&2
    exit 1
fi

for required_path in src src/KOKKOS cmake/CMakeLists.txt src/version.h; do
    if [[ ! -e "$lammps_dir/$required_path" ]]; then
        echo "Error: '$lammps_dir' is not a supported LAMMPS source tree; missing $required_path" >&2
        exit 1
    fi
done

lammps_version=$(sed -n 's/^#define[[:space:]]\+LAMMPS_VERSION[[:space:]]\+"\([^"]*\)".*/\1/p' \
    "$lammps_dir/src/version.h" | head -n 1)
if [[ ! $lammps_version =~ ^([0-9]{1,2})[[:space:]]+([A-Za-z]{3})[[:space:]]+([0-9]{4}) ]]; then
    echo "Error: could not parse LAMMPS_VERSION from $lammps_dir/src/version.h" >&2
    exit 1
fi

day=${BASH_REMATCH[1]}
month_name=${BASH_REMATCH[2]}
year=${BASH_REMATCH[3]}
case ${month_name,,} in
    jan) month=1 ;; feb) month=2 ;; mar) month=3 ;; apr) month=4 ;;
    may) month=5 ;; jun) month=6 ;; jul) month=7 ;; aug) month=8 ;;
    sep) month=9 ;; oct) month=10 ;; nov) month=11 ;; dec) month=12 ;;
    *) echo "Error: unknown month in LAMMPS_VERSION: $lammps_version" >&2; exit 1 ;;
esac
version_number=$((10#$year * 10000 + month * 100 + 10#$day))
if (( version_number < 20251210 )); then
    echo "Error: pair_symmetrix requires LAMMPS 10 Dec 2025 or newer; found $lammps_version" >&2
    exit 1
fi

case $script_dir in
    *'"'*|*'$'*|*';'*|*'\'*|*$'\n'*)
        echo "Error: the Symmetrix source path contains characters that CMake cannot quote safely" >&2
        exit 1
        ;;
esac

# Retired pair-style sources: the serial `symmetrix/mace` style is gone, so a
# checkout that installed an earlier revision still carries its symlinks and
# LAMMPS's own source glob would keep compiling them.  Remove the link (never a
# regular file the user put there) before linking the retained sources.  The
# base-header link is kept when it already points at the anchor installed below.
anchor_target="$script_dir/pair_symmetrix_mace_anchor.h"
for retired in pair_symmetrix_mace.h pair_symmetrix_mace.cpp; do
    destination="$lammps_dir/src/$retired"
    if [ -L "$destination" ]; then
        if [ "$destination" -ef "$anchor_target" ]; then
            continue
        fi
        rm -f -- "$destination"
    fi
done

# LAMMPS discovers a package style by pairing the base header
# src/pair_<name>.h with src/KOKKOS/pair_<name>_kokkos.h, so the Kokkos pair
# style needs a base header even though no non-Kokkos style exists.  Install the
# anchor under that name; a file the user placed there is left untouched.
if [ ! -e "$lammps_dir/src/pair_symmetrix_mace.h" ]; then
    ln -sfn -- "$anchor_target" "$lammps_dir/src/pair_symmetrix_mace.h"
fi

polar_anchor_target="$script_dir/pair_symmetrix_mace_polar_anchor.h"
if [ ! -e "$lammps_dir/src/pair_symmetrix_mace_polar.h" ]; then
    ln -sfn -- "$polar_anchor_target" \
        "$lammps_dir/src/pair_symmetrix_mace_polar.h"
fi

ln -sfn -- "$script_dir/compute_symmetrix_timing.h" \
    "$lammps_dir/src/compute_symmetrix_timing.h"
ln -sfn -- "$script_dir/compute_symmetrix_timing.cpp" \
    "$lammps_dir/src/compute_symmetrix_timing.cpp"
ln -sfn -- "$script_dir/pair_symmetrix_mace_kokkos.h" \
    "$lammps_dir/src/KOKKOS/pair_symmetrix_mace_kokkos.h"
ln -sfn -- "$script_dir/pair_symmetrix_mace_kokkos.cpp" \
    "$lammps_dir/src/KOKKOS/pair_symmetrix_mace_kokkos.cpp"
ln -sfn -- "$script_dir/polar_mesh_mpi.hpp" \
    "$lammps_dir/src/KOKKOS/polar_mesh_mpi.hpp"
ln -sfn -- "$script_dir/mh1_halo_plan.hpp" \
    "$lammps_dir/src/KOKKOS/mh1_halo_plan.hpp"
ln -sfn -- "$script_dir/pair_symmetrix_mace_polar_admission.hpp" \
    "$lammps_dir/src/KOKKOS/pair_symmetrix_mace_polar_admission.hpp"
ln -sfn -- "$script_dir/pair_symmetrix_mace_polar_kokkos.h" \
    "$lammps_dir/src/KOKKOS/pair_symmetrix_mace_polar_kokkos.h"
ln -sfn -- "$script_dir/pair_symmetrix_mace_polar_kokkos.cpp" \
    "$lammps_dir/src/KOKKOS/pair_symmetrix_mace_polar_kokkos.cpp"

cmake_file="$lammps_dir/cmake/CMakeLists.txt"
temporary_file=$(mktemp "$lammps_dir/cmake/CMakeLists.symmetrix.XXXXXX")
trap 'rm -f -- "$temporary_file"' EXIT

# The LAMMPS build embeds the same source provenance the Python extension
# embeds, so the staged loaders validate a real identity instead of the
# "unknown" placeholder. It is computed from this source tree at install time;
# an install that cannot compute it fails rather than shipping a build that can
# never admit a stage artifact.
symmetrix_root=$(cd -- "$script_dir/.." && pwd -P)
python_interpreter=${PYTHON:-python3}
if ! command -v "$python_interpreter" >/dev/null 2>&1; then
    echo "Error: '$python_interpreter' is required to compute the Symmetrix source provenance embedded in the LAMMPS build" >&2
    exit 1
fi
if ! provenance=$(PYTHONPATH="$symmetrix_root" "$python_interpreter" - "$symmetrix_root" <<'PY'
import sys
from pathlib import Path

from tools._symmetrix_build.source_provenance import (
    symmetrix_native_source_fingerprint,
    symmetrix_source_fingerprint,
)

root = Path(sys.argv[1]).resolve()
print(symmetrix_source_fingerprint(root))
print(symmetrix_native_source_fingerprint(root))
PY
); then
    echo "Error: could not compute the Symmetrix source provenance from $symmetrix_root" >&2
    exit 1
fi
source_content_sha256=$(printf '%s\n' "$provenance" | sed -n '1p')
native_source_content_sha256=$(printf '%s\n' "$provenance" | sed -n '2p')
for digest in "$source_content_sha256" "$native_source_content_sha256"; do
    if [[ ! $digest =~ ^[0-9a-f]{64}$ ]]; then
        echo "Error: the computed Symmetrix source provenance is not a SHA-256 digest: '$digest'" >&2
        exit 1
    fi
done

# Remove a block written by this installer, including the unmarked legacy form.
awk '
    /^# BEGIN SYMMETRIX PAIR STYLE$/ { marked = 1; next }
    /^# END SYMMETRIX PAIR STYLE$/ { marked = 0; next }
    marked { next }
    /^function\(symmetrix_add_lammps_library\)$/ { legacy = 1; next }
    legacy && /^target_link_libraries\(lammps PRIVATE symmetrix\)$/ {
        legacy = 0
        next
    }
    legacy { next }
    { print }
' "$cmake_file" > "$temporary_file"

cat >> "$temporary_file" <<EOF

# BEGIN SYMMETRIX PAIR STYLE
function(symmetrix_add_lammps_library)
  # LAMMPS builds bundled Kokkos statically even when liblammps is shared.
  # Keep Symmetrix and KokkosKernels static so only one Kokkos runtime is linked.
  set(BUILD_SHARED_LIBS OFF)
  # Provenance of the Symmetrix sources this build compiles; the staged
  # loaders refuse a build that embeds no identity.
  set(SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256 "$source_content_sha256")
  set(SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256 "$native_source_content_sha256")
  add_subdirectory("$script_dir/../libsymmetrix" "\${CMAKE_BINARY_DIR}/libsymmetrix")
  if(BUILD_MPI AND SYMMETRIX_PARTICLE_MESH_AVAILABLE)
    add_executable(symmetrix_polar_mesh_mpi_test EXCLUDE_FROM_ALL
        "$script_dir/test/polar_mesh_mpi.cpp")
    target_include_directories(symmetrix_polar_mesh_mpi_test PRIVATE "$script_dir")
    target_link_libraries(symmetrix_polar_mesh_mpi_test PRIVATE
        symmetrix MPI::MPI_CXX Kokkos::kokkos)
    target_compile_features(symmetrix_polar_mesh_mpi_test PRIVATE cxx_std_20)
  endif()
endfunction()
symmetrix_add_lammps_library()
target_include_directories(lammps BEFORE PRIVATE "$script_dir/../libsymmetrix/external/json/single_include")
target_include_directories(lammps PRIVATE "$script_dir/../libsymmetrix/source")
target_link_libraries(lammps PRIVATE symmetrix)
# END SYMMETRIX PAIR STYLE
EOF

chmod --reference="$cmake_file" "$temporary_file"
mv -- "$temporary_file" "$cmake_file"
trap - EXIT

echo "Installed pair_symmetrix into $lammps_dir"
