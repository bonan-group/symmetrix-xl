"""The residency-derived persistent grid rule.

`symmetrix/test/cpp/residency_launch_grid.cpp` holds the cases; this module
compiles and runs it. The rule is pure arithmetic over a launch request, so the
test needs a C++ compiler and nothing else - no Kokkos, no device, no built
extension - which keeps the red/green loop fast.

A missing compiler is the only admissible skip: once the compile is attempted,
a failure must fail the test.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "libsymmetrix" / "source"
SOURCE = Path(__file__).with_name("cpp") / "residency_launch_grid.cpp"


def _compiler():
    for candidate in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if candidate and shutil.which(candidate):
            return candidate
    return None


def test_residency_grid_matches_the_measured_launch_geometries(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++ compiler is available for the residency grid probe")

    binary = tmp_path / "residency_launch_grid"
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O0",
            "-Wall",
            "-Wextra",
            "-I",
            str(NATIVE),
            "-o",
            str(binary),
            str(SOURCE),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stderr

    run = subprocess.run(
        [str(binary)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "all residency grid checks passed" in run.stdout

    # Pin the grids themselves, not just the program's own verdict: these are
    # the two launch geometries that measured 5.48x apart on one kernel.
    reported = {}
    for line in run.stdout.splitlines():
        if not line.startswith("case="):
            continue
        fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
        reported[fields["case"]] = fields

    assert reported["a100_40k"]["blocks"] == "432"
    assert reported["a100_40k"]["utilization"] == "1.000000"
    assert reported["rtx5090_40k"]["blocks"] == "340"
    assert reported["rtx5090_40k"]["utilization"] == "1.000000"
    # 5,000 atoms cannot satisfy both invariants; the rule says so instead of
    # silently picking one.
    assert reported["a100_5k"]["blocks"] == "432"
    assert reported["a100_5k"]["amortization_satisfied"] == "0"
