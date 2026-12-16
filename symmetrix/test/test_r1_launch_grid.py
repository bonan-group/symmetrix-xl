"""The R1 factorized stages' residency-derived persistent grid.

`symmetrix/test/cpp/r1_launch_grid.cpp` holds the cases; this module compiles
and runs it. The stage decision is pure arithmetic over a launch identity, so
the test needs a C++ compiler and nothing else - no Kokkos, no device, no built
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
SOURCE = Path(__file__).with_name("cpp") / "r1_launch_grid.cpp"


def _compiler():
    for candidate in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if candidate and shutil.which(candidate):
            return candidate
    return None


def test_r1_stage_grid_is_one_whole_resident_wave(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++ compiler is available for the R1 launch grid probe")

    binary = tmp_path / "r1_launch_grid"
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
    assert "all R1 launch grid checks passed" in run.stdout

    # Pin the grids themselves, not just the program's own verdict: the same
    # forward launch is one whole wave on both devices and a number that
    # differs between them, which a fixed multiple of the SM count cannot be.
    reported = {}
    for line in run.stdout.splitlines():
        if not line.startswith("case="):
            continue
        fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
        reported[fields["case"]] = fields

    assert reported["forward_5090"]["blocks"] == "340"
    assert reported["forward_5090"]["utilization"] == "1.000000"
    assert reported["forward_a100"]["blocks"] == "432"
    assert reported["failed_query"]["selection_source"] == "static_fallback"
    assert reported["unavailable_stage"]["selection_source"] == "static_fallback"
    assert reported["static_policy"]["selection_source"] == "static"
    assert reported["calibrated"]["blocks"] == "1360"
