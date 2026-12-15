"""MACE_Nonlinear admission and the pair-style MH1 whole-module default.

The Kokkos style serves the MH1 family. The whole-module monolith is the
default owner; staged execution is the explicit `execution_stage_pipeline
staged` opt-in whose routes live in ``test_pair_symmetrix_stage_pipeline.py``.
These subprocess cases pin the default route and its refusal of removed
keywords; the LAMMPS Python module is not required.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

try:
    from lammps import lammps
except ImportError:  # the subprocess tests still run without the module
    lammps = None


def _kokkos_cmdargs():
    args = ["-k", "on"]
    if os.environ.get("SYMMETRIX_BACKEND", "").startswith(("cuda", "hip", "rocm")):
        args += ["g", "1"]
    return args + ["-sf", "kk"]


def _lmp_executable():
    candidates = [
        os.environ.get("SYMMETRIX_LAMMPS_BINARY"),
        "/tmp/m7a-lammps-cpu.YwYqLH/build/lmp",
        shutil.which("lmp"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _run_lmp(tmp_path, name, body, *, cache, extra_env=None):
    executable = _lmp_executable()
    if executable is None:
        pytest.skip("no LAMMPS executable is available")
    script = tmp_path / f"{name}.in"
    script.write_text(body)
    environment = dict(os.environ)
    environment.update(
        {
            "SYMMETRIX_JIT_CACHE": str(cache),
            "SYMMETRIX_BACKEND": os.environ.get("SYMMETRIX_BACKEND", "cpu"),
        }
    )
    for variable in (
        "SYMMETRIX_STAGE_PACKAGE_ROOTS",
        "SYMMETRIX_LAMMPS_MH1_PREPARE_REQUEST",
        "SYMMETRIX_LAMMPS_MH1_COMPILE_ON_MISS",
        "SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS",
        "SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS",
    ):
        environment.pop(variable, None)
    if extra_env:
        environment.update(extra_env)
    Path(cache).mkdir(parents=True, exist_ok=True)
    Path(cache).chmod(0o700)
    result = subprocess.run(
        [executable, *_kokkos_cmdargs(), "-in", str(script), "-log", "none"],
        capture_output=True,
        text=True,
        timeout=1200,
        env=environment,
        cwd=tmp_path,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


def test_environment_package_roots_do_not_change_default_routes(tmp_path):
    package_root = tmp_path / "package"
    (package_root / "bundle").mkdir(parents=True)
    environment = {"SYMMETRIX_STAGE_PACKAGE_ROOTS": str(package_root)}

    whole = "\n".join(
        [
            "units metal",
            "atom_style atomic",
            "region box block 0 4 0 4 0 4",
            "create_box 1 box",
            "mass 1 1.0",
            "pair_style symmetrix/mace/kk no_domain_decomposition",
            "",
        ]
    )
    code, log = _run_lmp(
        tmp_path, "whole", whole, cache=tmp_path / "whole-cache", extra_env=environment
    )
    # The empty box never calls pair_coeff, so the route is reported at coeff
    # time; this run only proves the settings parse with the variable present.
    assert code == 0, log[-4000:]

    ordinary = tmp_path / "ordinary.json"
    ordinary.write_text(
        json.dumps({"symmetrix_format_version": 3, "model_type": "MACE"})
    )
    ordinary_input = "\n".join(
        [
            "units metal",
            "atom_style atomic",
            "region box block 0 4 0 4 0 4",
            "create_box 1 box",
            "mass 1 1.0",
            "pair_style symmetrix/mace/kk no_domain_decomposition",
            f"pair_coeff * * {ordinary} H",
            "",
        ]
    )
    code, log = _run_lmp(
        tmp_path,
        "ordinary",
        ordinary_input,
        cache=tmp_path / "o-cache",
        extra_env=environment,
    )
    assert code != 0
    assert "could not load model" in log


def test_staged_selector_without_the_pipeline_is_refused(tmp_path):
    body = "\n".join(
        [
            "units metal",
            "atom_style atomic",
            "region box block 0 4 0 4 0 4",
            "create_box 1 box",
            "mass 1 1.0",
            "pair_style symmetrix/mace/kk no_domain_decomposition mh1_walk native",
            "",
        ]
    )
    code, log = _run_lmp(tmp_path, "walk", body, cache=tmp_path / "cache")
    assert code != 0
    assert "require execution_stage_pipeline staged" in log


def test_removed_mh1_keywords_are_invalid(tmp_path):
    for keyword in (
        "execution_mh1_pipeline bundle",
        "mh1_bundle manifest.json",
        "mh1_prepare_request request.json",
        "mh1_package_bundles package",
        "mh1_compile_on_miss yes",
    ):
        body = "\n".join(
            [
                "units metal",
                "atom_style atomic",
                "region box block 0 4 0 4 0 4",
                "create_box 1 box",
                "mass 1 1.0",
                f"pair_style symmetrix/mace/kk no_domain_decomposition {keyword}",
                "",
            ]
        )
        code, log = _run_lmp(tmp_path, "removed", body, cache=tmp_path / "cache")
        assert code != 0, keyword
        assert "is invalid" in log, (keyword, log[-2000:])


def _require_lammps_module():
    if lammps is None:
        pytest.skip("LAMMPS Python module is not available")
    return lammps


def test_lammps_admits_nonlinear_mace_in_the_mh1_owner(tmp_path):
    module = _require_lammps_module()
    model_path = tmp_path / "nonlinear.json"
    model_path.write_text(
        json.dumps({"symmetrix_format_version": 3, "model_type": "MACE_Nonlinear"})
    )
    for cmdargs in (["-k", "on", "t", "1", "-sf", "kk"], _kokkos_cmdargs()):
        lmp = module(cmdargs=["-screen", "none", *cmdargs])
        try:
            lmp.commands_string(
                """
                clear
                units       metal
                atom_style  atomic
                region      box block 0 4 0 4 0 4
                create_box  1 box
                mass        1 1.0
                pair_style  symmetrix/mace/kk no_domain_decomposition
                """
            )
            with pytest.raises(Exception, match="Failed to load MACE_Nonlinear model"):
                lmp.command(f"pair_coeff * * {model_path} H")
        finally:
            lmp.close()
