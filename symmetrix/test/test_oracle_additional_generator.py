from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest


GENERATOR_PATH = (
    Path(__file__).resolve().parents[2] / "tools" / "generate_additional_oracles.py"
)
SPEC = importlib.util.spec_from_file_location(
    "generate_additional_oracles", GENERATOR_PATH
)
assert SPEC is not None and SPEC.loader is not None
generator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = generator
sys.path.insert(0, str(GENERATOR_PATH.parent))
SPEC.loader.exec_module(generator)
foundation = importlib.import_module("foundation_oracle")


def test_additional_case_matrix_adds_requested_models_and_structures():
    cases = generator.additional_case_specs()

    assert [(case.name, case.atoms, case.family) for case in cases] == [
        ("srtio3_40_rattled_omat0_mh1_float64", 40, "omat0_mh1"),
        ("srtio3_40_rattled_macefield_field0p1_float64", 40, "macefield"),
        ("water48_bulk_mace_off_float64", 48, "mace_off"),
    ]
    assert all(case.dtype == "float64" for case in cases)
    assert cases[0].electric_field == (0.0, 0.0, 0.0)
    assert cases[1].electric_field == (0.1, 0.0, 0.0)
    assert cases[2].electric_field == (0.0, 0.0, 0.0)
    assert cases[2].composition == "mace_off_water"


def test_mace_off_water_preserves_every_molecular_bond_without_rng(monkeypatch):
    def forbidden_rng(*args, **kwargs):
        raise AssertionError("MACE-OFF water generation must not invoke an RNG")

    monkeypatch.setattr(np.random, "default_rng", forbidden_rng)
    first = foundation.mace_off_water_geometry()
    second = foundation.mace_off_water_geometry()

    np.testing.assert_array_equal(first["numbers"], [8, 1, 1] * 16)
    np.testing.assert_array_equal(first["positions"], second["positions"])
    np.testing.assert_array_equal(first["cell"], second["cell"])
    np.testing.assert_allclose(first["cell"], np.diag([6.2, 6.2, 12.4]))
    np.testing.assert_array_equal(first["pbc"], [True, True, True])
    positions = first["positions"]
    for oxygen in range(0, 48, 3):
        assert np.linalg.norm(positions[oxygen + 1] - positions[oxygen]) == (
            pytest.approx(0.96, abs=1e-14)
        )
        assert np.linalg.norm(positions[oxygen + 2] - positions[oxygen]) == (
            pytest.approx(np.hypot(0.2403648, 0.9294217), abs=1e-14)
        )


def test_worker_pythonpath_includes_repository_geometry_builders():
    assert generator.worker_pythonpath().split(os.pathsep) == [
        str(generator.REPOSITORY),
        str(generator.REPOSITORY / "symmetrix" / "source"),
    ]


def test_additional_cases_pin_the_current_generator_and_support_sources():
    support_paths = (
        "tools/foundation_oracle.py",
        "tools/generate_oracle_corpus.py",
        "symmetrix/test/data/oracle/srtio3_40_rattled.extxyz",
    )
    for case_name in (
        "srtio3_40_rattled_omat0_mh1_float64",
        "srtio3_40_rattled_macefield_field0p1_float64",
        "water48_bulk_mace_off_float64",
    ):
        manifest_path = (
            generator.REPOSITORY
            / "symmetrix/test/data/oracle"
            / case_name
            / "manifest.json"
        )
        generation = json.loads(manifest_path.read_text())["generation"]
        generator_sha256 = hashlib.sha256(GENERATOR_PATH.read_bytes()).hexdigest()
        assert generation["generator_sha256"] == generator_sha256
        for relative_path in support_paths:
            support_sha256 = hashlib.sha256(
                (generator.REPOSITORY / relative_path).read_bytes()
            ).hexdigest()
            assert generation["support_sha256"][relative_path] == support_sha256


def test_fixed_prerattled_srtio3_is_a_stoichiometric_40_atom_supercell(monkeypatch):
    def forbidden_rng(*args, **kwargs):
        raise AssertionError("oracle generation must not invoke an RNG")

    monkeypatch.setattr(np.random, "default_rng", forbidden_rng)
    first = foundation.srtio3_geometry()
    second = foundation.srtio3_geometry()

    assert first["numbers"].shape == (40,)
    assert np.count_nonzero(first["numbers"] == 38) == 8
    assert np.count_nonzero(first["numbers"] == 22) == 8
    assert np.count_nonzero(first["numbers"] == 8) == 24
    np.testing.assert_array_equal(first["numbers"], second["numbers"])
    np.testing.assert_array_equal(first["positions"], second["positions"])
    np.testing.assert_array_equal(first["cell"], second["cell"])
    np.testing.assert_allclose(first["cell"], np.eye(3) * (2 * 3.905))
    np.testing.assert_array_equal(first["pbc"], [True, True, True])
    np.testing.assert_allclose(
        first["positions"][0], [-0.00083204, -0.01234642, 0.03667751]
    )
    assert np.isfinite(first["positions"]).all()
    assert foundation.SRTIO3_GEOMETRY_SHA256 == (
        "edb69f6e5bbb12a256c522d47d4ee04f949a561f66cf1aed7c4b0a07b8e0c981"
    )


def test_bootstrap_commands_create_isolated_envs_at_exact_upstream_commits():
    root = Path("/home/user/task")

    mace = generator.bootstrap_commands("mace", root)
    mace_field = generator.bootstrap_commands("mace-field", root)

    assert mace[0][:4] == [
        "git",
        "clone",
        "--no-checkout",
        "https://github.com/ACEsuit/mace.git",
    ]
    assert mace[1] == [
        "git",
        "-C",
        str(root / "mace" / "source"),
        "checkout",
        "--detach",
        "22f0809735bd4dd1deba80cf8e16f89913a35ff4",
    ]
    assert mace_field[1][-1] == "136e4ef040d7c51a5b051a7a609ffb1f29307478"
    for name, commands in (("mace", mace), ("mace-field", mace_field)):
        python = root / name / "venv" / "bin" / "python"
        assert commands[2] == [
            "uv",
            "venv",
            "--python",
            "3.12",
            str(python.parent.parent),
        ]
        assert commands[3] == [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "torch==2.8.0",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ]
        assert commands[-1][:4] == ["uv", "pip", "install", "--python"]
        assert str(root / name / "source") in commands[-1]
        assert "numpy==2.5.5" in commands[-1]
        assert "ase==3.30.0" in commands[-1]
        assert "--no-deps" not in commands[-1]


def test_macefield_srtio3_export_does_not_reuse_water_species():
    options = foundation.export_options("macefield", species=[8, 22, 38])

    assert options == {
        "species": [8, 22, 38],
        "head": "mp-dielectric",
        "num_spline_points": 4096,
    }
    assert foundation.export_options("macefield")["species"] == [1, 8]


def test_checkpoint_download_resumes_partial_files(tmp_path, monkeypatch):
    destination = tmp_path / "mace_off.model"
    observed = {}

    def run(command, check):
        observed["command"] = command
        observed["check"] = check
        (tmp_path / "mace_off.model.part").write_bytes(b"upstream checkpoint")

    monkeypatch.setattr(generator.subprocess, "run", run)
    monkeypatch.setattr(
        generator,
        "_sha256_file",
        lambda _path: generator._CHECKPOINTS["mace_off"]["sha256"],
    )

    commands = generator._download_checkpoint("mace_off", destination)

    assert observed["check"] is True
    assert observed["command"][:2] == ["curl", "--fail"]
    continue_at = observed["command"].index("--continue-at")
    assert observed["command"][continue_at : continue_at + 2] == ["--continue-at", "-"]
    assert destination.read_bytes() == b"upstream checkpoint"
    assert len(commands) == 1


def test_mace_off_checkpoint_is_pinned_and_uses_standard_mace_layout():
    checkpoint = generator._CHECKPOINTS["mace_off"]

    assert checkpoint["checkpoint_id"] == "MACE-OFF23_small"
    assert checkpoint["model_type"] == "MACE"
    assert checkpoint["head"] is None
    assert checkpoint["checkpoint_url"] == (
        "https://raw.githubusercontent.com/ACEsuit/mace-off/"
        "91a78c5a9c300d1104700d9352c8bfe449227737/mace_off23/"
        "MACE-OFF23_small.model"
    )
    assert checkpoint["sha256"] == (
        "165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f"
    )
