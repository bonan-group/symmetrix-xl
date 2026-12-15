"""Tests for the development-only math-oracle generator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from math_oracle_harness import require_mace_field
from symmetrix.oracle import (
    load_math_oracle_case,
    math_required_tap_names,
    validate_math_oracle_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = REPO_ROOT / "tools" / "generate_math_oracle.py"
HARNESS_PATH = REPO_ROOT / "symmetrix" / "test" / "math_oracle_harness.py"

#: The pristine mace-field checkout the generator must verify.
MACE_FIELD_COMMIT = "2c4270697483e21bb5ba745bf3302a64e3ecca07"

#: Checkpoint environment overrides and their default cache names.
_MODELS = {
    "omat0": ("SYMMETRIX_MATH_ORACLE_OMAT0", "maceomat0mediummodel"),
    "off24": ("SYMMETRIX_MATH_ORACLE_OFF24", "MACE-OFF24_medium.model"),
    "mh1": ("SYMMETRIX_MATH_ORACLE_MH1", "mace-mh-1.model"),
}

_GENERATOR_MODULE = None


def _generator():
    """The generator module, imported by path from ``tools/``."""
    global _GENERATOR_MODULE
    if _GENERATOR_MODULE is None:
        if not GENERATOR_PATH.is_file():
            raise FileNotFoundError(
                f"the math-oracle generator is missing: {GENERATOR_PATH}"
            )
        spec = importlib.util.spec_from_file_location(
            "generate_math_oracle", GENERATOR_PATH
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot import the generator from {GENERATOR_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _GENERATOR_MODULE = module
    return _GENERATOR_MODULE


def _checkpoint_path(name):
    env, default = _MODELS[name]
    return Path(
        os.environ.get(env, Path.home() / ".cache" / "mace" / default)
    ).expanduser()


def _checkpoint(name):
    path = _checkpoint_path(name)
    if not path.exists():
        pytest.skip(f"math-oracle checkpoint is missing: {path}")
    return path


def _mace_field_checkout():
    path = Path(
        os.environ.get(
            "SYMMETRIX_MACE_FIELD_CHECKOUT",
            Path.home() / "tmp" / "macefield-probe" / "mace-field-1.1.0",
        )
    ).expanduser()
    if not path.is_dir():
        pytest.skip(f"mace-field checkout is missing: {path}")
    return path


def _stock_model(name):
    require_mace_field()
    path = _checkpoint(name)
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield torch.load(path, map_location="cpu", weights_only=False)
    finally:
        torch.set_default_dtype(previous)


@pytest.fixture(scope="module")
def mh1_stock():
    yield from _stock_model("mh1")


def _generate_case(tmp_path, model_key, structure, case_name, **overrides):
    generate = _generator()
    arguments = {
        "model_key": model_key,
        "checkpoint_path": _checkpoint(model_key),
        "structure": structure,
        "output_dir": tmp_path,
        "case_name": case_name,
        "mace_field_checkout": _mace_field_checkout(),
    }
    arguments.update(overrides)
    return generate.generate_case(**arguments)


def test_generated_case_loads_and_declares_every_tap(tmp_path):
    require_mace_field()
    generate = _generator()
    directory = _generate_case(
        tmp_path,
        "omat0",
        generate.STRUCTURES["nacl2"],
        "nacl2_omat0_float64",
    )
    case = load_math_oracle_case(directory)
    assert case.manifest["architecture"] == "density"
    required = math_required_tap_names("density")
    assert set(case.manifest["taps"]) == set(required)
    for name in required:
        assert f"tap__{name}" in case.arrays
    assert set(case.manifest["properties"]) == {
        "energy",
        "energies",
        "forces",
        "stress",
        "node_energies",
    }
    for name in case.manifest["properties"]:
        assert case.manifest["properties"][name]["array_key"] == name


def test_generated_case_records_the_pin_and_provenance(tmp_path):
    require_mace_field()
    generate = _generator()
    directory = _generate_case(
        tmp_path,
        "omat0",
        generate.STRUCTURES["nacl2"],
        "nacl2_omat0_float64",
    )
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["agreement"]) == {
        "energy",
        "forces",
        "stress",
        "node_energy",
        "node_feats",
    }
    for value in manifest["agreement"].values():
        assert value <= 1.0e-12
    generation = manifest["generation"]
    assert set(generation) == {
        "command",
        "generation_date",
        "generator",
        "generator_sha256",
        "harness_sha256",
        "upstream",
    }
    assert generation["generator"] == "tools/generate_math_oracle.py"
    assert (
        generation["generator_sha256"]
        == hashlib.sha256(GENERATOR_PATH.read_bytes()).hexdigest()
    )
    assert (
        generation["harness_sha256"]
        == hashlib.sha256(HARNESS_PATH.read_bytes()).hexdigest()
    )
    assert "--model omat0" in generation["command"]
    assert "--structure nacl2" in generation["command"]
    upstream = generation["upstream"]
    assert upstream["mace_field_commit"] == MACE_FIELD_COMMIT
    assert upstream["mace_field_version"] == "1.1.0"
    assert upstream["torch_version"]
    assert upstream["numpy_version"]
    assert upstream["ase_version"]


def test_mh1_case_uses_the_declared_head(tmp_path, mh1_stock):
    require_mace_field()
    generate = _generator()
    directory = _generate_case(
        tmp_path,
        "mh1",
        generate.STRUCTURES["water_dimer"],
        "water_dimer_mh1_float64",
        head="omat_pbe",
    )
    case = load_math_oracle_case(directory)
    assert case.manifest["head"] == "omat_pbe"
    assert case.manifest["architecture"] == "nonlinear"
    index = list(mh1_stock.heads).index("omat_pbe")
    row = mh1_stock.atomic_energies_fn.atomic_energies[index]
    row = row.detach().cpu().numpy()
    species = case.arrays["tap__node_attrs"].argmax(axis=1)
    np.testing.assert_allclose(
        case.arrays["tap__node_e0"], row[species], rtol=0.0, atol=0.0
    )


def test_an_unknown_head_name_is_refused(mh1_stock):
    require_mace_field()
    generate = _generator()
    atoms = generate.STRUCTURES["water_dimer"]()
    with pytest.raises(ValueError, match="head"):
        generate.build_batch(mh1_stock, atoms, head="not-a-declared-head")


def test_generation_refuses_a_broken_pin(tmp_path, monkeypatch):
    require_mace_field()
    generate = _generator()
    import math_oracle_harness

    original_capture = math_oracle_harness.capture

    def broken_capture(oracle, data, **overrides):
        return original_capture(oracle, data, fault="no-density-division")

    monkeypatch.setattr(math_oracle_harness, "capture", broken_capture)
    monkeypatch.setattr(generate, "_load_harness", lambda: math_oracle_harness)
    with pytest.raises(RuntimeError, match="pin"):
        _generate_case(
            tmp_path,
            "omat0",
            generate.STRUCTURES["nacl2"],
            "nacl2_broken_float64",
        )
    assert not (tmp_path / "nacl2_broken_float64").exists()


def test_generation_refuses_an_unsupported_element(tmp_path):
    require_mace_field()
    generate = _generator()
    with pytest.raises(ValueError, match="Na"):
        _generate_case(
            tmp_path,
            "off24",
            generate.STRUCTURES["nacl2"],
            "nacl2_off24_float64",
        )


def test_digest_above_switches_large_taps_to_digest_records(tmp_path):
    require_mace_field()
    generate = _generator()
    directory = _generate_case(
        tmp_path,
        "omat0",
        generate.STRUCTURES["nacl2"],
        "nacl2_digest_float64",
        digest_above=1024,
    )
    case = load_math_oracle_case(directory)
    stored = 0
    for name, record in case.manifest["taps"].items():
        if record["storage"] == "array":
            assert f"tap__{name}" in case.arrays
            stored += 1
        else:
            assert record["storage"] == "sha256-summary"
            assert f"tap__{name}" not in case.arrays
    assert case.manifest["taps"]["mji_1"]["storage"] == "sha256-summary"
    assert case.manifest["taps"]["node_e0"]["storage"] == "array"
    assert stored < len(case.manifest["taps"])


def test_structure_file_generates_an_on_demand_case(tmp_path):
    require_mace_field()
    from ase import Atoms

    structure = Atoms(
        "OH2",
        positions=[(0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)],
        cell=8.0 * np.eye(3),
        pbc=True,
    )
    path = tmp_path / "water.extxyz"
    structure.write(path, format="extxyz")
    generate = _generator()
    exit_code = generate.main(
        [
            "--model",
            "off24",
            "--checkpoint",
            str(_checkpoint("off24")),
            "--structure-file",
            str(path),
            "--output-dir",
            str(tmp_path),
            "--case-name",
            "water_ondemand_float64",
            "--mace-field",
            str(_mace_field_checkout()),
        ]
    )
    assert exit_code == 0
    case = load_math_oracle_case(tmp_path / "water_ondemand_float64")
    assert case.manifest["atoms"] == 3
    assert case.manifest["architecture"] == "plain"
    assert case.arrays["positions"].shape == (3, 3)
    assert case.arrays["edge_index"].shape[0] == 2


def test_a_cell_free_structure_file_is_refused(tmp_path):
    require_mace_field()
    from ase import Atoms

    structure = Atoms(
        "OH2", positions=[(0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)]
    )
    path = tmp_path / "no_cell.extxyz"
    structure.write(path, format="extxyz")
    generate = _generator()
    with pytest.raises(ValueError, match="no_cell"):
        generate.generate_case(
            model_key="off24",
            checkpoint_path=_checkpoint("off24"),
            structure=path,
            output_dir=tmp_path / "out",
            case_name="no_cell_float64",
            mace_field_checkout=_mace_field_checkout(),
        )


def test_non_periodic_case_records_input_and_evaluation_cells(tmp_path):
    require_mace_field()
    generate = _generator()
    directory = _generate_case(
        tmp_path,
        "off24",
        generate.STRUCTURES["water_dimer"],
        "water_dimer_off24_float64",
    )
    case = load_math_oracle_case(directory)
    input_cell = case.arrays["input_cell"]
    cell = case.arrays["cell"]
    assert np.allclose(input_cell, 20.0 * np.eye(3))
    assert cell.shape == (3, 3)
    assert not np.allclose(cell, input_cell)
    assert case.arrays["edge_index"].shape == (2, 30)
    assert case.arrays["pbc"].tolist() == [False, False, False]
    np.testing.assert_allclose(
        case.arrays["positions"],
        generate.STRUCTURES["water_dimer"]().get_positions(),
        rtol=0.0,
        atol=0.0,
    )


def test_regeneration_updates_an_existing_root_without_orphans(tmp_path):
    require_mace_field()
    generate = _generator()
    _generate_case(
        tmp_path,
        "omat0",
        generate.STRUCTURES["nacl2"],
        "nacl2_omat0_float64",
    )
    _generate_case(
        tmp_path,
        "off24",
        generate.STRUCTURES["water_dimer"],
        "water_dimer_off24_float64",
    )
    cases = validate_math_oracle_corpus(tmp_path)
    assert [case.name for case in cases] == [
        "nacl2_omat0_float64",
        "water_dimer_off24_float64",
    ]
    _generate_case(
        tmp_path,
        "omat0",
        generate.STRUCTURES["nacl2"],
        "nacl2_omat0_float64",
    )
    assert len(validate_math_oracle_corpus(tmp_path)) == 2


#: The committed cases and the generator arguments each one must reproduce.
COMMITTED_CASE_REGENERATION = {
    "nacl2_mh1_float64": {"model": "mh1", "structure": "nacl2", "head": "omat_pbe"},
    "nacl2_omat0_float64": {"model": "omat0", "structure": "nacl2"},
    "water_dimer_mh1_float64": {
        "model": "mh1",
        "structure": "water_dimer",
        "head": "omat_pbe",
    },
    "water_dimer_off24_float64": {"model": "off24", "structure": "water_dimer"},
}

COMMITTED_MATH_ORACLE_ROOT = REPO_ROOT / "symmetrix" / "test" / "data" / "math_oracle"


@pytest.mark.parametrize(
    "case",
    [
        "nacl2_mh1_float64",
        "nacl2_omat0_float64",
        "water_dimer_mh1_float64",
        "water_dimer_off24_float64",
    ],
)
def test_regeneration_reproduces_the_committed_case_exactly(case, tmp_path):
    require_mace_field()
    committed = COMMITTED_MATH_ORACLE_ROOT / case
    assert (
        committed / "values.npz"
    ).is_file(), f"the committed case is missing: {committed}"
    arguments = COMMITTED_CASE_REGENERATION[case]
    # The committed cases were written by fresh CLI processes; an in-process
    # rerun inherits torch state from the other generation tests and diverges
    # at round-off, so reproduce the recorded command in a fresh interpreter.
    command = [
        sys.executable,
        str(GENERATOR_PATH),
        "--model",
        arguments["model"],
        "--checkpoint",
        str(_checkpoint(arguments["model"])),
        "--structure",
        arguments["structure"],
        "--case-name",
        case,
        "--output-dir",
        str(tmp_path),
        "--mace-field",
        str(_mace_field_checkout()),
    ]
    if "head" in arguments:
        command += ["--head", arguments["head"]]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, f"regenerating {case} failed:\n{completed.stderr}"
    with (
        np.load(committed / "values.npz", allow_pickle=False) as expected,
        np.load(tmp_path / case / "values.npz", allow_pickle=False) as actual,
    ):
        assert sorted(expected.files) == sorted(actual.files)
        for name in expected.files:
            assert np.array_equal(expected[name], actual[name]), name
