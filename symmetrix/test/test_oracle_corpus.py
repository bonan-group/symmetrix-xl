from __future__ import annotations

import builtins
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from symmetrix.oracle import OracleValidationError, load_oracle_case


PROPERTY_SHAPES = {
    "energy": (),
    "energies": (2,),
    "forces": (2, 3),
    "stress": (3, 3),
    "charges": (2,),
    "total_dipole": (3,),
    "node_energies": (2,),
}
STAGE_SHAPES = {
    "density": (2, 2),
    "readout_input": (1, 2, 1),
    "readout_output": (2,),
}


def _stage_record(array: np.ndarray) -> dict:
    contiguous = np.ascontiguousarray(array, dtype="<f8")
    return {
        "storage": "array",
        "array_key": "",
        "shape": list(array.shape),
        "dtype": "float64",
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        "summary": {
            "min": float(array.min()),
            "max": float(array.max()),
            "mean": float(array.mean()),
            "l2_norm": float(np.linalg.norm(array)),
        },
    }


def _write_case(root: Path, name: str = "fixture") -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    arrays = {
        "model_sha256": np.array("a" * 64),
        "dtype": np.array("float64"),
        "atoms": np.array(2, dtype=np.int64),
        "directed_edges": np.array(4, dtype=np.int64),
        "cutoff": np.array(4.0, dtype=np.float64),
        "numbers": np.array([1, 8], dtype=np.int64),
        "positions": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]),
        "cell": np.eye(3) * 10.0,
        "input_cell": np.eye(3) * 9.0,
        "pbc": np.array([False, False, False]),
        "total_charge": np.array(0.0),
        "total_spin": np.array(1.0),
        "external_field": np.zeros(3),
        "fermi_level": np.array(0.0),
    }
    for property_name, shape in PROPERTY_SHAPES.items():
        arrays[property_name] = np.linspace(0.1, 0.2, int(np.prod(shape))).reshape(
            shape
        )
    for stage_name, shape in STAGE_SHAPES.items():
        arrays[f"stage__{stage_name}"] = np.linspace(
            0.3, 0.4, int(np.prod(shape))
        ).reshape(shape)
    values_path = directory / "values.npz"
    np.savez_compressed(values_path, **arrays)
    manifest = {
        "schema": "symmetrix.external-oracle-case-v1",
        "name": name,
        "model_sha256": "a" * 64,
        "compact_model_sha256": "b" * 64,
        "upstream": {
            "mace_commit": "c" * 40,
            "graph_electrostatics_commit": "d" * 40,
        },
        "generation": {
            "id": "test-generation",
            "command": "test command",
            "date": "2026-11-29T00:00:00Z",
        },
        "dtype": "float64",
        "atoms": 2,
        "directed_edges": 4,
        "cutoff": 4.0,
        "structure": {
            "geometry": "molecule",
            "channel": "singlet",
            "density_width": 1,
            "layers": 1,
            "feature_width": 1,
        },
        "properties": {
            property_name: {
                "array_key": property_name,
                "shape": list(shape),
                "units": "test",
                "atol": 1.0e-4,
            }
            for property_name, shape in PROPERTY_SHAPES.items()
        },
        "stages": {
            stage_name: {
                **_stage_record(arrays[f"stage__{stage_name}"]),
                "array_key": f"stage__{stage_name}",
                "atol": 1.0e-4,
            }
            for stage_name in STAGE_SHAPES
        },
        "values_sha256": hashlib.sha256(values_path.read_bytes()).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def _doctored_case(tmp_path: Path, field: str, value) -> Path:
    directory = _write_case(tmp_path)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest))
    return directory


def test_load_oracle_case_reads_a_valid_payload_without_torch(tmp_path, monkeypatch):
    _write_case(tmp_path)
    original_import = builtins.__import__

    def reject_torch_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("oracle loading must not import torch")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_torch_import)
    case = load_oracle_case("fixture", corpus_root=tmp_path)

    assert case.name == "fixture"
    assert case.dtype == "float64"
    assert case.atoms == 2
    assert case.directed_edges == 4
    assert case.arrays["forces"].shape == (2, 3)
    assert case.stages == ("density", "readout_input", "readout_output")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_sha256", "b" * 64, "model_sha256"),
        ("dtype", "float32", "dtype"),
        ("atoms", 3, "atoms"),
        ("directed_edges", 5, "directed_edges"),
    ],
)
def test_load_oracle_case_refuses_doctored_identity(tmp_path, field, value, message):
    directory = _doctored_case(tmp_path, field, value)

    with pytest.raises(OracleValidationError, match=message):
        load_oracle_case(directory)


def test_load_oracle_case_refuses_a_replaced_payload(tmp_path):
    directory = _write_case(tmp_path)
    values_path = directory / "values.npz"
    with np.load(values_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    arrays["forces"][0, 0] += 1.0
    np.savez_compressed(values_path, **arrays)

    with pytest.raises(OracleValidationError, match="values_sha256"):
        load_oracle_case(directory)


def test_load_oracle_case_refuses_a_property_shape_mismatch(tmp_path):
    directory = _write_case(tmp_path)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["properties"]["forces"]["shape"] = [2, 2]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(OracleValidationError, match="forces.*shape"):
        load_oracle_case(directory)


def test_load_oracle_case_refuses_path_traversal(tmp_path):
    _write_case(tmp_path)

    with pytest.raises(OracleValidationError, match="case name"):
        load_oracle_case("../fixture", corpus_root=tmp_path)


def _write_regeneration(root: Path) -> None:
    directory = root / "fixture"
    manifest = json.loads((directory / "manifest.json").read_text())
    record = {
        key: manifest[key]
        for key in (
            "model_sha256",
            "compact_model_sha256",
            "dtype",
            "atoms",
            "directed_edges",
            "values_sha256",
        )
    }
    record["manifest_sha256"] = hashlib.sha256(
        (directory / "manifest.json").read_bytes()
    ).hexdigest()
    (root / "regeneration.json").write_text(
        json.dumps(
            {
                "schema": "symmetrix.external-oracle-regeneration-v1",
                "cases": {"fixture": record},
            }
        )
    )


def test_active_regeneration_record_is_cross_checked(tmp_path):
    from symmetrix.oracle import validate_oracle_corpus

    directory = _write_case(tmp_path)
    _write_regeneration(tmp_path)

    assert load_oracle_case(directory).name == "fixture"
    assert [case.name for case in validate_oracle_corpus(tmp_path)] == ["fixture"]
    regeneration_path = tmp_path / "regeneration.json"
    regeneration = json.loads(regeneration_path.read_text())
    regeneration["cases"]["fixture"]["model_sha256"] = "f" * 64
    regeneration_path.write_text(json.dumps(regeneration))

    with pytest.raises(OracleValidationError, match="regeneration.*model_sha256"):
        load_oracle_case(directory)


def test_validate_oracle_corpus_refuses_an_orphaned_record(tmp_path):
    from symmetrix.oracle import validate_oracle_corpus

    _write_case(tmp_path)
    _write_regeneration(tmp_path)
    regeneration_path = tmp_path / "regeneration.json"
    regeneration = json.loads(regeneration_path.read_text())
    regeneration["cases"]["orphan"] = regeneration["cases"]["fixture"]
    regeneration_path.write_text(json.dumps(regeneration))

    with pytest.raises(OracleValidationError, match="orphan"):
        validate_oracle_corpus(tmp_path)
