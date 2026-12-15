from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from symmetrix.oracle import OracleValidationError, load_oracle_case
from test_oracle_corpus import _stage_record, _write_case


def _foundation_case(tmp_path, family: str, *, digest_only: bool = False):
    directory = _write_case(tmp_path, family)
    values_path = directory / "values.npz"
    with np.load(values_path, allow_pickle=False) as archive:
        arrays = {key: np.array(archive[key], copy=True) for key in archive.files}
    arrays.pop("charges")
    arrays.pop("total_dipole")
    arrays.pop("stage__density")
    if family in ("MACE", "MACEField"):
        arrays.pop("stage__readout_input")
    arrays["stage__atomic_reference"] = arrays["energies"] - arrays["node_energies"]
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["family"] = family
    manifest["head"] = {
        "MACE_Nonlinear": "omat_pbe",
        "MACEField": "mp-dielectric",
    }.get(family)
    for name in ("charges", "total_dipole"):
        manifest["properties"].pop(name)
    manifest["stages"].pop("density")
    if family in ("MACE", "MACEField"):
        manifest["stages"].pop("readout_input")
    if family == "MACEField":
        arrays["stress"] = (arrays["stress"] + arrays["stress"].T) / 2.0
        atomic = np.where(arrays["numbers"] == 1, -13.0, -4.0)
        arrays["stage__atomic_reference"] = atomic
        arrays["node_energies"] = arrays["energies"] - atomic
        arrays["stage__readout_output"] = arrays["node_energies"]
        arrays["external_field"] = np.array([0.1, 0.0, 0.0])
        arrays["polarization"] = np.array([0.01, -0.02, 0.03])
        arrays["becs"] = np.linspace(-0.5, 0.5, 18).reshape(2, 9)
        arrays["polarizability"] = np.linspace(1.0, 2.0, 9)
        for name, atol in (
            ("polarization", 1.0e-5),
            ("becs", 5.0e-2),
            ("polarizability", 5.0e-3),
        ):
            manifest["properties"][name] = {
                "array_key": name,
                "shape": list(arrays[name].shape),
                "units": "test",
                "atol": atol,
            }
        manifest["stages"]["readout_output"] = {
            **_stage_record(arrays["stage__readout_output"]),
            "array_key": "stage__readout_output",
            "atol": 1.0e-4,
        }
    atomic = arrays["stage__atomic_reference"]
    manifest["stages"]["atomic_reference"] = {
        **_stage_record(atomic),
        "array_key": "stage__atomic_reference",
        "atol": 1.0e-4,
    }
    if digest_only and family == "MACE_Nonlinear":
        record = manifest["stages"]["readout_input"]
        record["storage"] = "sha256-summary"
        record.pop("array_key")
        arrays.pop("stage__readout_input")
    np.savez_compressed(values_path, **arrays)
    manifest["values_sha256"] = hashlib.sha256(values_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    return directory


@pytest.mark.parametrize("family", ["MACE_Nonlinear", "MACE"])
def test_foundation_case_loads_without_polar_only_values(tmp_path, family):
    case = load_oracle_case(_foundation_case(tmp_path, family))

    assert case.manifest["family"] == family
    assert set(case.manifest["properties"]) == {
        "energy",
        "energies",
        "forces",
        "stress",
        "node_energies",
    }
    assert "charges" not in case.arrays
    assert "stage__atomic_reference" in case.arrays
    if family == "MACE":
        assert case.stages == ("readout_output", "atomic_reference")
    else:
        assert case.stages == ("readout_input", "readout_output", "atomic_reference")


def test_macefield_case_loads_response_properties(tmp_path):
    case = load_oracle_case(_foundation_case(tmp_path, "MACEField"))

    assert set(case.manifest["properties"]) == {
        "energy",
        "energies",
        "forces",
        "stress",
        "polarization",
        "becs",
        "polarizability",
        "node_energies",
    }
    assert case.arrays["polarization"].shape == (3,)
    assert case.arrays["becs"].shape == (2, 9)
    assert case.arrays["polarizability"].shape == (9,)
    assert case.stages == ("readout_output", "atomic_reference")


def test_foundation_digest_only_readout_input_is_valid(tmp_path):
    case = load_oracle_case(
        _foundation_case(tmp_path, "MACE_Nonlinear", digest_only=True)
    )

    record = case.manifest["stages"]["readout_input"]
    assert record["storage"] == "sha256-summary"
    assert "stage__readout_input" not in case.arrays


def test_foundation_case_requires_its_complete_property_set(tmp_path):
    directory = _foundation_case(tmp_path, "MACE")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["properties"].pop("energies")
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(OracleValidationError, match="property set"):
        load_oracle_case(directory)
