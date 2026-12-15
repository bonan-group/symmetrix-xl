"""Export and capture numerical oracles from released MACE foundation models."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from generate_oracle_corpus import (
    _property_record,
    _sha256_file,
    stage_record,
    water_geometry,
)


@dataclass(frozen=True)
class FoundationCaseSpec:
    name: str
    atoms: int
    geometry: str
    dtype: str
    family: str
    head: str | None
    electric_field: tuple[float, float, float] = (0.0, 0.0, 0.0)
    composition: str = "water"


MACEFIELD_UPSTREAM_COMMIT = "136e4ef040d7c51a5b051a7a609ffb1f29307478"
SRTIO3_GEOMETRY_PATH = (
    Path(__file__).resolve().parents[1]
    / "symmetrix/test/data/oracle/srtio3_40_rattled.extxyz"
)
SRTIO3_GEOMETRY_SHA256 = (
    "edb69f6e5bbb12a256c522d47d4ee04f949a561f66cf1aed7c4b0a07b8e0c981"
)


_CHECKPOINTS = {
    "macefield": {
        "checkpoint_id": "MACEField-MH-0-omat-dielectric",
        "checkpoint_url": "https://github.com/mdi-group/mace-field/releases/download/1.0.2/MACEField-MH-0-omat-dielectric.model",
        "sha256": "f92e043aaf2cd8879919db8452503553fe7b608cb749d8d169dd96d4aa094aa2",
        "model_type": "MACEField",
        "head": "mp-dielectric",
    },
    "omat0_mh1": {
        "checkpoint_id": "mace-mh-1",
        "checkpoint_url": "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model",
        "sha256": "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47",
        "model_type": "MACE_Nonlinear",
        "head": "omat_pbe",
    },
    "mpa0": {
        "checkpoint_id": "mace-mpa-0-medium",
        "checkpoint_url": "https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model",
        "sha256": "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638",
        "model_type": "MACE",
        "head": None,
    },
    "mace_off": {
        "checkpoint_id": "MACE-OFF23_small",
        "checkpoint_url": "https://raw.githubusercontent.com/ACEsuit/mace-off/91a78c5a9c300d1104700d9352c8bfe449227737/mace_off23/MACE-OFF23_small.model",
        "sha256": "165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f",
        "model_type": "MACE",
        "head": None,
    },
}


def case_specs() -> tuple[FoundationCaseSpec, ...]:
    return tuple(
        FoundationCaseSpec(
            f"water{atoms}_{geometry}_{family}_{dtype}",
            atoms,
            geometry,
            dtype,
            family,
            _CHECKPOINTS[family]["head"],
        )
        for family in ("omat0_mh1", "mpa0")
        for atoms, geometry, dtype in ((48, "bulk", "float64"),)
    )


def macefield_case_specs() -> tuple[FoundationCaseSpec, ...]:
    return tuple(
        FoundationCaseSpec(
            f"water48_bulk_macefield_{channel}_float64",
            48,
            "bulk",
            "float64",
            "macefield",
            "mp-dielectric",
            field,
        )
        for channel, field in (
            ("zero", (0.0, 0.0, 0.0)),
            ("field0p1", (0.1, 0.0, 0.0)),
        )
    )


def srtio3_geometry() -> dict[str, np.ndarray]:
    """Load the committed fixed pre-rattled SrTiO3 structure."""

    from ase.io import read

    actual_sha256 = _sha256_file(SRTIO3_GEOMETRY_PATH)
    if actual_sha256 != SRTIO3_GEOMETRY_SHA256:
        raise RuntimeError(
            "fixed SrTiO3 geometry SHA-256 mismatch: expected "
            f"{SRTIO3_GEOMETRY_SHA256}, got {actual_sha256}"
        )
    atoms = read(SRTIO3_GEOMETRY_PATH, format="extxyz")
    return {
        "numbers": np.asarray(atoms.numbers, dtype=np.int64),
        "positions": np.asarray(atoms.positions, dtype="<f8"),
        "cell": np.asarray(atoms.cell.array, dtype="<f8"),
        "pbc": np.asarray(atoms.pbc, dtype=np.bool_),
    }


def mace_off_water_geometry() -> dict[str, np.ndarray]:
    """Build 16 undistorted waters on the established deterministic grid."""

    from benchmarks.polar_paper_systems import water_box

    atoms = water_box((2, 2, 4), (6.2, 6.2, 12.4), pbc=True)
    return {
        "numbers": np.asarray(atoms.numbers, dtype=np.int64),
        "positions": np.asarray(atoms.positions, dtype="<f8"),
        "cell": np.asarray(atoms.cell.array, dtype="<f8"),
        "pbc": np.asarray(atoms.pbc, dtype=np.bool_),
    }


def additional_case_specs() -> tuple[FoundationCaseSpec, ...]:
    return (
        FoundationCaseSpec(
            "srtio3_40_rattled_omat0_mh1_float64",
            40,
            "bulk",
            "float64",
            "omat0_mh1",
            "omat_pbe",
            composition="srtio3",
        ),
        FoundationCaseSpec(
            "srtio3_40_rattled_macefield_field0p1_float64",
            40,
            "bulk",
            "float64",
            "macefield",
            "mp-dielectric",
            (0.1, 0.0, 0.0),
            "srtio3",
        ),
        FoundationCaseSpec(
            "water48_bulk_mace_off_float64",
            48,
            "bulk",
            "float64",
            "mace_off",
            None,
            composition="mace_off_water",
        ),
    )


def export_options(family: str, species: list[int] | None = None) -> dict:
    if family == "macefield":
        return {
            "species": [1, 8] if species is None else species,
            "head": "mp-dielectric",
            "num_spline_points": 4096,
        }
    if family == "omat0_mh1":
        if species is not None:
            raise ValueError("OMAT-0 MH-1 extraction requires the full species domain")
        return {"head": "omat_pbe", "num_spline_points": 4096}
    if family in ("mpa0", "mace_off"):
        options = {
            "species": [1, 8] if species is None else species,
            "num_spline_points": 4096,
        }
        if family == "mpa0":
            options["r1_num_spline_points"] = 4096
        return options
    raise ValueError(f"unknown foundation family: {family}")


def export_model(
    family: str,
    checkpoint: Path,
    model_output: Path,
    *,
    species: list[int] | None = None,
) -> dict:
    if model_output.exists():
        raise FileExistsError(f"refusing to overwrite model output: {model_output}")
    if family not in _CHECKPOINTS:
        raise ValueError(f"unknown foundation family: {family}")

    checkpoint_info = _CHECKPOINTS[family]
    model_sha256 = _sha256_file(checkpoint)
    if model_sha256 != checkpoint_info["sha256"]:
        raise ValueError(
            f"{family} checkpoint SHA-256 mismatch: expected "
            f"{checkpoint_info['sha256']}, got {model_sha256}"
        )

    import symmetrix.extract_mace_data as mace_extractor

    options = export_options(family, species=species)
    extracted = mace_extractor.extract_mace_data(str(checkpoint), **options)
    model_output.write_text(
        json.dumps(extracted, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "family": family,
        "checkpoint_id": checkpoint_info["checkpoint_id"],
        "checkpoint_url": checkpoint_info["checkpoint_url"],
        "model_sha256": model_sha256,
        "compact_model_sha256": _sha256_file(model_output),
        "model_type": extracted["model_type"],
        "head": checkpoint_info["head"],
        "export_options": options,
    }


def capture_case(
    spec: FoundationCaseSpec,
    *,
    checkpoint: Path,
    model_sha256: str,
    compact_model_sha256: str,
    upstream: dict,
    generation: dict,
) -> tuple[dict, dict[str, np.ndarray], dict]:
    import torch
    from ase import Atoms
    from ase.stress import voigt_6_to_full_3x3_stress
    from mace.calculators import MACECalculator

    if spec.family not in _CHECKPOINTS:
        raise ValueError(f"unknown foundation family: {spec.family}")
    checkpoint_info = _CHECKPOINTS[spec.family]
    if spec.composition == "water":
        structure = water_geometry(spec.atoms, spec.geometry)
    elif spec.composition == "mace_off_water":
        structure = mace_off_water_geometry()
    elif spec.composition == "srtio3":
        structure = srtio3_geometry()
    else:
        raise ValueError(f"unknown oracle composition: {spec.composition}")
    atoms = Atoms(
        numbers=structure["numbers"],
        positions=structure["positions"],
        cell=structure["cell"],
        pbc=structure["pbc"],
    )
    if spec.family == "macefield":
        atoms.info["electric_field"] = np.asarray(spec.electric_field, dtype=np.float64)
    previous_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32 if spec.dtype == "float32" else torch.float64)
    try:
        calculator_options = {
            "model_paths": str(checkpoint),
            "device": "cpu",
            "default_dtype": spec.dtype,
            "head": spec.head,
        }
        if spec.family == "macefield":
            calculator_options["model_type"] = "MACEField"
        calculator = MACECalculator(**calculator_options)
        atoms.calc = calculator

        readout_inputs = []

        def capture_readout_input(_module, arguments):
            readout_inputs.append(arguments[0].detach().cpu().numpy())

        handles = [
            readout.register_forward_pre_hook(capture_readout_input)
            for readout in calculator.models[0].readouts
        ]
        try:
            if spec.family == "macefield":
                calculator.calculate(
                    atoms,
                    properties=[
                        "energy",
                        "energies",
                        "forces",
                        "stress",
                        "polarization",
                        "becs",
                        "polarizability",
                    ],
                )
                results = dict(calculator.results)
                energy = float(results["energy"])
                forces = np.asarray(results["forces"], dtype="<f8")
                stress = np.asarray(results["stress"], dtype="<f8")
            else:
                energy = float(atoms.get_potential_energy())
                forces = np.asarray(atoms.get_forces(), dtype="<f8")
                stress = np.asarray(atoms.get_stress(), dtype="<f8")
                results = dict(calculator.results)
        finally:
            for handle in handles:
                handle.remove()
    finally:
        torch.set_default_dtype(previous_default_dtype)

    expected_captures = len(calculator.models[0].readouts)
    if len(readout_inputs) != expected_captures:
        raise RuntimeError(
            f"{spec.name}: expected {expected_captures} readout inputs, "
            f"got {len(readout_inputs)}"
        )
    final_readout_input = np.asarray(readout_inputs[-1], dtype="<f8", order="C")
    if final_readout_input.ndim != 2 or final_readout_input.shape[0] != spec.atoms:
        raise RuntimeError(
            f"{spec.name}: invalid final readout input shape "
            f"{final_readout_input.shape}"
        )

    energies = np.asarray(results["energies"], dtype="<f8", order="C")
    node_energies = np.asarray(results["node_energy"], dtype="<f8", order="C")
    decomposition_residual = energy - float(np.sum(energies))
    residual_atol = 2.0e-8 if spec.dtype == "float64" else 2.0e-4
    if abs(decomposition_residual) > residual_atol:
        raise RuntimeError(
            f"{spec.name}: upstream decomposition_residual="
            f"{decomposition_residual:.6e} exceeds {residual_atol:.1e}"
        )

    graph = calculator._atoms_to_batch(atoms).to_dict()
    directed_edges = int(graph["edge_index"].shape[1])
    evaluation_cell = np.asarray(
        graph["cell"].detach().cpu().numpy(), dtype="<f8"
    ).reshape(3, 3)
    cutoff = float(calculator.r_max)
    atol = 2.0e-4 if spec.dtype == "float64" else 2.0e-3
    properties = {
        "energy": (np.asarray(energy, dtype="<f8"), "eV"),
        "energies": (energies, "eV"),
        "forces": (forces, "eV/A"),
        "stress": (
            np.asarray(voigt_6_to_full_3x3_stress(stress), dtype="<f8", order="C"),
            "eV/A^3",
        ),
        "node_energies": (node_energies, "eV"),
    }
    if spec.family == "macefield":
        properties.update(
            polarization=(np.asarray(results["polarization"], dtype="<f8"), "e/A^2"),
            becs=(np.asarray(results["becs"], dtype="<f8", order="C"), "e"),
            polarizability=(
                np.asarray(results["polarizability"], dtype="<f8", order="C"),
                "dimensionless (vacuum-permittivity units)",
            ),
        )
    stages = {}
    if spec.family == "omat0_mh1":
        stages["readout_input"] = final_readout_input
    stages["readout_output"] = node_energies
    stages["atomic_reference"] = np.asarray(
        energies - node_energies, dtype="<f8", order="C"
    )

    arrays = {
        key: np.asarray(value, dtype="<f8", order="C")
        for key, (value, _units) in properties.items()
    }
    arrays.update(
        {
            "numbers": np.asarray(structure["numbers"], dtype=np.int64),
            "positions": np.asarray(structure["positions"], dtype="<f8"),
            "cell": evaluation_cell,
            "input_cell": np.asarray(structure["cell"], dtype="<f8"),
            "pbc": np.asarray(structure["pbc"], dtype=np.bool_),
            "total_charge": np.asarray(0.0, dtype="<f8"),
            "total_spin": np.asarray(0.0, dtype="<f8"),
            "external_field": np.asarray(spec.electric_field, dtype="<f8"),
            "fermi_level": np.asarray(0.0, dtype="<f8"),
            "model_sha256": np.asarray(model_sha256),
            "dtype": np.asarray(spec.dtype),
            "atoms": np.asarray(spec.atoms, dtype=np.int64),
            "directed_edges": np.asarray(directed_edges, dtype=np.int64),
            "cutoff": np.asarray(cutoff, dtype="<f8"),
            "decomposition_residual": np.asarray(decomposition_residual, dtype="<f8"),
        }
    )
    property_records = {
        key: _property_record(key, value, units, atol)
        for key, (value, units) in properties.items()
    }
    if spec.family == "macefield":
        for name, response_atol in (
            ("polarization", 1.0e-5),
            ("becs", 5.0e-2),
            ("polarizability", 5.0e-3),
        ):
            property_records[name]["atol"] = response_atol
    stage_records = {}
    for name, values in stages.items():
        record = stage_record(name, values, atol=atol)
        stage_records[name] = record
        if record["storage"] == "array":
            arrays[record["array_key"]] = np.asarray(values, dtype="<f8", order="C")

    manifest = {
        "schema": "symmetrix.external-oracle-case-v1",
        "name": spec.name,
        "family": checkpoint_info["model_type"],
        "head": spec.head,
        "checkpoint_id": checkpoint_info["checkpoint_id"],
        "checkpoint": dict(checkpoint_info),
        "model_sha256": model_sha256,
        "compact_model_sha256": compact_model_sha256,
        "upstream": upstream,
        "generation": generation,
        "dtype": spec.dtype,
        "atoms": spec.atoms,
        "directed_edges": directed_edges,
        "cutoff": cutoff,
        "structure": {
            "geometry": spec.geometry,
            "composition": spec.composition,
            "numbers": list(arrays["numbers"].shape),
            "positions": list(arrays["positions"].shape),
            "cell": list(arrays["cell"].shape),
            "input_cell": list(arrays["input_cell"].shape),
            "pbc": list(arrays["pbc"].shape),
        },
        "properties": property_records,
        "stages": stage_records,
        "decomposition_residual": decomposition_residual,
    }
    if spec.composition == "srtio3":
        manifest["structure"].update(
            lattice_A=3.905,
            repeat=[2, 2, 2],
            fixed_prerattled=True,
            geometry_file="srtio3_40_rattled.extxyz",
            geometry_sha256=SRTIO3_GEOMETRY_SHA256,
        )
    record = {
        "family": spec.family,
        "head": spec.head,
        "dtype": spec.dtype,
        "atoms": spec.atoms,
        "directed_edges": directed_edges,
        "model_sha256": model_sha256,
        "compact_model_sha256": compact_model_sha256,
    }
    return manifest, arrays, record
