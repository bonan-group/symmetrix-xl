#!/usr/bin/env python3
"""Generate external numerical references with pinned upstream mace-torch."""

from __future__ import annotations

from dataclasses import dataclass
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys

import numpy as np


POLAR_CHECKPOINT = {
    "checkpoint_id": "symmetrix-test-polar-v0",
    "checkpoint_url": None,
    "sha256": "f7c556e525acaa3ceae51e61f5602c3f5f771b1b572cd382f0ac02b5fcaccacf",
    "model_type": "MACE_Polar",
    "head": None,
}


@dataclass(frozen=True)
class CaseSpec:
    name: str
    atoms: int
    geometry: str
    channel: str
    dtype: str


def case_specs() -> tuple[CaseSpec, ...]:
    cases = [
        CaseSpec(
            f"water48_{geometry}_singlet_{dtype}",
            48,
            geometry,
            "singlet",
            dtype,
        )
        for geometry in ("bulk", "slab", "molecule")
        for dtype in ("float32", "float64")
    ]
    cases.extend(
        CaseSpec(
            f"water48_molecule_{channel}_{dtype}",
            48,
            "molecule",
            channel,
            dtype,
        )
        for channel in ("charged_triplet", "field")
        for dtype in ("float32", "float64")
    )
    return tuple(cases)


def _rotation(alpha: float, beta: float, gamma: float) -> np.ndarray:
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, cb, 0.0], [-sb, 0.0, cb]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cg, -sg], [0.0, sg, cg]])
    return rz @ ry @ rx


def water_geometry(atoms: int, geometry: str) -> dict[str, np.ndarray]:
    """Build one deterministic water cell with generic molecular orientations."""

    if atoms not in (48, 60):
        raise ValueError("oracle water cells contain 48 or 60 atoms")
    if geometry not in ("bulk", "slab", "molecule"):
        raise ValueError(f"unknown oracle geometry: {geometry}")
    molecule_count = atoms // 3
    water = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    numbers = np.tile([8, 1, 1], molecule_count)
    rng = np.random.default_rng(20261129 + atoms + len(geometry))
    centers = []
    if geometry == "bulk":
        nz = molecule_count // 4
        cell = np.diag([7.5, 7.5, 3.5 * nz + 1.0])
        pbc = np.array([True, True, True])
        for index in range(molecule_count):
            centers.append(
                np.array(
                    [
                        0.5 + (index % 2) * 3.5,
                        0.5 + ((index // 2) % 2) * 3.5,
                        0.5 + (index // 4) * 3.5,
                    ]
                )
            )
    elif geometry == "slab":
        ny = molecule_count // 4
        cell = np.diag([14.5, 3.5 * ny + 1.0, 20.0])
        pbc = np.array([True, True, False])
        for index in range(molecule_count):
            centers.append(
                np.array(
                    [
                        0.75 + (index % 4) * 3.5,
                        0.75 + (index // 4) * 3.5,
                        10.0,
                    ]
                )
            )
    else:
        nx = 4
        ny = 2
        nz = molecule_count // (nx * ny)
        cell = np.diag([3.2 * nx + 12.0, 3.2 * ny + 12.0, 3.2 * nz + 12.0])
        pbc = np.array([False, False, False])
        for index in range(molecule_count):
            centers.append(
                np.array(
                    [
                        6.0 + (index % nx) * 3.2,
                        6.0 + ((index // nx) % ny) * 3.2,
                        6.0 + (index // (nx * ny)) * 3.2,
                    ]
                )
            )
    positions = []
    for center in centers:
        rotation = _rotation(*rng.uniform(0.0, 2.0 * np.pi, size=3))
        positions.extend(center + water @ rotation.T)
    positions_array = np.asarray(positions, dtype=np.float64)
    if geometry == "bulk":
        positions_array %= np.diag(cell)
    elif geometry == "molecule":
        positions_array -= (
            positions_array.min(axis=0) + positions_array.max(axis=0)
        ) / 2.0
    return {
        "numbers": numbers,
        "positions": positions_array,
        "cell": np.asarray(cell, dtype=np.float64),
        "pbc": pbc,
    }


def bounded_nonperiodic_neighborhood(upstream):
    """Preserve MACE's non-periodic graph but use the declared solver cell."""

    def wrapped(**kwargs):
        input_cell = np.array(kwargs["cell"], dtype=np.float64, copy=True)
        edge_index, shifts, unit_shifts, _ = upstream(**kwargs)
        return edge_index, shifts, unit_shifts, input_cell

    return wrapped


def stage_record(name: str, values: np.ndarray, *, atol: float) -> dict:
    array = np.ascontiguousarray(values, dtype="<f8")
    record = {
        "storage": "array" if array.nbytes <= 50_000 else "sha256-summary",
        "shape": list(array.shape),
        "dtype": "float64",
        "atol": float(atol),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "summary": {
            "min": float(array.min()),
            "max": float(array.max()),
            "mean": float(array.mean()),
            "l2_norm": float(np.linalg.norm(array)),
        },
    }
    if record["storage"] == "array":
        record["array_key"] = f"stage__{name}"
    return record


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_runner():
    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "polar_end_to_end_oracle_runner.py"
    )
    spec = importlib.util.spec_from_file_location("polar_oracle_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import POLAR runner from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _require_pristine_checkout(path: Path, expected_commit: str) -> None:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    actual = git("rev-parse", "HEAD")
    if actual != expected_commit:
        raise RuntimeError(f"{path} is at {actual}, expected {expected_commit}")
    if git("status", "--porcelain"):
        raise RuntimeError(f"upstream checkout is not pristine: {path}")


def _build_compact_model(torch, runner, gto_module):
    from e3nn import o3
    from mace.modules.blocks import (
        NonLinearBiasReadoutBlock,
        RealAgnosticResidualNonLinearInteractionBlock,
    )
    from mace.modules.extensions import PolarMACE

    torch.manual_seed(20261129)
    model = PolarMACE(
        r_max=4.0,
        num_bessel=4,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=RealAgnosticResidualNonLinearInteractionBlock,
        interaction_cls_first=RealAgnosticResidualNonLinearInteractionBlock,
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("4x0e+4x1o"),
        MLP_irreps=o3.Irreps("4x0e"),
        atomic_energies=np.zeros((1, 2)),
        avg_num_neighbors=4.0,
        atomic_numbers=[1, 8],
        correlation=3,
        gate=torch.nn.functional.silu,
        use_agnostic_product=True,
        edge_irreps=o3.Irreps("2x0e+2x1o"),
        use_edge_irreps_first=True,
        radial_MLP=[],
        heads=["test"],
        readout_cls=NonLinearBiasReadoutBlock,
        apply_cutoff=False,
        atomic_multipoles_max_l=1,
        atomic_multipoles_smearing_width=1.5,
        field_feature_max_l=0,
        field_feature_widths=[1.5],
        num_recursion_steps=1,
        field_si=False,
        include_electrostatic_self_interaction=False,
        add_local_electron_energy=True,
        kspace_cutoff_factor=1.0,
    )
    return runner.prepare_checkpoint(model, gto_module)


def _property_record(key: str, array: np.ndarray, units: str, atol: float) -> dict:
    return {
        "array_key": key,
        "shape": list(array.shape),
        "units": units,
        "atol": float(atol),
    }


def _capture_case(
    spec: CaseSpec,
    *,
    checkpoint: Path,
    model_sha256: str,
    compact_model_sha256: str,
    torch,
    gto_module,
    runner,
    upstream: dict,
    generation: dict,
) -> tuple[dict, dict[str, np.ndarray], dict]:
    from ase import Atoms
    from ase.stress import voigt_6_to_full_3x3_stress
    from mace.calculators import MACECalculator

    model = torch.load(checkpoint, map_location="cpu", weights_only=False)
    runner.prepare_checkpoint(model, gto_module)
    cutoff = float(model.r_max)
    calculator = MACECalculator(
        models=[model],
        model_type="PolarMACE",
        device="cpu",
        default_dtype=spec.dtype,
        info_keys={
            "total_spin": "spin",
            "total_charge": "charge",
            "external_field": "external_field",
            "fermi_level": "fermi_level",
        },
    )
    structure = water_geometry(spec.atoms, spec.geometry)
    species = tuple("O" if number == 8 else "H" for number in structure["numbers"])
    charge = 1.0 if spec.channel == "charged_triplet" else 0.0
    spin = 3.0 if spec.channel == "charged_triplet" else 1.0
    field = np.array([0.1, -0.04, 0.02]) if spec.channel == "field" else np.zeros(3)
    channel = (spec.channel, charge, spin, tuple(field), 0.0, ())
    geometry = {**structure, "species": species}
    original_neighborhood = None
    if spec.geometry == "molecule":
        vacuum = np.diag(structure["cell"]) / 2.0 - np.max(
            np.abs(structure["positions"]), axis=0
        )
        if np.any(vacuum <= cutoff):
            raise RuntimeError(
                f"{spec.name}: insufficient declared-cell vacuum {vacuum} "
                f"for cutoff {cutoff}"
            )
        from mace.data import atomic_data

        original_neighborhood = atomic_data.get_neighborhood
        atomic_data.get_neighborhood = bounded_nonperiodic_neighborhood(
            original_neighborhood
        )
    readout_inputs = []

    def capture_readout_input(_module, arguments):
        readout_inputs.append(arguments[0].detach().cpu().numpy())

    handles = [
        readout.register_forward_pre_hook(capture_readout_input)
        for readout in model.readouts
    ]
    try:
        values = runner.evaluate(calculator, geometry, channel)
    finally:
        for handle in handles:
            handle.remove()
        if original_neighborhood is not None:
            atomic_data.get_neighborhood = original_neighborhood
    expected_captures = len(model.readouts)
    if len(readout_inputs) != expected_captures:
        raise RuntimeError(
            f"{spec.name}: expected {expected_captures} readout inputs, "
            f"got {len(readout_inputs)}"
        )
    residual_atol = 2.0e-8 if spec.dtype == "float64" else 2.0e-4
    for residual_name in ("decomposition_residual", "interaction_residual"):
        if abs(values[residual_name]) > residual_atol:
            raise RuntimeError(
                f"{spec.name}: upstream {residual_name}="
                f"{values[residual_name]:.6e} exceeds {residual_atol:.1e}"
            )

    graph_atoms = Atoms(
        species,
        positions=structure["positions"],
        cell=structure["cell"],
        pbc=structure["pbc"],
    )
    graph = calculator._atoms_to_batch(graph_atoms).to_dict()
    directed_edges = int(graph["edge_index"].shape[1])
    broad_atol = 2.0e-4 if spec.dtype == "float64" else 2.0e-3
    charge_atol = 2.0e-5 if spec.dtype == "float64" else 2.0e-4
    properties = {
        "energy": (np.asarray(values["energy"], dtype="<f8"), "eV", broad_atol),
        "energies": (
            np.asarray(calculator.results["energies"], dtype="<f8"),
            "eV",
            broad_atol,
        ),
        "forces": (np.asarray(values["forces"], dtype="<f8"), "eV/A", broad_atol),
        "stress": (
            np.asarray(voigt_6_to_full_3x3_stress(values["stress"]), dtype="<f8"),
            "eV/A^3",
            broad_atol,
        ),
        "charges": (
            np.asarray(values["charges"], dtype="<f8"),
            "e",
            charge_atol,
        ),
        "total_dipole": (
            np.asarray(values["total_dipole"], dtype="<f8"),
            "e*A",
            charge_atol,
        ),
        "node_energies": (
            np.asarray(values["node_interaction_energies"], dtype="<f8"),
            "eV",
            broad_atol,
        ),
    }
    stages = {
        "density": np.asarray(values["spin_charge_density"], dtype="<f8").reshape(
            spec.atoms, -1
        ),
        "readout_input": np.asarray(np.stack(readout_inputs), dtype="<f8"),
        "readout_output": np.asarray(values["node_interaction_energies"], dtype="<f8"),
    }
    arrays = {
        key: np.asarray(value, dtype="<f8", order="C")
        for key, (value, _units, _atol) in properties.items()
    }
    arrays.update(
        {
            "numbers": np.asarray(structure["numbers"], dtype=np.int64),
            "positions": np.asarray(structure["positions"], dtype="<f8"),
            "cell": np.asarray(values["evaluation_cell"], dtype="<f8").reshape(3, 3),
            "input_cell": np.asarray(structure["cell"], dtype="<f8"),
            "pbc": np.asarray(structure["pbc"], dtype=np.bool_),
            "total_charge": np.asarray(charge, dtype="<f8"),
            "total_spin": np.asarray(spin, dtype="<f8"),
            "external_field": np.asarray(field, dtype="<f8"),
            "fermi_level": np.asarray(0.0, dtype="<f8"),
            "model_sha256": np.asarray(model_sha256),
            "dtype": np.asarray(spec.dtype),
            "atoms": np.asarray(spec.atoms, dtype=np.int64),
            "directed_edges": np.asarray(directed_edges, dtype=np.int64),
            "cutoff": np.asarray(cutoff, dtype="<f8"),
            "decomposition_residual": np.asarray(
                values["decomposition_residual"], dtype="<f8"
            ),
            "interaction_residual": np.asarray(
                values["interaction_residual"], dtype="<f8"
            ),
        }
    )
    property_records = {
        key: _property_record(key, value, units, atol)
        for key, (value, units, atol) in properties.items()
    }
    stage_records = {}
    for name, stage_values in stages.items():
        atol = charge_atol if name == "density" else broad_atol
        record = stage_record(name, stage_values, atol=atol)
        stage_records[name] = record
        if record["storage"] == "array":
            arrays[record["array_key"]] = np.ascontiguousarray(stage_values)
    manifest = {
        "schema": "symmetrix.external-oracle-case-v1",
        "name": spec.name,
        "family": "MACE_Polar",
        "head": None,
        "checkpoint_id": POLAR_CHECKPOINT["checkpoint_id"],
        "checkpoint": dict(POLAR_CHECKPOINT),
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
            "channel": spec.channel,
            "numbers": list(arrays["numbers"].shape),
            "positions": list(arrays["positions"].shape),
            "cell": list(arrays["cell"].shape),
            "input_cell": list(arrays["input_cell"].shape),
            "pbc": list(arrays["pbc"].shape),
        },
        "properties": property_records,
        "stages": stage_records,
        "decomposition_residual": float(values["decomposition_residual"]),
        "interaction_residual": float(values["interaction_residual"]),
    }
    record = {
        "dtype": spec.dtype,
        "atoms": spec.atoms,
        "directed_edges": directed_edges,
        "model_sha256": model_sha256,
        "compact_model_sha256": compact_model_sha256,
    }
    return manifest, arrays, record


def _write_active_case(
    output_dir: Path,
    name: str,
    manifest: dict,
    arrays: dict[str, np.ndarray],
    record: dict,
    active_cases: dict,
) -> None:
    case_dir = output_dir / name
    case_dir.mkdir()
    values_path = case_dir / "values.npz"
    np.savez_compressed(values_path, **arrays)
    values_sha256 = _sha256_file(values_path)
    manifest["values_sha256"] = values_sha256
    _write_json(case_dir / "manifest.json", manifest)
    record["values_sha256"] = values_sha256
    record["manifest_sha256"] = _sha256_file(case_dir / "manifest.json")
    active_cases[name] = record
    print(
        f"{name}: atoms={record['atoms']} edges={record['directed_edges']} "
        f"energy={float(arrays['energy']):.12f}",
        flush=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-mace", type=Path, required=True)
    parser.add_argument("--oracle-graph-electrostatics", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--initialize-checkpoint", action="store_true")
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--omat0-mh1-checkpoint", type=Path)
    parser.add_argument("--omat0-mh1-model-output", type=Path)
    parser.add_argument("--mpa0-checkpoint", type=Path)
    parser.add_argument("--mpa0-model-output", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    model_output = args.model_output.expanduser().resolve()
    foundation_paths = (
        args.omat0_mh1_checkpoint,
        args.omat0_mh1_model_output,
        args.mpa0_checkpoint,
        args.mpa0_model_output,
    )
    if any(path is not None for path in foundation_paths) and not all(
        path is not None for path in foundation_paths
    ):
        raise SystemExit(
            "foundation generation requires all four foundation path options"
        )
    foundation_enabled = all(path is not None for path in foundation_paths)
    if foundation_enabled:
        foundation_paths = tuple(
            path.expanduser().resolve() for path in foundation_paths
        )
    checkpoint = args.checkpoint.expanduser().resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite corpus directory: {output_dir}")
    model_outputs = [model_output]
    if foundation_enabled:
        model_outputs.extend((foundation_paths[1], foundation_paths[3]))
    for path in model_outputs:
        if path.exists():
            raise SystemExit(f"refusing to overwrite model output: {path}")
    if foundation_enabled:
        for path in (foundation_paths[0], foundation_paths[2]):
            if not path.is_file():
                raise SystemExit(f"missing foundation checkpoint: {path}")
    if not checkpoint.exists() and not args.initialize_checkpoint:
        raise SystemExit("missing checkpoint requires --initialize-checkpoint")
    mace_commit = "22f0809735bd4dd1deba80cf8e16f89913a35ff4"
    graph_commit = "e0eb8945c21e203656f4e0bbece5d1da488b6753"
    _require_pristine_checkout(args.oracle_mace.expanduser().resolve(), mace_commit)
    _require_pristine_checkout(
        args.oracle_graph_electrostatics.expanduser().resolve(), graph_commit
    )
    runner = _load_runner()
    torch, gto_module = runner.load_oracle(args)
    torch.set_num_threads(1)
    if not checkpoint.exists():
        model = _build_compact_model(torch, runner, gto_module)
        torch.save(model, checkpoint)
    model_sha256 = _sha256_file(checkpoint)
    if model_sha256 != POLAR_CHECKPOINT["sha256"]:
        raise SystemExit(
            "POLAR checkpoint SHA-256 mismatch: expected "
            f"{POLAR_CHECKPOINT['sha256']}, got {model_sha256}"
        )
    model = torch.load(checkpoint, map_location="cpu", weights_only=False)
    runner.prepare_checkpoint(model, gto_module)
    from symmetrix.extract_mace_polar import extract_mace_polar_data

    extracted = extract_mace_polar_data(model, num_spline_points=4096)
    model_output.write_text(
        json.dumps(extracted, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    compact_model_sha256 = _sha256_file(model_output)
    foundation_metadata = {}
    if foundation_enabled:
        from foundation_oracle import capture_case as capture_foundation_case
        from foundation_oracle import case_specs as foundation_case_specs
        from foundation_oracle import export_model

        for family, checkpoint_path, output_path in (
            ("omat0_mh1", foundation_paths[0], foundation_paths[1]),
            ("mpa0", foundation_paths[2], foundation_paths[3]),
        ):
            foundation_metadata[family] = export_model(
                family, checkpoint_path, output_path
            )
    import ase

    upstream = {
        "mace_commit": mace_commit,
        "graph_electrostatics_commit": graph_commit,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "ase_version": ase.__version__,
    }
    generation_id = datetime.now(timezone.utc).isoformat()
    generation = {
        "generation_id": generation_id,
        "generation_date": generation_id,
        "generator": "tools/generate_oracle_corpus.py",
        "generator_sha256": _sha256_file(Path(__file__).resolve()),
        "command": shlex.join(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        ),
    }
    if foundation_enabled:
        generation["support_sha256"] = {
            "tools/foundation_oracle.py": _sha256_file(
                Path(__file__).with_name("foundation_oracle.py").resolve()
            )
        }
    output_dir.mkdir()
    active_cases = {}
    for spec in case_specs():
        manifest, arrays, record = _capture_case(
            spec,
            checkpoint=checkpoint,
            model_sha256=model_sha256,
            compact_model_sha256=compact_model_sha256,
            torch=torch,
            gto_module=gto_module,
            runner=runner,
            upstream=upstream,
            generation=generation,
        )
        _write_active_case(
            output_dir, spec.name, manifest, arrays, record, active_cases
        )
    if foundation_enabled:
        for spec in foundation_case_specs():
            metadata = foundation_metadata[spec.family]
            manifest, arrays, record = capture_foundation_case(
                spec,
                checkpoint=(
                    foundation_paths[0]
                    if spec.family == "omat0_mh1"
                    else foundation_paths[2]
                ),
                model_sha256=metadata["model_sha256"],
                compact_model_sha256=metadata["compact_model_sha256"],
                upstream=upstream,
                generation=generation,
            )
            _write_active_case(
                output_dir, spec.name, manifest, arrays, record, active_cases
            )
    regeneration = {
        "schema": "symmetrix.external-oracle-regeneration-v1",
        "generation": generation,
        "upstream": upstream,
        "models": {
            "polar": {
                "checkpoint_id": POLAR_CHECKPOINT["checkpoint_id"],
                "checkpoint_url": POLAR_CHECKPOINT["checkpoint_url"],
                "model_sha256": model_sha256,
                "compact_model_sha256": compact_model_sha256,
                "export_options": {"num_spline_points": 4096},
            },
            **foundation_metadata,
        },
        "setup_commands": [
            f"git clone https://github.com/ACEsuit/mace.git {args.oracle_mace}",
            f"git -C {args.oracle_mace} checkout {mace_commit}",
            "git clone https://github.com/Hanseung2/graph_electrostatics.git "
            f"{args.oracle_graph_electrostatics}",
            f"git -C {args.oracle_graph_electrostatics} checkout {graph_commit}",
            f"uv venv --python 3.12 {Path(sys.executable).parent.parent}",
            f"uv pip install --python {sys.executable} torch==2.8.0 "
            "--index-url https://download.pytorch.org/whl/cpu",
            f"uv pip install --python {sys.executable} numpy==2.4.3 ase==3.30.0",
        ],
        "cases": active_cases,
    }
    _write_json(output_dir / "regeneration.json", regeneration)
    total_bytes = sum(
        path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
    )
    print(f"generated {len(active_cases)} cases, {total_bytes} bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
