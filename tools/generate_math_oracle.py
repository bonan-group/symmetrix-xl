#!/usr/bin/env python3
"""Generate math-oracle cases from pinned MACE foundation checkpoints.

Development-only: the runtime loader never imports this module. It loads a
released checkpoint, adopts the subclass oracle harness
(``symmetrix/test/math_oracle_harness.py``) against the unmodified stock
model, and writes one validated case (``manifest.json`` + ``values.npz``)
plus the root ``regeneration.json`` record set into ``--output-dir``.

torch and mace-field are needed only to *generate*; importing this module
without them stays clean so the test module collects in a torch-free
environment and every test skips before generation is attempted.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ase import Atoms

from symmetrix.oracle import (
    MATH_PROPERTY_NAMES,
    MATH_REGENERATION_SCHEMA,
    MATH_SCHEMA,
    math_required_tap_names,
)

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised by the skip path
    torch = None
    torch_import_error: Exception | None = exc
else:
    torch_import_error = None

#: The upstream mace-field release the taps are defined against.
MACE_FIELD_VERSION = "1.1.0"
MACE_FIELD_COMMIT = "2c4270697483e21bb5ba745bf3302a64e3ecca07"

#: The adopted oracle harness, loaded by path so its SHA-256 is recorded.
HARNESS_PATH = (
    Path(__file__).resolve().parents[1]
    / "symmetrix"
    / "test"
    / "math_oracle_harness.py"
)

#: The pinned released checkpoints. ``head`` is the per-graph head a case
#: must select; ``None`` is the single-head case.
CHECKPOINTS: dict[str, dict] = {
    "omat0": {
        "checkpoint_id": "mace-omat-0-medium",
        "checkpoint_url": (
            "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/"
            "mace-omat-0-medium.model"
        ),
        "sha256": ("d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"),
        "architecture": "density",
        "head": None,
    },
    "off24": {
        "checkpoint_id": "mace-off24-medium",
        "checkpoint_url": (
            "https://raw.githubusercontent.com/ACEsuit/mace-off/"
            "91a78c5a9c300d1104700d9352c8bfe449227737/mace_off24/"
            "MACE-OFF24_medium.model"
        ),
        "sha256": ("e5ccf5837f685899811a68754e7c994393bfd1a81720393b03c643b46c70bc69"),
        "architecture": "plain",
        "head": None,
    },
    "mh1": {
        "checkpoint_id": "mace-mh-1",
        "checkpoint_url": (
            "https://github.com/ACEsuit/mace-foundations/releases/download/"
            "mace_mh_1/mace-mh-1.model"
        ),
        "sha256": ("a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47"),
        "architecture": "nonlinear",
        "head": "omat_pbe",
    },
}

#: Checkpoint resolution: environment override, then the download cache.
_CHECKPOINT_SOURCES = {
    "omat0": ("SYMMETRIX_MATH_ORACLE_OMAT0", "maceomat0mediummodel"),
    "off24": ("SYMMETRIX_MATH_ORACLE_OFF24", "MACE-OFF24_medium.model"),
    "mh1": ("SYMMETRIX_MATH_ORACLE_MH1", "mace-mh-1.model"),
}
_CHECKOUT_ENV = "SYMMETRIX_MACE_FIELD_CHECKOUT"
_CHECKOUT_DEFAULT = Path.home() / "tmp" / "macefield-probe" / "mace-field-1.1.0"

#: v1's float64 tolerance, used for properties and taps alike.
_ATOL = 2.0e-4

_PROPERTY_UNITS = {
    "energy": "eV",
    "energies": "eV",
    "forces": "eV/A",
    "stress": "eV/A^3",
    "node_energies": "eV",
}


def _water_dimer():
    """The 6-atom non-periodic dimer declaring a 20 A cubic input cell."""
    from ase import Atoms

    return Atoms(
        numbers=[8, 1, 1, 8, 1, 1],
        positions=[
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [2.9, 0.2, 0.1],
            [3.86, 0.2, 0.1],
            [2.66, 1.13, 0.1],
        ],
        cell=20.0 * np.eye(3),
        pbc=False,
    )


def _nacl2():
    """The 2-atom NaCl cell, Na displaced 0.05 A along (1,1,1)/sqrt(3).

    ``numbers=[11, 17]`` puts Na first, so the displaced atom is Na; Cl stays
    at the ideal ``[2.82, 2.82, 2.82]`` site.
    """
    from ase import Atoms

    distance = 0.05 / np.sqrt(3.0)
    return Atoms(
        numbers=[11, 17],
        positions=[[distance, distance, distance], [2.82, 2.82, 2.82]],
        cell=5.64 * np.eye(3),
        pbc=True,
    )


#: The built-in literal coordinate tables (no RNG).
STRUCTURES: dict[str, Callable[[], "Atoms"]] = {
    "water_dimer": _water_dimer,
    "nacl2": _nacl2,
}


def build_batch(model, atoms, head=None) -> dict:
    """Build the float64 single-graph batch with upstream's own pipeline.

    An unknown head name must raise here: upstream's ``AtomicData.from_config``
    silently falls back to the last head when the name is unknown, and MH-1's
    last head is ``omat_pbe`` itself, so a wrong name would otherwise produce
    a correct-looking case for the wrong head.
    """
    _require_torch()
    from mace.data import AtomicData
    from mace.data.utils import Configuration
    from mace.tools import AtomicNumberTable
    from mace.tools.torch_geometric.batch import Batch

    torch.set_default_dtype(torch.float64)
    heads = list(getattr(model, "heads", []) or [])
    name = head if head is not None else (heads[0] if heads else "Default")
    if heads and name not in heads:
        raise ValueError(f"unknown head {name!r}; the model declares {heads}")
    configuration = Configuration(
        atomic_numbers=np.asarray(atoms.get_atomic_numbers(), dtype=np.int64),
        positions=np.asarray(atoms.get_positions(), dtype=np.float64),
        properties={},
        property_weights={},
        cell=np.asarray(atoms.get_cell().array, dtype=np.float64),
        pbc=tuple(bool(value) for value in atoms.get_pbc()),
        head=name,
    )
    data = AtomicData.from_config(
        configuration,
        z_table=AtomicNumberTable(model.atomic_numbers.tolist()),
        cutoff=float(model.r_max),
        heads=heads or None,
    )
    if heads:
        expected = heads.index(name)
        resolved = int(data.head.item())
        if resolved != expected:
            raise RuntimeError(
                f"resolved per-graph head index {resolved} ({heads[resolved]!r}) "
                f"does not match the declared head {name!r} (index {expected})"
            )
    return Batch.from_data_list([data]).to_dict()


def generate_case(
    *,
    model_key: str,
    checkpoint_path: Path,
    structure,
    output_dir: Path,
    case_name: str,
    mace_field_checkout: Path,
    head: str | None = None,
    digest_above: int | None = None,
) -> Path:
    """Generate one math-oracle case and rewrite the root's record set.

    Returns the case directory. Raises when the checkpoint bytes disagree
    with the pin, when any pin value exceeds ``PIN_TOLERANCE``, or when the
    structure carries an element outside the checkpoint's table.
    """
    _require_torch()
    if model_key not in CHECKPOINTS:
        raise ValueError(f"unknown model key: {model_key!r}")
    pin = CHECKPOINTS[model_key]
    head = pin["head"] if head is None else head
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    checkout = Path(mace_field_checkout).expanduser().resolve()

    upstream = _verify_upstream(checkout)
    if not checkpoint_path.is_file():
        raise RuntimeError(f"math-oracle checkpoint is missing: {checkpoint_path}")
    model_sha256 = _sha256_file(checkpoint_path)
    if model_sha256 != pin["sha256"]:
        raise RuntimeError(
            f"{model_key} checkpoint SHA-256 mismatch: expected "
            f"{pin['sha256']}, got {model_sha256}"
        )
    harness = _load_harness()
    generation = {
        "command": _command(
            model_key=model_key,
            checkpoint_path=checkpoint_path,
            structure=structure,
            output_dir=output_dir,
            case_name=case_name,
            checkout=checkout,
            head=head,
            digest_above=digest_above,
        ),
        "generation_date": datetime.now(timezone.utc).isoformat(),
        "generator": "tools/generate_math_oracle.py",
        "generator_sha256": _sha256_file(Path(__file__).resolve()),
        "harness_sha256": _sha256_file(HARNESS_PATH),
        "upstream": upstream,
    }

    num_threads = torch.get_num_threads()
    previous_dtype = torch.get_default_dtype()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    try:
        model = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        atoms = (
            structure()
            if callable(structure)
            else _read_structure_file(Path(structure))
        )
        _check_elements(atoms, model)
        batch = build_batch(model, atoms, head=head)

        oracle = harness.adopt(model)
        if oracle.architecture != pin["architecture"]:
            raise RuntimeError(
                f"{model_key} architecture {oracle.architecture!r} disagrees "
                f"with the pinned {pin['architecture']!r}"
            )
        captured = harness.capture(oracle, batch)
        stock = harness.stock_outputs(model, batch)
        out = oracle(batch, compute_force=True, compute_stress=True)
        raw = {
            key: np.ascontiguousarray(out[key].detach().cpu().numpy(), dtype=np.float64)
            for key in (
                "energy",
                "node_energy",
                "interaction_energy",
                "forces",
                "stress",
                "node_feats",
            )
            if out.get(key) is not None
        }
        differences = harness.pin(raw, stock)
        block_differences = harness.block_pin(oracle, model, batch)
        for name, value in (*differences.items(), *block_differences.items()):
            if value > harness.PIN_TOLERANCE:
                raise RuntimeError(
                    f"pin exceeded {harness.PIN_TOLERANCE:.1e}: " f"{name}={value:.3e}"
                )
        agreement = {
            field: float(differences[field])
            for field in ("energy", "forces", "stress", "node_energy", "node_feats")
        }
    finally:
        torch.set_num_threads(num_threads)
        torch.set_default_dtype(previous_dtype)

    num_atoms = int(len(atoms))
    directed_edges = int(batch["edge_index"].shape[1])
    cutoff = float(model.r_max)
    arrays = _payload_arrays(atoms, batch, captured, model_sha256, cutoff)
    tap_names = math_required_tap_names(pin["architecture"])
    tap_records = {}
    for name in tap_names:
        array = np.ascontiguousarray(captured[name], dtype="<f8")
        if digest_above is not None and array.nbytes > digest_above:
            tap_records[name] = _digest_record(
                array, atoms=num_atoms, edges=directed_edges
            )
        else:
            key = f"tap__{name}"
            arrays[key] = array
            tap_records[name] = _tap_record(
                key, array, atoms=num_atoms, edges=directed_edges
            )
    manifest = {
        "schema": MATH_SCHEMA,
        "name": case_name,
        "checkpoint_id": pin["checkpoint_id"],
        "checkpoint": dict(pin),
        "architecture": pin["architecture"],
        "head": head,
        "model_sha256": model_sha256,
        "dtype": "float64",
        "atoms": num_atoms,
        "directed_edges": directed_edges,
        "cutoff": cutoff,
        "agreement": agreement,
        "properties": {
            name: _property_record(name, arrays[name], _PROPERTY_UNITS[name])
            for name in MATH_PROPERTY_NAMES
        },
        "taps": tap_records,
        "generation": generation,
    }
    case_dir = _write_case(output_dir, case_name, manifest, arrays)
    _rewrite_regeneration(output_dir, generation)
    payload_bytes = (case_dir / "values.npz").stat().st_size
    agreement_text = " ".join(
        f"{field}={value:.3e}" for field, value in agreement.items()
    )
    print(
        f"{case_name}: atoms={num_atoms} edges={directed_edges} "
        f"payload={payload_bytes}B energy={float(arrays['energy']):.9f} "
        f"{agreement_text}",
        flush=True,
    )
    return case_dir


def _require_torch() -> None:
    if torch is None or torch_import_error is not None:
        raise RuntimeError(
            "generating a math-oracle case requires torch and mace-field "
            f"{MACE_FIELD_VERSION} in the interpreter: {torch_import_error}"
        )


def _verify_upstream(checkout: Path) -> dict:
    """The mace-field provenance record, after verifying commit and version."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(checkout), *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    actual = git("rev-parse", "HEAD")
    if actual != MACE_FIELD_COMMIT:
        raise RuntimeError(f"{checkout} is at {actual}, expected {MACE_FIELD_COMMIT}")
    if git("status", "--porcelain"):
        raise RuntimeError(f"mace-field checkout is not pristine: {checkout}")
    version = importlib.metadata.version("mace-field-torch")
    if version != MACE_FIELD_VERSION:
        raise RuntimeError(
            f"mace-field-torch {version} installed, expected {MACE_FIELD_VERSION}"
        )
    import ase

    return {
        "mace_field_commit": MACE_FIELD_COMMIT,
        "mace_field_version": version,
        "mace_field_direct_url": _distribution_direct_url("mace-field-torch"),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "ase_version": ase.__version__,
    }


def _distribution_direct_url(distribution: str) -> str | None:
    """The URL a distribution was installed from, or ``None`` when unrecorded.

    ``direct_url.json`` is absent for an index install, so this records what
    the interpreter can prove and never refuses: a wheel from anywhere still
    generates, but the manifest then says where the imported package came
    from instead of only naming the verified local checkout.
    """
    try:
        raw = importlib.metadata.distribution(distribution).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        return None
    url = record.get("url") if isinstance(record, dict) else None
    return url if isinstance(url, str) and url else None


def _load_harness():
    """The adopted oracle harness, imported by path from ``symmetrix/test``."""
    existing = sys.modules.get("math_oracle_harness")
    if existing is not None and getattr(existing, "__file__", None) == str(
        HARNESS_PATH
    ):
        return existing
    spec = importlib.util.spec_from_file_location("math_oracle_harness", HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import the math-oracle harness from {HARNESS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_structure_file(path: Path):
    """An extxyz structure; a cell-free file is refused, naming the file."""
    from ase.io import read

    atoms = read(path.expanduser().resolve(), format="extxyz")
    if isinstance(atoms, list):
        atoms = atoms[0]
    cell = np.asarray(atoms.get_cell().array, dtype=np.float64)
    if not cell.any():
        raise ValueError(
            f"structure file {path} declares no cell; a math-oracle case "
            "needs an explicit input_cell to rebuild the graph from"
        )
    return atoms


def _check_elements(atoms, model) -> None:
    """Every element must be inside the checkpoint's table, named on refusal."""
    from ase.data import chemical_symbols

    supported = {int(z) for z in model.atomic_numbers.tolist()}
    for number in atoms.get_atomic_numbers():
        number = int(number)
        if number not in supported:
            raise ValueError(
                f"element {chemical_symbols[number]} (Z={number}) is outside "
                f"the checkpoint element set {sorted(supported)}"
            )


def _payload_arrays(atoms, batch, captured, model_sha256, cutoff) -> dict:
    """The structure, identity and property arrays of one case payload."""
    return {
        "numbers": np.asarray(atoms.get_atomic_numbers(), dtype=np.int64),
        "positions": np.ascontiguousarray(atoms.get_positions(), dtype="<f8"),
        "cell": np.asarray(batch["cell"].detach().cpu().numpy(), dtype="<f8").reshape(
            3, 3
        ),
        "input_cell": np.ascontiguousarray(
            np.asarray(atoms.get_cell().array, dtype=np.float64), dtype="<f8"
        ),
        "pbc": np.asarray(atoms.get_pbc(), dtype=np.bool_),
        "total_charge": np.asarray(0.0, dtype="<f8"),
        "total_spin": np.asarray(0.0, dtype="<f8"),
        "external_field": np.zeros(3, dtype="<f8"),
        "fermi_level": np.asarray(0.0, dtype="<f8"),
        "model_sha256": np.asarray(model_sha256),
        "dtype": np.asarray("float64"),
        "cutoff": np.asarray(cutoff, dtype="<f8"),
        "atoms": np.asarray(len(atoms), dtype=np.int64),
        "directed_edges": np.asarray(batch["edge_index"].shape[1], dtype=np.int64),
        "edge_index": np.asarray(
            batch["edge_index"].detach().cpu().numpy(), dtype=np.int64
        ),
        "shifts": np.asarray(batch["shifts"].detach().cpu().numpy(), dtype="<f8"),
        "unit_shifts": np.asarray(
            batch["unit_shifts"].detach().cpu().numpy(), dtype="<f8"
        ),
        "energy": np.asarray(captured["energy"], dtype="<f8"),
        "energies": np.ascontiguousarray(captured["energies"], dtype="<f8"),
        "forces": np.ascontiguousarray(captured["forces"], dtype="<f8"),
        "stress": np.ascontiguousarray(captured["stress"], dtype="<f8"),
        "node_energies": np.ascontiguousarray(captured["node_energies"], dtype="<f8"),
    }


def _tap_record(key: str, array: np.ndarray, *, atoms: int, edges: int) -> dict:
    return {
        "storage": "array",
        "array_key": key,
        "axes": _tap_axes(array, atoms=atoms, edges=edges),
        "shape": list(array.shape),
        "dtype": "float64",
        "atol": _ATOL,
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "summary": _summary(array),
    }


def _digest_record(array: np.ndarray, *, atoms: int, edges: int) -> dict:
    return {
        "storage": "sha256-summary",
        "axes": _tap_axes(array, atoms=atoms, edges=edges),
        "shape": list(array.shape),
        "dtype": "float64",
        "atol": _ATOL,
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "summary": _summary(array),
    }


def _summary(array: np.ndarray) -> dict:
    return {
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "l2_norm": float(np.linalg.norm(array)),
    }


def _tap_axes(array: np.ndarray, *, atoms: int, edges: int) -> list[str]:
    """Describe the record's layout; the loader requires non-empty axes."""
    if array.ndim == 0:
        return ["scalar"]
    if array.shape[0] == edges and edges != atoms:
        axes = ["edge"]
    elif array.shape[0] == atoms:
        axes = ["atom"]
    else:
        axes = ["index"]
    axes.extend("cartesian" if width == 3 else "channel" for width in array.shape[1:])
    return axes


def _property_record(key: str, array: np.ndarray, units: str) -> dict:
    return {
        "array_key": key,
        "shape": list(array.shape),
        "units": units,
        "atol": _ATOL,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_case(output_dir: Path, name: str, manifest: dict, arrays: dict) -> Path:
    case_dir = output_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)
    values_path = case_dir / "values.npz"
    np.savez_compressed(values_path, **arrays)
    manifest["values_sha256"] = _sha256_file(values_path)
    _write_json(case_dir / "manifest.json", manifest)
    return case_dir


def _rewrite_regeneration(output_dir: Path, generation: dict) -> None:
    """Rewrite the root's active record set from the directories present."""
    cases = {}
    for directory in sorted(output_dir.iterdir()):
        if not directory.is_dir() or not (directory / "manifest.json").is_file():
            continue
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        cases[directory.name] = {
            "model_sha256": manifest["model_sha256"],
            "dtype": manifest["dtype"],
            "atoms": manifest["atoms"],
            "directed_edges": manifest["directed_edges"],
            "values_sha256": manifest["values_sha256"],
            "manifest_sha256": _sha256_file(directory / "manifest.json"),
        }
    _write_json(
        output_dir / "regeneration.json",
        {"schema": MATH_REGENERATION_SCHEMA, "generation": generation, "cases": cases},
    )


def _command(
    *,
    model_key: str,
    checkpoint_path: Path,
    structure,
    output_dir: Path,
    case_name: str,
    checkout: Path,
    head: str | None,
    digest_above: int | None,
) -> str:
    """The exact command that reproduces this case."""
    parts = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--model",
        model_key,
        "--checkpoint",
        str(checkpoint_path),
    ]
    built_in = next(
        (key for key, builder in STRUCTURES.items() if builder is structure), None
    )
    if built_in is not None:
        parts += ["--structure", built_in]
    elif callable(structure):
        raise ValueError(
            "structure is callable but is not one of the STRUCTURES builders "
            f"{sorted(STRUCTURES)}; no command can reproduce this case"
        )
    else:
        parts += ["--structure-file", str(structure)]
    parts += [
        "--case-name",
        case_name,
        "--output-dir",
        str(output_dir),
        "--mace-field",
        str(checkout),
    ]
    if head is not None:
        parts += ["--head", head]
    if digest_above is not None:
        parts += ["--digest-above", str(digest_above)]
    return shlex.join(parts)


def _checkpoint_path(model_key: str) -> Path:
    env, default = _CHECKPOINT_SOURCES[model_key]
    return Path(
        os.environ.get(env, Path.home() / ".cache" / "mace" / default)
    ).expanduser()


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="defaults to SYMMETRIX_MATH_ORACLE_<MODEL> or the download cache",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--structure", choices=sorted(STRUCTURES))
    group.add_argument("--structure-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-name", required=True)
    parser.add_argument("--head", default=None)
    parser.add_argument("--mace-field", type=Path, default=None)
    parser.add_argument(
        "--digest-above",
        type=int,
        default=None,
        help="store taps larger than this many bytes as sha256-summary records",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    checkpoint = (
        args.checkpoint if args.checkpoint is not None else _checkpoint_path(args.model)
    )
    checkout = (
        args.mace_field
        if args.mace_field is not None
        else Path(os.environ.get(_CHECKOUT_ENV, _CHECKOUT_DEFAULT)).expanduser()
    )
    if not checkpoint.is_file():
        raise SystemExit(f"missing math-oracle checkpoint: {checkpoint}")
    if not checkout.is_dir():
        raise SystemExit(f"missing mace-field checkout: {checkout}")
    structure = STRUCTURES[args.structure] if args.structure else args.structure_file
    generate_case(
        model_key=args.model,
        checkpoint_path=checkpoint,
        structure=structure,
        output_dir=args.output_dir,
        case_name=args.case_name,
        mace_field_checkout=checkout,
        head=args.head,
        digest_above=args.digest_above,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
