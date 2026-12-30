"""Validated loading for the external upstream numerical oracle corpora."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import zipfile

import numpy as np


SCHEMA = "symmetrix.external-oracle-case-v1"
PROPERTY_NAMES = (
    "energy",
    "energies",
    "forces",
    "stress",
    "charges",
    "total_dipole",
    "node_energies",
)
STAGE_NAMES = ("density", "readout_input", "readout_output")
FOUNDATION_PROPERTY_NAMES = (
    "energy",
    "energies",
    "forces",
    "stress",
    "node_energies",
)
FOUNDATION_STAGE_NAMES = ("readout_input", "readout_output", "atomic_reference")
MACEFIELD_PROPERTY_NAMES = (
    "energy",
    "energies",
    "forces",
    "stress",
    "polarization",
    "becs",
    "polarizability",
    "node_energies",
)
_CASE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _family_layout(manifest: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    family = manifest.get("family", "MACE_Polar")
    if family == "MACE_Polar":
        return PROPERTY_NAMES, STAGE_NAMES
    if family == "MACE_Nonlinear":
        return FOUNDATION_PROPERTY_NAMES, FOUNDATION_STAGE_NAMES
    if family == "MACE":
        return FOUNDATION_PROPERTY_NAMES, ("readout_output", "atomic_reference")
    if family == "MACEField":
        return MACEFIELD_PROPERTY_NAMES, ("readout_output", "atomic_reference")
    raise OracleValidationError(f"unsupported oracle model family: {family}")


class OracleValidationError(ValueError):
    """The oracle corpus or one of its arrays is invalid."""


@dataclass(frozen=True)
class OracleCase:
    name: str
    directory: Path
    manifest: dict
    arrays: dict[str, np.ndarray]

    @property
    def dtype(self) -> str:
        return self.manifest["dtype"]

    @property
    def atoms(self) -> int:
        return self.manifest["atoms"]

    @property
    def directed_edges(self) -> int:
        return self.manifest["directed_edges"]

    @property
    def stages(self) -> tuple[str, ...]:
        return tuple(self.manifest["stages"])


def default_corpus_root() -> Path:
    configured = os.environ.get("SYMMETRIX_ORACLE_CORPUS")
    if configured:
        return Path(configured).expanduser().resolve()
    source_candidate = Path(__file__).resolve().parents[2] / "test" / "data" / "oracle"
    if source_candidate.is_dir():
        return source_candidate
    for root in (Path.cwd() / "symmetrix", Path.cwd()):
        checkout_candidate = root / "test" / "data" / "oracle"
        if checkout_candidate.is_dir():
            return checkout_candidate
    return source_candidate


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    return _sha256_bytes(np.ascontiguousarray(array, dtype="<f8").tobytes())


def _scalar(arrays: dict[str, np.ndarray], name: str):
    array = arrays[name]
    if array.shape != ():
        raise OracleValidationError(f"{name} must be an NPZ scalar")
    return array.item()


def _validate_identity(manifest: dict, arrays: dict[str, np.ndarray]) -> None:
    for name in ("model_sha256", "dtype"):
        if _scalar(arrays, name) != manifest[name]:
            raise OracleValidationError(
                f"manifest {name} disagrees with the values payload"
            )
    for name in ("atoms", "directed_edges"):
        value = _scalar(arrays, name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise OracleValidationError(f"{name} payload identity must be an integer")
        if int(value) != manifest[name]:
            raise OracleValidationError(
                f"manifest {name} disagrees with the values payload"
            )
    if not math.isclose(
        float(_scalar(arrays, "cutoff")),
        float(manifest["cutoff"]),
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise OracleValidationError("manifest cutoff disagrees with the values payload")


def _validate_structure(manifest: dict, arrays: dict[str, np.ndarray]) -> None:
    atoms = manifest["atoms"]
    expected_shapes = {
        "numbers": (atoms,),
        "positions": (atoms, 3),
        "cell": (3, 3),
        "input_cell": (3, 3),
        "pbc": (3,),
        "total_charge": (),
        "total_spin": (),
        "external_field": (3,),
        "fermi_level": (),
    }
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise OracleValidationError(
                f"structure {name} has shape {arrays[name].shape}, expected {shape}"
            )
        if arrays[name].dtype.kind == "f" and not np.isfinite(arrays[name]).all():
            raise OracleValidationError(f"structure {name} contains non-finite values")


def _validate_summary(record: dict, array: np.ndarray, stage: str) -> None:
    expected = {
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "l2_norm": float(np.linalg.norm(array)),
    }
    summary = record["summary"]
    if set(summary) != set(expected):
        raise OracleValidationError(f"stage {stage} has invalid summary fields")
    for name, value in expected.items():
        if not math.isclose(
            float(summary[name]), value, rel_tol=1.0e-12, abs_tol=1.0e-15
        ):
            raise OracleValidationError(f"stage {stage} summary {name} disagrees")


def _validate_array_record(
    record: dict,
    array: np.ndarray,
    *,
    name: str,
    stage: bool,
) -> None:
    if tuple(record["shape"]) != array.shape:
        raise OracleValidationError(
            f"{name} shape {array.shape} does not match manifest {record['shape']}"
        )
    if array.dtype != np.dtype("float64"):
        raise OracleValidationError(f"{name} must be stored as float64")
    if not np.isfinite(array).all():
        raise OracleValidationError(f"{name} contains non-finite values")
    atol = record["atol"]
    if isinstance(atol, bool) or not isinstance(atol, (int, float)):
        raise OracleValidationError(f"{name} tolerance must be numeric")
    if not math.isfinite(float(atol)) or float(atol) < 0.0:
        raise OracleValidationError(f"{name} tolerance must be finite and nonnegative")
    if stage:
        if record.get("dtype") != "float64":
            raise OracleValidationError(f"stage {name} must declare float64")
        if record.get("sha256") != _array_sha256(array):
            raise OracleValidationError(f"stage {name} content sha256 disagrees")
        _validate_summary(record, array, name)


def _validate_digest_record(record: dict, name: str) -> None:
    shape = record["shape"]
    if not isinstance(shape, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in shape
    ):
        raise OracleValidationError(f"stage {name} has an invalid digest-only shape")
    if record.get("dtype") != "float64" or "array_key" in record:
        raise OracleValidationError(f"stage {name} has an invalid digest-only layout")
    if not re.fullmatch(r"[0-9a-f]{64}", record.get("sha256", "")):
        raise OracleValidationError(f"stage {name} has an invalid content sha256")
    atol = record["atol"]
    if (
        isinstance(atol, bool)
        or not isinstance(atol, (int, float))
        or not math.isfinite(float(atol))
        or float(atol) < 0.0
    ):
        raise OracleValidationError(f"stage {name} has an invalid tolerance")
    summary = record["summary"]
    if set(summary) != {"min", "max", "mean", "l2_norm"} or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in summary.values()
    ):
        raise OracleValidationError(f"stage {name} has invalid summary statistics")


def _case_directory(case: str | Path, corpus_root: Path | None) -> tuple[str, Path]:
    if isinstance(case, Path):
        directory = case.expanduser().resolve()
        return directory.name, directory
    if not _CASE_NAME.fullmatch(case):
        raise OracleValidationError(f"invalid oracle case name: {case!r}")
    root = default_corpus_root() if corpus_root is None else corpus_root
    return case, root.expanduser().resolve() / case


def load_oracle_case(
    case: str | Path, *, corpus_root: Path | None = None
) -> OracleCase:
    """Load one case, refusing identity, digest, shape, or fineness mismatches."""

    name, directory = _case_directory(case, corpus_root)
    manifest_path = directory / "manifest.json"
    values_path = directory / "values.npz"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise OracleValidationError(
            f"cannot load oracle case {name}: {error}"
        ) from error
    try:
        if manifest["schema"] != SCHEMA or manifest["name"] != name:
            raise OracleValidationError(f"oracle case {name} has an invalid header")
        payload = values_path.read_bytes()
        if _sha256_bytes(payload) != manifest["values_sha256"]:
            raise OracleValidationError(f"oracle case {name} values_sha256 disagrees")
        with np.load(values_path, allow_pickle=False) as archive:
            arrays = {
                key: np.array(archive[key], copy=True, order="C")
                for key in archive.files
            }
    except OracleValidationError:
        raise
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        raise OracleValidationError(
            f"cannot load oracle case {name}: {error}"
        ) from error

    property_names, stage_names = _family_layout(manifest)
    required = {
        "model_sha256",
        "dtype",
        "atoms",
        "directed_edges",
        "cutoff",
        "numbers",
        "positions",
        "cell",
        "input_cell",
        "pbc",
        "total_charge",
        "total_spin",
        "external_field",
        "fermi_level",
        *property_names,
    }
    missing = required - set(arrays)
    if missing:
        raise OracleValidationError(
            f"oracle case {name} lacks payload arrays: {', '.join(sorted(missing))}"
        )
    try:
        _validate_identity(manifest, arrays)
        _validate_structure(manifest, arrays)
        properties = manifest["properties"]
        if set(properties) != set(property_names):
            raise OracleValidationError(f"oracle case {name} property set disagrees")
        for property_name in property_names:
            record = properties[property_name]
            if record["array_key"] != property_name:
                raise OracleValidationError(f"{property_name} array key disagrees")
            _validate_array_record(
                record, arrays[property_name], name=property_name, stage=False
            )
        stages = manifest["stages"]
        if set(stages) != set(stage_names):
            raise OracleValidationError(f"oracle case {name} stage set disagrees")
        for stage_name in stage_names:
            record = stages[stage_name]
            array_key = f"stage__{stage_name}"
            if record.get("storage") == "array":
                if record.get("array_key") != array_key:
                    raise OracleValidationError(
                        f"stage {stage_name} array key disagrees"
                    )
                _validate_array_record(
                    record, arrays[array_key], name=stage_name, stage=True
                )
            elif record.get("storage") == "sha256-summary":
                _validate_digest_record(record, stage_name)
            else:
                raise OracleValidationError(f"stage {stage_name} has invalid storage")
    except (KeyError, TypeError) as error:
        raise OracleValidationError(
            f"oracle case {name} has an incomplete manifest: {error}"
        ) from error
    _validate_regeneration_record(name, directory, manifest)
    return OracleCase(name, directory, manifest, arrays)


def _validate_regeneration_record(name: str, directory: Path, manifest: dict) -> None:
    regeneration_path = directory.parent / "regeneration.json"
    if not regeneration_path.exists():
        return
    try:
        regeneration = json.loads(regeneration_path.read_text(encoding="utf-8"))
        record = regeneration["cases"][name]
    except (OSError, json.JSONDecodeError, KeyError) as error:
        raise OracleValidationError(
            f"oracle case {name} has no valid active regeneration record: {error}"
        ) from error
    for key in (
        "model_sha256",
        "compact_model_sha256",
        "dtype",
        "atoms",
        "directed_edges",
        "values_sha256",
    ):
        if record.get(key) != manifest[key]:
            raise OracleValidationError(
                f"regeneration {key} disagrees for oracle case {name}"
            )
    if record.get("manifest_sha256") != _sha256_bytes(
        (directory / "manifest.json").read_bytes()
    ):
        raise OracleValidationError(
            f"regeneration manifest_sha256 disagrees for oracle case {name}"
        )


def validate_oracle_corpus(corpus_root: str | Path) -> list[OracleCase]:
    """Load exactly the active record set, rejecting missing and orphan cases."""

    root = Path(corpus_root).expanduser().resolve()
    path = root / "regeneration.json"
    try:
        regeneration = json.loads(path.read_text(encoding="utf-8"))
        if regeneration["schema"] != "symmetrix.external-oracle-regeneration-v1":
            raise OracleValidationError("invalid regeneration schema")
        records = regeneration["cases"]
    except OracleValidationError:
        raise
    except (OSError, json.JSONDecodeError, KeyError) as error:
        raise OracleValidationError(
            f"cannot load regeneration records: {error}"
        ) from error
    directories = {
        directory.name
        for directory in root.iterdir()
        if directory.is_dir() and (directory / "manifest.json").is_file()
    }
    if set(records) != directories:
        missing = sorted(directories - set(records))
        orphaned = sorted(set(records) - directories)
        raise OracleValidationError(
            f"regeneration case set disagrees: missing={missing}, orphan={orphaned}"
        )
    return [load_oracle_case(name, corpus_root=root) for name in sorted(records)]


# The math-oracle corpus stores upstream MACE torch intermediates for the
# foundation models as a second, torch-free schema in this module.

MATH_SCHEMA = "symmetrix.math-oracle-case-v1"
MATH_REGENERATION_SCHEMA = "symmetrix.math-oracle-regeneration-v1"
MATH_PROPERTY_NAMES = FOUNDATION_PROPERTY_NAMES
MATH_STRUCTURE_ARRAYS = ("edge_index", "shifts", "unit_shifts")
MATH_COMMON_TAP_NAMES = (
    "node_attrs",
    "node_e0",
    "node_feats_embedding",
    "edge_vectors",
    "edge_lengths",
    "radial_cutoff",
    "edge_attrs",
    "edge_feats",
    "node_feats_out",
)
MATH_LAYER_TAP_NAMES = (
    "readout_output_{i}",
    "linear_up_{i}",
    "tp_weights_{i}",
    "mji_{i}",
    "message_{i}",
    "linear_message_{i}",
    "normalized_message_{i}",
    "skip_tp_{i}",
    "interaction_output_{i}",
    "contraction_{i}",
    "product_output_{i}",
)
MATH_DENSITY_TAP_NAMES = (
    "edge_lengths_radial",
    "zbl_edge_energy",
    "pair_node_energy",
    "edge_density_{i}",
    "density_{i}",
)
MATH_NONLINEAR_TAP_NAMES = (
    "source_embedding_{i}",
    "target_embedding_{i}",
    "block_edge_feats_{i}",
    "node_feats_res_{i}",
    "linear_1_message_{i}",
    "gate_input_{i}",
    "gate_output_{i}",
    "linear_2_message_{i}",
    "alpha_{i}",
    "beta_{i}",
)
_MATH_AGREEMENT_FIELDS = ("energy", "forces", "stress", "node_energy", "node_feats")
_MATH_GENERATION_FIELDS = (
    "command",
    "generation_date",
    "generator",
    "generator_sha256",
    "harness_sha256",
    "upstream",
)


def _expand_math_tap_names(names: tuple[str, ...]) -> tuple[str, ...]:
    """Expand ``{i}`` tap patterns per interaction layer, layer 0 then layer 1."""

    return tuple(name.format(i=layer) for layer in (0, 1) for name in names)


def math_required_tap_names(architecture: str) -> tuple[str, ...]:
    """The tap names a math-oracle case must declare for one block architecture."""

    if architecture == "plain":
        layer_names = MATH_LAYER_TAP_NAMES
        family_names: tuple[str, ...] = ()
    elif architecture == "density":
        layer_names = MATH_LAYER_TAP_NAMES
        family_names = MATH_DENSITY_TAP_NAMES
    elif architecture == "nonlinear":
        layer_names = tuple(
            "sc_{i}" if name == "skip_tp_{i}" else name for name in MATH_LAYER_TAP_NAMES
        )
        family_names = MATH_DENSITY_TAP_NAMES + MATH_NONLINEAR_TAP_NAMES
    else:
        raise OracleValidationError(
            f"unsupported math oracle architecture: {architecture!r}"
        )
    layered = _expand_math_tap_names(
        layer_names + tuple(name for name in family_names if "{i}" in name)
    )
    model_level = tuple(name for name in family_names if "{i}" not in name)
    return MATH_COMMON_TAP_NAMES + layered + model_level


def default_math_oracle_root() -> Path:
    configured = os.environ.get("SYMMETRIX_MATH_ORACLE_CORPUS")
    if configured:
        return Path(configured).expanduser().resolve()
    source_candidate = (
        Path(__file__).resolve().parents[2] / "test" / "data" / "math_oracle"
    )
    if source_candidate.is_dir():
        return source_candidate
    for root in (Path.cwd() / "symmetrix", Path.cwd()):
        checkout_candidate = root / "test" / "data" / "math_oracle"
        if checkout_candidate.is_dir():
            return checkout_candidate
    return source_candidate


def _validate_math_structure(manifest: dict, arrays: dict[str, np.ndarray]) -> None:
    """Validate the v1 structure arrays plus the stored graph arrays."""

    _validate_structure(manifest, arrays)
    edges = manifest["directed_edges"]
    expected_shapes = {
        "edge_index": (2, edges),
        "shifts": (edges, 3),
        "unit_shifts": (edges, 3),
    }
    for name in MATH_STRUCTURE_ARRAYS:
        shape = expected_shapes[name]
        if arrays[name].shape != shape:
            raise OracleValidationError(
                f"structure {name} has shape {arrays[name].shape}, expected {shape}"
            )
    if arrays["edge_index"].dtype != np.dtype(np.int64):
        raise OracleValidationError("structure edge_index must be stored as int64")
    if arrays["numbers"].dtype.kind not in "iu":
        raise OracleValidationError(
            f"structure numbers must be stored as integers, got {arrays['numbers'].dtype}"
        )
    edge_index = arrays["edge_index"]
    if edge_index.size and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= int(manifest["atoms"])
    ):
        raise OracleValidationError(
            "structure edge_index must index atoms in [0, atoms)"
        )
    for name in ("shifts", "unit_shifts"):
        if arrays[name].dtype != np.dtype("float64"):
            raise OracleValidationError(f"structure {name} must be stored as float64")
        if not np.isfinite(arrays[name]).all():
            raise OracleValidationError(f"structure {name} contains non-finite values")


def load_math_oracle_case(
    case: str | Path, *, corpus_root: Path | None = None
) -> OracleCase:
    """Load one math-oracle case, refusing identity, digest, shape, or fineness mismatches."""

    root = default_math_oracle_root() if corpus_root is None else corpus_root
    name, directory = _case_directory(case, root)
    manifest_path = directory / "manifest.json"
    values_path = directory / "values.npz"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise OracleValidationError(
            f"cannot load math oracle case {name}: {error}"
        ) from error
    try:
        if manifest["schema"] != MATH_SCHEMA or manifest["name"] != name:
            raise OracleValidationError(
                f"math oracle case {name} has an invalid header"
            )
        payload = values_path.read_bytes()
        if _sha256_bytes(payload) != manifest["values_sha256"]:
            raise OracleValidationError(
                f"math oracle case {name} values_sha256 disagrees"
            )
        with np.load(values_path, allow_pickle=False) as archive:
            arrays = {
                key: np.array(archive[key], copy=True, order="C")
                for key in archive.files
            }
    except OracleValidationError:
        raise
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        raise OracleValidationError(
            f"cannot load math oracle case {name}: {error}"
        ) from error

    required = {
        "model_sha256",
        "dtype",
        "atoms",
        "directed_edges",
        "cutoff",
        "numbers",
        "positions",
        "cell",
        "input_cell",
        "pbc",
        "total_charge",
        "total_spin",
        "external_field",
        "fermi_level",
        *MATH_STRUCTURE_ARRAYS,
        *MATH_PROPERTY_NAMES,
    }
    missing = required - set(arrays)
    if missing:
        raise OracleValidationError(
            f"math oracle case {name} lacks payload arrays: "
            f"{', '.join(sorted(missing))}"
        )
    try:
        _validate_identity(manifest, arrays)
        _validate_math_structure(manifest, arrays)
        properties = manifest["properties"]
        if set(properties) != set(MATH_PROPERTY_NAMES):
            raise OracleValidationError(
                f"math oracle case {name} property set disagrees"
            )
        for property_name in MATH_PROPERTY_NAMES:
            record = properties[property_name]
            if record["array_key"] != property_name:
                raise OracleValidationError(f"{property_name} array key disagrees")
            _validate_array_record(
                record, arrays[property_name], name=property_name, stage=False
            )
        tap_names = math_required_tap_names(manifest["architecture"])
        taps = manifest["taps"]
        if set(taps) != set(tap_names):
            raise OracleValidationError(f"math oracle case {name} tap set disagrees")
        for tap_name in tap_names:
            record = taps[tap_name]
            axes = record.get("axes")
            if (
                not isinstance(axes, list)
                or not axes
                or any(not isinstance(axis, str) or not axis for axis in axes)
            ):
                raise OracleValidationError(
                    f"tap {tap_name} must declare its axes as a nonempty string list"
                )
            shape = record.get("shape")
            # A 0-d tap has no axis to name; the generator records it as
            # ``["scalar"]``. Every other shape must declare one axis per axis.
            if not isinstance(shape, list) or not (
                (shape == [] and axes == ["scalar"]) or len(axes) == len(shape)
            ):
                raise OracleValidationError(
                    f"tap {tap_name} declares {len(axes)} axes for shape {shape!r}"
                )
            if record.get("storage") == "array":
                if record.get("array_key") != f"tap__{tap_name}":
                    raise OracleValidationError(f"tap {tap_name} array key disagrees")
                _validate_array_record(
                    record, arrays[f"tap__{tap_name}"], name=tap_name, stage=True
                )
            elif record.get("storage") == "sha256-summary":
                _validate_digest_record(record, tap_name)
            else:
                raise OracleValidationError(f"tap {tap_name} has invalid storage")
        agreement = manifest.get("agreement")
        if not isinstance(agreement, dict) or set(agreement) != set(
            _MATH_AGREEMENT_FIELDS
        ):
            raise OracleValidationError(
                f"math oracle case {name} agreement block disagrees"
            )
        for field in _MATH_AGREEMENT_FIELDS:
            maximum = agreement[field]
            if (
                isinstance(maximum, bool)
                or not isinstance(maximum, (int, float))
                or not math.isfinite(float(maximum))
                or float(maximum) < 0.0
            ):
                raise OracleValidationError(
                    f"math oracle case {name} agreement {field} must be a "
                    "finite nonnegative maximum"
                )
        generation = manifest.get("generation")
        if not isinstance(generation, dict):
            raise OracleValidationError(
                f"math oracle case {name} generation block disagrees"
            )
        for field in _MATH_GENERATION_FIELDS:
            if field not in generation:
                raise OracleValidationError(
                    f"math oracle case {name} generation lacks {field}"
                )
    except (KeyError, TypeError) as error:
        raise OracleValidationError(
            f"math oracle case {name} has an incomplete manifest: {error}"
        ) from error
    _validate_math_regeneration(name, directory, manifest)
    return OracleCase(name, directory, manifest, arrays)


def _validate_math_regeneration(name: str, directory: Path, manifest: dict) -> None:
    regeneration_path = directory.parent / "regeneration.json"
    if not regeneration_path.exists():
        return
    try:
        regeneration = json.loads(regeneration_path.read_text(encoding="utf-8"))
        if regeneration["schema"] != MATH_REGENERATION_SCHEMA:
            raise OracleValidationError(
                f"math oracle case {name} regeneration schema disagrees"
            )
        record = regeneration["cases"][name]
    except OracleValidationError:
        raise
    except (OSError, json.JSONDecodeError, KeyError) as error:
        raise OracleValidationError(
            f"math oracle case {name} has no valid active regeneration record: {error}"
        ) from error
    for key in ("model_sha256", "dtype", "atoms", "directed_edges", "values_sha256"):
        if record.get(key) != manifest[key]:
            raise OracleValidationError(
                f"regeneration {key} disagrees for math oracle case {name}"
            )
    if record.get("manifest_sha256") != _sha256_bytes(
        (directory / "manifest.json").read_bytes()
    ):
        raise OracleValidationError(
            f"regeneration manifest_sha256 disagrees for math oracle case {name}"
        )


def validate_math_oracle_corpus(corpus_root: str | Path) -> list[OracleCase]:
    """Load exactly the active record set, rejecting missing and orphan cases."""

    root = Path(corpus_root).expanduser().resolve()
    path = root / "regeneration.json"
    try:
        regeneration = json.loads(path.read_text(encoding="utf-8"))
        if regeneration["schema"] != MATH_REGENERATION_SCHEMA:
            raise OracleValidationError("invalid regeneration schema")
        records = regeneration["cases"]
    except OracleValidationError:
        raise
    except (OSError, json.JSONDecodeError, KeyError) as error:
        raise OracleValidationError(
            f"cannot load regeneration records: {error}"
        ) from error
    generation = regeneration.get("generation")
    if not isinstance(generation, dict):
        raise OracleValidationError("regeneration root generation block disagrees")
    for field in _MATH_GENERATION_FIELDS:
        if field not in generation:
            raise OracleValidationError(f"regeneration root generation lacks {field}")
    for field in ("generator_sha256", "harness_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(generation[field])):
            raise OracleValidationError(
                f"regeneration root generation {field} is not a sha256 digest"
            )
    if not isinstance(generation["upstream"], dict):
        raise OracleValidationError(
            "regeneration root generation upstream block disagrees"
        )
    directories = {
        directory.name
        for directory in root.iterdir()
        if directory.is_dir() and (directory / "manifest.json").is_file()
    }
    if set(records) != directories:
        missing = sorted(directories - set(records))
        orphaned = sorted(set(records) - directories)
        raise OracleValidationError(
            f"regeneration case set disagrees: missing={missing}, orphan={orphaned}"
        )
    return [load_math_oracle_case(name, corpus_root=root) for name in sorted(records)]
