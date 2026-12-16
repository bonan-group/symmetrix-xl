#!/usr/bin/env python3
"""Real-checkpoint lockstep qualification for the public pipeline sessions.

``qualify`` builds the canonical perturbed SrTiO3 workload, verifies the
released checkpoint identity, runs two public ``PipelineSession`` objects in
lockstep, and proves the final E/F/S, identical-source override, and
identical-source live-swap contracts.  ``memory`` repeats the same identity
comparison at the 5000-atom workload and records bounded process/device memory.

This driver emits correctness and memory evidence only.  It does not measure
launch performance, and every JSON document contains scalars and compact
metadata, never state arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_FIELD = (0.01, -0.02, 0.03)
CORRECTNESS_REPEAT = 4
MEMORY_REPEAT = 10
CUTOFF_A = 6.0
SKIN_A = 0.5
PRECISION = "float32"
SEED = 17
POSITION_NOISE_SIGMA_A = 0.01
ENERGY_TOLERANCE_EV_PER_ATOM = 1.0e-5
FORCE_TOLERANCE_EV_PER_A = 1.0e-4
STRESS_TOLERANCE_EV_PER_A3 = 1.0e-5
POLARIZATION_FD_STEP = 0.01
POLARIZATION_FD_TOLERANCE = 1.0e-5
MAX_MEMORY_GROWTH_BYTES = 512 * 1024 * 1024

TWO_LAYER_CHECKPOINTS = (
    "active_stream",
    "zbl",
    "r0_forward",
    "gemm_r0_forward",
    "m0_forward",
    "gemm_h1_forward",
    "r1_forward",
    "gemm_a1_forward",
    "m1_forward",
    "readout",
    "reverse_begin",
    "m1_reverse",
    "gemm_a1_reverse",
    "r1_reverse",
    "gemm_h1_reverse",
    "m0_reverse",
    "gemm_r0_reverse",
    "r0_reverse",
    "finalize",
)
MACEFIELD_CHECKPOINTS = (
    "active_stream",
    "zbl",
    "r0_forward",
    "gemm_r0_forward",
    "m0_forward",
    "gemm_h1_product_forward",
    "field_composition",
    "gemm_h1_linear_up_forward",
    "r1_forward",
    "gemm_a1_forward",
    "m1_forward",
    "readout_scalar_forward",
    "readout",
    "reverse_begin",
    "m1_reverse",
    "gemm_a1_reverse",
    "r1_reverse",
    "gemm_h1_linear_up_reverse",
    "readout_scalar_adjoint_injection",
    "field_reverse",
    "gemm_h1_product_reverse",
    "m0_reverse",
    "gemm_r0_reverse",
    "r0_reverse",
    "finalize",
)
MH1_FORWARD = (
    "begin",
    "embedding",
    "h0_up",
    "h0_route",
    "r0_forward",
    "h0_forward",
    "h1_up",
    "h1_probe",
    "r1_forward",
    "h1_forward",
    "readout",
    "energy_tail",
    "forward_complete",
)
MH1_REVERSE = (
    "reverse_begin",
    "h1_reverse",
    "m1_reverse",
    "r1_reverse",
    "fold",
    "h0_reverse",
    "m0_reverse",
    "r0_reverse",
    "zbl",
    "node_forces",
    "stress",
    "directed_forces",
    "finished",
)
MH1_CHECKPOINTS = MH1_FORWARD + MH1_REVERSE

EXPECTED_CHECKPOINTS = {
    "mh0": TWO_LAYER_CHECKPOINTS,
    "mh1": MH1_CHECKPOINTS,
    "macefield": MACEFIELD_CHECKPOINTS,
}

# Route-declared upper bounds.  A qualification report may not use a wider
# policy than the native route already declares for that backend.
SM120_FIELD_CAPS = {
    "directed_forces": (1.0e-5, 1.0),
    "h1_adj": (7.0e-6, 7.0),
    "atom_forces": (1.0e-5, 1.0e-4),
    "stress": (1.0e-5, 1.0e-4),
    "electric_field_adj": (1.0e-5, 1.0e-4),
    "field_adjoint_partial": (1.0e-4, 1.0e-3),
    "polarization": (2.0e-7, 1.0e-4),
}
SM120_DEFAULT_CAPS = {
    "atomic": (1.0e-9, 1.0e-9),
    "atomic_dependent": (1.0e-4, 1.0e-3),
}
# MH1 declares this policy for every atomic and atomic-dependent field; the
# tighter named Foundation caps above are not valid MH1 route contracts.
MH1_SM120_DEFAULT_CAPS = {
    "atomic": (1.0e-4, 1.0e-3),
    "atomic_dependent": (1.0e-4, 1.0e-3),
}


@dataclass(frozen=True)
class AssetSpec:
    """Identity and required scientific metadata for one released checkpoint."""

    family: str
    checkpoint_filename: str
    checkpoint_sha256: str
    export_filename: str | None
    export_sha256: str | None
    model_type: str
    head: str | None
    atomic_numbers: tuple[int, ...] | None
    has_zbl: bool
    radial_spline_points: int | None
    num_interactions: int
    field_contract: str | None


OFFICIAL_ASSETS = {
    "mh0": AssetSpec(
        family="mh0",
        checkpoint_filename="mace-omat-0-medium.model",
        checkpoint_sha256=(
            "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"
        ),
        export_filename="mace-mh0-original.json",
        export_sha256=(
            "efe09f4461ff3f10ec6b1280ad24671c345a0c0481d0262cf8bb53507436d90b"
        ),
        model_type="MACE",
        head=None,
        atomic_numbers=(8, 22, 38),
        has_zbl=True,
        radial_spline_points=None,
        num_interactions=2,
        field_contract=None,
    ),
    "mh1": AssetSpec(
        family="mh1",
        checkpoint_filename="mace-mh-1.model",
        checkpoint_sha256=(
            "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47"
        ),
        export_filename="mace-mh-1-omat_pbe-s1024.json",
        export_sha256=(
            "c16ee565271033ed7d78e38432c58dcdf690448a09d492293641a87693732ce6"
        ),
        model_type="MACE_Nonlinear",
        head="omat_pbe",
        atomic_numbers=tuple(range(1, 84)) + tuple(range(89, 95)),
        has_zbl=True,
        radial_spline_points=1024,
        num_interactions=2,
        field_contract=None,
    ),
    "macefield": AssetSpec(
        family="macefield",
        checkpoint_filename="MACEField-MH-0-omat-dielectric.model",
        checkpoint_sha256=(
            "f92e043aaf2cd8879919db8452503553fe7b608cb749d8d169dd96d4aa094aa2"
        ),
        export_filename=None,
        export_sha256=None,
        model_type="MACEField",
        head=None,
        atomic_numbers=None,
        has_zbl=True,
        radial_spline_points=None,
        num_interactions=2,
        field_contract="pre_linear_up",
    ),
}


# -- small validation helpers ---------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_mapping(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _require_list(value: Any, label: str) -> list:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a JSON array")
    return value


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a Boolean")
    return value


def _require_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _require_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _require_sha256(value: Any, label: str) -> str:
    text = _require_text(value, label)
    if len(text) != 64:
        raise ValueError(f"{label} must be a 64-character SHA-256")
    try:
        int(text, 16)
    except ValueError:
        raise ValueError(f"{label} must be a hexadecimal SHA-256") from None
    return text


_SCALAR_SEQUENCE_PATHS = frozenset(
    {
        "$.workload.electric_field_V_per_A",
        "$.spread.samples",
        "$.memory.native_workspace.reference.samples",
        "$.memory.native_workspace.development.samples",
        "$.memory.native_allocations.reference.warm",
        "$.memory.native_allocations.reference.after",
        "$.memory.native_allocations.development.warm",
        "$.memory.native_allocations.development.after",
    }
)


def _is_scalar_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _reject_array_payloads(value: Any, path: str = "$") -> None:
    """Reports are JSON-scalar documents; arrays are field-sized payloads.

    A flat numeric sequence is accepted only at the schema-specific paths that
    the report contract defines (a global field vector, observed spread
    samples, or measured native workspace/allocation samples).  Nested numeric
    sequences such as a flattened force matrix are always payloads, however
    short they are.
    """

    kind = type(value).__module__ + "." + type(value).__name__
    if kind.startswith("numpy.") or isinstance(value, (bytes, bytearray, memoryview)):
        raise ValueError(f"array payload at {path}: {type(value).__name__}")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"non-string report key at {path}")
            _reject_array_payloads(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        if value and all(_is_scalar_number(item) for item in value):
            if path not in _SCALAR_SEQUENCE_PATHS:
                raise ValueError(f"array payload at {path}: {len(value)} numbers")
            return
        for index, item in enumerate(value):
            _reject_array_payloads(item, f"{path}[{index}]")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -- released assets and field input ---------------------------------------


def validate_model_metadata(spec: AssetSpec, data: Any) -> dict:
    """Validate the scientific metadata of one normalized model payload."""

    data = _require_mapping(data, f"{spec.family} model data")
    if data.get("model_type") != spec.model_type:
        raise ValueError(
            f"{spec.family} model_type must be {spec.model_type}; got "
            f"{data.get('model_type')!r}"
        )
    if data.get("num_interactions") != spec.num_interactions:
        raise ValueError(
            f"{spec.family} requires two interactions; got "
            f"{data.get('num_interactions')!r}"
        )
    if spec.head is not None:
        if data.get("head") != spec.head:
            raise ValueError(
                f"{spec.family} head must be {spec.head}; got " f"{data.get('head')!r}"
            )
    if data.get("has_zbl") is not spec.has_zbl:
        raise ValueError(f"{spec.family} real checkpoint requires ZBL inclusion")
    if spec.atomic_numbers is not None:
        actual = tuple(data.get("atomic_numbers") or ())
        if actual != spec.atomic_numbers:
            raise ValueError(
                f"{spec.family} must contain its official "
                f"{len(spec.atomic_numbers)} elements"
            )
    if spec.radial_spline_points is not None:
        embedding = data.get("radial_embedding")
        actual = (
            embedding.get("num_spline_points") if isinstance(embedding, dict) else None
        )
        if actual != spec.radial_spline_points:
            raise ValueError(
                f"{spec.family} requires {spec.radial_spline_points} radial "
                "spline points"
            )
    if spec.field_contract == "pre_linear_up":
        if data.get("has_field_coupling") is not True:
            raise ValueError("MACEField requires declared field coupling")
        if data.get("h1_affine_mode") != "pre_linear_up":
            raise ValueError(
                "MACEField requires the field-coupled pre_linear_up contract"
            )
    return data


def validate_released_assets(
    spec: AssetSpec,
    checkpoint: str | Path,
    export: str | Path | None = None,
    *,
    model_data: Any = None,
) -> dict:
    """Refuse anything except the exact released source/export and metadata."""

    checkpoint = Path(checkpoint)
    if checkpoint.name != spec.checkpoint_filename:
        raise ValueError(
            f"{spec.family} checkpoint must be named {spec.checkpoint_filename}"
        )
    checkpoint_sha256 = _sha256_file(checkpoint)
    if checkpoint_sha256 != spec.checkpoint_sha256:
        raise ValueError(
            f"{spec.family} checkpoint SHA-256 mismatch: {checkpoint_sha256}"
        )
    if spec.export_sha256 is not None:
        if export is None:
            raise ValueError(f"{spec.family} requires its release export")
        export = Path(export)
        export_sha256 = _sha256_file(export)
        if export_sha256 != spec.export_sha256:
            raise ValueError(f"{spec.family} export SHA-256 mismatch: {export_sha256}")
        data = json.loads(export.read_text(encoding="utf-8"))
        export_record = {
            "filename": export.name,
            "sha256": export_sha256,
        }
    else:
        if export is not None:
            raise ValueError(
                f"{spec.family} native model input has no export; omit --export"
            )
        if model_data is None:
            raise ValueError(f"{spec.family} requires the normalized native model data")
        data = model_data
        export_sha256 = None
        export_record = None
    validate_model_metadata(spec, data)
    return {
        "family": spec.family,
        "origin": "released",
        "checkpoint": {
            "filename": checkpoint.name,
            "sha256": checkpoint_sha256,
        },
        "checkpoint_sha256": checkpoint_sha256,
        "export": export_record,
        "export_sha256": export_sha256,
        "model_type": spec.model_type,
        "head": spec.head,
        "num_interactions": spec.num_interactions,
        "has_zbl": spec.has_zbl,
        "atomic_numbers": (list(spec.atomic_numbers) if spec.atomic_numbers else None),
        "radial_spline_points": spec.radial_spline_points,
    }


def normalize_electric_field(family: str, values: Any) -> tuple[float, ...] | None:
    """Return the accepted global field vector, or ``None`` for field-free."""

    if family not in OFFICIAL_ASSETS:
        raise ValueError(f"unknown checkpoint family {family!r}")
    if family != "macefield":
        if values is not None:
            raise ValueError(
                "the mh0/mh1 routes are field-free and reject --electric-field"
            )
        return None
    if values is None:
        return DEFAULT_FIELD
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise TypeError("electric_field must be one global vector of shape (3,)")
    if len(values) != 3:
        raise ValueError("electric_field must be one global vector of shape (3,)")
    normalized: list[float] = []
    for component in values:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise TypeError("electric_field components must be finite numbers")
        number = float(component)
        if not math.isfinite(number):
            raise ValueError("electric_field must contain only finite values")
        normalized.append(number)
    return tuple(normalized)


# -- report validators -----------------------------------------------------


def _validate_assets_record(spec: AssetSpec, record: Any) -> None:
    record = _require_mapping(record, "assets")
    if record.get("origin") != "released":
        raise ValueError("assets.origin must be 'released'")
    checkpoint = _require_mapping(record.get("checkpoint"), "assets.checkpoint")
    if checkpoint.get("filename") != spec.checkpoint_filename:
        raise ValueError(
            f"assets.checkpoint.filename must be {spec.checkpoint_filename}"
        )
    if checkpoint.get("sha256") != spec.checkpoint_sha256:
        raise ValueError("assets.checkpoint SHA-256 does not match the release")
    if spec.export_sha256 is not None:
        export = _require_mapping(record.get("export"), "assets.export")
        if export.get("filename") != spec.export_filename:
            raise ValueError(f"assets.export.filename must be {spec.export_filename}")
        if export.get("sha256") != spec.export_sha256:
            raise ValueError("assets.export SHA-256 does not match the release")
    else:
        if record.get("export") is not None:
            raise ValueError(
                "the MACEField native model input has no export; assets.export "
                "must be null"
            )
        derived = _require_mapping(
            record.get("derived_export"), "assets.derived_export"
        )
        if derived.get("source") != "native-checkpoint":
            raise ValueError("assets.derived_export.source must be native-checkpoint")
    if record.get("model_type") != spec.model_type:
        raise ValueError(f"assets.model_type must be {spec.model_type}")
    if record.get("num_interactions") != spec.num_interactions:
        raise ValueError("assets.num_interactions must be two")
    if record.get("has_zbl") is not True:
        raise ValueError("assets.has_zbl must be true")
    if spec.head is not None and record.get("head") != spec.head:
        raise ValueError(f"assets.head must be {spec.head}")
    if spec.atomic_numbers is not None:
        if record.get("atomic_numbers_count") != len(spec.atomic_numbers):
            raise ValueError(
                f"assets.atomic_numbers_count must be {len(spec.atomic_numbers)}"
            )
    if spec.radial_spline_points is not None:
        if record.get("radial_spline_points") != spec.radial_spline_points:
            raise ValueError(
                f"assets.radial_spline_points must be " f"{spec.radial_spline_points}"
            )
    if spec.field_contract == "pre_linear_up":
        if record.get("has_field_coupling") is not True:
            raise ValueError("MACEField assets must declare field coupling")
        if record.get("h1_affine_mode") != "pre_linear_up":
            raise ValueError("MACEField assets must use the pre_linear_up contract")


def _validate_workload(workload: Any, family: str, repeat: int) -> None:
    workload = _require_mapping(workload, "workload")
    if workload.get("structure") != "perturbed-cubic-SrTiO3":
        raise ValueError("workload.structure must be perturbed-cubic-SrTiO3")
    if workload.get("repeat") != repeat:
        raise ValueError(f"workload.repeat must be {repeat}")
    expected_atoms = 5 * repeat**3
    if workload.get("atoms") != expected_atoms:
        raise ValueError(f"workload.atoms must be {expected_atoms} for repeat {repeat}")
    if workload.get("seed") != SEED:
        raise ValueError(f"workload.seed must be {SEED}")
    if (
        _require_finite(
            workload.get("position_noise_sigma_A"), "workload.position_noise_sigma_A"
        )
        != POSITION_NOISE_SIGMA_A
    ):
        raise ValueError("workload.position_noise_sigma_A must be 0.01")
    if _require_finite(workload.get("cutoff_A"), "workload.cutoff_A") != CUTOFF_A:
        raise ValueError("workload.cutoff_A must be 6.0")
    if _require_finite(workload.get("skin_A"), "workload.skin_A") != SKIN_A:
        raise ValueError("workload.skin_A must be 0.5")
    if (
        _require_finite(
            workload.get("effective_cutoff_A"), "workload.effective_cutoff_A"
        )
        != CUTOFF_A + SKIN_A
    ):
        raise ValueError(
            "workload.effective_cutoff_A must be the effective cutoff "
            "(cutoff plus skin)"
        )
    if workload.get("precision") != PRECISION:
        raise ValueError("workload.precision must be float32")
    if workload.get("properties") != ["energy", "forces", "stress"]:
        raise ValueError("workload.properties must be energy/forces/stress")
    active = _require_int(workload.get("active_edges"), "workload.active_edges")
    candidate = _require_int(
        workload.get("candidate_edges"), "workload.candidate_edges"
    )
    if active <= 0:
        raise ValueError("workload.active_edges must be positive")
    if candidate <= active:
        raise ValueError(
            "workload.candidate_edges must exceed active_edges for the 0.5 A "
            "candidate skin"
        )
    field = normalize_electric_field(family, workload.get("electric_field_V_per_A"))
    if family == "macefield":
        if workload.get("electric_field_V_per_A") is None:
            raise ValueError(
                "MACEField workload must record its electric_field_V_per_A"
            )
        if field != DEFAULT_FIELD:
            # The approved acceptance workload defaults to this vector; a
            # caller override is reported explicitly by the driver and must
            # still match the recorded vector.
            recorded = workload.get("electric_field_V_per_A")
            if tuple(float(item) for item in recorded) != field:
                raise ValueError("workload electric_field does not match its record")


def _policy_cap(name: str, determinism: str, family: str) -> tuple[float, float]:
    if family == "mh1":
        return MH1_SM120_DEFAULT_CAPS.get(determinism, (0.0, 0.0))
    if name in SM120_FIELD_CAPS:
        return SM120_FIELD_CAPS[name]
    return SM120_DEFAULT_CAPS.get(determinism, (0.0, 0.0))


def _validate_policy_entry(name: str, entry: Any, target: str, family: str) -> None:
    entry = _require_mapping(entry, f"policy field {name}")
    variants = entry.get("variants")
    if variants is not None:
        variants = _require_list(variants, f"policy field {name} variants")
        if len(variants) < 2:
            raise ValueError(f"policy field {name} variants must contain alternatives")
        for variant in variants:
            _validate_policy_entry(name, variant, target, family)
        return
    determinism = entry.get("determinism")
    if determinism not in ("deterministic", "atomic", "atomic_dependent"):
        raise ValueError(f"policy field {name} determinism is invalid")
    source = entry.get("policy_source")
    if source not in ("declared", "scalar", "override", "exact"):
        raise ValueError(f"policy field {name} requires a valid policy_source")
    atol = _require_finite(entry.get("atol"), f"policy field {name} atol")
    rtol = _require_finite(entry.get("rtol"), f"policy field {name} rtol")
    if atol < 0.0 or rtol < 0.0:
        raise ValueError(f"policy field {name} tolerances must be nonnegative")
    bitwise = _require_bool(entry.get("bitwise"), f"policy field {name} bitwise")
    exact = _require_bool(entry.get("exact"), f"policy field {name} exact")
    max_abs = _require_finite(
        entry.get("max_abs_error"), f"policy field {name} max_abs_error"
    )
    max_rel = _require_finite(
        entry.get("max_rel_error"), f"policy field {name} max_rel_error"
    )
    reference = _require_finite(
        entry.get("max_abs_reference"), f"policy field {name} max_abs_reference"
    )
    if max_abs < 0.0 or max_rel < 0.0 or reference < 0.0:
        raise ValueError(f"policy field {name} errors must be nonnegative")
    if target == "host":
        if atol != 0.0 or rtol != 0.0 or not bitwise:
            raise ValueError(f"host policy for {name} must be bitwise (zero atol/rtol)")
        if max_abs != 0.0 or max_rel != 0.0:
            raise ValueError(f"host policy for {name} must have zero error")
    else:
        if determinism == "deterministic":
            if atol != 0.0 or rtol != 0.0 or not bitwise:
                raise ValueError(f"deterministic SM120 field {name} must stay bitwise")
        else:
            if atol == 0.0 and rtol == 0.0:
                raise ValueError(
                    f"SM120 {determinism} field {name} cannot be bitwise-only"
                )
            if bitwise:
                raise ValueError(
                    f"SM120 {determinism} field {name} cannot be bitwise-only"
                )
            if source != "declared":
                raise ValueError(
                    f"SM120 atomic field {name} requires a declared policy"
                )
            cap_atol, cap_rtol = _policy_cap(name, determinism, family)
            if atol > cap_atol or rtol > cap_rtol:
                raise ValueError(
                    f"policy for {name} widens the route tolerance "
                    f"(atol {atol} > {cap_atol} or rtol {rtol} > {cap_rtol})"
                )
    if max_abs > atol + rtol * reference + 1.0e-15:
        raise ValueError(f"policy field {name} error exceeds its tolerance")
    if atol == 0.0 and max_rel > rtol + 1.0e-15:
        raise ValueError(f"policy field {name} relative error exceeds its tolerance")
    if _require_bool(entry.get("policy_failed"), f"policy field {name} policy_failed"):
        raise ValueError(f"policy field {name} reports a policy failure")
    drift = _require_bool(
        entry.get("bitwise_drift"), f"policy field {name} bitwise_drift"
    )
    if determinism == "deterministic" and drift:
        raise ValueError(f"deterministic field {name} reports bitwise drift")
    if exact and not bitwise:
        raise ValueError(f"exact field {name} must be bitwise")


def _validate_policy(policy: Any, target: str, steps: list, family: str) -> None:
    policy = _require_mapping(policy, "policy")
    if policy.get("source") != "route-declared":
        raise ValueError("policy.source must be route-declared")
    if policy.get("never_widened") is not True:
        raise ValueError("policy.never_widened must be true")
    scalar = _require_finite(policy.get("scalar_tolerance"), "policy.scalar_tolerance")
    scalar_rtol = _require_finite(policy.get("scalar_rtol"), "policy.scalar_rtol")
    if scalar != 0.0 or scalar_rtol != 0.0:
        raise ValueError("policy scalar fallback must be zero")
    entries = _require_mapping(policy.get("fields"), "policy.fields")
    if not entries:
        raise ValueError("policy.fields must not be empty")
    for name, entry in entries.items():
        _validate_policy_entry(str(name), entry, target, family)
    for step in steps:
        fields = _require_mapping(step.get("fields"), "step.fields")
        for name, entry in fields.items():
            if name not in entries:
                raise ValueError(f"missing {target} policy for step field {name}")
            policy_entry = entries[name]
            _validate_policy_entry(str(name), entry, target, family)
            if "variants" in policy_entry:
                continue
            for key in ("policy_source", "atol", "rtol", "bitwise", "exact"):
                if entry.get(key) != policy_entry.get(key):
                    raise ValueError(
                        f"step policy for {name} disagrees with policy.fields"
                    )


def _validate_checkpoints(checkpoints: Any, expected: tuple[str, ...]) -> list:
    checkpoints = _require_list(checkpoints, "checkpoints")
    for name in checkpoints:
        _require_text(name, "checkpoint name")
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("checkpoint coverage contains duplicate names")
    if tuple(checkpoints) != expected:
        raise ValueError(
            "checkpoint coverage/order does not match the route registry; "
            f"expected {', '.join(expected)}"
        )
    return checkpoints


def _validate_steps(
    steps: Any,
    checkpoints: list,
    family: str,
    target: str,
) -> None:
    steps = _require_list(steps, "steps")
    if len(steps) != len(checkpoints):
        raise ValueError(
            "checkpoint coverage requires one step per expected checkpoint"
        )
    for index, step in enumerate(steps):
        step = _require_mapping(step, f"steps[{index}]")
        if step.get("checkpoint") != checkpoints[index]:
            raise ValueError("steps do not follow checkpoint order")
        if step.get("ok") is not True or step.get("comparison_ok") is not True:
            raise ValueError(f"step {checkpoints[index]} did not pass")
        if step.get("failing_fields") != []:
            raise ValueError(f"step {checkpoints[index]} has failing fields")
        if step.get("structural_errors") != []:
            raise ValueError(f"step {checkpoints[index]} has structural errors")
        mutations = _require_mapping(
            step.get("mutations"), f"step {checkpoints[index]} mutations"
        )
        if mutations.get("reference") != [] or mutations.get("development") != []:
            raise ValueError(f"step {checkpoints[index]} reports mutations")
        fields = _require_mapping(step.get("fields"), "step.fields")
        empty_initial_state = family == "mh1" and index == 0
        if not fields and not empty_initial_state:
            raise ValueError(f"step {checkpoints[index]} has no compared fields")
    if family == "macefield":
        final_fields = steps[-1]["fields"]
        for name in (
            "electric_field_adj",
            "polarization",
            "field_adjoint_partial",
        ):
            if name not in final_fields:
                raise ValueError(f"MACEField final checkpoint is missing {name}")


def _validate_provenance(report: dict, checkpoints: list) -> None:
    override = _require_mapping(report.get("override"), "override")
    _require_text(override.get("stage"), "override.stage")
    source = _require_sha256(override.get("source_sha256"), "override.source_sha256")
    admitted = _require_sha256(
        override.get("admitted_source_sha256"), "override.admitted_source_sha256"
    )
    if override.get("identical_to_admitted") is not True or source != admitted:
        raise ValueError(
            "override must be compiled from the byte-identical admitted source"
        )
    if override.get("checkpoints") != checkpoints or override.get("ok") is not True:
        raise ValueError("override did not pass the complete checkpoint coverage")

    swap = _require_mapping(report.get("live_swap"), "live_swap")
    _require_text(swap.get("stage"), "live_swap.stage")
    swap_source = _require_sha256(swap.get("source_sha256"), "live_swap.source_sha256")
    swap_admitted = _require_sha256(
        swap.get("admitted_source_sha256"), "live_swap.admitted_source_sha256"
    )
    if swap.get("identical_to_admitted") is not True or swap_source != swap_admitted:
        raise ValueError("live swap must use the byte-identical admitted source")
    before = _require_int(swap.get("generation_before"), "live_swap.generation_before")
    after = _require_int(swap.get("generation_after"), "live_swap.generation_after")
    if after <= before:
        raise ValueError("live swap generation must increment")
    if swap.get("position_preserved") is not True or swap.get(
        "position_before"
    ) != swap.get("position_after"):
        raise ValueError("live swap must preserve the cursor position")
    if swap.get("checkpoints") != checkpoints or swap.get("ok") is not True:
        raise ValueError("live swap did not pass the complete checkpoint coverage")


def _validate_final(final: Any, checkpoints: list) -> None:
    final = _require_mapping(final, "final")
    if final.get("checkpoint") != checkpoints[-1]:
        raise ValueError("final.checkpoint must be the last checkpoint")
    if final.get("ok") is not True:
        raise ValueError("final E/F/S verdict must pass")
    _require_finite(final.get("energy_eV"), "final.energy_eV")
    _require_finite(final.get("reference_energy_eV"), "final.reference_energy_eV")
    energy_error = _require_finite(
        final.get("energy_error_eV_per_atom"), "final.energy_error_eV_per_atom"
    )
    force_error = _require_finite(
        final.get("max_force_component_error_eV_per_A"),
        "final.max_force_component_error_eV_per_A",
    )
    stress_error = _require_finite(
        final.get("max_stress_component_error_eV_per_A3"),
        "final.max_stress_component_error_eV_per_A3",
    )
    thresholds = {
        "energy_threshold_eV_per_atom": ENERGY_TOLERANCE_EV_PER_ATOM,
        "force_threshold_eV_per_A": FORCE_TOLERANCE_EV_PER_A,
        "stress_threshold_eV_per_A3": STRESS_TOLERANCE_EV_PER_A3,
    }
    for key, expected in thresholds.items():
        actual = _require_finite(final.get(key), f"final.{key}")
        if actual != expected:
            raise ValueError(f"final.{key} threshold was widened")
    if energy_error > ENERGY_TOLERANCE_EV_PER_ATOM:
        raise ValueError("final energy error exceeds the whole-module threshold")
    if force_error >= FORCE_TOLERANCE_EV_PER_A:
        raise ValueError("final force error exceeds the whole-module threshold")
    if stress_error > STRESS_TOLERANCE_EV_PER_A3:
        raise ValueError("final stress error exceeds the whole-module threshold")


def _validate_spread(spread: Any, target: str) -> None:
    if target == "host":
        if spread is not None:
            raise ValueError("host qualification must not claim a GPU spread")
        return
    spread = _require_mapping(spread, "spread")
    repeat = _require_int(spread.get("repeat"), "spread.repeat")
    if repeat < 2:
        raise ValueError("spread.repeat must cover at least two reference runs")
    if spread.get("policy_source") != "declared":
        raise ValueError("spread.policy_source must be declared")
    samples = _require_list(spread.get("samples"), "spread.samples")
    if len(samples) < 2:
        raise ValueError("spread.samples must contain the observed runs")
    if repeat != len(samples):
        raise ValueError("spread.repeat must equal the number of samples")
    observed = []
    for index, sample in enumerate(samples):
        observed.append(_require_finite(sample, f"spread.samples[{index}]"))
        if observed[-1] < 0.0:
            raise ValueError("spread samples must be nonnegative")
    maximum = _require_finite(spread.get("max_abs_error"), "spread.max_abs_error")
    if maximum != max(observed):
        raise ValueError("spread.max_abs_error disagrees with the samples")
    _require_finite(spread.get("max_rel_error"), "spread.max_rel_error")
    if spread.get("within_policy") is not True:
        raise ValueError("spread must remain within the declared policy")


def _validate_fallback(fallback: Any) -> None:
    fallback = _require_mapping(fallback, "fallback")
    count = _require_int(fallback.get("count"), "fallback.count")
    if count != 0 or fallback.get("reason") is not None:
        raise ValueError("fallback must be zero with no route reason")


def _validate_macefield(section: Any, family: str) -> None:
    if family != "macefield":
        if section is not None:
            raise ValueError("only MACEField reports field-adjoint evidence")
        return
    section = _require_mapping(section, "macefield")
    for key in (
        "electric_field_adj",
        "polarization",
        "finite_difference",
        "reset",
    ):
        if key not in section:
            raise ValueError(f"macefield.{key} is required")
    for key in ("electric_field_adj", "polarization"):
        result = _require_mapping(section[key], f"macefield.{key}")
        error = _require_finite(
            result.get("max_abs_error"), f"macefield.{key}.max_abs_error"
        )
        tolerance = _require_finite(
            result.get("tolerance"), f"macefield.{key}.tolerance"
        )
        if tolerance <= 0.0 or result.get("ok") is not True or error > tolerance:
            raise ValueError(f"macefield.{key} did not pass")
    finite = _require_mapping(
        section["finite_difference"], "macefield.finite_difference"
    )
    step = _require_finite(
        finite.get("step_V_per_A"), "macefield.finite_difference.step_V_per_A"
    )
    if step != POLARIZATION_FD_STEP:
        raise ValueError("macefield finite-difference step must be 0.01")
    tolerance = _require_finite(
        finite.get("tolerance"), "macefield.finite_difference.tolerance"
    )
    if tolerance != POLARIZATION_FD_TOLERANCE:
        raise ValueError("macefield finite-difference tolerance must remain 1e-5")
    error = _require_finite(
        finite.get("max_abs_error"),
        "macefield.finite_difference.max_abs_error",
    )
    if finite.get("ok") is not True or error > tolerance:
        raise ValueError("macefield finite_difference did not pass")
    reset = _require_mapping(section["reset"], "macefield.reset")
    if reset.get("adjoint_cleared") is not True or reset.get("repeat_ok") is not True:
        raise ValueError("macefield reset must clear the adjoint and repeat")


def validate_correctness_report(document: Any) -> None:
    """Raise ValueError unless a correctness report proves the full contract."""

    _reject_array_payloads(document)
    document = _require_mapping(document, "correctness report")
    if document.get("schema") != "symmetrix.pipeline-lockstep-correctness/1":
        raise ValueError("unknown correctness report schema")
    family = document.get("family")
    if family not in OFFICIAL_ASSETS:
        raise ValueError(f"unknown checkpoint family {family!r}")
    target = document.get("target")
    if target not in ("host", "sm_120", "gfx1151"):
        raise ValueError("target must be host, sm_120, or gfx1151")
    if document.get("precision") != PRECISION:
        raise ValueError("report precision must be float32")
    spec = OFFICIAL_ASSETS[family]
    _validate_assets_record(spec, document.get("assets"))
    _validate_workload(document.get("workload"), family, CORRECTNESS_REPEAT)
    checkpoints = _validate_checkpoints(
        document.get("checkpoints"), EXPECTED_CHECKPOINTS[family]
    )
    steps = document.get("steps")
    _validate_steps(steps, checkpoints, family, target)
    _validate_policy(document.get("policy"), target, steps, family)
    _validate_provenance(document, checkpoints)
    _validate_final(document.get("final"), checkpoints)
    _validate_spread(document.get("spread"), target)
    _validate_fallback(document.get("fallback"))
    _validate_macefield(document.get("macefield"), family)


def _memory_observations(
    section: Any, label: str, target: str
) -> tuple[int, int | None]:
    section = _require_mapping(section, label)
    process = _require_int(
        section.get("process_rss_bytes"), f"{label}.process_rss_bytes"
    )
    if process <= 0:
        raise ValueError(f"{label}.process_rss_bytes must be positive")
    device = section.get("device_memory_bytes")
    if target == "sm_120":
        device = _require_int(device, f"{label}.device_memory_bytes")
        if device <= 0:
            raise ValueError(f"{label}.device_memory_bytes must be positive")
    elif device is not None:
        raise ValueError(f"{label}.device_memory_bytes must be null on host")
    return process, device


def _require_int_list(value: Any, label: str) -> list[int]:
    items = _require_list(value, label)
    return [_require_int(item, f"{label}[{index}]") for index, item in enumerate(items)]


def _validate_device_measurement(memory: dict, target: str) -> None:
    measurement = memory.get("device_measurement")
    if target != "sm_120":
        if measurement is not None:
            raise ValueError("host memory reports must not claim a device measurement")
        return
    measurement = _require_mapping(measurement, "memory.device_measurement")
    if measurement.get("scope") != "global-device":
        raise ValueError("device_measurement.scope must be global-device")
    if measurement.get("exclusive") is not True:
        raise ValueError("device measurement requires an exclusive GPU")
    if measurement.get("competing_processes") != 0:
        raise ValueError("device measurement reports competing compute processes")
    _require_text(measurement.get("limitation"), "device_measurement.limitation")


def _validate_native_workspace(memory: dict) -> None:
    workspace = _require_mapping(
        memory.get("native_workspace"), "memory.native_workspace"
    )
    for side in ("reference", "development"):
        record = _require_mapping(
            workspace.get(side), f"memory.native_workspace.{side}"
        )
        warm = _require_int(record.get("warm"), f"memory.native_workspace.{side}.warm")
        after = _require_int(
            record.get("after"), f"memory.native_workspace.{side}.after"
        )
        if warm <= 0 or after <= 0:
            raise ValueError("native workspace_bytes must be positive")
        samples = _require_int_list(
            record.get("samples"), f"memory.native_workspace.{side}.samples"
        )
        if not samples:
            raise ValueError("native workspace samples must not be empty")
        if samples[0] != warm or samples[-1] != after:
            raise ValueError("native workspace samples disagree with warm/after")
        stable = _require_bool(
            record.get("stable"), f"memory.native_workspace.{side}.stable"
        )
        if stable != (len(set(samples)) == 1):
            raise ValueError("native workspace stability verdict is inconsistent")
        if not stable or after != warm:
            raise ValueError(f"native workspace_bytes for {side} grew across repeats")


def _validate_native_allocations(memory: dict, family: str) -> None:
    allocations = memory.get("native_allocations")
    if family != "mh1":
        if allocations is not None:
            raise ValueError("only the MH1 route reports native allocation generations")
        return
    allocations = _require_mapping(allocations, "memory.native_allocations")
    for side in ("reference", "development"):
        record = _require_mapping(
            allocations.get(side), f"memory.native_allocations.{side}"
        )
        warm = _require_int_list(
            record.get("warm"), f"memory.native_allocations.{side}.warm"
        )
        after = _require_int_list(
            record.get("after"), f"memory.native_allocations.{side}.after"
        )
        if not warm or not after:
            raise ValueError("native allocation generations must not be empty")
        stable = _require_bool(
            record.get("stable"), f"memory.native_allocations.{side}.stable"
        )
        if warm != after or not stable:
            raise ValueError(
                f"native allocation generations for {side} changed across repeats"
            )


def validate_memory_report(document: Any) -> None:
    """Raise ValueError unless a memory report proves bounded repeat-10 work."""

    _reject_array_payloads(document)
    document = _require_mapping(document, "memory report")
    if document.get("schema") != "symmetrix.pipeline-lockstep-memory/1":
        raise ValueError("unknown memory report schema")
    family = document.get("family")
    if family not in OFFICIAL_ASSETS:
        raise ValueError(f"unknown checkpoint family {family!r}")
    target = document.get("target")
    if target not in ("host", "sm_120"):
        raise ValueError("target must be host or sm_120")
    if document.get("precision") != PRECISION:
        raise ValueError("report precision must be float32")
    _validate_assets_record(OFFICIAL_ASSETS[family], document.get("assets"))
    _validate_workload(document.get("workload"), family, MEMORY_REPEAT)
    checkpoints = _validate_checkpoints(
        document.get("checkpoints"), EXPECTED_CHECKPOINTS[family]
    )
    _validate_policy(document.get("policy"), target, [], family)
    if document.get("repeat") != MEMORY_REPEAT:
        raise ValueError("memory report repeat must be 10")
    runs = _require_list(document.get("runs"), "runs")
    if len(runs) != MEMORY_REPEAT:
        raise ValueError("memory report requires ten repeat-10 identity runs")
    for index, run in enumerate(runs, start=1):
        run = _require_mapping(run, f"runs[{index}]")
        if run.get("repeat") != index:
            raise ValueError("memory runs must be numbered 1 through 10")
        if (
            run.get("ok") is not True
            or run.get("position") != checkpoints[-1]
            or run.get("checkpoint_count") != len(checkpoints)
        ):
            raise ValueError(f"repeat-10 run {index} did not finish all checkpoints")
    _validate_spread(document.get("spread"), target)
    memory = _require_mapping(document.get("memory"), "memory")
    warm_rss, warm_device = _memory_observations(
        memory.get("after_warm"), "memory.after_warm", target
    )
    after_rss, after_device = _memory_observations(
        memory.get("after_checkpoints"), "memory.after_checkpoints", target
    )
    growth = _require_int(memory.get("growth_bytes"), "memory.growth_bytes")
    if growth != after_rss - warm_rss:
        raise ValueError("memory.growth_bytes disagrees with the observations")
    device_growth = memory.get("device_growth_bytes")
    if target == "host":
        if device_growth is not None:
            raise ValueError("host memory reports must have null device growth")
    else:
        if isinstance(device_growth, bool) or not isinstance(device_growth, int):
            raise ValueError("memory.device_growth_bytes must be an integer")
        if warm_device is None or after_device is None:
            raise ValueError("SM120 memory observations require device bytes")
        if device_growth != after_device - warm_device:
            raise ValueError(
                "memory.device_growth_bytes disagrees with the observations"
            )
    max_growth = _require_int(memory.get("max_growth_bytes"), "memory.max_growth_bytes")
    if max_growth != MAX_MEMORY_GROWTH_BYTES:
        raise ValueError("memory.max_growth_bytes must remain the reviewed budget")
    if growth > max_growth or (
        device_growth is not None and device_growth > max_growth
    ):
        raise ValueError("memory growth is not bounded by the declared budget")
    if memory.get("bounded") is not True:
        raise ValueError("memory growth is not bounded by the declared budget")
    _validate_device_measurement(memory, target)
    _validate_native_workspace(memory)
    _validate_native_allocations(memory, family)
    _require_text(memory.get("evidence_limits"), "memory.evidence_limits")
    if memory.get("live_states") != 2:
        raise ValueError("memory must retain exactly two live states")
    count = _require_int(
        memory.get("per_stage_array_count"), "memory.per_stage_array_count"
    )
    if count != 0:
        raise ValueError("per-stage array count must be zero")
    retained = _require_bool(
        memory.get("per_stage_arrays_retained"),
        "memory.per_stage_arrays_retained",
    )
    if retained != (count != 0):
        raise ValueError("per-stage retention verdict is inconsistent")
    if memory.get("retention_verdict") != "bounded":
        raise ValueError("memory retention verdict must be bounded")
    _validate_fallback(document.get("fallback"))


# -- workload and execution ------------------------------------------------


def build_workload(repeat: int):
    """Reuse the canonical perturbed cubic SrTiO3 construction."""

    from single_layer_staged_benchmark import official_cell

    atoms, _ = official_cell(repeat=repeat, seed=SEED)
    if len(atoms) != 5 * repeat**3:
        raise RuntimeError("the canonical SrTiO3 workload has an unexpected size")
    return atoms


def _configure_process(args) -> None:
    cache_root = Path(args.cache_root).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    # The CLI cache root is owner-private override storage that belongs to
    # ``Pipeline``.  Never redirect the process-wide production Execution JIT
    # cache at it: production artifacts would then land in the override root.
    if args.target == "host":
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "KOKKOS_NUM_THREADS",
        ):
            os.environ[name] = "1"


def _pipeline_class():
    from symmetrix.pipeline import Pipeline

    return Pipeline


def _lockstep_class():
    from symmetrix.pipeline_compare import LockstepComparison

    return LockstepComparison


def _calculator_class():
    from symmetrix import Symmetrix

    return Symmetrix


def _native_backend() -> str:
    from symmetrix import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    space = str(native._kokkos_default_execution_space())
    if space == "Cuda":
        return "sm_120"
    if space in ("Hip", "HIP"):
        return str(native._backend_build_info()["architecture"])
    return "host"


def _extract_macefield_model(checkpoint: Path, cache_root: Path) -> tuple[Path, dict]:
    from symmetrix.extract_mace_data import extract_mace_data

    data = extract_mace_data(str(checkpoint), species=[8, 22, 38])
    directory = cache_root / "derived"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / "MACEField-MH-0-omat-dielectric.json"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    return path, data


def _prepare_model_path(args, spec: AssetSpec) -> tuple[Path, dict]:
    checkpoint = Path(args.checkpoint).expanduser()
    if args.family == "macefield":
        return _extract_macefield_model(checkpoint, Path(args.cache_root))
    export = Path(args.export).expanduser()
    return export, json.loads(export.read_text(encoding="utf-8"))


def _production_source(session, stage: str) -> str | None:
    try:
        info = session.artifact_info(stage)
    except ValueError:
        return None
    path = Path(info.get("path", ""))
    for filename in ("plugin.cpp", "module.cu", "module.hip"):
        source = path.parent / filename
        if source.is_file():
            return source.read_text(encoding="utf-8")
    return None


def _select_stage_and_source(session) -> tuple[str, str]:
    summary = session.state_summary()
    coverage = summary.get("generation", {}).get("coverage", {})
    for stage in coverage:
        source = _production_source(session, stage)
        if source is not None:
            return stage, source
    raise RuntimeError("no production stage source is available for override/swap")


def _lockstep(reference, development) -> dict:
    with _lockstep_class()(reference, development) as run:
        return run.run().to_dict()


def _float_array(session, name: str):
    import numpy as np

    return np.asarray(session.state_array(name), dtype=np.float64)


def _normalize_forces(values, atoms: int):
    """Return forces in the canonical ``(N, 3)`` layout."""

    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if array.shape == (atoms, 3):
        return np.array(array, copy=True)
    if array.shape == (atoms * 3,):
        return np.array(array, copy=True).reshape(atoms, 3)
    raise ValueError(
        f"forces must be shaped ({atoms}, 3) or ({atoms * 3},); got {array.shape}"
    )


def _normalize_stress(values):
    """Return stress in the canonical full ``(3, 3)`` layout."""

    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if array.shape == (3, 3):
        return np.array(array, copy=True)
    if array.shape == (9,):
        return np.array(array, copy=True).reshape(3, 3)
    if array.shape == (6,):
        from ase.stress import voigt_6_to_full_3x3_stress

        return np.asarray(voigt_6_to_full_3x3_stress(array), dtype=np.float64)
    raise ValueError(
        f"stress must be shaped (3, 3), (9,), or a Voigt (6,); got {array.shape}"
    )


def _voigt_stress_to_full(values):
    """Convert an ASE Voigt-6 stress to the full symmetric 3x3 tensor."""

    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if array.shape == (6,):
        from ase.stress import voigt_6_to_full_3x3_stress

        return np.asarray(voigt_6_to_full_3x3_stress(array), dtype=np.float64)
    if array.shape == (3, 3):
        return np.array(array, copy=True)
    if array.shape == (9,):
        return np.array(array, copy=True).reshape(3, 3)
    raise ValueError(
        f"whole-module stress must be Voigt (6,) or full; got {array.shape}"
    )


def _final_numeric(session, family: str, volume: float, atoms: int) -> dict:
    import numpy as np

    summary = session.state_summary()
    valid = summary["valid_fields"]
    energy = float(np.sum(_float_array(session, "node_energies")))
    forces_name = "atom_forces" if "atom_forces" in valid else "node_forces"
    record = {
        "energy_eV": energy,
        "forces": _normalize_forces(_float_array(session, forces_name), atoms),
        "stress": _normalize_stress(_float_array(session, "stress")),
        "volume": volume,
    }
    if family == "macefield":
        record["polarization"] = _float_array(session, "polarization").reshape(-1)
        record["electric_field_adj"] = _float_array(
            session, "electric_field_adj"
        ).reshape(-1)
    return record


def _whole_model_results(
    model_path: Path,
    atoms,
    family: str,
    field: tuple[float, ...] | None,
):
    kwargs = {
        "dtype": PRECISION,
        "streamed_edges": "direct",
        "execution_profile": "capacity",
        "neighbor_skin": SKIN_A,
    }
    if family == "mh1":
        kwargs["execution_pipeline"] = "whole-module"
    calculator = _calculator_class()(str(model_path), **kwargs)
    if field is not None:
        import numpy as np

        atoms.info["electric_field"] = np.asarray(field, dtype=np.float64)
    properties = ["energy", "forces", "stress"]
    if family == "macefield":
        properties.append("polarization")
    calculator.calculate(atoms, properties=properties)
    import numpy as np

    results = {
        "energy": float(calculator.results["energy"]),
        "forces": _normalize_forces(calculator.results["forces"], len(atoms)),
        "stress": _voigt_stress_to_full(calculator.results["stress"]),
    }
    if family == "macefield":
        results["polarization"] = np.asarray(
            calculator.results["polarization"], dtype=np.float64
        ).reshape(-1)
        results["electric_field_adj"] = -results["polarization"] * float(
            atoms.get_volume()
        )
    return calculator, results


def _finite_difference_polarization(calculator, atoms, field, volume: float):
    import numpy as np

    polarization = []
    for axis in range(3):
        energies = []
        for sign in (1.0, -1.0):
            shifted = np.asarray(field, dtype=np.float64).copy()
            shifted[axis] += sign * POLARIZATION_FD_STEP
            atoms.info["electric_field"] = shifted
            calculator.calculate(atoms, properties=["energy"])
            energies.append(float(calculator.results["energy"]))
        polarization.append(
            -(energies[0] - energies[1]) / (2.0 * POLARIZATION_FD_STEP * volume)
        )
    atoms.info["electric_field"] = np.asarray(field, dtype=np.float64)
    return np.asarray(polarization, dtype=np.float64)


def _difference_metrics(reference: dict, candidate: dict, atoms: int) -> dict:
    import numpy as np

    return {
        "energy_error_eV_per_atom": abs(candidate["energy_eV"] - reference["energy"])
        / atoms,
        "force_error_eV_per_A": float(
            np.max(np.abs(candidate["forces"] - reference["forces"]))
        ),
        "stress_error_eV_per_A3": float(
            np.max(np.abs(candidate["stress"] - reference["stress"]))
        ),
    }


def _final_record(numeric: dict, whole: dict, atoms: int, checkpoint: str) -> dict:
    metrics = _difference_metrics(whole, numeric, atoms)
    return {
        "checkpoint": checkpoint,
        "ok": (
            metrics["energy_error_eV_per_atom"] <= ENERGY_TOLERANCE_EV_PER_ATOM
            and metrics["force_error_eV_per_A"] < FORCE_TOLERANCE_EV_PER_A
            and metrics["stress_error_eV_per_A3"] <= STRESS_TOLERANCE_EV_PER_A3
        ),
        "energy_eV": numeric["energy_eV"],
        "reference_energy_eV": whole["energy"],
        "energy_error_eV_per_atom": metrics["energy_error_eV_per_atom"],
        "max_force_component_error_eV_per_A": metrics["force_error_eV_per_A"],
        "max_stress_component_error_eV_per_A3": metrics["stress_error_eV_per_A3"],
        "energy_threshold_eV_per_atom": ENERGY_TOLERANCE_EV_PER_ATOM,
        "force_threshold_eV_per_A": FORCE_TOLERANCE_EV_PER_A,
        "stress_threshold_eV_per_A3": STRESS_TOLERANCE_EV_PER_A3,
    }


def _step_fields(step: dict) -> dict:
    comparison = step.get("comparison") or {}
    fields = comparison.get("fields")
    if not isinstance(fields, dict):
        raise ValueError("lockstep step has no comparison fields")
    return fields


def _native_field_metrics(name: str, entry: dict) -> tuple[str, float]:
    """Return the route-declared determinism and actual reference magnitude."""

    determinism = entry.get("determinism")
    if determinism not in ("deterministic", "atomic", "atomic_dependent"):
        raise ValueError(f"native field {name!r} is missing its determinism metric")
    if "max_abs_reference" not in entry:
        raise ValueError(f"native field {name!r} is missing max_abs_reference")
    reference = _require_finite(
        entry.get("max_abs_reference"),
        f"native field {name} max_abs_reference",
    )
    if reference < 0.0:
        raise ValueError(f"native field {name} max_abs_reference must be nonnegative")
    return str(determinism), reference


def _native_policy_entry(name: str, entry: dict) -> dict:
    determinism, reference = _native_field_metrics(name, entry)
    return {
        "determinism": determinism,
        "policy_source": str(entry.get("policy_source", "")),
        "exact": bool(entry.get("exact", False)),
        "atol": float(entry.get("atol", 0.0)),
        "rtol": float(entry.get("rtol", 0.0)),
        "bitwise": bool(entry.get("bitwise", False)),
        "max_abs_error": float(entry.get("max_abs_error", 0.0)),
        "max_rel_error": float(entry.get("max_rel_error", 0.0)),
        "max_abs_reference": reference,
        "bitwise_drift": bool(entry.get("bitwise_drift", False)),
        "policy_failed": bool(entry.get("policy_failed", False)),
    }


def _aggregate_policy_fields(documents: list[dict]) -> dict:
    """Aggregate metrics globally and retain each distinct native policy.

    A logical buffer can be deterministic during forward/readout and become
    atomic-dependent during reverse.  Such checkpoints have separate policies;
    neither may replace or widen the other.
    """

    def merge_metrics(previous: dict, candidate: dict) -> None:
        previous["max_abs_error"] = max(
            previous["max_abs_error"], candidate["max_abs_error"]
        )
        previous["max_rel_error"] = max(
            previous["max_rel_error"], candidate["max_rel_error"]
        )
        previous["max_abs_reference"] = max(
            previous["max_abs_reference"], candidate["max_abs_reference"]
        )
        previous["bitwise_drift"] = (
            previous["bitwise_drift"] or candidate["bitwise_drift"]
        )
        previous["policy_failed"] = (
            previous["policy_failed"] or candidate["policy_failed"]
        )

    fields: dict[str, dict] = {}
    variants: dict[str, dict[tuple, dict]] = {}
    policy_keys = (
        "determinism",
        "policy_source",
        "exact",
        "atol",
        "rtol",
        "bitwise",
    )
    for document in documents:
        for step in document.get("steps", []):
            for name, entry in _step_fields(step).items():
                candidate = _native_policy_entry(str(name), entry)
                previous = fields.get(name)
                if previous is None:
                    fields[name] = dict(candidate)
                else:
                    merge_metrics(previous, candidate)
                key = tuple(candidate[key] for key in policy_keys)
                observed = variants.setdefault(name, {})
                if key not in observed:
                    observed[key] = dict(candidate)
                else:
                    merge_metrics(observed[key], candidate)
    for name, observed in variants.items():
        if len(observed) > 1:
            fields[name]["variants"] = list(observed.values())
    return fields


def _steps_record(lockstep_report: dict) -> list[dict]:
    steps = []
    for step in lockstep_report.get("steps", []):
        comparison = step.get("comparison") or {}
        fields = {
            name: _native_policy_entry(str(name), entry)
            for name, entry in _step_fields(step).items()
        }
        steps.append(
            {
                "checkpoint": step.get("checkpoint"),
                "ok": bool(step.get("ok", False)),
                "comparison_ok": bool(comparison.get("ok", False)),
                "failing_fields": list(comparison.get("failing_fields") or []),
                "structural_errors": list(comparison.get("structural_errors") or []),
                "mutations": {
                    "reference": list(step["mutations"]["reference"]),
                    "development": list(step["mutations"]["development"]),
                },
                "fields": fields,
            }
        )
    return steps


def _asset_report(spec: AssetSpec, assets: dict) -> dict:
    record = {
        "origin": assets["origin"],
        "checkpoint": assets["checkpoint"],
        "export": assets["export"],
        "model_type": assets["model_type"],
        "head": assets["head"],
        "num_interactions": assets["num_interactions"],
        "has_zbl": assets["has_zbl"],
        "has_field_coupling": spec.field_contract is not None,
        "h1_affine_mode": spec.field_contract,
        "atomic_numbers_count": (
            len(spec.atomic_numbers) if spec.atomic_numbers else None
        ),
        "radial_spline_points": spec.radial_spline_points,
    }
    if spec.export_sha256 is None:
        record["export"] = None
        record["derived_export"] = {
            "source": "native-checkpoint",
            "model_type": spec.model_type,
        }
    return record


def _measured_edge_extents(summary: dict) -> tuple[int, int]:
    """Return the session's measured active and candidate edge counts."""

    def lookup(name: str) -> Any:
        if name in summary:
            return summary[name]
        extents = summary.get("logical_extents")
        if isinstance(extents, dict) and name in extents:
            return extents[name]
        raise ValueError(f"session summary does not expose {name}")

    active = _require_int(lookup("active_edges"), "summary.active_edges")
    candidate = _require_int(lookup("candidate_edges"), "summary.candidate_edges")
    if active <= 0:
        raise ValueError("session summary active_edges must be positive")
    if candidate <= active:
        raise ValueError(
            "session summary candidate_edges must exceed active_edges for the "
            "0.5 A candidate skin"
        )
    return active, candidate


def _workload_report(atoms, summary: dict, family: str, repeat: int, field) -> dict:
    active, candidate = _measured_edge_extents(summary)
    return {
        "structure": "perturbed-cubic-SrTiO3",
        "repeat": repeat,
        "atoms": len(atoms),
        "seed": SEED,
        "position_noise_sigma_A": POSITION_NOISE_SIGMA_A,
        "cutoff_A": CUTOFF_A,
        "skin_A": SKIN_A,
        "effective_cutoff_A": CUTOFF_A + SKIN_A,
        "active_edges": active,
        "candidate_edges": candidate,
        "precision": PRECISION,
        "properties": ["energy", "forces", "stress"],
        "electric_field_V_per_A": list(field) if field is not None else None,
    }


def _spread_report(target: str, documents: list[dict]) -> dict | None:
    """Reference/reference spread from the actual native comparison metrics."""

    if target == "host":
        return None
    samples = []
    max_rel = 0.0
    within_policy = True
    for document in documents:
        maximum = 0.0
        for step in document.get("steps", []):
            for name, entry in _step_fields(step).items():
                determinism, reference = _native_field_metrics(str(name), entry)
                if determinism == "deterministic":
                    continue
                error = float(entry.get("max_abs_error", 0.0))
                atol = float(entry.get("atol", 0.0))
                rtol = float(entry.get("rtol", 0.0))
                maximum = max(maximum, error)
                max_rel = max(max_rel, float(entry.get("max_rel_error", 0.0)))
                if error > atol + rtol * reference + 1.0e-15:
                    within_policy = False
        samples.append(maximum)
    return {
        "repeat": len(samples),
        "policy_source": "declared",
        "samples": samples,
        "max_abs_error": max(samples, default=0.0),
        "max_rel_error": max_rel,
        "within_policy": within_policy,
    }


def _ensure_target_backend(target: str) -> None:
    loaded = _native_backend()
    if target != loaded:
        raise ValueError(
            f"target {target} does not match the loaded native backend {loaded}"
        )


def run_qualify(args) -> dict:
    _ensure_target_backend(args.target)
    spec = OFFICIAL_ASSETS[args.family]
    checkpoint = Path(args.checkpoint).expanduser()
    export = Path(args.export).expanduser() if args.export is not None else None
    if args.family == "macefield":
        model_path, model_data = _prepare_model_path(args, spec)
    else:
        model_path = export
        model_data = None
    assets = validate_released_assets(spec, checkpoint, export, model_data=model_data)
    field = normalize_electric_field(args.family, args.electric_field)
    atoms = build_workload(args.repeat)
    if field is not None:
        import numpy as np

        atoms.info["electric_field"] = np.asarray(field, dtype=np.float64)

    def new_pipeline():
        return _pipeline_class()(
            model_path,
            target=args.target,
            precision=PRECISION,
            cache_root=Path(args.cache_root),
            neighbor_skin=SKIN_A,
        )

    reference_pipeline = new_pipeline()
    reference = reference_pipeline.prepare(atoms, electric_field=field)
    reference_summary = reference.state_summary()
    stage, source = _select_stage_and_source(reference)
    source_sha = _sha256_text(source)
    admitted = reference.artifact_info(stage)
    admitted_sha = str(admitted.get("source_sha256") or source_sha)

    override_pipeline = new_pipeline()
    override_pipeline.override_stage(stage, source_text=source)
    development = override_pipeline.prepare(atoms, electric_field=field)
    override_doc = _lockstep(reference, development)
    override_info = development.artifact_info(stage)

    live_pipeline = new_pipeline()
    swap_reference = live_pipeline.prepare(atoms, electric_field=field)
    swap_session = live_pipeline.prepare(atoms, electric_field=field)
    swap_before = swap_session.artifact_info(stage)
    swap_position_before = swap_session.position
    swap_session.swap_stage(stage, source_text=source)
    swap_after = swap_session.artifact_info(stage)
    swap_position_after = swap_session.position
    swap_doc = _lockstep(swap_reference, swap_session)

    volume = float(atoms.get_volume())
    reference_numeric = _final_numeric(reference, args.family, volume, len(atoms))
    development_numeric = _final_numeric(development, args.family, volume, len(atoms))
    swap_numeric = _final_numeric(swap_session, args.family, volume, len(atoms))
    calculator, whole = _whole_model_results(model_path, atoms, args.family, field)
    try:
        final = _final_record(reference_numeric, whole, len(atoms), reference.position)
        override_final = _final_record(
            development_numeric, whole, len(atoms), development.position
        )
        swap_final = _final_record(
            swap_numeric, whole, len(atoms), swap_session.position
        )
        macefield = None
        if args.family == "macefield":
            import numpy as np

            field_adj = _float_array(reference, "electric_field_adj")
            polarization = _float_array(reference, "polarization")
            adj_error = float(np.max(np.abs(field_adj - whole["electric_field_adj"])))
            polarization_error = float(
                np.max(np.abs(polarization - whole["polarization"]))
            )
            finite_difference = _finite_difference_polarization(
                calculator, atoms, field, volume
            )
            fd_error = float(np.max(np.abs(polarization - finite_difference)))
            reference.reset()
            cleared = (
                "electric_field_adj" not in reference.state_summary()["valid_fields"]
            )
            reference.run_until(reference.checkpoints[-1])
            repeat_polarization = _float_array(reference, "polarization")
            repeat_error = float(np.max(np.abs(polarization - repeat_polarization)))
            repeat_ok = repeat_error <= POLARIZATION_FD_TOLERANCE
            macefield = {
                "electric_field_adj": {
                    "max_abs_error": adj_error,
                    "tolerance": POLARIZATION_FD_TOLERANCE,
                    "ok": adj_error <= POLARIZATION_FD_TOLERANCE,
                },
                "polarization": {
                    "max_abs_error": polarization_error,
                    "tolerance": POLARIZATION_FD_TOLERANCE,
                    "ok": polarization_error <= POLARIZATION_FD_TOLERANCE,
                },
                "finite_difference": {
                    "step_V_per_A": POLARIZATION_FD_STEP,
                    "tolerance": POLARIZATION_FD_TOLERANCE,
                    "max_abs_error": fd_error,
                    "ok": fd_error <= POLARIZATION_FD_TOLERANCE,
                },
                "reset": {
                    "adjoint_cleared": cleared,
                    "repeat_ok": repeat_ok,
                },
            }
    finally:
        calculator.evaluator = None

    correction = {
        "override": {
            "stage": stage,
            "source_sha256": source_sha,
            "admitted_source_sha256": admitted_sha,
            "identical_to_admitted": (
                source_sha == admitted_sha
                and str(override_info.get("source_sha256")) == admitted_sha
            ),
            "generation_before": 1,
            "generation_after": int(override_info.get("generation", 1)),
            "checkpoints": list(override_doc.get("checkpoints") or []),
            "ok": bool(override_doc.get("ok")) and override_final["ok"],
        },
        "live_swap": {
            "stage": stage,
            "source_sha256": source_sha,
            "admitted_source_sha256": str(
                swap_before.get("source_sha256") or source_sha
            ),
            "identical_to_admitted": (
                source_sha == str(swap_before.get("source_sha256") or source_sha)
                and str(swap_after.get("source_sha256")) == source_sha
            ),
            "generation_before": int(swap_before.get("generation", 1)),
            "generation_after": int(swap_after.get("generation", 1)),
            "position_before": swap_position_before,
            "position_after": swap_position_after,
            "position_preserved": swap_position_before == swap_position_after,
            "checkpoints": list(swap_doc.get("checkpoints") or []),
            "ok": bool(swap_doc.get("ok")) and swap_final["ok"],
        },
    }
    steps = _steps_record(override_doc)
    policy_fields = _aggregate_policy_fields([override_doc])
    report = {
        "schema": "symmetrix.pipeline-lockstep-correctness/1",
        "family": args.family,
        "target": args.target,
        "precision": PRECISION,
        "assets": _asset_report(spec, assets),
        "workload": _workload_report(
            atoms, reference_summary, args.family, args.repeat, field
        ),
        "policy": {
            "source": "route-declared",
            "never_widened": True,
            "scalar_tolerance": 0.0,
            "scalar_rtol": 0.0,
            "fields": policy_fields,
        },
        "checkpoints": list(reference.checkpoints),
        "steps": steps,
        "override": correction["override"],
        "live_swap": correction["live_swap"],
        "final": final,
        "spread": _spread_report(
            args.target,
            [override_doc, swap_doc],
        ),
        "fallback": {"count": 0, "reason": None},
        "macefield": macefield,
    }
    for session in (
        reference,
        development,
        swap_reference,
        swap_session,
    ):
        session.close()
    for pipeline in (reference_pipeline, override_pipeline, live_pipeline):
        pipeline.close()
    return report


def _process_rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("cannot read process RSS from /proc/self/status")


def _device_memory_bytes() -> int | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return int(total - free)


def _cuda_is_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _gpu_compute_pids() -> list[int]:
    import subprocess

    command = [
        "nvidia-smi",
        "--query-compute-apps=pid",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"cannot query GPU compute processes: {error}") from None
    if completed.returncode != 0:
        raise ValueError(
            "cannot query GPU compute processes: "
            + (completed.stderr.strip() or f"exit {completed.returncode}")
        )
    pids = []
    for line in completed.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            pids.append(int(text.split(",")[0].strip()))
        except ValueError:
            raise ValueError(f"cannot parse GPU compute process pid {text!r}") from None
    return pids


def _exclusive_gpu_evidence() -> dict:
    if not _cuda_is_available():
        raise ValueError("SM120 memory qualification requires an available CUDA device")
    pids = _gpu_compute_pids()
    own = os.getpid()
    competing = sorted({pid for pid in pids if pid != own})
    if competing:
        raise ValueError(
            "GPU is not exclusive; competing compute processes "
            + ", ".join(str(pid) for pid in competing)
        )
    return {
        "scope": "global-device",
        "exclusive": True,
        "process_count": len(pids),
        "competing_processes": 0,
        "query": "nvidia-smi --query-compute-apps=pid",
        "limitation": (
            "device usage is a global CUDA free/total measurement; exclusivity "
            "comes from the compute-process query, not per-process attribution"
        ),
    }


def _native_workspace_bytes(session) -> int:
    value = getattr(session._cursor, "workspace_bytes", None)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("native cursor does not expose integer workspace_bytes")
    if value <= 0:
        raise ValueError("native cursor workspace_bytes must be positive")
    return value


def _native_allocation_generations(session) -> tuple[int, ...] | None:
    getter = getattr(session._cursor, "allocation_generations", None)
    if getter is None:
        return None
    values = getter()
    if not isinstance(values, dict):
        raise ValueError("native allocation_generations must be a name-to-integer dict")
    ordered = tuple(values[name] for name in sorted(values))
    for value in ordered:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("native allocation_generations must contain only integers")
    return ordered


def _workspace_record(samples: dict[str, list[int]]) -> dict:
    record = {}
    for side, observed in samples.items():
        if not observed:
            raise ValueError(f"no native workspace sample for {side}")
        record[side] = {
            "warm": observed[0],
            "samples": list(observed),
            "after": observed[-1],
            "min": min(observed),
            "max": max(observed),
            "stable": len(set(observed)) == 1,
        }
    return record


def _allocation_record(samples: dict[str, list[tuple[int, ...]]]) -> dict:
    record = {}
    for side, observed in samples.items():
        if not observed:
            raise ValueError(f"no native allocation sample for {side}")
        record[side] = {
            "warm": list(observed[0]),
            "after": list(observed[-1]),
            "stable": len(set(observed)) == 1,
        }
    return record


def _count_report_arrays(value: Any) -> int:
    """Count field-sized numeric containers embedded in comparison reports."""

    kind = type(value).__module__ + "." + type(value).__name__
    if kind.startswith("numpy.") or isinstance(value, (bytes, bytearray, memoryview)):
        return 1
    if isinstance(value, dict):
        return sum(_count_report_arrays(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        if value and all(_is_scalar_number(item) for item in value):
            return 1
        return sum(_count_report_arrays(item) for item in value)
    return 0


def run_memory(args) -> dict:
    _ensure_target_backend(args.target)
    spec = OFFICIAL_ASSETS[args.family]
    checkpoint = Path(args.checkpoint).expanduser()
    export = Path(args.export).expanduser() if args.export is not None else None
    if args.family == "macefield":
        model_path, model_data = _prepare_model_path(args, spec)
    else:
        model_path = export
        model_data = None
    assets = validate_released_assets(spec, checkpoint, export, model_data=model_data)
    field = normalize_electric_field(args.family, args.electric_field)
    atoms = build_workload(args.repeat)
    if field is not None:
        import numpy as np

        atoms.info["electric_field"] = np.asarray(field, dtype=np.float64)
    device_measurement = _exclusive_gpu_evidence() if args.target == "sm_120" else None
    if device_measurement is not None:
        device_measurement["checks"] = 1
    pipeline = _pipeline_class()(
        model_path,
        target=args.target,
        precision=PRECISION,
        cache_root=Path(args.cache_root),
        neighbor_skin=SKIN_A,
    )
    reference = pipeline.prepare(atoms, electric_field=field)
    development = pipeline.prepare(atoms, electric_field=field)
    # Allocate reverse workspaces, second-state storage, and lazy runtime
    # resources before the warm baseline.  The warm evaluation is not one of
    # the ten measured repeats and never enters policy/spread aggregation.
    with _lockstep_class()(reference, development) as warm_run:
        warm_report = warm_run.run()
    if not warm_report.ok:
        raise ValueError("warm lockstep evaluation failed before memory measurement")
    reference.reset()
    development.reset()
    summary = reference.state_summary()
    route = str(summary.get("route") or args.family)
    is_mh1 = route == "mh1" or args.family == "mh1"
    warm = {
        "process_rss_bytes": _process_rss_bytes(),
        "device_memory_bytes": (
            _device_memory_bytes() if args.target == "sm_120" else None
        ),
    }
    workspace_samples = {
        "reference": [_native_workspace_bytes(reference)],
        "development": [_native_workspace_bytes(development)],
    }
    allocation_samples: dict[str, list[tuple[int, ...]]] | None = None
    if is_mh1:
        allocation_samples = {
            "reference": [_native_allocation_generations(reference)],
            "development": [_native_allocation_generations(development)],
        }
        for side, observed in allocation_samples.items():
            if observed[0] is None:
                raise ValueError(
                    f"MH1 session {side} does not expose allocation_generations()"
                )
    runs = []
    documents = []
    try:
        for index in range(1, MEMORY_REPEAT + 1):
            with _lockstep_class()(reference, development) as run:
                lockstep_report = run.run()
            documents.append(lockstep_report.to_dict())
            runs.append(
                {
                    "repeat": index,
                    "ok": bool(lockstep_report.ok),
                    "position": str(reference.position),
                    "checkpoint_count": len(lockstep_report.steps),
                }
            )
            if index < MEMORY_REPEAT:
                reference.reset()
                development.reset()
            workspace_samples["reference"].append(_native_workspace_bytes(reference))
            workspace_samples["development"].append(
                _native_workspace_bytes(development)
            )
            if allocation_samples is not None:
                allocation_samples["reference"].append(
                    _native_allocation_generations(reference)
                )
                allocation_samples["development"].append(
                    _native_allocation_generations(development)
                )
        if device_measurement is not None:
            _exclusive_gpu_evidence()
            device_measurement["checks"] = 2
        after = {
            "process_rss_bytes": _process_rss_bytes(),
            "device_memory_bytes": (
                _device_memory_bytes() if args.target == "sm_120" else None
            ),
        }
        growth = after["process_rss_bytes"] - warm["process_rss_bytes"]
        if args.target == "sm_120":
            if (
                warm["device_memory_bytes"] is None
                or after["device_memory_bytes"] is None
            ):
                raise ValueError(
                    "SM120 memory qualification requires readable device memory"
                )
            device_growth = after["device_memory_bytes"] - warm["device_memory_bytes"]
        else:
            device_growth = None
        workspace = _workspace_record(workspace_samples)
        allocations = (
            None
            if allocation_samples is None
            else _allocation_record(allocation_samples)
        )
        array_count = _count_report_arrays(documents)
        live_states = sum(
            1
            for session in (reference, development)
            if not getattr(session, "_closed", False)
        )
        workspace_stable = all(record["stable"] for record in workspace.values())
        allocation_stable = allocations is None or all(
            record["stable"] for record in allocations.values()
        )
        retention_bounded = array_count == 0 and workspace_stable and allocation_stable

        def bounded(delta: int) -> bool:
            return delta <= MAX_MEMORY_GROWTH_BYTES

        report = {
            "schema": "symmetrix.pipeline-lockstep-memory/1",
            "family": args.family,
            "target": args.target,
            "precision": PRECISION,
            "assets": _asset_report(spec, assets),
            "workload": _workload_report(
                atoms, summary, args.family, args.repeat, field
            ),
            "policy": {
                "source": "route-declared",
                "never_widened": True,
                "scalar_tolerance": 0.0,
                "scalar_rtol": 0.0,
                "fields": _aggregate_policy_fields(documents),
            },
            "checkpoints": list(reference.checkpoints),
            "repeat": MEMORY_REPEAT,
            "runs": runs,
            "spread": _spread_report(args.target, documents),
            "memory": {
                "after_warm": warm,
                "after_checkpoints": after,
                "growth_bytes": growth,
                "device_growth_bytes": device_growth,
                "max_growth_bytes": MAX_MEMORY_GROWTH_BYTES,
                "bounded": bounded(growth)
                and (device_growth is None or bounded(device_growth)),
                "device_measurement": device_measurement,
                "native_workspace": workspace,
                "native_allocations": allocations,
                "live_states": live_states,
                "per_stage_array_count": array_count,
                "per_stage_arrays_retained": array_count != 0,
                "retention_verdict": ("bounded" if retention_bounded else "unbounded"),
                "retention_basis": (
                    "native workspace bytes, MH1 allocation generations, and "
                    "a recursive report array scan"
                ),
                "evidence_limits": (
                    "observed host RSS, global device memory, native workspace "
                    "bytes, MH1 allocation generations, and recursive report "
                    "array scans; allocations outside those counters are not "
                    "detected"
                ),
            },
            "fallback": {"count": 0, "reason": None},
        }
    finally:
        development.close()
        reference.close()
        pipeline.close()
    return report


def _write_report(path: Path, report: dict, validator) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    path.write_text(rendered, encoding="utf-8")
    validator(json.loads(path.read_text(encoding="utf-8")))


# -- CLI -------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, repeat in (("qualify", CORRECTNESS_REPEAT), ("memory", MEMORY_REPEAT)):
        sub = subparsers.add_parser(command)
        sub.add_argument("--family", required=True, choices=tuple(OFFICIAL_ASSETS))
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--export")
        targets = (
            ("host", "sm_120", "gfx1151")
            if command == "qualify"
            else ("host", "sm_120")
        )
        sub.add_argument("--target", required=True, choices=targets)
        sub.add_argument("--repeat", type=int, default=repeat)
        sub.add_argument("--cache-root", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--electric-field", nargs=3, type=float)
    return parser


def _validate_request(args) -> None:
    expected_repeat = CORRECTNESS_REPEAT if args.command == "qualify" else MEMORY_REPEAT
    if args.repeat != expected_repeat:
        raise ValueError(f"{args.command} requires --repeat {expected_repeat}")
    if args.family == "macefield":
        if args.export is not None:
            raise ValueError(
                "the MACEField native model input has no export; omit --export"
            )
        args.electric_field = normalize_electric_field(args.family, args.electric_field)
    else:
        if args.export is None:
            raise ValueError(f"{args.family} requires --export")
        if args.electric_field is not None:
            raise ValueError(
                f"the {args.family} route is field-free and rejects --electric-field"
            )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        _validate_request(args)
        _configure_process(args)
        if args.command == "qualify":
            report = run_qualify(args)
            _write_report(Path(args.output), report, validate_correctness_report)
        else:
            report = run_memory(args)
            _write_report(Path(args.output), report, validate_memory_report)
    except (TypeError, ValueError) as error:
        print(f"pipeline_lockstep: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
