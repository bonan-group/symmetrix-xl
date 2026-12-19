"""Explicit registry for the nine foundation pipeline launch stages."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .foundation_pipeline_shape import _r0_shape, _r1_l_max_rule
from .foundation_pipeline_contract import validate_readout_hidden_width

STAGE_ORDER = (
    "r0_forward",
    "m0_forward",
    "r1_forward",
    "m1_forward",
    "readout",
    "m1_reverse",
    "r1_reverse",
    "m0_reverse",
    "r0_reverse",
)
SINGLE_LAYER_STAGE_ORDER = (
    "r0_forward",
    "m0_forward",
    "readout",
    "m0_reverse",
    "r0_reverse",
)
FOUNDATION_SEQUENCE_VERSION = "angular-slabs-v1"
SINGLE_LAYER_SEQUENCE_VERSION = "angular-slabs-single-layer-v1"


def foundation_stage_order(model_data: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the declared launch sequence without relaxing either identity."""

    if model_data.get("num_interactions") == 1:
        return SINGLE_LAYER_STAGE_ORDER
    return STAGE_ORDER


def foundation_stage_sequence_version(model_data: Mapping[str, Any]) -> str:
    if model_data.get("num_interactions") == 1:
        return SINGLE_LAYER_SEQUENCE_VERSION
    return FOUNDATION_SEQUENCE_VERSION


FOUNDATION_STAGE_PROFILE_GENERIC = "generic_abi3"
FOUNDATION_STAGE_PROFILE_V3 = "v3_segmented_fp32"
FOUNDATION_STAGE_PROFILES = (
    FOUNDATION_STAGE_PROFILE_GENERIC,
    FOUNDATION_STAGE_PROFILE_V3,
)


def _validate_profile(profile):
    if profile not in FOUNDATION_STAGE_PROFILES:
        raise ValueError(f"unknown foundation stage profile {profile!r}")
    return profile


DEFAULT_STAGE_VARIANTS = {name: "baseline" for name in STAGE_ORDER}
# Task 1 promotion: upstream FP32 hidden readout with an FP64 energy tail is
# the production default under the declared baseline->warp_float contract.
# Task 2 promotion: M density normalization and reductions use FP32 arithmetic.
DEFAULT_STAGE_VARIANTS["readout"] = "warp_float"
DEFAULT_STAGE_VARIANTS["m0_reverse"] = "warp_reduce_fp32"
DEFAULT_STAGE_VARIANTS["m1_reverse"] = "warp_reduce_fp32"
# Task 9 promotion: packed-edge reverse passed the production numerical,
# admission, and performance gates; forward packed-edge remains opt-in.
DEFAULT_STAGE_VARIANTS["r1_reverse"] = "packed_edge"
# Task 7 M-stage synthetic workflow declarations.  Forward workflows prove
# complete deterministic overwrite plus an FP64 forward oracle; reverse
# workflows add the raw density-dot oracle, nonzero/zero accumulated adjoint
# inputs, and exact/disjoint alias layout parity.
_M_FORWARD_SYNTHETIC = (
    "poisoned_adjoint_outputs",
    "forward_oracle",
    "logical_tails",
    "capacity_guards",
)
_M_REVERSE_SYNTHETIC = (
    "poisoned_adjoint_outputs",
    "reverse_oracle",
    "nonzero_adjoint_inputs",
    "alias_layout_parity",
    "logical_tails",
    "capacity_guards",
)

# Density-dot bounds are output-specific because M adjoints remain bitwise.
# The FP32 oracle covers 38 separate-product/addition terms for the baseline
# schedule and 39 for the combined schedule. The absolute floors are fixed
# engineering margins above those unit-roundoff bounds and the observed
# integrated density-force scale; they are not fixture-fitting or physical-gate
# relaxations.
_M_FP32_DENSITY_POLICY = {
    "policy": "m_density_dot_tolerance",
    "max_abs": 1.0e-6,
    "max_rel": 4.0e-6,
}

# Task 8 R-stage synthetic workflow declarations. Forward stages prove
# complete deterministic overwrite plus empty rows, boundary degrees,
# directed-edge identity, FP32 geometry semantics, a single-edge analytic
# oracle, and launch-transition coverage; reverse stages add accumulator
# delta coverage on top.
_R_FORWARD_SYNTHETIC = (
    "poisoned_adjoint_outputs",
    "empty_receiver_rows",
    "edge_degree_rows",
    "fp32_geometry_semantics",
    "single_edge_oracle",
    "launch_transitions",
    "logical_tails",
    "capacity_guards",
)
_R_REVERSE_SYNTHETIC = (
    "poisoned_adjoint_outputs",
    "empty_receiver_rows",
    "edge_degree_rows",
    "directed_edge_identity",
    "fp32_geometry_semantics",
    "accumulator_deltas",
    "single_edge_oracle",
    "launch_transitions",
    "logical_tails",
    "capacity_guards",
)

_CANONICAL_ABI = "symmetrix.foundation-pipeline/8"
_CANONICAL_LAYOUT = "angular-slabs-v1"
_DESCRIPTOR_LIMIT = 512

# The module scalar vocabulary the generated symbols declare and the native
# loader compares: kind 1 is float32, kind 2 is float64.
_SCALAR_POLICY = {
    "float32": (1, 4),
    "float64": (2, 8),
}


def _scalar_policy(precision: str) -> tuple[int, int]:
    try:
        return _SCALAR_POLICY[precision]
    except KeyError:
        raise ValueError(
            "foundation stage precision must be float32 or float64; "
            f"got {precision!r}"
        ) from None


def apply_precision_aware_r1_reverse_default(
    variants: dict[str, str],
    *,
    device_target: bool,
    precision: str | None,
    explicit: bool,
) -> None:
    """Apply the precision-aware FP64 device default for the R1 reverse stage.

    The promoted ``packed_edge`` body tiles 128 edges whose per-edge shared
    struct doubles with the scalar, so at scalar size 8 it needs 63,488
    static shared bytes and exceeds the 48 KiB CUDA window (ptxas 0xf800 >
    0xc000), while the declared ``baseline`` body (tile 64) fits at every
    precision. The default for a device target is therefore ``baseline`` at
    scalar size 8; scalar size 4 and the host table are unchanged, and an
    explicit ``r1_reverse`` request still wins over this default. Maps
    without an ``r1_reverse`` stage (the MH1 registries) are untouched.
    """

    if (
        "r1_reverse" in variants
        and device_target
        and precision is not None
        and _scalar_policy(precision)[1] == 8
        and not explicit
    ):
        variants["r1_reverse"] = "baseline"


def foundation_stage_abi_header(header: str, precision: str = "float32") -> str:
    """Spell the scalar-typed ABI header for one stage source.

    ``foundation_pipeline_abi.h`` declares every scalar arena slot ``void*``;
    a generated source declares the slots of the scalar it compiles with. The
    FP32 spelling is the historical ``float`` declaration, so its rendered
    bodies are unchanged.
    """

    _, scalar_size = _scalar_policy(precision)
    spelling = "float" if scalar_size == 4 else "double"
    if "void*" not in header:
        raise ValueError(
            "foundation stage ABI header declares no scalar `void*` slot to spell"
        )
    header = header.replace("const void*", f"const {spelling}*")
    return header.replace("void*", f"{spelling}*")


STAGE_ABI = {"tag": _CANONICAL_ABI, "version": int(_CANONICAL_ABI.rsplit("/", 1)[1])}
# Host-target artifacts export one uniform C entry instead of per-stage
# device kernels; the native host loader resolves it by this name.
HOST_STAGE_LAUNCH_ENTRY = "symmetrix_foundation_stage_launch_v1"
# Host stage matrix: HOST_STAGE_VARIANTS is the default variant per stage
# for host bundles; HOST_STAGE_ALLOWED lists every variant with a host body
# so the closed-matrix check can admit tuned variants alongside the default.
HOST_STAGE_VARIANTS = {name: "baseline" for name in STAGE_ORDER}
# Task 10B promotion: the recovered ``eb_tiled`` R1 pair measured 0.72862x the
# host direct owner at 5000 atoms with numerical parity, so it is the host
# default. ``baseline`` stays admitted for comparisons; the device table is
# unchanged.
HOST_STAGE_VARIANTS["r1_forward"] = "eb_tiled"
HOST_STAGE_VARIANTS["r1_reverse"] = "eb_tiled"
HOST_STAGE_ALLOWED = {name: ("baseline",) for name in STAGE_ORDER}
HOST_STAGE_ALLOWED["r1_forward"] = ("baseline", "eb_tiled")
# r1_reverse also admits the opt-in deterministic body: the same eb_tiled
# arithmetic scattered by source row in a fixed edge order, so two identical
# host runs agree bitwise at any thread count. It stays opt-in; eb_tiled is
# the measured fast path and remains the host default.
HOST_STAGE_ALLOWED["r1_reverse"] = ("baseline", "eb_tiled", "deterministic")
# r0_reverse also admits the opt-in deterministic body on every target:
# the baseline arithmetic with the multi-warp force tail replaced by
# shared partials and one fixed-order per-edge add, so repeated device
# evaluations agree bitwise. It stays opt-in; baseline is the default.
HOST_STAGE_ALLOWED["r0_reverse"] = ("baseline", "deterministic")
STAGE_BUILD = {
    "schema": "symmetrix.foundation-stage-build/1",
    "version": 1,
    "generator": "symmetrix.foundation-stage",
    "layout": _CANONICAL_LAYOUT,
    "precision": "float32",
}

_PACKET_FIELDS = (
    "struct_size",
    "abi_version",
    "nodes",
    "edges",
    "types",
    "active_types",
    "basis_width",
    "r0_intervals",
    "r1_intervals",
    "scalar_size",
    "row_begin",
    "row_count",
    "edge_begin",
    "edge_count",
    "slab_row_begin",
    "slab_rows",
    "slab_edge_begin",
    "row_to_node",
    "node_to_row",
    "node_types",
    "type_to_active",
    "receiver_offsets",
    "neighbor_offsets",
    "source_rows",
    "neigh_indices",
    "pair_types",
    "original_edges",
    "geometry",
    "r0_spline_intervals",
    "r0_spline_coordinates",
    "r1_spline_intervals",
    "r1_spline_coordinates",
    "phi_offsets",
    "phi_paths",
    "r1_term_offsets",
    "r1_term_lm1",
    "r1_term_lm2",
    "r1_term_path",
    "r1_term_coefficients",
    "r0_basis_coefficients",
    "r1_coefficients",
    "r0_h",
    "r0_min",
    "r1_h",
    "r1_min",
    "cutoff",
    "inverse_density0",
    "inverse_density1",
    "m0_weights",
    "m1_weights",
    "readout_m0",
    "readout_m1",
    "readout_hidden_m0",
    "readout_linear",
    "readout_bias",
    "readout_last",
    "atomic_energies",
    "readout_scale",
    "phi0",
    "a0",
    "m0",
    "h1",
    "phi1",
    "a1",
    "m1",
    "phi0_adj",
    "a0_adj",
    "m0_adj",
    "h1_adj",
    "phi1_adj",
    "a1_adj",
    "m1_adj",
    "m0_scalar_adj",
    "density_dot0",
    "density_dot1",
    "node_energies",
    "directed_forces",
    "edge_weights",
    "node_weights",
)


@dataclass(frozen=True)
class AccessSpec:
    """Access contract for one packet field."""

    kind: str
    aliases: tuple[str, ...] = ()
    atomic: bool = False
    nonzero: bool = False


@dataclass(frozen=True)
class LaunchSpec:
    """Versioned launch descriptor consumed by the native launcher."""

    threads: int
    rows_per_block: int
    grid_y_mode: str
    group_threshold: int
    groups: int
    edge_tile: int
    shared_bytes: int
    alias_class: str
    max_receiver_split: int = 1


@dataclass(frozen=True)
class StageSpec:
    """Static identity, exports, and contracts for one launch stage."""

    name: str
    launch_id: int
    renderer: str
    variants: tuple[str, ...]
    entry_points: tuple[str, ...]
    topology: dict[str, Any]
    abi: str
    layout: str
    generator_closure: tuple[str, ...]
    preconditions: tuple[str, ...]
    fixtures: tuple[str, ...]
    comparison: dict[str, str]
    launch: LaunchSpec
    access: MappingProxyType
    synthetic: tuple[str, ...] = ()


def _access(
    *,
    read_only: tuple[str, ...] = (),
    overwrite: tuple[str, ...] = (),
    read_modify_write: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...]] | None = None,
    atomic: tuple[str, ...] = (),
    nonzero: tuple[str, ...] = (),
) -> MappingProxyType:
    aliases = aliases or {}
    read_only_set = set(read_only)
    overwrite_set = set(overwrite)
    modify_set = set(read_modify_write)
    declared = read_only_set | overwrite_set | modify_set
    unknown = declared - set(_PACKET_FIELDS)
    if unknown:
        raise ValueError(f"unknown packet fields: {sorted(unknown)}")
    unknown = set(aliases) - set(_PACKET_FIELDS)
    if unknown:
        raise ValueError(f"unknown alias fields: {sorted(unknown)}")
    table = {}
    for field in _PACKET_FIELDS:
        if field in modify_set:
            kind = "read_modify_write"
        elif field in overwrite_set:
            kind = "overwrite"
        elif field in read_only_set:
            kind = "read_only"
        else:
            kind = "unused"
        table[field] = AccessSpec(
            kind,
            tuple(aliases.get(field, ())),
            field in atomic,
            field in nonzero,
        )
    return MappingProxyType(table)


# Qualified C128 topology defaults.  These tables are fallbacks only: when a
# model payload is available the emitted topology is derived from the
# validated foundation payload / execution contracts instead (see
# ``_derived_topology``); the literals remain for contract-less renders and
# as the qualified second-shape absence defaults.
_M_TOPOLOGY = {
    "kind": "m_node_channel",
    "channels": 128,
    "input_components": 16,
    "value_count": 18,
}
_R1_MULTI_ENTRY_VARIANTS = ("adaptive_rows", "autotune_rows")
_R1_ROW_VARIANTS = ("warp_rows", "block_rows", *_R1_MULTI_ENTRY_VARIANTS)
_R1_TOPOLOGY = {
    "kind": "r1_receiver_channel",
    "channels": 128,
    "edge_harmonics": 16,
    "source_harmonics": 4,
    "edge_tile": 64,
}
_R0_TOPOLOGY = {
    "kind": "r0_row_species_basis",
    "basis_width": 64,
    "harmonics": 16,
}
_READOUT_TOPOLOGY = {
    "kind": "readout_node_channel",
    "channels": 128,
}


def _execution_contract(model_data: Any, interaction: str) -> Mapping[str, Any] | None:
    """Return the model's execution contract for one interaction, if any."""
    if not isinstance(model_data, Mapping):
        return None
    contracts = model_data.get("execution_contracts")
    if isinstance(contracts, Mapping) and isinstance(
        contracts.get(interaction), Mapping
    ):
        return contracts[interaction]
    single = model_data.get("execution_contract")
    if isinstance(single, Mapping) and single.get("interaction") == interaction:
        return single
    return None


def _derived_topology(default: Mapping[str, Any], model_data: Any) -> dict[str, Any]:
    """Overlay contract-derived topology onto the qualified C128 defaults.

    The contract payload is the single source for every topology field it
    carries; fields the payload does not define (the R0/R1 shapes of a
    contract-less render) keep the qualified C128 default. The readout
    ``hidden`` width is model state: the payload's ``readout_hidden``, else
    the model's ``readout_2_hidden_size``.
    For the qualified C128 models the derived table equals the literal
    default byte for byte.  The R0/R1 branches apply exactly the rules the
    kernel renderers apply (``_r0_shape`` / ``_static_program``), so the
    manifest topology a bundle declares can never disagree with the
    constants the rendered kernels were built from.
    """
    topology = dict(default)
    payload = (
        model_data.get("foundation_pipeline")
        if isinstance(model_data, Mapping)
        else None
    )
    if isinstance(payload, Mapping):
        if (
            "channels" in topology
            and "channels" in payload
            and not isinstance(payload["channels"], bool)
        ):
            topology["channels"] = int(payload["channels"])
        stages = payload.get("stages")
        if isinstance(stages, Mapping):
            if topology["kind"] == "m_node_channel":
                label = "M0" if topology.get("output_components") != 1 else "M1"
                stage = stages.get(label)
                if isinstance(stage, Mapping):
                    for key in ("input_components", "output_components", "value_count"):
                        if key in stage:
                            topology[key] = int(stage[key])
    if topology["kind"] == "readout_node_channel":
        payload_hidden = (
            payload.get("readout_hidden")
            if isinstance(payload, Mapping) and "readout_hidden" in payload
            else None
        )
        declared = (
            model_data.get("readout_2_hidden_size", 16)
            if isinstance(model_data, Mapping)
            else 16
        )
        topology["hidden"] = validate_readout_hidden_width(
            declared if payload_hidden is None else payload_hidden
        )
    if topology["kind"] == "r1_receiver_channel":
        contract = _execution_contract(model_data, "R1")
        if contract is not None:
            edge = contract.get("edge_harmonics")
            source = contract.get("source_harmonics")
            # A present harmonics object must declare its l_max: the native
            # registry rejects a missing or non-integer value by name, so
            # silently retaining the 16/4 defaults here would let the
            # manifest topology disagree with the rendered kernels.
            if isinstance(edge, Mapping):
                _r1_l_max_rule("edge_harmonics", edge.get("l_max"), 3)
                topology["edge_harmonics"] = (edge["l_max"] + 1) ** 2
            if isinstance(source, Mapping):
                _r1_l_max_rule("source_harmonics", source.get("l_max"), 2)
                topology["source_harmonics"] = (source["l_max"] + 1) ** 2
    if topology["kind"] == "r0_row_species_basis":
        contract = _execution_contract(model_data, "R0")
        if contract is not None:
            basis_width, harmonics = _r0_shape(model_data)
            topology["basis_width"] = basis_width
            topology["harmonics"] = harmonics
    return topology


# Generator closure provenance after the C++ cutover: the stage bodies are
# rendered by the native binding (libsymmetrix jit_stage_render_*.cpp
# translation units, whose identity rides on
# native_source_content_sha256); the files below are the Python-side
# generators whose bytes still shape every rendered stage artifact — the
# registry seam and its symbol/descriptor emission, the shared shape
# rules, the payload contract validator, and the ABI header text.
_GENERATOR_CLOSURE = (
    "foundation_pipeline_stages.py",
    "foundation_pipeline_shape.py",
    "foundation_pipeline_contract.py",
    "foundation_pipeline_abi.h",
)
_M_ENTRY = "symmetrix_foundation_{}"
_CPP_RENDERER = {
    "r0": "cpp:libsymmetrix/source/jit_stage_render_r0.cpp#render_stage_source",
    "m": "cpp:libsymmetrix/source/jit_stage_render_m.cpp#render_stage_source",
    "r1": "cpp:libsymmetrix/source/jit_stage_render_r1.cpp#render_stage_source",
    "readout": (
        "cpp:libsymmetrix/source/jit_stage_render_readout.cpp#render_stage_source"
    ),
}

_LAUNCH = {
    "r0_forward": LaunchSpec(64, 2, "active_types", 1, 1, 64, 0, "disjoint"),
    "r0_reverse": LaunchSpec(128, 1, "active_types", 1, 1, 64, 0, "disjoint"),
    "r1_forward": LaunchSpec(128, 1, "adaptive_angular", 0, 4, 64, 0, "disjoint"),
    "r1_reverse": LaunchSpec(
        128, 1, "adaptive_angular", 0, 4, 64, 0, "exact_or_disjoint"
    ),
    "readout": LaunchSpec(128, 1, "one", 1, 1, 64, 0, "disjoint"),
    "m0_forward": LaunchSpec(128, 1, "one", 1, 1, 64, 0, "disjoint"),
    "m0_reverse": LaunchSpec(128, 1, "one", 1, 1, 64, 0, "exact_or_disjoint"),
    "m1_forward": LaunchSpec(128, 1, "one", 1, 1, 64, 0, "disjoint"),
    "m1_reverse": LaunchSpec(128, 1, "one", 1, 1, 64, 0, "exact_or_disjoint"),
}

_ACCESS = {
    "r0_forward": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "active_types",
            "basis_width",
            "neighbor_offsets",
            "geometry",
            "r0_spline_intervals",
            "r0_spline_coordinates",
            "pair_types",
            "r0_intervals",
            "r0_basis_coefficients",
            "edge_weights",
        ),
        overwrite=("phi0",),
    ),
    "r0_reverse": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "active_types",
            "basis_width",
            "neighbor_offsets",
            "geometry",
            "r0_spline_intervals",
            "r0_spline_coordinates",
            "pair_types",
            "r0_intervals",
            "r0_basis_coefficients",
            "edge_weights",
            "phi0_adj",
        ),
        read_modify_write=("directed_forces",),
        atomic=("directed_forces",),
        # Directed forces are ZBL-initialized in the qualified models, but a
        # universal nonzero BEFORE declaration would forbid legitimate zero
        # accumulators; nonzero synthetic fixtures keep explicit checks.
    ),
    "r1_forward": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "receiver_offsets",
            "source_rows",
            "pair_types",
            "r1_spline_intervals",
            "r1_spline_coordinates",
            "geometry",
            "h1",
            "r1_coefficients",
            "r1_intervals",
            "phi_offsets",
            "phi_paths",
            "edge_weights",
        ),
        overwrite=("phi1",),
    ),
    "r1_reverse": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "receiver_offsets",
            "source_rows",
            "pair_types",
            "r1_spline_intervals",
            "r1_spline_coordinates",
            "geometry",
            "h1",
            "r1_coefficients",
            "r1_intervals",
            "phi_offsets",
            "phi_paths",
            "phi1_adj",
            "edge_weights",
        ),
        read_modify_write=("h1_adj", "directed_forces"),
        atomic=("h1_adj", "directed_forces"),
        # Production zero-initializes h1_adj, so a universal nonzero BEFORE
        # declaration would reject valid baseline replay; directed forces are
        # ZBL-initialized in the qualified models, but legitimate zero
        # accumulators must not be forbidden either.  Zero-initial production
        # and nonzero-initial synthetic accumulation are covered by dedicated
        # synthetic cases instead of unsound universal declarations.
    ),
    "readout": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "row_to_node",
            "node_types",
            "readout_m0",
            "readout_m1",
            "readout_hidden_m0",
            "readout_last",
            "readout_bias",
            "readout_scale",
            "atomic_energies",
            "m0",
            "m1",
            "node_weights",
        ),
        overwrite=("m1_adj", "m0_scalar_adj"),
        read_modify_write=("node_energies",),
        nonzero=("node_energies",),
    ),
    "m0_forward": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "row_to_node",
            "node_types",
            "inverse_density0",
            "a0",
            "m0_weights",
        ),
        overwrite=("m0",),
    ),
    "m0_reverse": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "row_to_node",
            "node_types",
            "inverse_density0",
            "a0",
            "m0_weights",
            "m0_adj",
            "m0_scalar_adj",
        ),
        overwrite=("a0_adj", "density_dot0"),
        aliases={"a0": ("a0_adj",), "a0_adj": ("a0",)},
    ),
    "m1_forward": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "row_to_node",
            "node_types",
            "inverse_density1",
            "a1",
            "m1_weights",
        ),
        overwrite=("m1",),
    ),
    "m1_reverse": _access(
        read_only=(
            "nodes",
            "row_begin",
            "row_count",
            "edge_begin",
            "edge_count",
            "slab_row_begin",
            "slab_rows",
            "slab_edge_begin",
            "row_to_node",
            "node_types",
            "inverse_density1",
            "a1",
            "m1_weights",
            "m1_adj",
        ),
        overwrite=("a1_adj", "density_dot1"),
        aliases={"a1": ("a1_adj",), "a1_adj": ("a1",)},
    ),
}


def _comparison(**outputs: str) -> dict[str, str]:
    return dict(outputs)


_SPECS = (
    StageSpec(
        "r0_forward",
        0,
        _CPP_RENDERER["r0"],
        (DEFAULT_STAGE_VARIANTS["r0_forward"], "upstream_v03", "autotune"),
        ("symmetrix_foundation_r0_forward",),
        dict(_R0_TOPOLOGY),
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("basis_width_64",),
        ("coupled_model",),
        _comparison(phi0="bitwise"),
        _LAUNCH["r0_forward"],
        _ACCESS["r0_forward"],
        synthetic=_R_FORWARD_SYNTHETIC,
    ),
    StageSpec(
        "m0_forward",
        1,
        _CPP_RENDERER["m"],
        (DEFAULT_STAGE_VARIANTS["m0_forward"],),
        ("symmetrix_foundation_m0_forward",),
        {**_M_TOPOLOGY, "output_components": 4},
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("density_normalized_inputs",),
        ("coupled_model",),
        _comparison(m0="bitwise"),
        _LAUNCH["m0_forward"],
        _ACCESS["m0_forward"],
        synthetic=_M_FORWARD_SYNTHETIC,
    ),
    StageSpec(
        "r1_forward",
        2,
        _CPP_RENDERER["r1"],
        (
            "baseline",
            "packed_edge",
            "upstream_v03",
            "eb_tiled",
            *_R1_ROW_VARIANTS,
        ),
        ("symmetrix_foundation_r1_forward",),
        dict(_R1_TOPOLOGY),
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("source_harmonics_l_max_1",),
        ("coupled_model",),
        _comparison(phi1="bitwise"),
        _LAUNCH["r1_forward"],
        _ACCESS["r1_forward"],
        synthetic=_R_FORWARD_SYNTHETIC,
    ),
    StageSpec(
        "m1_forward",
        3,
        _CPP_RENDERER["m"],
        (DEFAULT_STAGE_VARIANTS["m1_forward"],),
        ("symmetrix_foundation_m1_forward",),
        {**_M_TOPOLOGY, "output_components": 1},
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("density_normalized_inputs",),
        ("coupled_model",),
        _comparison(m1="bitwise"),
        _LAUNCH["m1_forward"],
        _ACCESS["m1_forward"],
        synthetic=_M_FORWARD_SYNTHETIC,
    ),
    StageSpec(
        "readout",
        4,
        _CPP_RENDERER["readout"],
        # Both variants stay declared after any promotion so baseline remains
        # renderable, capturable, and replayable.
        ("baseline", "warp_double", "warp_float"),
        ("symmetrix_foundation_readout",),
        dict(_READOUT_TOPOLOGY),
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("m0_m1_forward_present",),
        ("coupled_model",),
        _comparison(
            m1_adj="bitwise",
            m0_scalar_adj="bitwise",
            node_energies="tolerance",
        ),
        _LAUNCH["readout"],
        _ACCESS["readout"],
        # Task 5 readout-applicable synthetic checks; `check` enumerates these
        # declarations, never a CLI-only list.
        synthetic=(
            "sub_warp_rows",
            "poisoned_adjoint_outputs",
            "nonzero_initial_node_energies",
            "logical_tails",
            "capacity_guards",
        ),
    ),
    StageSpec(
        "m1_reverse",
        5,
        _CPP_RENDERER["m"],
        ("baseline", "warp_reduce", "fp32_accum", "warp_reduce_fp32"),
        ("symmetrix_foundation_m1_reverse",),
        {**_M_TOPOLOGY, "output_components": 1},
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("forward_activations_loaded",),
        ("coupled_model",),
        _comparison(a1_adj="bitwise", density_dot1="tolerance"),
        _LAUNCH["m1_reverse"],
        _ACCESS["m1_reverse"],
        synthetic=_M_REVERSE_SYNTHETIC,
    ),
    StageSpec(
        "r1_reverse",
        6,
        _CPP_RENDERER["r1"],
        # sparse_hoist is the key-hoisted sparse adjoint candidate,
        # sparse_hoist_v4 keeps its exact algebra and accumulation order
        # while moving the shared harmonic/gradient staging to 128-bit
        # accesses with compile-time source-plane offsets, and upstream_full
        # ports the complete upstream force formulation (staged D-table,
        # deferred tangential projection, packed butterfly reduction) on
        # the vectorized staging base.  packed_edge is the promoted
        # production reverse variant; upstream_full remains selectable.
        # eb_tiled is a host-only reverse body; deterministic is the
        # source-row body with a host emission and a device emission that
        # walks the evaluator's source-row index.
        (
            "baseline",
            "sparse_hoist",
            "sparse_hoist_v4",
            "upstream_full",
            "packed_edge",
            *_R1_ROW_VARIANTS,
            "upstream_v03",
            "eb_tiled",
            "deterministic",
        ),
        ("symmetrix_foundation_r1_reverse",),
        dict(_R1_TOPOLOGY),
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        (
            "phi1_forward_present",
            "zero_initialized_h1_adj",
            "zbl_initialized_directed_forces",
        ),
        ("coupled_model",),
        # Measured atomic repeatability policies (Task 8): every constant is
        # the maximum spread across the valid records with a 4x documented
        # margin, rounded upward.  Records (results/task8/, all under the
        # task cache jit-cache-task8-omat with model file SHA
        # efe09f4461...36d90b): repeatability-r1_reverse-compact.json
        # (boundary degrees [0,63,64,65]), -omat-captured.json (OMAT-5k
        # captured state), -omat-edge.json (the exact edge_degree_rows
        # state on OMAT), -omat-{1023,1024}.json (both grid transition
        # sides).  Near-total-cancellation elements produce the large
        # recorded rel/ULP spreads; the absolute criterion is the
        # meaningful bound there and all three criteria must hold.
        _comparison(
            h1_adj={
                "policy": "atomic_tolerance",
                "max_abs": 7.0e-6,
                "max_rel": 7.0,
                "max_ulp": 7.0e9,
            },
            directed_forces={
                "policy": "atomic_tolerance",
                "max_abs": 1.0e-5,
                "max_rel": 1.0,
                "max_ulp": 2.0e7,
            },
        ),
        _LAUNCH["r1_reverse"],
        _ACCESS["r1_reverse"],
        synthetic=_R_REVERSE_SYNTHETIC,
    ),
    StageSpec(
        "m0_reverse",
        7,
        _CPP_RENDERER["m"],
        ("baseline", "warp_reduce", "fp32_accum", "warp_reduce_fp32"),
        ("symmetrix_foundation_m0_reverse",),
        {**_M_TOPOLOGY, "output_components": 4},
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("forward_activations_loaded",),
        ("coupled_model",),
        _comparison(a0_adj="bitwise", density_dot0="tolerance"),
        _LAUNCH["m0_reverse"],
        _ACCESS["m0_reverse"],
        synthetic=_M_REVERSE_SYNTHETIC,
    ),
    StageSpec(
        "r0_reverse",
        8,
        _CPP_RENDERER["r0"],
        # The opt-in deterministic body serves both targets: the baseline
        # arithmetic with a fixed-order multi-warp force tail.
        (
            DEFAULT_STAGE_VARIANTS["r0_reverse"],
            "upstream_v03",
            "deterministic",
            "autotune",
        ),
        ("symmetrix_foundation_r0_reverse",),
        dict(_R0_TOPOLOGY),
        _CANONICAL_ABI,
        _CANONICAL_LAYOUT,
        _GENERATOR_CLOSURE,
        ("phi0_forward_present", "zbl_initialized_directed_forces"),
        ("coupled_model",),
        # Measured atomic repeatability policy (Task 8): maximum spread
        # across repeatability-r0_reverse-compact.json (boundary degrees
        # [0,31,32,33]), -omat-captured.json (OMAT-5k captured state), and
        # -omat-edge.json (the exact edge_degree_rows state on OMAT), 4x
        # documented margin, rounded upward.
        _comparison(
            directed_forces={
                "policy": "atomic_tolerance",
                "max_abs": 1.0e-6,
                "max_rel": 4.0e-2,
                "max_ulp": 3.0e5,
            },
        ),
        _LAUNCH["r0_reverse"],
        _ACCESS["r0_reverse"],
        synthetic=_R_REVERSE_SYNTHETIC,
    ),
)

STAGES = {spec.name: spec for spec in _SPECS}
if tuple(spec.name for spec in _SPECS) != STAGE_ORDER:
    raise ValueError("foundation stage registry does not match STAGE_ORDER")


def _single_layer_readout_access() -> MappingProxyType:
    table = dict(STAGES["readout"].access)
    for field, kind in {
        "h1": "read_only",
        "h1_adj": "overwrite",
        "m1_weights": "read_only",
        "m1": "unused",
        "m1_adj": "unused",
    }.items():
        previous = table[field]
        table[field] = AccessSpec(
            kind, previous.aliases, previous.atomic, previous.nonzero
        )
    return MappingProxyType(table)


_SINGLE_LAYER_READOUT_SPEC = replace(
    STAGES["readout"], access=_single_layer_readout_access()
)


def get_stage_spec(name: str, model_data: Any = None) -> StageSpec:
    """Return the registered specification for one stage and canonical shape."""

    if (
        name == "readout"
        and isinstance(model_data, Mapping)
        and model_data.get("num_interactions") == 1
    ):
        return _SINGLE_LAYER_READOUT_SPEC
    try:
        return STAGES[name]
    except KeyError:
        raise ValueError(f"unknown foundation stage {name!r}") from None


def get_r1_model_identity(model_data: Any) -> dict[str, Any]:
    from .foundation_pipeline_shape import foundation_r1_model_identity

    return foundation_r1_model_identity(model_data)


def get_stage_comparison(
    stage: str,
    *,
    reference_variant: str,
    candidate_variant: str,
    profile=FOUNDATION_STAGE_PROFILE_GENERIC,
) -> dict[str, Any]:
    """Resolve the per-output comparison policy for one stage variant pair.

    Identical variants use the stage declaration. Declared baseline-reference
    contracts cover readout reassociation, M density-dot rounding, and R1
    atomic ordering; reverse or undeclared directions fail explicitly.
    """

    profile = _validate_profile(profile)
    spec = get_stage_spec(stage)
    if (
        profile == FOUNDATION_STAGE_PROFILE_GENERIC
        and candidate_variant == "upstream_v03"
    ):
        raise ValueError("upstream_v03 requires the v3_segmented_fp32 profile")
    if reference_variant not in spec.variants:
        raise ValueError(
            f"foundation stage {stage} does not support reference variant "
            f"{reference_variant!r}"
        )
    if candidate_variant not in spec.variants:
        raise ValueError(
            f"foundation stage {stage} does not support candidate variant "
            f"{candidate_variant!r}"
        )
    if reference_variant == candidate_variant:
        return dict(spec.comparison)
    if (
        stage in ("r0_forward", "r0_reverse")
        and "autotune" in (reference_variant, candidate_variant)
        and {reference_variant, candidate_variant}
        <= (
            {"baseline", "autotune", "upstream_v03"}
            if profile == FOUNDATION_STAGE_PROFILE_V3
            else {"baseline", "autotune"}
        )
    ):
        # R0 tuning changes only the size of the shared edge staging tile.
        # The segmented v03 comparison uses the same declared policy.
        return dict(spec.comparison)
    if stage in ("r1_forward", "r1_reverse"):
        # Both row schedules use the same per-edge arithmetic. Only the
        # reverse atomic accumulation order can differ.
        schedules = {*_R1_ROW_VARIANTS, DEFAULT_STAGE_VARIANTS[stage]}
        if reference_variant in schedules and candidate_variant in schedules:
            return dict(spec.comparison)
    if (
        stage == "readout"
        and reference_variant == "baseline"
        and candidate_variant == "warp_double"
    ):
        return {
            "m1_adj": "tolerance",
            "m0_scalar_adj": "tolerance",
            "node_energies": "tolerance",
        }
    if (
        stage == "readout"
        and reference_variant == "baseline"
        and candidate_variant == "warp_float"
    ):
        return {
            "m1_adj": "tolerance",
            "m0_scalar_adj": "tolerance",
            "node_energies": "tolerance",
        }
    if (
        stage in ("m0_reverse", "m1_reverse")
        and reference_variant == "baseline"
        and candidate_variant == "warp_reduce"
    ):
        return dict(spec.comparison)
    if (
        stage in ("m0_reverse", "m1_reverse")
        and reference_variant == "baseline"
        and candidate_variant in ("fp32_accum", "warp_reduce_fp32")
    ):
        policy = dict(spec.comparison)
        density = f"density_dot{stage[1]}"
        policy[density] = dict(_M_FP32_DENSITY_POLICY)
        return policy
    if (
        stage == "r1_reverse"
        and reference_variant == "baseline"
        and candidate_variant in ("sparse_hoist", "sparse_hoist_v4")
    ):
        return dict(spec.comparison)
    if (
        stage == "r1_reverse"
        and reference_variant == "baseline"
        and candidate_variant in ("upstream_full", "packed_edge", *_R1_ROW_VARIANTS)
    ):
        policy = dict(spec.comparison)
        policy["directed_forces"] = {
            **policy["directed_forces"],
            "ulp_enforcement": "advisory",
        }
        return policy
    if (
        stage == "r1_reverse"
        and reference_variant == "baseline"
        and candidate_variant == "upstream_v03"
    ):
        policy = dict(spec.comparison)
        policy["directed_forces"] = {
            **policy["directed_forces"],
            "ulp_enforcement": "advisory",
        }
        return policy
    if (
        stage == "r0_reverse"
        and reference_variant == "baseline"
        and candidate_variant == "upstream_v03"
    ):
        # The warp_add3 butterfly changes the warp-level accumulation
        # order (butterfly XOR tree with three lane atomics vs per-
        # component warp_sum with one). The stage declaration's measured
        # atomic policy still governs unchanged because it was derived to
        # tolerate reduction reordering, not because the order is
        # identical; the V3 gate passes inside it on the capture model.
        return dict(spec.comparison)
    if (
        stage == "r1_forward"
        and reference_variant == "baseline"
        and candidate_variant == "packed_edge"
    ):
        return dict(spec.comparison)
    if (
        stage in ("r0_forward", "r1_forward")
        and reference_variant == "baseline"
        and candidate_variant == "upstream_v03"
    ):
        # The V3 forward schedules preserve the baseline arithmetic order
        # (staging and table addressing only), so the stage declaration's
        # bitwise contract governs the outputs.
        return dict(spec.comparison)
    raise ValueError(
        f"no declared cross-variant comparison contract for foundation stage "
        f"{stage}: {reference_variant!r} -> {candidate_variant!r}"
    )


def _native_stage_binding():
    """Return the process-native stage-renderer binding.

    The registry module is also loaded from explicit source trees through a
    synthetic package, but the renderer binding itself is process-global:
    the absolute import always resolves to the loaded native backend, so a
    copied source tree swaps the Python seam (descriptors, symbols,
    closures) while the rendered stage bodies keep coming from the one
    native renderer that produced the qualified artifacts.
    """

    import symmetrix

    return symmetrix


def effective_launch_topology(
    spec: StageSpec,
    *,
    stage: str,
    variant: str,
    edge_tile: int,
    profile=FOUNDATION_STAGE_PROFILE_GENERIC,
    model_data: Any = None,
    target: str = "sm_120",
    precision: str = "float32",
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Return the launch/topology identity actually emitted for a stage.

    ``model_data`` overlays the contract-derived topology onto the qualified
    C128 defaults; without it the declared default table is used unchanged.
    """
    profile = _validate_profile(profile)
    if profile == FOUNDATION_STAGE_PROFILE_GENERIC and variant == "upstream_v03":
        raise ValueError("upstream_v03 requires the v3_segmented_fp32 profile")
    launch = {
        field.name: getattr(spec.launch, field.name) for field in fields(spec.launch)
    }
    topology = _derived_topology(spec.topology, model_data)
    if topology.get("channels", 0) > 128:
        launch["threads"] = topology["channels"]
    effective_edge_tile = edge_tile
    if stage in ("r1_forward", "r1_reverse"):
        from .pipeline_targets import is_cuda_stage_target

        forward = stage == "r1_forward"
        rows = variant in _R1_ROW_VARIANTS
        packed = variant in ("packed_edge", "upstream_v03") or (rows and not forward)
        if packed:
            effective_edge_tile = 128
        elif rows:
            effective_edge_tile = 64
        if not forward and packed:
            launch["max_receiver_split"] = 4
        production_rows = (
            variant == "baseline" and edge_tile == 64
            if forward
            else variant == "packed_edge"
        )
        if (
            is_cuda_stage_target(target)
            and precision == "float32"
            and (rows or production_rows)
        ):
            launch["threads"] = topology["channels"]
        launch["edge_tile"] = effective_edge_tile
        topology["edge_tile"] = effective_edge_tile
    return launch, topology, effective_edge_tile


def _stage_symbols(
    spec: StageSpec,
    *,
    variant: str,
    artifact_id: str,
    stage_fingerprint: str,
    edge_tile: int,
    model_data: Any = None,
    profile=FOUNDATION_STAGE_PROFILE_GENERIC,
    target: str = "sm_120",
    precision: str = "float32",
) -> str:
    scalar_kind, scalar_size = _scalar_policy(precision)
    launch, topology, _ = effective_launch_topology(
        spec,
        stage=spec.name,
        variant=variant,
        edge_tile=edge_tile,
        profile=profile,
        model_data=model_data,
        target=target,
        precision=precision,
    )
    descriptor = {
        "version": 1,
        "abi": spec.abi,
        "layout": spec.layout,
        "launch_id": spec.launch_id,
        "stage": spec.name,
        "variant": variant,
        "entry_points": (
            list(spec.entry_points) if target != "host" else [HOST_STAGE_LAUNCH_ENTRY]
        ),
        "launch": launch,
    }
    if profile == FOUNDATION_STAGE_PROFILE_V3:
        descriptor["profile"] = profile
    if variant == "autotune" and spec.name in ("r0_forward", "r0_reverse"):
        descriptor["entry_points"].extend(["r0_t16", "r0_t8", "r0_t64"])
    if variant in _R1_MULTI_ENTRY_VARIANTS:
        descriptor["entry_points"].append(f"{spec.entry_points[0]}_warp")
    if variant == "autotune_rows":
        # Short names keep the V3 descriptor within its 512-byte ABI limit.
        descriptor["entry_points"].extend(
            ["r1_b16", "r1_w2", "r1_w8", "r1_wu2", "r1_bu2"]
        )
    if spec.name == "r1_reverse" and variant == "deterministic" and target != "host":
        # The deterministic device reverse kernel takes the evaluator's
        # source-row index as two kernel arguments after the packet, so its
        # descriptor declares the key and the driver picks the indexed
        # launch; the host body takes the packet alone.
        descriptor["source_row_index"] = True
    text = json.dumps(descriptor, separators=(",", ":"), sort_keys=True)
    if len(text) >= _DESCRIPTOR_LIMIT:
        raise ValueError(
            f"foundation stage descriptor is {len(text)} bytes; limit is {_DESCRIPTOR_LIMIT}"
        )
    topology_text = json.dumps(topology, separators=(",", ":"), sort_keys=True)
    linkage = (
        'extern "C" __device__ __constant__ ' if target != "host" else 'extern "C" '
    )
    return (
        f"{linkage}char "
        f"symmetrix_foundation_stage_descriptor_v1[] = {json.dumps(text)};\n"
        f"{linkage}char "
        f"symmetrix_foundation_stage_topology_v1[] = {json.dumps(topology_text)};\n"
        f"{linkage}unsigned int "
        "symmetrix_operator_kind_v1 = "
        "SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1;\n"
        f"{linkage}unsigned int "
        "symmetrix_operator_abi_version_v1 = SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1;\n"
        f"{linkage}unsigned int "
        f"symmetrix_operator_scalar_kind_v1 = {scalar_kind};\n"
        f"{linkage}unsigned int "
        f"symmetrix_operator_scalar_size_v1 = {scalar_size};\n"
        f"{linkage}char "
        f"symmetrix_operator_artifact_id_v1[] = {json.dumps(artifact_id)};\n"
        f"{linkage}char "
        "symmetrix_operator_structure_fingerprint_v1[] = "
        f"{json.dumps(stage_fingerprint)};\n"
        f"{linkage}char "
        f"symmetrix_operator_target_v1[] = {json.dumps(target)};\n"
    )


def render_foundation_pipeline_stage(
    model_data: Any,
    stage: str,
    *,
    variant: str,
    artifact_id: str,
    stage_fingerprint: str | None = None,
    target: str = "sm_120",
    edge_tile: int = 64,
    profile=FOUNDATION_STAGE_PROFILE_GENERIC,
    precision: str = "float32",
) -> str:
    """Render one stage artifact source with only its exported entry points."""

    profile = _validate_profile(profile)
    spec = get_stage_spec(stage, model_data)
    if profile == FOUNDATION_STAGE_PROFILE_GENERIC and variant == "upstream_v03":
        raise ValueError("upstream_v03 requires the v3_segmented_fp32 profile")
    if variant not in spec.variants:
        raise ValueError(
            f"foundation stage {stage} does not support variant {variant!r}"
        )
    if not artifact_id:
        raise ValueError("foundation stage requires artifact identity")
    if stage_fingerprint is None:
        stage_fingerprint = "unqualified-stage-render"
    from .pipeline_targets import is_cuda_stage_target, is_gfx_stage_target

    if (
        target != "host"
        and not is_cuda_stage_target(target)
        and not is_gfx_stage_target(target)
    ):
        raise ValueError(f"unknown foundation stage target {target!r}")
    if variant == "autotune" and (
        not is_cuda_stage_target(target)
        or precision != "float32"
        or (isinstance(model_data, Mapping) and model_data.get("num_interactions") == 1)
    ):
        raise ValueError("R0 autotune requires a two-layer CUDA float32 model")
    if target == "host":
        allowed = HOST_STAGE_ALLOWED.get(stage, ("baseline",))
        if variant not in allowed:
            supported = ", ".join(
                f"{name}/{','.join(host_variants)}"
                for name, host_variants in sorted(HOST_STAGE_ALLOWED.items())
                if len(host_variants) > 1
            )
            raise ValueError(
                "the host stage target currently supports only "
                f"{supported or 'baseline'}"
            )
    host_only = ("eb_tiled",)
    if (
        target != "host"
        and stage in ("r1_forward", "r1_reverse")
        and variant in host_only
    ):
        # eb_tiled has a host body only (HOST_STAGE_ALLOWED); the stage
        # matrix still declares it so host bundles clear the shared variant
        # admission.  The deterministic reverse has a device body too, so
        # only eb_tiled is rejected by name here.
        raise ValueError(
            f"foundation stage {stage} variant {variant!r} is host-only; "
            "request it on the host target"
        )
    if target != "host" and edge_tile not in (64, 128):
        raise ValueError("foundation stage requires edge_tile 64 or 128")

    _, topology, effective_edge_tile = effective_launch_topology(
        spec,
        stage=stage,
        variant=variant,
        edge_tile=edge_tile,
        profile=profile,
        model_data=model_data,
        target=target,
        precision=precision,
    )
    native = _native_stage_binding()
    parts = [
        foundation_stage_abi_header(
            Path(__file__).with_name("foundation_pipeline_abi.h").read_text(),
            precision,
        ),
        _stage_symbols(
            spec,
            variant=variant,
            artifact_id=artifact_id,
            stage_fingerprint=stage_fingerprint,
            edge_tile=effective_edge_tile,
            model_data=model_data,
            profile=profile,
            target=target,
            precision=precision,
        ),
    ]
    if spec.name.startswith("m") or (
        stage == "readout" and model_data.get("num_interactions") == 1
    ):
        # Addressing shares the one channel derivation: the topology table
        # above int()-coerced the payload's channels exactly like the native
        # body renderer's python_int, so float/str payload channels (96.0,
        # "96") cannot split the addressing width from the kernel width
        # (128-lane offsets over 96-channel kernels).  For every int or
        # absent channels the emitted bytes are unchanged.
        parts.append(
            native._render_pipeline_addressing(target, topology.get("channels"))
        )
    # The stage body — device kernels and host OpenMP bodies for every
    # family and variant — comes from the native renderer; the registry
    # contributes the ABI header, the descriptor/symbol tables, and (for
    # the M stages) the shared addressing helper above.
    # The body must spell the same scalar the header and symbols declare:
    # the native renderer defaults to the FP32 pair, which would run float
    # arithmetic over the double buffers an FP64 header declares.
    scalar_kind, scalar_size = _scalar_policy(precision)
    parts.append(
        native._render_stage_source(
            stage,
            variant,
            model_data,
            target,
            effective_edge_tile,
            scalar_kind,
            scalar_size,
        )
    )
    return "\n".join(parts)


__all__ = [
    "DEFAULT_STAGE_VARIANTS",
    "FOUNDATION_STAGE_PROFILE_GENERIC",
    "FOUNDATION_STAGE_PROFILE_V3",
    "FOUNDATION_STAGE_PROFILES",
    "FOUNDATION_SEQUENCE_VERSION",
    "SINGLE_LAYER_SEQUENCE_VERSION",
    "SINGLE_LAYER_STAGE_ORDER",
    "STAGE_ABI",
    "STAGE_BUILD",
    "STAGE_ORDER",
    "STAGES",
    "apply_precision_aware_r1_reverse_default",
    "AccessSpec",
    "LaunchSpec",
    "effective_launch_topology",
    "foundation_stage_order",
    "foundation_stage_sequence_version",
    "StageSpec",
    "get_stage_comparison",
    "get_r1_model_identity",
    "get_stage_spec",
    "render_foundation_pipeline_stage",
]
