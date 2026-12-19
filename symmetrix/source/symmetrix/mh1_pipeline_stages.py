"""Explicit registry for the MH1 pipeline stage artifacts.

MH1 counterpart of ``foundation_pipeline_stages``: the per-stage identity,
variants, contract topology, access contract, and symbol emission for the
stages the MH1 pipeline extracts as artifacts. Two rules shape it:

- **The stage order is not restated here.** Sequence v3 is native data
  (``libsymmetrix/source/mh1_pipeline_sequence.hpp``) and the Python side
  reads it through ``mh1_pipeline_topology.mh1_pipeline_sequence_manifest``,
  which fails closed on version drift. The registry derives its order from
  that manifest, so a native reorder cannot silently disagree with Python,
  and it reads each slot's liveness (live / superseded) and proof flag from
  the same manifest instead of re-encoding them.
- **The renderable set is not restated here either.** Which stages have a
  renderer is native state (``jit_stage_render_mh1.cpp``) read through
  ``_mh1_stage_renderer_information``; the registry reports what native
  reports and refuses to fingerprint a stage outside it.

The stage ABI itself (kind codes, direction codes, the packed stage code, and
the packet struct) lives in the packaged ``mh1_pipeline_abi.h``; the mirrors
below are pinned against that header text by
``symmetrix/test/test_mh1_pipeline_stages.py``.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from types import MappingProxyType, ModuleType
from typing import Any, Mapping

from .mh1_pipeline_topology import (
    MH1_PIPELINE_ABI_TAG,
    MH1_PIPELINE_ABI_VERSION,
    LAYER_COUNT,
    mh1_pipeline_artifact_stages,
    mh1_pipeline_identity,
    mh1_pipeline_sequence_manifest,
    mh1_pipeline_sequence_version,
    mh1_packet_extents,
)

# Mirrors of the packaged stage ABI header (mh1_pipeline_abi.h). The header is
# the source; these names let Python build descriptors and rejections without
# parsing C text at runtime, and the test suite asserts each value against the
# header bytes so a drift is a test failure, not a silent misidentification.
MH1_STAGE_ABI_VERSION = 2
MH1_STAGE_OPERATOR_KIND = 5
MH1_STAGE_DESCRIPTOR_VERSION = 5
MH1_STAGE_KIND_CODES = MappingProxyType(
    {
        "embedding": 0,
        "radial": 1,
        "conditioning": 2,
        "message": 3,
        "node_program": 4,
        "readout": 5,
    }
)
MH1_STAGE_DIRECTION_CODES = MappingProxyType({"forward": 0, "reverse": 1})

# Descriptor size ceiling: the MH0 foundation descriptor limit is 512 bytes
# (foundation_pipeline_stages._DESCRIPTOR_LIMIT) because the loader reads it
# into one fixed buffer. The MH1 descriptor carries the same class of content
# plus the packed stage code, so it keeps the same ceiling.
_DESCRIPTOR_LIMIT = 512

_CANONICAL_LAYOUT = "angular-slabs-v1"


@dataclass(frozen=True)
class Mh1AccessField:
    """Access contract for one stage-args tensor field."""

    kind: str
    aliases: tuple[str, ...] = ()
    atomic: bool = False
    nonzero: bool = False


# Stage build identity of the MH1 stage family. Like the foundation one this
# feeds the artifact cache key; the identity literal keeps an MH1 stage
# artifact from ever colliding with an MH0 one.
STAGE_BUILD = {
    "schema": "symmetrix.mh1-stage-build/1",
    "version": 1,
    "generator": "symmetrix.mh1-stage",
    "pipeline": MH1_PIPELINE_ABI_TAG,
    "sequence": None,  # filled from the native sequence at import time
    "layout": _CANONICAL_LAYOUT,
    "precision": "float32",
}
STAGE_BUILD["sequence"] = mh1_pipeline_sequence_version()
STAGE_BUILD = MappingProxyType(STAGE_BUILD)

STAGE_ABI = MappingProxyType(
    {"tag": MH1_PIPELINE_ABI_TAG, "version": MH1_PIPELINE_ABI_VERSION}
)


def stage_code(kind: str, layer: int, direction: str) -> int:
    """Packed ABI identity of one stage slot: kind, layer, direction.

    The packing rule is the header's macro:
    ``(kind * layer_count + layer) * 2 + direction``. Native cross-check: the
    sequence manifest carries the same integer per slot (``stage_code``), and
    ``stage_spec`` below asserts the two agree for every artifact slot, so the
    rule has one implementation and one enforcement point.
    """

    try:
        kind_code = MH1_STAGE_KIND_CODES[kind]
    except KeyError:
        raise ValueError(f"unknown MH1 stage kind {kind!r}") from None
    try:
        direction_code = MH1_STAGE_DIRECTION_CODES[direction]
    except KeyError:
        raise ValueError(f"unknown MH1 stage direction {direction!r}") from None
    if int(layer) == 2:
        return 0x100 | (kind_code * 4 + direction_code)
    if not 0 <= int(layer) < LAYER_COUNT:
        raise ValueError(
            f"MH1 stage layer {layer!r} is outside the declared layer count "
            f"{LAYER_COUNT}"
        )
    return (kind_code * LAYER_COUNT + int(layer)) * 2 + direction_code


_ACCESS_NOTE = (
    "MH1 stage access contracts are declared per stage family as the "
    "renderers land (M2 Tasks 4-5, M3 Tasks 2-4): the radial family's, the "
    "message family's, the conditioning family's, the node-program family's, "
    "and the readout family's are declared below. MH1 stages launch with "
    "stage-scoped args structs (mh1_pipeline_abi.h) rather than the packet, "
    "so the field names below are prefixed by the struct they belong to "
    "instead of the foundation table's packet fields. Two fidelity rules "
    "apply, both proven by the stage parity harnesses: a field the body "
    "accumulates into is read_modify_write with nonzero False (the executor "
    "zero-fills it), and no field is atomic - every forward and reverse "
    "output element is owned by exactly one lane, in a fixed order."
)


def _mh1_access_entry(kind, *, atomic=False, nonzero=False):
    return Mh1AccessField(kind=kind, aliases=(), atomic=atomic, nonzero=nonzero)


# Radial stage access contract (Task 4): the tensor fields of the stage-scoped
# launch structs the rendered kernels read and write. Forward reads the
# receiver CSR, the pair-spline packet, and the ir_mul node inputs, and
# accumulates into the density output (the channel-0 owner adds each edge's
# density contribution, so a second launch over a non-zero buffer would
# double-count); reverse consumes the source-owner schedule and the adjoints,
# and accumulates into the executor-zero-filled input adjoint and
# directed-force buffers. `nonzero` marks the dense value tensors whose
# all-zero buffer would make the stage's arithmetic vacuous; index, geometry,
# and zero-filled accumulator fields are exempt.
_RADIAL_ACCESS = {
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only")
        for field in (
            "radial",
            "node_types",
            "num_neigh",
            "first_neigh",
            "neigh_indices",
            "neigh_types",
            "radius",
            "harmonics_values",
            "neighbor_features",
            "output_mask",
        )
    },
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in ("radial", "harmonics_values", "neighbor_features", "output_mask")
    },
    # The channel-0 owner adds into this buffer, one edge contribution at a
    # time: overwrite would only be true for the first edge of the first
    # owner, so the contract must say read_modify_write (and the executor must
    # zero it before a launch).
    "forward_args.node_density": _mh1_access_entry("read_modify_write"),
    "forward_args.output": _mh1_access_entry("overwrite"),
    **{
        f"source_args.{field}": _mh1_access_entry("read_only")
        for field in (
            "radial",
            "node_types",
            "neigh_indices",
            "neigh_types",
            "receiver_offsets",
            "radius",
            "output_adjoint",
            "output_mask",
            "node_density_adjoint",
        )
    },
    **{
        f"source_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in (
            "radial",
            "output_adjoint",
            "output_mask",
            "node_density_adjoint",
        )
    },
    # The reverse is receiver-owned in both execution spaces: every receiver
    # block scatters its edges' source contributions, so one source row is
    # shared across blocks; the host adds ordinarily, the device atomically.
    "source_args.source_adjoint": _mh1_access_entry("read_modify_write", atomic=True),
    **{
        f"edge_args.{field}": _mh1_access_entry("read_only")
        for field in (
            "xyz",
            "radius",
            "radial",
            "harmonics_values",
            "harmonics_gradients",
            "neighbor_features",
            "output_adjoint",
        )
    },
    **{
        f"edge_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in (
            "radial",
            "harmonics_values",
            "neighbor_features",
            "output_adjoint",
        )
    },
    "edge_args.directed_forces": _mh1_access_entry("read_modify_write"),
}


# Message stage access contract (Task 5): the UVU contraction's launch
# structs. Forward reads the receiver CSR, the ir_mul input block, the edge
# harmonics, and the B-conditioned per-edge weights, and overwrites the
# message block. Reverse is receiver-owned in both execution spaces: it walks
# the receiver CSR and accumulates into the three zero-filled adjoint buffers
# (input adjoint, weight adjoint, harmonics adjoint). Every receiver block
# scatters its edges' source contributions, so one source row is shared
# across blocks; the host adds ordinarily, the device atomically.
_MESSAGE_ACCESS = {
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only")
        for field in (
            "num_neigh",
            "first_neigh",
            "neigh_indices",
            "input_1",
            "input_2",
            "weights",
            "output_mask",
        )
    },
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in ("input_1", "input_2", "weights", "output_mask")
    },
    "forward_args.output": _mh1_access_entry("overwrite"),
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_only")
        for field in (
            "neigh_indices",
            "receiver_offsets",
            "input_1",
            "input_2",
            "weights",
            "output_mask",
            "output_adjoint",
        )
    },
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in (
            "input_1",
            "input_2",
            "weights",
            "output_mask",
            "output_adjoint",
        )
    },
    "reverse_args.source_adjoint": _mh1_access_entry("read_modify_write", atomic=True),
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_modify_write")
        for field in ("weight_adjoint", "harmonics_adjoint")
    },
}

# Conditioning stage access contract (M3 Task 2): the conditioner pair's
# launch structs. Forward reads the per-edge radial block, the species
# contribution tables, and the packed network parameters, and accumulates
# into the node density output (one owner per receiver adds its whole edge
# sum, so a second launch over a non-zero buffer would double-count) while
# overwriting the per-edge phi block; reverse consumes the phi and density
# adjoints and accumulates into the two executor-zero-filled adjoint buffers
# (radial adjoint, edge cutoff adjoint). `edge_cutoff_scale` is read only
# under the apply-cutoff flag, so it carries no nonzero mark; the radial
# block, contribution tables, and parameter arrays are the dense value
# tensors whose all-zero buffer would make the stage's arithmetic vacuous.
_CONDITIONING_ACCESS = {
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only")
        for field in (
            "source_types",
            "target_indices",
            "node_types",
            "active_receivers",
            "receiver_offsets",
            "edge_cutoff_scale",
        )
    },
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in (
            "radial",
            "convolution_source_contributions",
            "convolution_target_contributions",
            "density_source_contributions",
            "density_target_contributions",
            "convolution_parameters",
            "density_parameters",
        )
    },
    "forward_args.edge_phi": _mh1_access_entry("overwrite"),
    "forward_args.node_density": _mh1_access_entry("read_modify_write"),
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_only")
        for field in (
            "source_types",
            "target_indices",
            "node_types",
            "edge_cutoff_scale",
        )
    },
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in (
            "radial",
            "convolution_source_contributions",
            "convolution_target_contributions",
            "density_source_contributions",
            "density_target_contributions",
            "convolution_parameters",
            "density_parameters",
            "edge_phi_adjoint",
            "node_density_adjoint",
        )
    },
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_modify_write")
        for field in ("radial_adjoint", "edge_cutoff_scale_adjoint")
    },
}

# Readout stage access contract (M3 Task 4): the model-wide readout slot's
# single launch struct (one artifact covering both layers' blocks plus the
# adjoint seeding, Ruling 3). The launch reads both layers' node states and
# packed readout parameters, accumulates += into the double energy
# accumulator and += onto both executor-zero-filled layer adjoint buffers
# (the oracle's seeding is a `_reverse_add` spell, so a second launch over a
# non-zero buffer would double-count), and computes no adjoint the oracle
# does not (Ruling 14).
_READOUT_ACCESS = {
    **{
        f"args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in ("layer_output", "readout_parameters")
    },
    **{
        f"args.{field}": _mh1_access_entry("read_modify_write")
        for field in ("node_energies", "layer_output_adjoint")
    },
}

# Node-program stage access contract (M3 Task 3): the per-layer node tail's
# launch structs (Rulings 22-24). Forward reads the layer input, the message
# block, and the node densities, computes `up` in-slot, and overwrites the
# layer output plus the retained seam tensors (`pre_gate`,
# `interaction_output`) and `up`; reverse consumes the forward-retained
# `pre_gate` and `interaction_output` (the upstream A/X/Tg reuse), the seed
# adjoint, and the input blocks the beta!=0 density dot needs. Layer 0 keeps
# the raw `linear_1` product in `pre_gate` (the register-resident gate rebuilds
# the scaled row), so its reverse recomputes that row; layer 1's register gate
# also holds the rebuilt scaled row, stores it back to `pre_gate`, and its
# reverse consumes that stored row. Reverse then
# overwrites the three executor-owned adjoint outputs (`message_adjoint`,
# `up_adjoint`, `density_adjoint` — every element is written exactly once by
# its node's lane) and `previous_layer_adjoint` (skip_reverse
# zeroes-then-accumulates, then linear_up adds). The h0_reverse body neither
# reads nor writes `previous_layer_adjoint` or `up_adjoint` (no previous
# layer; the oracle computes no layer-0 up adjoint), so the executor may bind
# empty buffers there.
_NODE_PROGRAM_ACCESS = {
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only")
        for field in ("node_density",)
    },
    **{
        f"forward_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in (
            "layer_input",
            "messages",
            "linear_parameters",
            "product_tree_weights",
        )
    },
    # `residual_output` is layer 1's residual GEMM row. Layer 0's forward has
    # no such row - its residual is the reduced `h0_residual` table - so that
    # route binds null and the declaration is unused there; a null pointer on
    # the layer-0 forward is the contract, not a violation.
    **{
        f"forward_args.{field}": _mh1_access_entry("overwrite")
        for field in (
            "up",
            "pre_gate",
            "interaction_output",
            "layer_output",
            "residual_output",
        )
    },
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_only")
        for field in ("node_density", "prepared_reverse_weights")
    },
    **{
        f"reverse_args.{field}": _mh1_access_entry("read_only", nonzero=True)
        for field in (
            "messages",
            "layer_output_adjoint",
            "linear_parameters",
            "product_tree_weights",
            "retained_pre_gate",
            "retained_interaction_output",
        )
    },
    **{
        f"reverse_args.{field}": _mh1_access_entry("overwrite")
        for field in (
            "previous_layer_adjoint",
            "message_adjoint",
            "up_adjoint",
            "density_adjoint",
        )
    },
}


@dataclass(frozen=True)
class StageSpec:
    """Static identity, exports, and contracts for one MH1 stage artifact."""

    name: str
    kind: str
    layer: int
    direction: str
    stage_code: int
    launch_id: int
    renderer: str
    variants: tuple[str, ...]
    entry_points: tuple[str, ...]
    topology: Mapping[str, Any]
    abi: str
    abi_version: int
    layout: str
    generator_closure: tuple[str, ...]
    access: Mapping[str, Any]

    @property
    def artifact_id(self) -> str:
        """Artifact identity of the stage's default variant."""

        return f"{self.name}:{self.variants[0]}"


# Generator closure after the C++ cutover, exactly as for the foundation
# stages: the stage body comes from libsymmetrix (its identity rides on
# native_source_content_sha256); these are the Python-side generators whose
# bytes still shape an MH1 stage artifact — this registry, the topology
# projection it reads, the shared codegen core helpers, and the ABI header
# text inlined into every rendered stage.
_GENERATOR_CLOSURE = (
    "mh1_pipeline_stages.py",
    "mh1_pipeline_topology.py",
    "mh1_pipeline_abi.h",
    # The radial renderer's payload is the projected v3 contract interaction
    # (Task 4); its projection module shapes the rendered bytes.
    "mace_nonlinear_execution_contract.py",
    # The staged tree product payload: the projection and the compile-time
    # upstream plan it embeds. Task 2 renders the plan into the product body,
    # so both are generator inputs now; a plan or projection change must
    # re-key every MH1 stage artifact.
    "mh1_pipeline_projection.py",
    "mh1_product_tree_tables.json",
)

# Stage family -> the native renderer TU that owns its body: the radial body
# (Task 4), the message body (Task 5), the conditioning body (M3 Task 2), the
# node-program body (M3 Task 3), and the readout body (M3 Task 4), each a
# sibling of the dispatch TU.
_CPP_RENDERER = {
    "radial": "cpp:libsymmetrix/source/jit_stage_render_mh1_r.cpp#radial",
    "conditioning": ("cpp:libsymmetrix/source/jit_stage_render_mh1_c.cpp#conditioning"),
    "message": "cpp:libsymmetrix/source/jit_stage_render_mh1_m.cpp#message",
    "node_program": ("cpp:libsymmetrix/source/jit_stage_render_mh1_h.cpp#node_program"),
    "readout": ("cpp:libsymmetrix/source/jit_stage_render_mh1_readout.cpp#readout"),
}

# Topology fallbacks per family. Like the foundation registry's qualified C128
# literals these are fallbacks only: every model-facing path derives the
# emitted topology from the model's own v4 contract projection
# (``model_stage_topology``), and the literals remain for a contract-less
# ``stage_topology`` call.
_TOPOLOGY = {
    "radial": MappingProxyType(
        {
            "kind": "mh1_radial_receiver_channel",
            "channels": 128,
            "radial": 8,
            "edge_channels": 128,
        }
    ),
    "conditioning": MappingProxyType(
        {
            "kind": "mh1_conditioning_edge_network",
            "channels": 128,
            "types": 4,
            "radial": 8,
            "edge_channels": 128,
            "phi": 128,
            "density_output": 1,
        }
    ),
    "message": MappingProxyType(
        {
            "kind": "mh1_message_node_channel",
            "channels": 128,
            "edge_channels": 128,
        }
    ),
    "node_program": MappingProxyType(
        {
            "kind": "mh1_node_program_node_channel",
            "channels": 128,
        }
    ),
    "readout": MappingProxyType(
        {
            "kind": "mh1_readout_node_scalar",
            "channels": 128,
        }
    ),
}

_DEFAULT_VARIANT = "baseline"


def _native() -> Any:
    import symmetrix

    return symmetrix


def _renderer_information() -> dict[str, Any]:
    """Native renderable-stage table, after the identity cross-checks."""

    mh1_pipeline_identity()
    mh1_pipeline_sequence_version()
    return dict(_native()._mh1_stage_renderer_information())


def artifact_stage_slots(layers: int = LAYER_COUNT) -> list[dict[str, Any]]:
    """Sequence v3's artifact slots in order, as the native manifest reports.

    The bundle's required stage order — all 17 slots, superseded ones
    included (liveness is reported metadata, never an admission
    relaxation). Read from the native sequence, never restated: the registry
    has no second copy of the order or the liveness table to drift.
    """

    return [
        slot
        for slot in mh1_pipeline_sequence_manifest(layers)["slots"]
        if slot["artifact"]
    ]


def stage_order() -> tuple[str, ...]:
    """The MH1 bundle's required stage order (the sequence's artifact slots).

    Every slot except `e` is a stage artifact (17 slots; sequence v3 keeps
    that set even though the executor launches 11 of them and skips the six
    superseded slots), and
    every artifact family now has a landed renderer (M2 Tasks 4-5, M3 Tasks
    2-4). This
    function is the *bundle* order;
    `registered_stages` / `renderable_stages` are the families that can
    actually be built, and `get_stage_spec` refuses a stage outside those.
    """

    return tuple(mh1_pipeline_artifact_stages())


def mh1_interaction_count(model_data: Mapping[str, Any]) -> int:
    """Resolve model depth, retaining v3 for a family-only prepare header."""
    # Registry callers can request the sequence from the model header alone.
    count = model_data.get("num_interactions")
    if "interactions" in model_data:
        layers = len(model_data["interactions"])
        if count is not None and count != layers:
            raise ValueError("num_interactions disagrees with the MH1 interaction list")
        count = layers
    if count is None and "num_interactions" not in model_data:
        return LAYER_COUNT
    if isinstance(count, bool) or not isinstance(count, int) or count not in (1, 2, 3):
        raise ValueError("MH1 stage order requires one, two, or three interactions")
    return count


def mh1_stage_order(model_data: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the native artifact order for this interaction count."""
    return tuple(mh1_pipeline_artifact_stages(mh1_interaction_count(model_data)))


def mh1_stage_defaults(layers: int) -> dict[str, str]:
    """Native sequence defaults, including the third layer absent from v3."""
    return {name: _DEFAULT_VARIANT for name in mh1_pipeline_artifact_stages(layers)}


def mh1_stage_specs() -> ModuleType:
    """Return the MH1 stage registry as one object.

    The MH1 sequence, its liveness, and its renderable set are native data
    read through this module, so the registry *is* the module: unlike the
    foundation registry it loads no stage module from a source root.  The
    entry point exists so both cursor families publish one ``stage_specs``
    shape -- a zero-argument loader whose result answers
    ``get_stage_spec(name)`` -- instead of a consumer branching on whether a
    family's symbol names a callable or a module.
    """

    return sys.modules[__name__]


def registered_stages() -> tuple[str, ...]:
    """Artifact stages whose family has a registered native renderer arm.

    Native truth: the registry's family table (`_CPP_RENDERER`) only names the
    families whose renderer body and dispatch arm exist, so a sequence slot
    whose kind is absent here has no artifact and no spec — the bundle flow
    reports it pending rather than fabricating a stage contract for it.
    """

    return tuple(
        stage for stage in stage_order() if _slot(stage)["kind"] in _CPP_RENDERER
    )


def stage_family(stage: str) -> str | None:
    """Registered stage family of one artifact stage, or None when pending."""

    kind = _slot(stage)["kind"]
    return kind if kind in _CPP_RENDERER else None


def stage_kind(stage: str) -> str:
    """Sequence slot kind of one artifact stage, registered or not."""

    return str(_slot(stage)["kind"])


def renderable_stages() -> tuple[str, ...]:
    """Artifact stages that have a native renderer, in sequence order."""

    return tuple(_renderer_information()["renderable"])


def renderer_available(stage: str) -> bool:
    """Whether one stage has a native renderer yet."""

    if stage not in stage_order():
        raise ValueError(
            f"unknown MH1 stage {stage!r}; the sequence's artifact stages are "
            f"{list(stage_order())}"
        )
    return stage in renderable_stages()


def _layer_topology(
    packet_topology: Mapping[str, Any] | None, layer: int
) -> dict[str, Any]:
    """Per-layer topology slice of a declared packet projection."""

    if packet_topology is None:
        return {}
    declared = packet_topology
    if "identity" in declared and declared["identity"] != mh1_pipeline_identity(
        declared.get("layers", 2)
    ):
        raise ValueError(
            f"declared topology identity {declared['identity']!r} does not "
            f"match the MH1 pipeline identity {MH1_PIPELINE_ABI_TAG!r}"
        )
    slice_: dict[str, Any] = {}
    for axis in (
        "layers",
        "types",
        "channels",
        "l_max",
        "radial",
        "edge_channels",
        "product_tree_species",
    ):
        if axis in declared:
            slice_[axis] = int(declared[axis])
    per_layer = declared.get(f"layer_{layer}")
    if isinstance(per_layer, Mapping):
        for axis, value in per_layer.items():
            slice_[axis] = int(value)
    return slice_


def stage_topology(
    stage: str, packet_topology: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Emitted topology of one stage: family defaults overlaid by the packet.

    Every field the declared packet projection carries wins, so the descriptor
    a bundle records can never disagree with the extents the packet was sized
    from. Fields the projection does not declare keep the family default,
    exactly like the foundation registry's contract-less render path. Model
    renders do not call this directly: ``model_stage_topology`` supplies the
    projection from the model itself.
    """

    slot = _slot(stage, (packet_topology or {}).get("layers", 2))
    family = slot["kind"] if slot["kind"] in _CPP_RENDERER else None
    if family is None:
        raise ValueError(
            f"MH1 stage {stage!r} has kind {slot['kind']!r}, whose stage "
            "renderer has not landed, so it has no emitted topology yet"
        )
    topology = dict(_TOPOLOGY[family])
    topology.update(_layer_topology(packet_topology, int(slot["layer"])))
    if family != "node_program":
        # The tree arena is a node-program axis; the packet carries it per
        # layer, but other families' access contract does not read it.
        topology.pop("product_tree_weights", None)
    topology["kind"] = _TOPOLOGY[family]["kind"]
    topology["stage"] = stage
    topology["layer"] = int(slot["layer"])
    topology["direction"] = slot["direction"]
    # The loader's request-side admission accepts exactly the packet axes
    # plus the four stage identity fields, and the artifact-side validation
    # requires the embedded table to equal the declared one key-for-key, so
    # the family's renderer workspace variables (never read back from the
    # symbol; the kernels take their extents from the args structs) must not
    # survive into the emitted topology.
    axes = set(_layer_topology(packet_topology, int(slot["layer"])))
    axes.update(
        (
            "layers",
            "types",
            "channels",
            "l_max",
            "radial",
            "edge_channels",
            "product_tree_species",
        )
    )
    axes.update(("kind", "stage", "layer", "direction"))
    return {key: value for key, value in topology.items() if key in axes}


def model_stage_topology(stage: str, model_data: Any) -> dict[str, Any]:
    """Emitted topology of one stage, derived from the model's own contract.

    The foundation registry derives every stage's topology from the validated
    model payload (``foundation_pipeline_stages._derived_topology``); the MH1
    registry derives it from the packet extents the model's v4 contract
    projects to. Every path that materializes an artifact - the bundle flow,
    the single-stage prepare call, and a bare render - goes through this one
    derivation, so the topology embedded in an artifact, the topology its
    fingerprint covers, and the packet extents the bundle manifest declares
    are always the same numbers.
    """

    return stage_topology(
        stage, mh1_packet_extents(model_execution_contract(model_data))
    )


def _slot(stage: str, layers: int = LAYER_COUNT) -> dict[str, Any]:
    for slot in artifact_stage_slots(layers):
        if slot["stage"] == stage:
            return slot
    raise ValueError(
        f"unknown MH1 stage {stage!r}; the sequence's artifact stages are "
        f"{list(stage_order())}"
    )


def get_stage_spec(stage: str, layers: int = LAYER_COUNT) -> StageSpec:
    """Return the registered specification for one MH1 artifact stage.

    A stage whose kind has no registered stage family has no spec: the
    sequence lists it as an artifact slot, but its renderer has not landed yet,
    so there
    is no variant, access contract, or entry point to report. The refusal names
    the stage and the families that do exist, and the bundle flow reports the
    slot pending instead of reaching this point.
    """

    slot = _slot(stage, layers)
    kind = slot["kind"]
    if kind not in _CPP_RENDERER:
        raise ValueError(
            f"MH1 stage {stage!r} has kind {kind!r}, whose stage renderer has "
            f"not landed; registered stage families are "
            f"{sorted({_slot(other)['kind'] for other in registered_stages()})}"
        )
    code = stage_code(kind, int(slot["layer"]), slot["direction"])
    if code != int(slot["stage_code"]):
        raise ValueError(
            f"MH1 stage {stage!r} packed code {code} does not match the native "
            f"sequence's {slot['stage_code']}: the Python packing rule and the "
            "stage ABI header disagree"
        )
    return StageSpec(
        name=stage,
        kind=kind,
        layer=int(slot["layer"]),
        direction=slot["direction"],
        stage_code=code,
        launch_id=int(slot["index"]),
        renderer=_CPP_RENDERER[kind],
        variants=(_DEFAULT_VARIANT,),
        entry_points=(
            f"symmetrix_mh1_{stage}_unfactored"
            if stage in ("r0_forward", "h0_forward", "r0_reverse", "h0_reverse")
            else f"symmetrix_mh1_{stage}",
        ),
        topology=_TOPOLOGY[kind],
        abi=mh1_pipeline_identity(layers),
        abi_version=MH1_PIPELINE_ABI_VERSION if layers == 2 else 4,
        layout=_CANONICAL_LAYOUT,
        generator_closure=_GENERATOR_CLOSURE,
        access=MappingProxyType(
            dict(
                _RADIAL_ACCESS
                if kind == "radial"
                else _CONDITIONING_ACCESS
                if kind == "conditioning"
                else _MESSAGE_ACCESS
                if kind == "message"
                else _NODE_PROGRAM_ACCESS
                if kind == "node_program"
                else _READOUT_ACCESS
            )
        ),
    )


STAGES = MappingProxyType({name: get_stage_spec(name) for name in registered_stages()})
DEFAULT_STAGE_VARIANTS = MappingProxyType(
    {name: _DEFAULT_VARIANT for name in registered_stages()}
)


def native_stage_kind(stage: str) -> str:
    """Kind of one stage as the native closed vocabulary reports it."""

    return _native()._mh1_pipeline_stage_kind(_slot(stage)["kind"])


def _stage_symbols(
    spec: StageSpec,
    *,
    variant: str,
    artifact_id: str,
    stage_fingerprint: str,
    topology: Mapping[str, Any],
    target: str,
    precision: str = "float32",
) -> str:
    """The artifact's exported data symbols.

    Same ``symmetrix_operator_*`` pattern as the foundation stages — the
    artifact identity pattern the spec makes the norm for every generated
    artifact — with the MH1 operator kind, the MH1 pipeline ABI tag, and the
    pipeline's own descriptor/topology symbol names, so an MH1 stage module
    and an MH0 stage module can never be confused by the loader. The declared
    scalar width follows ``precision`` so the kind-5 loader can compare the
    module against the evaluator's own scalar size.
    """

    from .pipeline_targets import is_cuda_stage_target, is_gfx_stage_target

    if (
        target != "host"
        and not is_cuda_stage_target(target)
        and not is_gfx_stage_target(target)
    ):
        raise ValueError(
            f"MH1 stage target must be host, sm_<arch>, or gfx<arch>; got {target!r}"
        )
    if precision not in ("float32", "float64"):
        raise ValueError(
            f"MH1 stage precision must be float32 or float64; got {precision!r}"
        )
    scalar_kind = "2" if precision == "float64" else "1"
    scalar_size = "8" if precision == "float64" else "4"
    if not artifact_id:
        raise ValueError("MH1 stage requires artifact identity")
    descriptor = {
        "version": MH1_STAGE_DESCRIPTOR_VERSION,
        "abi": spec.abi,
        "abi_version": spec.abi_version,
        "layout": spec.layout,
        "stage": spec.name,
        "kind": spec.kind,
        "layer": spec.layer,
        "direction": spec.direction,
        "stage_code": spec.stage_code,
        "sequence": mh1_pipeline_sequence_version(topology.get("layers", LAYER_COUNT)),
        "variant": variant,
        "entry_points": list(spec.entry_points),
        "target": target,
    }
    text = json.dumps(descriptor, separators=(",", ":"), sort_keys=True)
    if len(text) >= _DESCRIPTOR_LIMIT:
        raise ValueError(
            f"MH1 stage descriptor is {len(text)} bytes; limit is {_DESCRIPTOR_LIMIT}"
        )
    topology_text = json.dumps(topology, separators=(",", ":"), sort_keys=True)
    linkage = (
        'extern "C" __device__ __constant__ ' if target != "host" else 'extern "C" '
    )
    return (
        f"{linkage}char "
        f"symmetrix_mh1_stage_descriptor_v1[] = {json.dumps(text)};\n"
        f"{linkage}char "
        f"symmetrix_mh1_stage_topology_v1[] = {json.dumps(topology_text)};\n"
        f"{linkage}unsigned int "
        "symmetrix_operator_kind_v1 = "
        "SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1;\n"
        f"{linkage}unsigned int "
        "symmetrix_operator_abi_version_v1 = SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1;"
        "\n"
        f"{linkage}unsigned int "
        f"symmetrix_operator_scalar_kind_v1 = {scalar_kind};\n"
        f"{linkage}unsigned int "
        f"symmetrix_operator_scalar_size_v1 = {scalar_size};\n"
        f"{linkage}unsigned int "
        f"symmetrix_operator_stage_code_v1 = {spec.stage_code}u;\n"
        f"{linkage}char "
        f"symmetrix_operator_artifact_id_v1[] = {json.dumps(artifact_id)};\n"
        f"{linkage}char "
        "symmetrix_operator_structure_fingerprint_v1[] = "
        f"{json.dumps(stage_fingerprint)};\n"
        f"{linkage}char "
        f"symmetrix_operator_target_v1[] = {json.dumps(target)};\n"
    )


def model_execution_contract(model_data: Any) -> dict[str, Any]:
    """The v4 contract this model's own stage projection derives.

    A family that mounts the MH-1 backbone's stages beside its own program
    derives the projection from *its* contract, not the plain MH-1 one: the
    polar family retains the last layer's product irreps as its feature basis,
    so its contract keeps that product where MH-1 would reject it. Rendering
    from the plain contract would describe a different program than the native
    projector derives for the same model -- and the two must agree, because
    the projector keys the artifact and the renderer emits its bytes.
    """

    from .mace_nonlinear_execution_contract import make_execution_mh1_v4_contract

    if model_data.get("model_type") == "MACE_Polar":
        from .mace_polar_execution_contract import (
            make_execution_polar_mh1_v4_contract,
        )

        return make_execution_polar_mh1_v4_contract(model_data)
    return make_execution_mh1_v4_contract(model_data)


def _interaction_render_payload(model_data: Any, layer: int) -> dict[str, Any]:
    """The projected contract payload the MH1 stage renderers consume.

    The renderers specialize to one interaction's UVU instruction structure
    (paths, offsets, multiplicities, weight extents, sparse Wigner terms),
    which is the projected v3 contract's interaction descriptor — the same
    payload the whole-module renderers compose their programs from. The
    projection is a pure function of ``model_data["interactions"][layer]``,
    which is exactly the slice ``_STAGE_SOURCE_KEYS`` keys each family's
    fingerprint on.
    """

    from .mace_nonlinear_execution_contract import (
        normalize_execution_mh1_v4_contract,
        project_execution_mh1_v3_contract,
    )

    contract = model_execution_contract(model_data)
    projected = project_execution_mh1_v3_contract(
        normalize_execution_mh1_v4_contract(contract)
    )
    return {
        "identity": mh1_pipeline_identity(len(model_data["interactions"])),
        "layer": int(layer),
        "interaction": projected["interactions"][layer],
    }


def _radial_render_payload(model_data: Any, layer: int) -> dict[str, Any]:
    """The projected payload the radial renderer consumes (Task 4)."""

    return _interaction_render_payload(model_data, layer)


def _message_render_payload(model_data: Any, layer: int) -> dict[str, Any]:
    """The projected payload the message renderer consumes (Task 5).

    The same projected interaction descriptor: the UVU contraction is a
    function of the same instruction table the radial band math reads, and
    both families key their fingerprints on ``interactions``.
    """

    return _interaction_render_payload(model_data, layer)


def _conditioning_render_payload(model_data: Any, layer: int) -> dict[str, Any]:
    """The projected payload the conditioning renderer consumes (M3 Task 2).

    The same projected interaction descriptor the radial and message
    renderers consume: the conditioner bodies specialize to the raw
    interaction's ``conditioned_mlp`` / ``density_mlp`` MLP descriptors and
    their ``factorization`` split, which is a pure function of the raw
    ``interactions`` entry the family's fingerprint keys on. The renderer
    computes the packed runtime parameter offsets itself, so no second
    projection enters the payload.
    """

    return _interaction_render_payload(model_data, layer)


def _product_tree_render_payload(
    model_data: Any, layer: int, *, precision: str = "float32"
) -> dict[str, Any]:
    """The native tree plan the forward product phase emits as literals.

    The runtime weight values are packed into the stage args, not the render
    payload: the artifact body is weight-independent, so its fingerprint keys
    the plan and the weights layout, and the packet carries the values.
    """

    from .mh1_pipeline_projection import project_product_tree

    tree = project_product_tree(model_data, int(layer), precision=precision)
    return {
        key: tree[key]
        for key in (
            "identity",
            "version",
            "plan_order",
            "layer",
            "num_b",
            "num_m",
            "num_values",
            "input_components",
            "output_components",
            "channels",
            "products",
            "coefficients",
            "basis",
        )
    }


def _node_program_render_payload(
    model_data: Any,
    layer: int,
    *,
    with_product_tree: bool = False,
    precision: str = "float32",
) -> dict[str, Any]:
    """The projected payload the node-program renderer consumes (M3 Task 3).

    The normalized v4 contract's node-program layer descriptor, sliced to the
    fields the node tail's bodies read: the five linears (``linear_up``,
    ``linear_res``, ``skip``, ``linear_1``, ``linear_2``), the gate, and the
    product — each a pure function of ``model_data["interactions"][layer]``
    and ``model_data["products"][layer]``, exactly the slice the family's
    fingerprint keys on. Each linear's ``output_written`` resolution is fixed
    here from the model's own e3nn output masks (steering F): the generated h
    bodies apply no mask, so an output block an instruction writes must carry
    mask exactly 1.0 and an unwritten block must be provably zero, or the
    projection refuses. The readout descriptor and the node-embedding table
    are deliberately absent: the readout artifact owns the readout blocks
    (Task 4) and the embedding linear is the ``e`` interlude's binding scope,
    so neither may shape an ``h`` stage's bytes or re-key its cache entry.
    The renderer computes its own packed parameter offsets (Ruling 23), so no
    second projection enters the payload.
    """

    from .mace_nonlinear_execution_contract import (
        linear_output_written,
        normalize_execution_mh1_v4_contract,
    )

    contract = normalize_execution_mh1_v4_contract(model_execution_contract(model_data))
    interaction = model_data["interactions"][int(layer)]
    product = model_data["products"][int(layer)]
    layer_descriptor = contract["node_program"]["layers"][int(layer)]
    linears = {}
    for name, key in (
        ("linear_up", "linear_up"),
        ("linear_res", "linear_res"),
        ("skip", "skip_tp"),
        ("linear_1", "linear_1"),
        ("linear_2", "linear_2"),
    ):
        linears[name] = {
            **layer_descriptor["linears"][name],
            "output_written": linear_output_written(
                interaction[key], f"interactions[{int(layer)}].{key}"
            ),
        }
    product_descriptor = {
        key: value
        for key, value in layer_descriptor["product"].items()
        if not str(key).startswith("runtime_tree_")
    }
    product_descriptor = {
        **product_descriptor,
        "linear": {
            **product_descriptor["linear"],
            "output_written": linear_output_written(
                product["linear"], f"products[{int(layer)}].linear"
            ),
        },
    }
    payload = {
        "identity": mh1_pipeline_identity(len(model_data["interactions"])),
        "layer": int(layer),
        "node_program": {
            "linears": linears,
            "gate": layer_descriptor["gate"],
            "product": product_descriptor,
        },
    }
    if with_product_tree:
        payload["product_tree"] = _product_tree_render_payload(
            model_data, int(layer), precision=precision
        )
    return payload


def _readout_render_payload(model_data: Any) -> dict[str, Any]:
    """The projected payload the readout renderer consumes (M3 Task 4).

    Both layers' readout descriptors (layer 0's ``LinearReadoutBlock`` linear,
    layer 1's ``NonLinearReadoutBlock`` linear_1/linear_2 + silu constants)
    plus each layer's packed readout parameter layout — pure functions of
    ``model_data["readouts"]``, exactly the slice the family's fingerprint
    keys on. The readout is ONE artifact covering both layers plus the adjoint
    seeding (Ruling 3), so the payload is model-wide and carries no layer
    index; the renderer computes the packed segment offsets from the layout,
    so no second projection enters the payload.
    """

    from .mace_nonlinear_execution_contract import (
        normalize_execution_mh1_v4_contract,
    )

    contract = normalize_execution_mh1_v4_contract(model_execution_contract(model_data))
    layers = contract["node_program"]["layers"]
    return {
        "identity": mh1_pipeline_identity(len(model_data["interactions"])),
        "layer_count": len(layers),
        # M2.2's composed readout tables are indexed by the exported species
        # row (`B[species]`); the payload carries the exported species count
        # so the renderer can size its packed layout (the executor sizes the
        # arenas from the same count in `mh1_packet_extents`).
        "species": len(model_data["model_indices"]),
        "readouts": [
            {
                "descriptor": layers[layer]["readout"],
                # The composed pack is model-static and built by the Python
                # packer from the reducer; the renderer derives every offset
                # from the descriptor dimensions and this species count.
                "pack": layers[layer]["runtime_parameter_packs"]["readout"],
            }
            for layer in range(len(layers))
        ],
    }


def render_mh1_pipeline_stage(
    model_data: Any,
    stage: str,
    *,
    variant: str,
    artifact_id: str,
    stage_fingerprint: str | None = None,
    target: str,
    precision: str = "float32",
) -> str:
    """Render one MH1 stage artifact source with only its exported symbols.

    Refuses — naming the stage, the kind, and the milestone — for any stage
    whose native renderer has not landed, so the prepare flow can never record
    an artifact for a body that does not exist. The embedded topology is
    derived from the model's own contract, so a render is the artifact's true
    identity whether or not it was reached through the bundle flow. ``target``
    is required: a CUDA target is the loaded device's own ``sm_<cc>``, so no
    architecture is assumed here.
    """

    from .pipeline_targets import is_cuda_stage_target, is_gfx_stage_target

    if (
        target != "host"
        and not is_cuda_stage_target(target)
        and not is_gfx_stage_target(target)
    ):
        raise ValueError(
            f"MH1 stage target must be host, sm_<arch>, or gfx<arch>; got {target!r}"
        )
    spec = get_stage_spec(stage, len(model_data["interactions"]))
    if variant not in spec.variants:
        raise ValueError(
            f"MH1 stage {stage} does not support variant {variant!r}; "
            f"declared variants are {list(spec.variants)}"
        )
    if stage_fingerprint is None:
        stage_fingerprint = "unqualified-stage-render"
    topology = model_stage_topology(stage, model_data)
    if spec.kind == "radial":
        payload = _radial_render_payload(model_data, spec.layer)
    elif spec.kind == "conditioning":
        payload = _conditioning_render_payload(model_data, spec.layer)
    elif spec.kind == "node_program":
        payload = _node_program_render_payload(
            model_data,
            spec.layer,
            with_product_tree=True,
            precision=precision,
        )
    elif spec.kind == "readout":
        payload = _readout_render_payload(model_data)
    else:
        payload = _message_render_payload(model_data, spec.layer)
    parts = [
        *_stage_source_identity(
            spec,
            variant=variant,
            artifact_id=artifact_id,
            stage_fingerprint=stage_fingerprint,
            topology=topology,
            target=target,
            precision=precision,
        ),
        _native()._render_mh1_stage_source(stage, variant, payload, target, precision),
    ]
    return "\n".join(parts)


def _stage_source_identity(
    spec: StageSpec,
    *,
    variant: str,
    artifact_id: str,
    stage_fingerprint: str,
    topology: Mapping[str, Any],
    target: str,
    precision: str = "float32",
) -> tuple[str, str]:
    """The packaged ABI header text and the artifact's exported symbols.

    The symbol emission is native (M4 Task 7: ``_stage_prepare_symbols``); the
    header bytes are the packaged file the native library compiles against, so
    both arms read the same source. ``_abi_header_text`` and ``_stage_symbols``
    below stay as the executable oracle the parity suite compares against
    (``test_cpp_stage_prepare.py``) and as the fallback when the extension
    predates the native prepare path. An FP64 stage gets the precision-widened
    header and declares scalar width 8; the FP32 bytes are unchanged.
    """

    from .jit_prepare_native import native_available, stage_symbols

    header = _precision_abi_header_text(precision)
    if native_available():
        return (
            header,
            stage_symbols(
                {
                    "stage": spec.name,
                    "kind": spec.kind,
                    "direction": spec.direction,
                    "variant": variant,
                    "artifact_id": artifact_id,
                    "stage_fingerprint": stage_fingerprint,
                    "target": target,
                    "layout": spec.layout,
                    "abi": spec.abi,
                    "layer": spec.layer,
                    "stage_code": spec.stage_code,
                    "abi_version": spec.abi_version,
                    "entry_points": list(spec.entry_points),
                    "topology": topology,
                    "sequence_version": mh1_pipeline_sequence_version(
                        topology.get("layers", LAYER_COUNT)
                    ),
                    "precision": precision,
                }
            ),
        )
    return (
        header,
        _stage_symbols(
            spec,
            variant=variant,
            artifact_id=artifact_id,
            stage_fingerprint=stage_fingerprint,
            topology=topology,
            target=target,
            precision=precision,
        ),
    )


def _abi_header_text() -> str:
    """The packaged MH1 stage ABI header, inlined verbatim.

    Byte-identical to the header the native library compiles against, the way
    the foundation registry inlines ``foundation_pipeline_abi.h``.
    """

    from pathlib import Path

    return (Path(__file__).with_name("mh1_pipeline_abi.h")).read_text()


def _precision_abi_header_text(precision: str = "float32") -> str:
    """The packaged ABI header in the spelling one stage precision needs.

    The FP32 text is the packaged file verbatim (its bytes are pinned by the
    rendered-source digests). An FP64 stage casts the model arenas to
    ``const double*``, so its copy of the header declares the same pointer
    slots ``const void*``; only those declarations widen and the struct
    layout is unchanged.
    """

    text = _abi_header_text()
    if precision == "float32":
        return text
    if precision != "float64":
        raise ValueError(
            f"MH1 stage precision must be float32 or float64; got {precision!r}"
        )
    widened = text.replace("const float*", "const void*").replace(
        "const float *", "const void*"
    )
    if widened == text:
        raise ValueError(
            "MH1 float64 stage ABI header declares no `const float*` arena "
            "pointer to widen"
        )
    return widened


def git_provenance(source_root: str | None = None) -> dict[str, Any]:
    """Git identity of the checkout the registry was loaded from."""

    from .foundation_pipeline_source import _git_provenance, _worktree_root
    from pathlib import Path

    package_directory = (
        Path(source_root) if source_root is not None else Path(__file__).parent
    )
    return _git_provenance(_worktree_root(package_directory))


def generator_closure_sha256() -> str:
    """Hash this registry's declared generator closure, in declared order."""

    import hashlib
    from pathlib import Path

    package_directory = Path(__file__).parent
    digest = hashlib.sha256()
    for relative in _GENERATOR_CLOSURE:
        path = package_directory / relative
        if not path.is_file():
            raise ValueError(f"MH1 stage generator is missing at {path}")
        content = path.read_bytes()
        name = relative.encode("utf-8")
        digest.update(len(name).to_bytes(8, "little"))
        digest.update(name)
        digest.update(len(content).to_bytes(8, "little"))
        digest.update(content)
    return digest.hexdigest()


__all__ = [
    "DEFAULT_STAGE_VARIANTS",
    "MH1_STAGE_ABI_VERSION",
    "MH1_STAGE_DESCRIPTOR_VERSION",
    "MH1_STAGE_DIRECTION_CODES",
    "MH1_STAGE_KIND_CODES",
    "MH1_STAGE_OPERATOR_KIND",
    "STAGE_ABI",
    "STAGE_BUILD",
    "STAGES",
    "StageSpec",
    "artifact_stage_slots",
    "generator_closure_sha256",
    "get_stage_spec",
    "git_provenance",
    "mh1_stage_order",
    "mh1_stage_specs",
    "model_stage_topology",
    "native_stage_kind",
    "render_mh1_pipeline_stage",
    "renderable_stages",
    "registered_stages",
    "renderer_available",
    "stage_code",
    "stage_family",
    "stage_kind",
    "stage_order",
    "stage_topology",
]
