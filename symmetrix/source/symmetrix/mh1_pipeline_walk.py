"""Production MH1 pipeline walk (M3 Task 6).

The execution flip's numerical core: the chained staged walk lifted from the
Task-5 harness (`test_mh1_pipeline_walk.py`) into the package, so the
calculator's MH1 bundle path and the qualification harness run the SAME
chain with no duplicated logic.

The live path is the oracle's own choice (Ruling 38 amended by Rulings
41-44): the qualified model's generic streamed execution runs the PAIR-SPLINE
path, so the radial stage (`r`) is the live producer of the per-layer
messages and densities and the message stage (`m`) is superseded - its UVU
contribution is not in the oracle's forward, which is why the chain adds no
`m` contribution and proves the superseded slot stays exactly zero by
launching the `m` reverse with a zero output adjoint. The conditioning (`c`)
is likewise superseded: its density folding is embedded in the pair-spline
tables the `r` artifact consumes (the boundary suite proves the `r`-produced
densities BIT-EXACT against the oracle's retained densities).

Chain per layer (forward): `e` (permanent native interlude, Ruling 2) -> the
Ruling-40 up interlude launching the `h` artifact's own emitted ``linear_up``
symbol as the sole ``up`` producer (the device artifacts export the mirrored
``__global__`` interlude) -> `r` over the oracle's streamed edge blocks
(Rulings 46-47 projection) -> `h`, consuming ``up`` read-only, with the model's
REAL packed linear and product parameters -> readout
accumulating the unscaled contribution (the monolith scales at the tail).
Reverse: the readout artifact's seeding (the packet's scale, floated), then
per descending layer `h` reverse and `r` reverse - whose edge arm produces
the directed forces directly. The tail is the monolith's own:
``e0[type] + scale * E + shift``.

The executor's inputs are the evaluator's own state, never a mirror: the
per-edge harmonics are the evaluator's own ``compute_Y`` values (Ruling 45)
projected through ``MACENonlinearKokkosT::compute_mh1_pipeline_harmonics``,
and the pair-spline tables are the model-state projection
(``mh1_pair_spline_tables``). The staged-vs-oracle comparison classes are
the Task-5 evidence: the walk's energies are bit-stable per arithmetic
domain (Ruling 44 per-path digests), compared against the domain oracle
token inside the Ruling-54 propagated-error envelope, and forces are
tolerance-compared (Ruling 5) after the Ruling-60 finite-difference
self-gradient proof.
"""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path

import numpy as np

from .mh1_pipeline_projection import (
    compact_spline_types,
    from_lmajor,
    interaction_layouts,
    mul_to_ir_mapping,
    project_product_tree,
    receiver_blocks,
    to_ir_mul,
    to_lmajor,
    type_segmentation,
)
from .mh1_pipeline_stages import (
    _message_render_payload,
    _node_program_render_payload,
    _radial_render_payload,
    _readout_render_payload,
    get_stage_spec,
)

__all__ = [
    "STREAMED_EDGE_BLOCK_SIZE_HOST",
    "STREAMED_EDGE_BLOCK_SIZE_DEVICE",
    "EMBEDDING_INPUT_CACHE_LIMIT",
    "interaction_layouts_for_model",
    "node_program_pack",
    "readout_pack",
    "packed_node_program_parameters",
    "product_tree_payload",
    "FOLDED_PRODUCT_COEFFICIENTS_LEGACY",
    "packed_readout_tensors",
    "packed_readout_parameters",
    "reverse_panel_parameters",
    "readout_tensors",
    "embedding_layer_input",
    "Mh1WalkPreparation",
    "Mh1PythonWalkPrecisionError",
    "prepare_walk",
    "walk_forward",
    "walk_reverse",
    "reduce_directed_forces",
    "reduce_stress",
    "launch_radial_forward",
    "prepare_l0_radial_forward",
    "launch_l0_radial_forward",
    "launch_radial_reverse",
    "launch_message_reverse",
    "launch_node_program_forward",
    "launch_node_program_reverse",
    "launch_up_interlude",
    "launch_readout",
]

# The monolith's streamed edge block sizes (Ruling 47): 1024 host, 16384
# device. The staged walk composes messages/densities per block in exactly
# the oracle's association.
STREAMED_EDGE_BLOCK_SIZE_HOST = 1024
STREAMED_EDGE_BLOCK_SIZE_DEVICE = 16384

# The per-bundle `e`-interlude memo bound (M4 Task 9 pre-work). The memo is
# keyed on the node-type bytes, so a composition sweep (many distinct node
# types on one configured bundle) would otherwise grow it without limit. The
# walk keeps at most this many rows; the oldest insertion is dropped first.
EMBEDDING_INPUT_CACHE_LIMIT = 32

# The launch-args sentinel fill: fresh output buffers start at 777.0 so the
# declared overwrite semantics are observable (the layer-0 reverse's
# untouched up/previous buffers keep it, Ruling 24).
_SENTINEL = np.float32(777.0)


class Mh1PythonWalkPrecisionError(RuntimeError):
    """The Python reference walk was asked to run a non-float32 preparation.

    ``walk_forward``/``walk_reverse`` mirror the monolith's stage ABI through
    ctypes structs whose activation pointers are ``float*`` (the radial
    boundary alone is double). An ``Mh1WalkPreparation`` built at
    ``precision="float64"`` carries double model tables for the
    evaluator-native pipeline; feeding it to these launches would silently
    read every activation arena at half width. The FP64 route is the
    evaluator-native staged walk, never this harness, so the mismatch is
    refused by name instead of downcast.
    """


# --------------------------------------------------------------------------
# ctypes mirrors of the packaged MH1 stage ABI structs (the header text is
# the source; the parity suites pin the offsets against the C++ ABI probe).
# --------------------------------------------------------------------------


class _RadialSplineV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("edge_types", ctypes.c_uint32),
        ("intervals", ctypes.c_uint32),
        ("functions", ctypes.c_uint32),
        ("h", ctypes.c_double),
        ("x0", ctypes.c_double),
        ("coefficients", ctypes.c_void_p),
    ]


class _RadialForwardArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("num_edges", ctypes.c_int64),
        ("active_type_count", ctypes.c_uint32),
        ("edge_block_size", ctypes.c_uint32),
        ("radial", _RadialSplineV1),
        ("node_types", ctypes.POINTER(ctypes.c_int32)),
        ("num_neigh", ctypes.POINTER(ctypes.c_int32)),
        ("first_neigh", ctypes.POINTER(ctypes.c_int32)),
        ("neigh_indices", ctypes.POINTER(ctypes.c_int32)),
        ("neigh_types", ctypes.POINTER(ctypes.c_int32)),
        ("radius", ctypes.POINTER(ctypes.c_double)),
        ("harmonics_values", ctypes.c_void_p),
        ("neighbor_features", ctypes.c_void_p),
        ("output_mask", ctypes.c_void_p),
        ("node_density", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        # Descriptor 4: the additive pair-type segmentation, sized
        # nodes*(active_type_count+1); NULL when a launch has no split.
        ("type_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("type_counts", ctypes.POINTER(ctypes.c_int32)),
        ("type_edges", ctypes.POINTER(ctypes.c_int32)),
    ]


class _RadialSourceArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("num_edges", ctypes.c_int64),
        ("active_type_count", ctypes.c_uint32),
        ("reserved2", ctypes.c_uint32),
        ("radial", _RadialSplineV1),
        ("node_types", ctypes.POINTER(ctypes.c_int32)),
        ("neigh_indices", ctypes.POINTER(ctypes.c_int32)),
        ("neigh_types", ctypes.POINTER(ctypes.c_int32)),
        ("radius", ctypes.POINTER(ctypes.c_double)),
        ("output_adjoint", ctypes.c_void_p),
        ("output_mask", ctypes.c_void_p),
        ("node_density_adjoint", ctypes.c_void_p),
        ("source_adjoint", ctypes.c_void_p),
        ("receiver_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("type_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("type_counts", ctypes.POINTER(ctypes.c_int32)),
        ("type_edges", ctypes.POINTER(ctypes.c_int32)),
        # Task 6 receiver-slice contract: zero in an untiled launch; a tiled
        # launch names the first receiver row and the full-N prefix stride.
        ("tile_first", ctypes.c_int64),
        ("tile_node_stride", ctypes.c_int64),
        ("reserved3", ctypes.c_uint32),
        ("reserved4", ctypes.c_uint32),
    ]


class _RadialEdgeArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("coordinate_scalar_size", ctypes.c_uint32),
        ("coordinates_are_unit", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("num_edges", ctypes.c_int64),
        ("xyz", ctypes.c_void_p),
        ("radius", ctypes.POINTER(ctypes.c_double)),
        ("radial", _RadialSplineV1),
        ("harmonics_values", ctypes.c_void_p),
        ("harmonics_gradients", ctypes.c_void_p),
        ("neighbor_features", ctypes.c_void_p),
        ("output_adjoint", ctypes.c_void_p),
        ("directed_forces", ctypes.POINTER(ctypes.c_double)),
    ]


class _MessageForwardArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("num_edges", ctypes.c_int64),
        ("num_neigh", ctypes.POINTER(ctypes.c_int32)),
        ("first_neigh", ctypes.POINTER(ctypes.c_int32)),
        ("neigh_indices", ctypes.POINTER(ctypes.c_int32)),
        ("input_1", ctypes.c_void_p),
        ("input_2", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("output_mask", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
    ]


class _MessageReverseArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("num_edges", ctypes.c_int64),
        ("neigh_indices", ctypes.POINTER(ctypes.c_int32)),
        ("input_1", ctypes.c_void_p),
        ("input_2", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("output_mask", ctypes.c_void_p),
        ("output_adjoint", ctypes.c_void_p),
        ("source_adjoint", ctypes.c_void_p),
        ("weight_adjoint", ctypes.c_void_p),
        ("harmonics_adjoint", ctypes.c_void_p),
        ("receiver_offsets", ctypes.POINTER(ctypes.c_int32)),
    ]


class _NodeProgramForwardArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("layer", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("layer_input", ctypes.POINTER(ctypes.c_float)),
        ("messages", ctypes.POINTER(ctypes.c_float)),
        ("node_density", ctypes.POINTER(ctypes.c_float)),
        ("linear_parameters", ctypes.POINTER(ctypes.c_float)),
        ("node_species", ctypes.POINTER(ctypes.c_int32)),
        ("h0_residual", ctypes.POINTER(ctypes.c_float)),
        ("h0_residual_width", ctypes.c_int32),
        ("reserved2", ctypes.c_int32),
        ("up", ctypes.POINTER(ctypes.c_float)),
        ("pre_gate", ctypes.POINTER(ctypes.c_float)),
        ("interaction_output", ctypes.POINTER(ctypes.c_float)),
        ("layer_output", ctypes.POINTER(ctypes.c_float)),
        ("gated", ctypes.POINTER(ctypes.c_float)),
        ("skip_block", ctypes.POINTER(ctypes.c_float)),
        ("contracted", ctypes.POINTER(ctypes.c_float)),
        ("residual_output", ctypes.POINTER(ctypes.c_float)),
        ("product_weights", ctypes.POINTER(ctypes.c_float)),
        ("product_num_m", ctypes.c_int32),
        ("product_channels", ctypes.c_int32),
        ("product_species", ctypes.c_int32),
        ("tile_first", ctypes.c_int64),
        ("tile_node_stride", ctypes.c_int64),
        ("tile_resident", ctypes.c_uint32),
        ("reserved3", ctypes.c_uint32),
    ]


class _NodeProgramReverseArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("layer", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("up", ctypes.POINTER(ctypes.c_float)),
        ("messages", ctypes.POINTER(ctypes.c_float)),
        ("node_density", ctypes.POINTER(ctypes.c_float)),
        ("layer_output_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("linear_parameters", ctypes.POINTER(ctypes.c_float)),
        ("node_species", ctypes.POINTER(ctypes.c_int32)),
        ("h0_residual", ctypes.POINTER(ctypes.c_float)),
        ("h0_residual_width", ctypes.c_int32),
        ("reserved2", ctypes.c_int32),
        ("previous_layer_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("message_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("up_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("density_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("pre_gate_row", ctypes.POINTER(ctypes.c_float)),
        ("gated", ctypes.POINTER(ctypes.c_float)),
        ("interaction_row", ctypes.POINTER(ctypes.c_float)),
        ("pre_gate_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("gated_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("interaction_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("contracted_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("up_input_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("density_path_values", ctypes.POINTER(ctypes.c_float)),
        ("retained_pre_gate", ctypes.POINTER(ctypes.c_float)),
        ("retained_interaction_output", ctypes.POINTER(ctypes.c_float)),
        ("prepared_reverse_weights", ctypes.POINTER(ctypes.c_float)),
        ("product_weights", ctypes.POINTER(ctypes.c_float)),
        # Task 4's tiled reverse fields (zero in an untiled launch).
        ("tile_first", ctypes.c_int64),
        ("tile_node_stride", ctypes.c_int64),
        ("tile_resident", ctypes.c_uint32),
        ("reserved3", ctypes.c_uint32),
        ("tile_pre_gate", ctypes.POINTER(ctypes.c_float)),
        ("tile_interaction_output", ctypes.POINTER(ctypes.c_float)),
        ("tile_residual_output", ctypes.POINTER(ctypes.c_float)),
        ("full_previous_layer_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("full_message_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("full_density_adjoint", ctypes.POINTER(ctypes.c_float)),
    ]


class _ReadoutArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("layer_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("energy_scale", ctypes.c_double),
        ("layer_output", ctypes.c_void_p * 2),
        ("readout_parameters", ctypes.c_void_p * 2),
        ("layer_output_adjoint", ctypes.c_void_p * 2),
        ("node_species", ctypes.POINTER(ctypes.c_int32)),
        ("node_energies", ctypes.c_void_p),
    ]


def _pointer(values, ctype=ctypes.POINTER(ctypes.c_float)):
    # The explicit dtype casts at the call sites exist because the ABI fields
    # are 32-bit: `np.ascontiguousarray` alone would overlay 8-byte elements
    # with 4-byte reads (the int64 pointer-overlay defect, Ruling 50).
    array = np.ascontiguousarray(values)
    return array.ctypes.data_as(ctype), array


_LIBRARIES: dict = {}


def _library(record):
    path = record["path"]
    library = _LIBRARIES.get(path)
    if library is None:
        library = ctypes.CDLL(str(Path(path)))
        _LIBRARIES[path] = library
    return library


def _l0_pre_gate_level_widths(pack):
    """Contiguous linear_1/linear_res level widths, or a named layout error."""

    linear = pack["linears"]["linear_1"]
    residual = pack["linears"]["linear_res"]
    blocks = linear["output_blocks"]
    residual_blocks = residual["output_blocks"]
    if len(blocks) != len(residual_blocks) or any(
        (int(left["l"]), int(left["multiplicity"]), int(left["components"]))
        != (int(right["l"]), int(right["multiplicity"]), int(right["components"]))
        for left, right in zip(blocks, residual_blocks, strict=True)
    ):
        raise ValueError("factored h0 requires matching linear_1 and residual levels")
    widths = []
    for block in blocks:
        level = int(block["l"])
        if level == len(widths):
            widths.append(int(block["multiplicity"]))
        elif level == len(widths) - 1:
            widths[level] += int(block["multiplicity"])
        else:
            raise ValueError("factored h0 requires contiguous levels")
    if not widths:
        raise ValueError("factored h0 requires contiguous levels")
    return widths


def _l0_pre_gate_offsets(pack, num_nodes):
    widths = _l0_pre_gate_level_widths(pack)
    offsets = np.zeros(len(widths) + 1, dtype=np.int64)
    for level, width in enumerate(widths):
        offsets[level + 1] = offsets[level] + num_nodes * (2 * level + 1) * width
    return offsets


def _validate_l0_projection(prepared, pack):
    widths = _l0_pre_gate_level_widths(pack)
    if len(prepared["Q"]) != len(widths) or any(
        np.asarray(q).shape != (int(prepared["K0"]), width)
        for q, width in zip(prepared["Q"], widths, strict=True)
    ):
        raise ValueError("factored h0 requires Q matrices matching contiguous levels")
    phi_offsets = np.asarray(prepared["level_offsets"], dtype=np.int64)
    if len(phi_offsets) != len(widths) + 1 or phi_offsets[0] != 0:
        raise ValueError("factored h0 requires contiguous per-level Phi0 strides")
    for level in range(len(widths)):
        expected = int(phi_offsets[level]) + int(prepared["num_nodes"]) * (
            2 * level + 1
        ) * int(prepared["K0"])
        if int(phi_offsets[level + 1]) != expected:
            raise ValueError("factored h0 requires contiguous per-level Phi0 strides")
    offsets = _l0_pre_gate_offsets(pack, int(prepared["num_nodes"]))
    if not np.array_equal(np.asarray(prepared["pre_gate_offsets"]), offsets):
        raise ValueError("factored h0 requires contiguous per-level pre_gate strides")
    return offsets


def project_l0_pre_gate(preparation, pack, pre_gate=None):
    """Project every Phi0_l by its Task-1 Q_l into one existing h0 slab."""

    from . import symmetrix as native

    if not preparation["available"]:
        raise ValueError(
            "factored h0 projection unavailable: " + preparation["unavailable_reason"]
        )
    offsets = _validate_l0_projection(preparation, pack)
    if pre_gate is None:
        pre_gate = preparation["pre_gate"]
    dtype = _pipeline_scalar_dtype(preparation["precision"])
    if not isinstance(pre_gate, np.ndarray) or pre_gate.dtype != dtype:
        raise TypeError("factored h0 pre_gate must use the preparation precision")
    if not pre_gate.flags.c_contiguous or pre_gate.size != int(offsets[-1]):
        raise ValueError("factored h0 requires a contiguous per-level pre_gate slab")
    for level, q in enumerate(preparation["Q"]):
        phi_begin, phi_end = preparation["level_offsets"][level : level + 2]
        out_begin, out_end = offsets[level : level + 2]
        native._mh1_l0_project_pre_gate(
            np.ascontiguousarray(preparation["phi0"][phi_begin:phi_end]),
            q,
            pre_gate[out_begin:out_end],
            int(preparation["num_nodes"]),
            2 * level + 1,
            int(preparation["K0"]),
            int(q.shape[1]),
        )
    preparation["factored_h0_forward_launch_count"] += 1
    return pre_gate


def project_l0_phi0_adjoint(preparation, pack, pre_gate_adjoint):
    """Compute dPhi0_l = pre_gate_adjoint_l @ Q_l^T into prepared storage."""

    from . import symmetrix as native

    offsets = _validate_l0_projection(preparation, pack)
    if len(preparation["Q_transpose"]) != len(preparation["Q"]):
        raise ValueError("factored h0 reverse requires one Q transpose per level")
    dtype = _pipeline_scalar_dtype(preparation["precision"])
    if not isinstance(pre_gate_adjoint, np.ndarray) or pre_gate_adjoint.dtype != dtype:
        raise TypeError("factored h0 reverse adjoint must use preparation precision")
    if not pre_gate_adjoint.flags.c_contiguous or pre_gate_adjoint.size != int(
        offsets[-1]
    ):
        raise ValueError("factored h0 reverse requires a contiguous pre-gate adjoint")
    dphi0 = preparation["dphi0"]
    for level, q_transpose in enumerate(preparation["Q_transpose"]):
        in_begin, in_end = offsets[level : level + 2]
        out_begin, out_end = preparation["level_offsets"][level : level + 2]
        native._mh1_l0_project_pre_gate(
            pre_gate_adjoint[in_begin:in_end],
            q_transpose,
            dphi0[out_begin:out_end],
            int(preparation["num_nodes"]),
            2 * level + 1,
            int(q_transpose.shape[0]),
            int(preparation["K0"]),
        )
    preparation["factored_h0_reverse_projection_count"] += 1
    return dphi0


def _spline_struct(tables, *, precision="float32"):
    coefficients = np.ascontiguousarray(
        tables["_coefficients"], dtype=_pipeline_scalar_dtype(precision)
    )
    spline = _RadialSplineV1()
    spline.struct_size = ctypes.sizeof(spline)
    spline.edge_types = int(tables["edge_types"])
    spline.intervals = int(tables["intervals"])
    spline.functions = int(tables["functions"])
    spline.h = float(tables["h"])
    spline.x0 = float(tables["x0"])
    spline.coefficients = coefficients.ctypes.data_as(ctypes.c_void_p)
    return spline, coefficients


def prepare_l0_radial_forward(
    model_data, graph, active_model_indices, *, precision="float32"
):
    """Prepare Task-1 tables and every factored-r0 output allocation.

    This explicit focused route is intentionally outside ``walk_forward``:
    calculator-wide dispatch and fallback ownership arrive with M4.4. The
    returned workspace is reused by ``launch_l0_radial_forward``; no Phi0 or
    density allocation occurs in that launch.
    """

    from . import symmetrix as native

    dtype = _pipeline_scalar_dtype(precision)
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    prepared = native._mh1_prepare_l0_tables(
        json.dumps(model_data, separators=(",", ":")),
        list(active_model_indices),
    )
    prepared["precision"] = precision
    if not prepared["available"]:
        return prepared
    interaction = _radial_render_payload(model_data, 0)["interaction"]
    edge_harmonics = int(interaction["dimensions"]["input_2"])
    level_count = math.isqrt(edge_harmonics)
    if level_count * level_count != edge_harmonics or len(prepared["Q"]) != level_count:
        prepared["available"] = False
        prepared["unavailable_reason"] = (
            "factored r0 requires contiguous levels matching edge harmonics"
        )
        return prepared
    nodes = int(graph["num_nodes"])
    k0 = int(prepared["K0"])
    level_offsets = np.zeros(level_count + 1, dtype=np.int64)
    for level in range(level_count):
        level_offsets[level + 1] = level_offsets[level] + nodes * (2 * level + 1) * k0
    coefficients = np.ascontiguousarray(prepared["basis"], dtype=dtype)
    prepared["table"] = {
        "_coefficients": coefficients,
        "edge_types": int(prepared["T"]) ** 2,
        "intervals": int(prepared["intervals"]),
        "functions": int(prepared["NB"]) + 1,
        "h": float(prepared["h"]),
        "x0": float(prepared["x0"]),
    }
    prepared["level_offsets"] = level_offsets
    prepared["phi0"] = np.zeros(int(level_offsets[-1]), dtype=dtype)
    prepared["density"] = np.zeros(nodes, dtype=dtype)
    prepared["num_nodes"] = nodes
    prepared["num_edges"] = int(graph["num_edges"])
    prepared["factored_h0_forward_launch_count"] = 0
    prepared["factored_h0_reverse_projection_count"] = 0
    prepared["factored_h0_fallback_count"] = 0
    try:
        pack = node_program_pack(model_data, 0)
        prepared["_h0_pack"] = pack
        prepared["Q"] = [np.ascontiguousarray(q, dtype=dtype) for q in prepared["Q"]]
        prepared["Q_transpose"] = [
            np.ascontiguousarray(qt, dtype=dtype) for qt in prepared["Q_transpose"]
        ]
        prepared["dphi0"] = np.zeros_like(prepared["phi0"])
        prepared["directed_forces"] = np.zeros(
            3 * prepared["num_edges"], dtype=np.float64
        )
        prepared["pre_gate_offsets"] = _l0_pre_gate_offsets(pack, nodes)
        _validate_l0_projection(prepared, pack)
        prepared["pre_gate"] = np.zeros(
            int(prepared["pre_gate_offsets"][-1]), dtype=dtype
        )
    except (KeyError, ValueError) as error:
        prepared["available"] = False
        prepared["unavailable_reason"] = str(error)
        return prepared

    # Own every reusable launch conversion and its keepalive here. The launch
    # only binds the current harmonics address, resets density in place, and
    # calls the artifact; it performs no CSR construction or NumPy conversion.
    spline, keep_coefficients = _spline_struct(prepared["table"], precision=precision)
    args = _RadialForwardArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.num_nodes = nodes
    args.num_edges = prepared["num_edges"]
    args.active_type_count = int(graph["active_type_count"])
    args.radial = spline
    num_neigh = np.asarray(
        [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
    )
    first_neigh = np.concatenate(([0], np.cumsum(num_neigh, dtype=np.int64))).astype(
        np.int32
    )
    type_offsets, type_counts, type_edges = type_segmentation(
        num_neigh, graph["neigh_types"], int(graph["active_type_count"])
    )
    keepalive = [keep_coefficients]
    for field, values in (
        ("node_types", graph["node_types"]),
        ("num_neigh", num_neigh),
        ("first_neigh", first_neigh),
        ("neigh_types", graph["neigh_types"]),
    ):
        pointer, keep = _pointer(
            np.asarray(values, dtype=np.int32), ctypes.POINTER(ctypes.c_int32)
        )
        setattr(args, field, pointer)
        keepalive.append(keep)
    split_pointers = {}
    for field, values in (
        ("type_offsets", type_offsets),
        ("type_counts", type_counts),
        ("type_edges", type_edges),
    ):
        pointer, keep = _pointer(
            np.asarray(values, dtype=np.int32), ctypes.POINTER(ctypes.c_int32)
        )
        setattr(args, field, pointer)
        split_pointers[field] = pointer
        keepalive.append(keep)
    radius, keep_radius = _pointer(
        np.asarray(graph["radius"], dtype=np.float64),
        ctypes.POINTER(ctypes.c_double),
    )
    phi0, keep_phi0 = _pointer(prepared["phi0"], ctypes.c_void_p)
    density, keep_density = _pointer(prepared["density"], ctypes.c_void_p)
    args.radius = radius
    # The factored body has no neighbor-feature/message inputs. These ABI
    # fields stay null deliberately, making an accidental read fail closed.
    args.neigh_indices = None
    args.neighbor_features = None
    args.output_mask = None
    args.output = phi0
    args.node_density = density
    keepalive.extend([keep_radius, keep_phi0, keep_density])
    prepared["_args"] = args
    prepared["_launch_keepalive"] = tuple(keepalive)

    source_args = _RadialSourceArgsV1()
    source_args.struct_size = ctypes.sizeof(source_args)
    source_args.num_nodes = nodes
    source_args.num_edges = prepared["num_edges"]
    source_args.active_type_count = int(graph["active_type_count"])
    source_args.radial = args.radial
    source_args.node_types = args.node_types
    source_args.neigh_types = args.neigh_types
    source_args.radius = args.radius
    source_args.output_adjoint = phi0_ptr = ctypes.c_void_p(
        prepared["dphi0"].ctypes.data
    )
    source_args.output_mask = None
    source_args.source_adjoint = None
    edge_args = _RadialEdgeArgsV1()
    edge_args.struct_size = ctypes.sizeof(edge_args)
    edge_args.coordinate_scalar_size = dtype.itemsize
    edge_args.coordinates_are_unit = 1
    edge_args.num_nodes = nodes
    edge_args.num_edges = prepared["num_edges"]
    edge_args.radial = args.radial
    edge_args.radius = args.radius
    edge_args.harmonics_gradients = None
    edge_args.neighbor_features = None
    edge_args.output_adjoint = phi0_ptr
    reverse_keepalive = []
    for field, values in (
        ("neigh_indices", graph["neigh_indices"]),
        (
            "receiver_offsets",
            np.concatenate(
                ([0], np.cumsum([len(edges) for edges in graph["edges_of_receiver"]]))
            ).astype(np.int32),
        ),
    ):
        pointer, keep = _pointer(
            np.asarray(values, dtype=np.int32), ctypes.POINTER(ctypes.c_int32)
        )
        setattr(source_args, field, pointer)
        reverse_keepalive.append(keep)
    for field, pointer in split_pointers.items():
        setattr(source_args, field, pointer)
    xyz, keep_xyz = _pointer(np.asarray(graph["xyz"], dtype=dtype), ctypes.c_void_p)
    edge_args.xyz = xyz
    forces = prepared["directed_forces"].ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    edge_args.directed_forces = forces
    reverse_keepalive.append(keep_xyz)
    prepared["_reverse_args"] = (source_args, edge_args)
    prepared["_reverse_keepalive"] = tuple(reverse_keepalive)
    return prepared


def launch_l0_radial_forward(record, graph, harmonics_values, preparation):
    """Run one complete factored graph through the focused host artifact.

    Density is reset in place for every graph, then accumulated by the kernel.
    The kernel retains its block-level ``+=`` semantics; a streamed caller resets
    once at graph start and launches its blocks before consuming the result.
    """
    if record["stage"] != "r0_forward":
        raise ValueError("factored radial launch requires the r0_forward record")
    if not preparation["available"]:
        raise RuntimeError(
            "factored r0 is unavailable: " + preparation["unavailable_reason"]
        )
    if int(graph["num_nodes"]) != int(preparation["num_nodes"]):
        raise ValueError("factored r0 workspace node count does not match the graph")
    if int(graph["num_edges"]) != int(preparation["num_edges"]):
        raise ValueError("factored r0 workspace edge count does not match the graph")
    if int(graph["active_type_count"]) != int(preparation["T"]):
        raise ValueError("factored r0 table active-type count does not match the graph")
    dtype = _pipeline_scalar_dtype(preparation["precision"])
    if not isinstance(harmonics_values, np.ndarray):
        raise TypeError("harmonics must be a prepared NumPy array")
    if harmonics_values.dtype != dtype or not harmonics_values.flags.c_contiguous:
        raise ValueError("harmonics dtype/contiguity do not match preparation")

    args = preparation["_args"]
    # ``data_as`` does not allocate a tensor or convert/copy graph data.
    args.harmonics_values = harmonics_values.ctypes.data_as(ctypes.c_void_p)
    preparation["density"].fill(0)
    entry = getattr(_library(record), "symmetrix_mh1_r0_forward")
    entry.argtypes = [ctypes.POINTER(_RadialForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    return preparation["phi0"], preparation["density"]


def launch_l0_radial_reverse(
    record, graph, harmonics_values, preparation, density_adjoint
):
    """Consume prepared dPhi0 and emit only directed/density forces."""

    if record["stage"] != "r0_reverse":
        raise ValueError("factored radial reverse requires the r0_reverse record")
    if not preparation["available"]:
        raise RuntimeError(
            "factored r0 is unavailable: " + preparation["unavailable_reason"]
        )
    if int(graph["num_nodes"]) != int(preparation["num_nodes"]):
        raise ValueError("factored r0 workspace node count does not match the graph")
    dtype = _pipeline_scalar_dtype(preparation["precision"])
    if not isinstance(harmonics_values, np.ndarray) or harmonics_values.dtype != dtype:
        raise TypeError("factored r0 reverse harmonics must use preparation precision")
    if not harmonics_values.flags.c_contiguous:
        raise ValueError("factored r0 reverse harmonics must be contiguous")
    density_adjoint = np.ascontiguousarray(density_adjoint, dtype=dtype)
    source_args, edge_args = preparation["_reverse_args"]
    source_args.output_adjoint = ctypes.c_void_p(preparation["dphi0"].ctypes.data)
    source_args.node_density_adjoint = ctypes.c_void_p(density_adjoint.ctypes.data)
    source_args.source_adjoint = None
    edge_args.harmonics_values = ctypes.c_void_p(harmonics_values.ctypes.data)
    edge_args.neighbor_features = None
    preparation["directed_forces"].fill(0)
    entry = getattr(_library(record), "symmetrix_mh1_r0_reverse")
    entry.argtypes = [
        ctypes.POINTER(_RadialSourceArgsV1),
        ctypes.POINTER(_RadialEdgeArgsV1),
    ]
    entry.restype = None
    entry(ctypes.byref(source_args), ctypes.byref(edge_args))
    return None, preparation["directed_forces"]


def launch_radial_forward(record, table, graph, tensors):
    """Launch the compiled radial forward over one streamed block.

    Returns (output, node_density) - the artifact's own scratch outputs for
    the block (the caller accumulates them in the oracle's block order).
    """

    spline, keep_coefficients = _spline_struct(table)
    output_dim = tensors["output_mask"].size
    num_nodes = int(graph["num_nodes"])
    output = np.zeros(num_nodes * output_dim, dtype=np.float32)
    node_density = np.zeros(num_nodes, dtype=np.float32)
    args = _RadialForwardArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.num_nodes = num_nodes
    args.num_edges = int(graph["num_edges"])
    args.active_type_count = int(graph["active_type_count"])
    args.radial = spline
    keeps = [keep_coefficients]
    for field, values, ctype in (
        ("node_types", graph["node_types"], ctypes.POINTER(ctypes.c_int32)),
        ("num_neigh", graph["num_neigh"], ctypes.POINTER(ctypes.c_int32)),
        ("first_neigh", graph["first_neigh"], ctypes.POINTER(ctypes.c_int32)),
        ("neigh_indices", graph["neigh_indices"], ctypes.POINTER(ctypes.c_int32)),
        ("neigh_types", graph["neigh_types"], ctypes.POINTER(ctypes.c_int32)),
        ("radius", graph["radius"], ctypes.POINTER(ctypes.c_double)),
    ):
        if ctype is ctypes.POINTER(ctypes.c_int32):
            values = np.asarray(values).astype(np.int32)
        pointer, keep = _pointer(values, ctype)
        setattr(args, field, pointer)
        keeps.append(keep)
    type_offsets, type_counts, type_edges = type_segmentation(
        graph["num_neigh"], graph["neigh_types"], int(graph["active_type_count"])
    )
    for field, values in (
        ("type_offsets", type_offsets),
        ("type_counts", type_counts),
        ("type_edges", type_edges),
    ):
        pointer, keep = _pointer(
            np.asarray(values, dtype=np.int32), ctypes.POINTER(ctypes.c_int32)
        )
        setattr(args, field, pointer)
        keeps.append(keep)
    for field, values in (
        ("harmonics_values", tensors["harmonics_values"]),
        ("neighbor_features", tensors["neighbor_features"]),
        ("output_mask", tensors["output_mask"]),
    ):
        pointer, keep = _pointer(values, ctypes.c_void_p)
        setattr(args, field, pointer)
        keeps.append(keep)
    density, keep_density = _pointer(node_density, ctypes.c_void_p)
    out, keep_output = _pointer(output, ctypes.c_void_p)
    args.node_density = density
    args.output = out
    keeps.extend([keep_density, keep_output])
    entry_stage = (
        "r0_forward_unfactored" if record["stage"] == "r0_forward" else record["stage"]
    )
    entry = getattr(_library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [ctypes.POINTER(_RadialForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    del keeps
    return output, node_density


def _receiver_offsets(graph):
    """The graph-wide receiver CSR (the reverse artifacts' only schedule)."""

    offsets = np.zeros(graph["num_nodes"] + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(
        np.bincount(
            np.asarray(graph["edge_receivers"], dtype=np.int64),
            minlength=graph["num_nodes"],
        )
    )
    return offsets


def launch_radial_reverse(record, table, graph, tensors, interaction):
    """Launch the compiled radial reverse (source arm + edge arm).

    Returns (source_adjoint, directed_forces): the adjoint wrt the stage's
    `up` input, and the directed per-edge forces (float64) - the edge arm is
    the walk's force producer.
    """

    extents = _radial_extents(interaction)
    receiver_offsets = _receiver_offsets(graph)
    type_offsets, type_counts, type_edges = type_segmentation(
        np.diff(receiver_offsets).astype(np.int32),
        graph["neigh_types"],
        int(graph["active_type_count"]),
    )
    spline, keep_coefficients = _spline_struct(table)
    source_width = extents["source_harmonics"] * extents["channels"]
    source_adjoint = np.zeros(graph["num_nodes"] * source_width, dtype=np.float32)
    directed_forces = np.zeros(3 * graph["num_edges"], dtype=np.float64)

    source_args = _RadialSourceArgsV1()
    source_args.struct_size = ctypes.sizeof(source_args)
    source_args.num_nodes = graph["num_nodes"]
    source_args.num_edges = graph["num_edges"]
    source_args.active_type_count = graph["active_type_count"]
    source_args.radial = spline
    keeps = [keep_coefficients]
    for field, values in (
        ("node_types", graph["node_types"]),
        ("neigh_indices", graph["neigh_indices"]),
        ("neigh_types", graph["neigh_types"]),
        ("receiver_offsets", receiver_offsets),
        ("type_offsets", type_offsets),
        ("type_counts", type_counts),
        ("type_edges", type_edges),
        ("radius", graph["radius"]),
    ):
        ctype = (
            ctypes.POINTER(ctypes.c_double)
            if field == "radius"
            else ctypes.POINTER(ctypes.c_int32)
        )
        pointer, keep = _pointer(values, ctype)
        setattr(source_args, field, pointer)
        keeps.append(keep)
    adjoint, keep_adjoint = _pointer(tensors["output_adjoint"], ctypes.c_void_p)
    mask, keep_mask = _pointer(tensors["output_mask"], ctypes.c_void_p)
    density_adjoint, keep_density_adjoint = _pointer(
        tensors["node_density_adjoint"], ctypes.c_void_p
    )
    source_adjoint_pointer, keep_source_adjoint = _pointer(
        source_adjoint, ctypes.c_void_p
    )
    source_args.output_adjoint = adjoint
    source_args.output_mask = mask
    source_args.node_density_adjoint = density_adjoint
    source_args.source_adjoint = source_adjoint_pointer
    keeps.extend([keep_adjoint, keep_mask, keep_density_adjoint, keep_source_adjoint])

    edge_args = _RadialEdgeArgsV1()
    edge_args.struct_size = ctypes.sizeof(edge_args)
    edge_args.coordinate_scalar_size = ctypes.sizeof(ctypes.c_float)
    edge_args.coordinates_are_unit = 1
    edge_args.num_nodes = graph["num_nodes"]
    edge_args.num_edges = graph["num_edges"]
    xyz, keep_xyz = _pointer(
        np.asarray(graph["xyz"], dtype=np.float32), ctypes.c_void_p
    )
    edge_args.xyz = xyz
    radius_pointer, keep_radius = _pointer(
        graph["radius"], ctypes.POINTER(ctypes.c_double)
    )
    edge_args.radius = radius_pointer
    edge_args.radial = spline
    harmonics, keep_harmonics = _pointer(tensors["harmonics_values"], ctypes.c_void_p)
    features, keep_features = _pointer(tensors["neighbor_features"], ctypes.c_void_p)
    edge_args.harmonics_values = harmonics
    # nullptr selects the direct harmonic-gradient path, which is the path
    # the reference mirrors (the emitter computes gradients on the fly).
    edge_args.harmonics_gradients = None
    edge_args.neighbor_features = features
    edge_args.output_adjoint = adjoint
    forces, keep_forces = _pointer(directed_forces, ctypes.POINTER(ctypes.c_double))
    edge_args.directed_forces = forces
    keeps.extend([keep_xyz, keep_radius, keep_harmonics, keep_features, keep_forces])

    entry_stage = (
        "r0_reverse_unfactored" if record["stage"] == "r0_reverse" else record["stage"]
    )
    entry = getattr(_library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [
        ctypes.POINTER(_RadialSourceArgsV1),
        ctypes.POINTER(_RadialEdgeArgsV1),
    ]
    entry.restype = None
    entry(ctypes.byref(source_args), ctypes.byref(edge_args))
    del keeps
    return source_adjoint, directed_forces


def launch_message_reverse(record, interaction, graph, seeds):
    """Launch the compiled message reverse; returns the three adjoints.

    The superseded-slot proof (Ruling 38 amended) launches this with a zero
    output adjoint and asserts all three adjoints stay exactly zero.
    """

    extents = _message_extents(interaction)
    source_adjoint = np.zeros(graph["num_nodes"] * extents["input_1"], dtype=np.float32)
    weight_adjoint = np.zeros(graph["num_edges"] * extents["weight"], dtype=np.float32)
    harmonics_adjoint = np.zeros(
        graph["num_edges"] * extents["input_2"], dtype=np.float32
    )
    receiver_offsets = _receiver_offsets(graph)
    args = _MessageReverseArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.num_nodes = graph["num_nodes"]
    args.num_edges = graph["num_edges"]
    keeps = []
    for field, values in (
        ("neigh_indices", graph["neigh_indices"]),
        ("receiver_offsets", receiver_offsets),
    ):
        pointer, keep = _pointer(values, ctypes.POINTER(ctypes.c_int32))
        setattr(args, field, pointer)
        keeps.append(keep)
    for field, values in (
        ("input_1", seeds["input_1"]),
        ("input_2", seeds["input_2"]),
        ("weights", seeds["weights"]),
        ("output_mask", seeds["output_mask"]),
        ("output_adjoint", seeds["output_adjoint"]),
    ):
        pointer, keep = _pointer(values, ctypes.c_void_p)
        setattr(args, field, pointer)
        keeps.append(keep)
    source_out, keep_source_adjoint = _pointer(source_adjoint, ctypes.c_void_p)
    weight_out, keep_weight_adjoint = _pointer(weight_adjoint, ctypes.c_void_p)
    harmonic_out, keep_harmonic_adjoint = _pointer(harmonics_adjoint, ctypes.c_void_p)
    args.source_adjoint = source_out
    args.weight_adjoint = weight_out
    args.harmonics_adjoint = harmonic_out
    keeps.extend([keep_source_adjoint, keep_weight_adjoint, keep_harmonic_adjoint])
    entry = getattr(_library(record), "symmetrix_mh1_" + record["stage"])
    entry.argtypes = [ctypes.POINTER(_MessageReverseArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    del keeps
    return source_adjoint, weight_adjoint, harmonics_adjoint


def launch_node_program_forward(
    record,
    pack,
    tensors,
    *,
    up,
    node_species=None,
    h0_residual=None,
    h0_residual_width=0,
    h0_skip_rows=None,
    l0_preparation=None,
    precision="float32",
):
    """Launch one compiled forward stage over read-only interlude ``up``.

    Layer 0 consumes the reduced ``h0_skip`` rows as its product epilogue
    slab and the ``h0_residual`` table in the seam; layer 1 keeps the linear
    producers. Returns (up, layer_output, pre_gate, interaction_output).
    """

    num_nodes = int(tensors["num_nodes"])
    dtype = _pipeline_scalar_dtype(
        l0_preparation["precision"] if l0_preparation is not None else precision
    )
    output_dimension = int(pack["product"]["output_dimension"])
    res_dimension = int(pack["linears"]["linear_res"]["output_dimension"])
    interaction_dimension = int(pack["linears"]["linear_2"]["output_dimension"])
    up_before = up.copy()
    layer_output = np.full(num_nodes * output_dimension, _SENTINEL, dtype=dtype)
    pre_gate = np.full(num_nodes * res_dimension, _SENTINEL, dtype=dtype)
    # Layer 1's residual GEMM owns a row of its own: the register gate adds it
    # last, so the launcher supplies the arena the emitted body writes.
    residual_output = np.full(num_nodes * res_dimension, _SENTINEL, dtype=dtype)
    if l0_preparation is not None:
        if get_stage_spec(record["stage"]).layer != 0:
            raise ValueError("factored h0 projection is only valid for layer zero")
        pre_gate = project_l0_pre_gate(l0_preparation, pack, pre_gate=pre_gate)
    interaction_output = np.full(
        num_nodes * interaction_dimension, _SENTINEL, dtype=dtype
    )
    # The emitted l-major forward body writes its three intermediate slabs
    # through the ABI arenas (gate output, skip output, folded correlation)
    # instead of stack locals, so the launcher owns their storage exactly as
    # the stage-parity harness does.
    gated = np.full(
        num_nodes * int(pack["gate"]["output_dimension"]),
        _SENTINEL,
        dtype=dtype,
    )
    # Layer 0's skip contribution is the reduced table row, already carrying
    # skip_tp's bias. It occupies the l=0 slab (prefix 0), so node n's row
    # starts at n*width. Layer 1 still computes skip through its phases.
    if h0_skip_rows is not None:
        rows = np.asarray(h0_skip_rows, dtype=dtype)
        width = int(rows.shape[1]) if rows.ndim == 2 else 0
        skip_block = np.zeros(num_nodes * output_dimension, dtype=dtype)
        for node in range(num_nodes):
            skip_block[node * width : (node + 1) * width] = rows[node]
    else:
        skip_block = np.full(num_nodes * output_dimension, _SENTINEL, dtype=dtype)
    contracted = np.full(
        num_nodes * int(pack["product_linear"]["input_dimension"]),
        _SENTINEL,
        dtype=dtype,
    )
    keeps = []
    args = _NodeProgramForwardArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.flags = 0
    args.num_nodes = num_nodes
    args.layer = int(get_stage_spec(record["stage"]).layer)
    for field, values in (
        ("layer_input", tensors["layer_input"]),
        ("messages", tensors["messages"]),
        ("node_density", tensors["node_density"]),
        ("linear_parameters", tensors["parameters"]),
    ):
        pointer, keep = _pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    if l0_preparation is not None:
        args.messages = None
    tree = pack.get("product_tree")
    if tree:
        weights = np.ascontiguousarray(pack["product_weights"], dtype=dtype)
        pointer, keep = _pointer(weights)
        args.product_weights = pointer
        args.product_num_m = int(tree["num_m"])
        args.product_channels = int(tree["channels"])
        args.product_species = len(tree["weights"])
        keeps.append(keep)
    if node_species is not None:
        pointer, keep = _pointer(
            np.asarray(node_species, dtype=np.int32),
            ctypes.POINTER(ctypes.c_int32),
        )
        args.node_species = pointer
        keeps.append(keep)
        residual = np.asarray(h0_residual, dtype=dtype).reshape(-1)
        pointer, keep = _pointer(residual)
        args.h0_residual = pointer
        args.h0_residual_width = int(h0_residual_width)
        keeps.append(keep)
    for field, values in (
        ("up", up),
        ("pre_gate", pre_gate),
        ("interaction_output", interaction_output),
        ("layer_output", layer_output),
        ("gated", gated),
        ("skip_block", skip_block),
        ("contracted", contracted),
        ("residual_output", residual_output),
    ):
        pointer, keep = _pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    entry_stage = record["stage"]
    if entry_stage == "h0_forward" and l0_preparation is None:
        entry_stage = "h0_forward_unfactored"
    entry = getattr(_library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [ctypes.POINTER(_NodeProgramForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    del keeps
    assert np.array_equal(up, up_before), "the h forward wrote its read-only up input"
    return up, layer_output, pre_gate, interaction_output


def launch_l0_node_forward(
    record,
    pack,
    tensors,
    preparation,
    *,
    up,
    node_species=None,
    h0_residual=None,
    h0_residual_width=0,
    h0_skip_rows=None,
):
    """Run factored h0, or the named independent legacy route on bad layout."""

    precision = preparation["precision"]
    try:
        if not preparation["available"]:
            raise ValueError(preparation["unavailable_reason"])
        _validate_l0_projection(preparation, pack)
    except (KeyError, ValueError) as error:
        preparation["factored_h0_fallback_count"] = (
            int(preparation.get("factored_h0_fallback_count", 0)) + 1
        )
        preparation["fallback"] = f"h0_forward_unfactored: {error}"
        preparation = None
    return launch_node_program_forward(
        record,
        pack,
        tensors,
        up=up,
        node_species=node_species,
        h0_residual=h0_residual,
        h0_residual_width=h0_residual_width,
        h0_skip_rows=h0_skip_rows,
        l0_preparation=preparation,
        precision=precision,
    )


def launch_node_program_reverse(
    record,
    pack,
    tensors,
    up,
    retained_pre_gate,
    retained_interaction_output,
    *,
    node_species=None,
    h0_residual=None,
    h0_residual_width=0,
    factored=False,
    return_pre_gate_adjoint=False,
    precision="float32",
):
    """Launch one compiled reverse stage.

    The seed adjoint and the forward-retained `pre_gate` /
    `interaction_output` seam come from the caller (the reverse consumes them
    instead of recomputing normalization/gate/linear_2); the adjoint outputs
    are fresh, and `previous_layer_adjoint` starts at a sentinel so the
    declared zero-then-accumulate overwrite is observable (layer 1).
    Every arena and the residual table use the artifact's `precision`, so an
    FP64 record is never fed FP32 pointers.
    """

    num_nodes = int(tensors["num_nodes"])
    dtype = _pipeline_scalar_dtype(precision)
    # The previous-layer adjoint is the adjoint wrt this layer's input - the
    # previous layer's output - so its width is the skip linear's input
    # dimension (the layer_input width), not this layer's output width.
    previous_width = int(pack["linears"]["skip"]["input_dimension"])
    message_dimension = int(pack["linears"]["linear_1"]["input_dimension"])
    up_dimension = int(pack["linears"]["linear_up"]["output_dimension"])
    res_dimension = int(pack["linears"]["linear_res"]["output_dimension"])
    gated_dimension = int(pack["gate"]["output_dimension"])
    interaction_dimension = int(pack["linears"]["linear_2"]["output_dimension"])
    output_dimension = int(pack["product"]["output_dimension"])
    layer = int(get_stage_spec(record["stage"]).layer)
    if layer == 0:
        if node_species is None or h0_residual is None:
            raise ValueError(
                "launch_node_program_reverse: layer 0 rebuilds its retained "
                "pre-gate row in registers, so it needs node_species and the "
                "reduced h0 residual table"
            )
        species = np.asarray(node_species, dtype=np.int32).reshape(-1)
        width = int(h0_residual_width)
        residual = np.asarray(h0_residual, dtype=dtype).reshape(-1)
        highest = int(species.max()) if species.size else -1
        if width < 0 or residual.size < (highest + 1) * width:
            raise ValueError(
                "launch_node_program_reverse: the layer-0 residual table is "
                f"too small for its width {width} and species range "
                f"0..{highest}: {residual.size} elements"
            )
    previous = np.full(num_nodes * previous_width, _SENTINEL, dtype=dtype)
    message_adjoint = np.full(num_nodes * message_dimension, _SENTINEL, dtype=dtype)
    up_adjoint = np.full(num_nodes * up_dimension, _SENTINEL, dtype=dtype)
    density_adjoint = np.full(num_nodes, _SENTINEL, dtype=dtype)
    # The Host reverse schedule's full-stage phase state: every phase runs
    # over the whole node range, so its adjoints are node-major global
    # arenas. They arrive at the sentinel and every helper must overwrite
    # them before reading them.
    pre_gate_adjoint = np.full(num_nodes * res_dimension, _SENTINEL, dtype=dtype)
    gated_adjoint = np.full(num_nodes * gated_dimension, _SENTINEL, dtype=dtype)
    interaction_adjoint = np.full(
        num_nodes * interaction_dimension, _SENTINEL, dtype=dtype
    )
    contracted_adjoint = np.full(num_nodes * output_dimension, _SENTINEL, dtype=dtype)
    up_input_adjoint = np.full(num_nodes * previous_width, _SENTINEL, dtype=dtype)
    keeps = []
    args = _NodeProgramReverseArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.flags = 0
    args.num_nodes = num_nodes
    args.layer = layer
    for field, values in (
        ("up", up),
        ("messages", tensors["messages"]),
        ("node_density", tensors["node_density"]),
        ("layer_output_adjoint", tensors["layer_output_adjoint"]),
        ("linear_parameters", tensors["parameters"]),
        ("retained_pre_gate", retained_pre_gate),
        ("retained_interaction_output", retained_interaction_output),
    ):
        pointer, keep = _pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    if factored:
        args.messages = None
        args.message_adjoint = None
    if node_species is not None:
        pointer, keep = _pointer(
            np.asarray(node_species, dtype=np.int32),
            ctypes.POINTER(ctypes.c_int32),
        )
        args.node_species = pointer
        keeps.append(keep)
    tree = pack.get("product_tree")
    if tree is not None:
        weights = np.ascontiguousarray(pack["product_weights"], dtype=dtype)
        pointer, keep = _pointer(weights)
        args.product_weights = pointer
        keeps.append(keep)
    if layer == 0:
        residual = np.asarray(h0_residual, dtype=dtype).reshape(-1)
        pointer, keep = _pointer(residual)
        args.h0_residual = pointer
        args.h0_residual_width = int(h0_residual_width)
        keeps.append(keep)
    for field, values in (
        ("previous_layer_adjoint", previous),
        ("message_adjoint", message_adjoint),
        ("up_adjoint", up_adjoint),
        ("density_adjoint", density_adjoint),
        ("pre_gate_adjoint", pre_gate_adjoint),
        ("gated_adjoint", gated_adjoint),
        ("interaction_adjoint", interaction_adjoint),
        ("contracted_adjoint", contracted_adjoint),
        ("up_input_adjoint", up_input_adjoint),
    ):
        pointer, keep = _pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    entry_stage = record["stage"]
    if entry_stage == "h0_reverse" and not factored:
        entry_stage = "h0_reverse_unfactored"
    if factored:
        args.message_adjoint = None
    entry = getattr(_library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [ctypes.POINTER(_NodeProgramReverseArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    del keeps
    if return_pre_gate_adjoint:
        return previous, message_adjoint, up_adjoint, density_adjoint, pre_gate_adjoint
    return previous, message_adjoint, up_adjoint, density_adjoint


def launch_l0_node_reverse(
    record,
    pack,
    tensors,
    preparation,
    up,
    retained_pre_gate,
    retained_interaction_output,
    *,
    node_species=None,
    h0_residual=None,
    h0_residual_width=0,
):
    """Run factored h0 reverse and Q^T, or named independent legacy fallback."""

    precision = preparation["precision"]
    factored = True
    try:
        if not preparation["available"]:
            raise ValueError(preparation["unavailable_reason"])
        _validate_l0_projection(preparation, pack)
    except (KeyError, ValueError) as error:
        preparation["factored_h0_fallback_count"] = (
            int(preparation.get("factored_h0_fallback_count", 0)) + 1
        )
        preparation["fallback"] = f"h0_reverse_unfactored: {error}"
        factored = False
    outputs = launch_node_program_reverse(
        record,
        pack,
        tensors,
        up,
        retained_pre_gate,
        retained_interaction_output,
        node_species=node_species,
        h0_residual=h0_residual,
        h0_residual_width=h0_residual_width,
        factored=factored,
        return_pre_gate_adjoint=True,
        precision=precision,
    )
    dphi0 = project_l0_phi0_adjoint(preparation, pack, outputs[4]) if factored else None
    return (*outputs[:4], dphi0)


def launch_up_interlude(record, pack, layer_input, parameters, h1_bias, node_species):
    """Ruling 40: launch the h artifact's own emitted linear_up symbol.

    The interlude is the sole ``up`` producer; the stage and radial slots
    consume its rows read-only. M2.2 adds the composed `H1_bias[species]` on
    the l = 0 level, so the launch carries the species table and the exported
    species row for every node.
    """

    input_width = int(pack["linears"]["skip"]["input_dimension"])
    up_dimension = int(pack["linears"]["linear_up"]["output_dimension"])
    num_nodes = layer_input.size // input_width
    up = np.full(num_nodes * up_dimension, _SENTINEL, dtype=np.float32)
    entry = getattr(_library(record), f"symmetrix_mh1_{record['stage']}_up_interlude")
    entry.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    entry.restype = None
    keeps = []
    pointers = []
    for values in (layer_input, parameters, h1_bias, node_species, up):
        pointer, keep_array = _pointer(values, ctypes.c_void_p)
        pointers.append(pointer)
        keeps.append(keep_array)
    entry(
        pointers[0],
        pointers[1],
        pointers[2],
        pointers[3],
        pointers[4],
        np.int32(num_nodes),
    )
    del keeps
    return up


def launch_readout(record, pack, tensors):
    """Launch the compiled readout stage (one launch covers both layers).

    The energy accumulator and both layer adjoints are accumulating fields
    (declared ``read_modify_write``): the caller owns their zero-fill.
    Returns (energies float64, layer adjoints).
    """

    num_nodes = int(tensors["num_nodes"])
    width0 = int(pack["layers"][0]["linear"]["input_dimension"])
    width1 = int(pack["layers"][1]["linear"]["input_dimension"])
    energies = np.zeros(num_nodes, dtype=np.float64)
    adjoints = (
        np.zeros(num_nodes * width0, dtype=np.float32),
        np.zeros(num_nodes * width1, dtype=np.float32),
    )
    keeps = []
    args = _ReadoutArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.flags = 0
    args.num_nodes = num_nodes
    args.layer_count = 2
    args.reserved = 0
    args.energy_scale = float(tensors["energy_scale"])
    species = np.ascontiguousarray(tensors["node_species"], dtype=np.int32)
    if species.size != num_nodes:
        raise ValueError("the composed readout needs one exported species row per node")
    args.node_species = species.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    keeps.append(species)
    layer_output_pointers = (ctypes.c_void_p * 2)()
    parameter_pointers = (ctypes.c_void_p * 2)()
    adjoint_pointers = (ctypes.c_void_p * 2)()
    for layer in (0, 1):
        output_keep = np.ascontiguousarray(tensors["layer_output"][layer])
        parameter_keep = np.ascontiguousarray(tensors["parameters"][layer])
        layer_output_pointers[layer] = output_keep.ctypes.data
        parameter_pointers[layer] = parameter_keep.ctypes.data
        keeps.append(output_keep)
        keeps.append(parameter_keep)
        adjoint_keep = np.ascontiguousarray(adjoints[layer])
        adjoint_pointers[layer] = adjoint_keep.ctypes.data
        keeps.append(adjoint_keep)
    args.layer_output = layer_output_pointers
    args.readout_parameters = parameter_pointers
    args.layer_output_adjoint = adjoint_pointers
    energies_keep = np.ascontiguousarray(energies)
    args.node_energies = energies_keep.ctypes.data
    keeps.append(energies_keep)
    entry = getattr(_library(record), "symmetrix_mh1_" + record["stage"])
    entry.argtypes = [ctypes.POINTER(_ReadoutArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    del keeps
    return energies_keep, adjoints[0], adjoints[1]


# --------------------------------------------------------------------------
# REAL packed parameters (the model's own tensors, the renderer's layout)
# --------------------------------------------------------------------------


def _irreps_blocks_with_offsets(signature):
    from .mh1_pipeline_topology import _dimension, _irreps_blocks

    blocks = _irreps_blocks(signature, "irreps")
    offset = 0
    enriched = []
    for multiplicity, l, _parity in blocks:
        width = 2 * l + 1
        enriched.append(
            {
                "offset": offset,
                "l": l,
                "multiplicity": multiplicity,
                "components": width,
            }
        )
        offset += multiplicity * width
    assert offset == _dimension(blocks)
    return enriched


def _mul_to_ir(signature):
    """The monolith's ``make_mul_to_ir`` for one irreps signature."""

    return mul_to_ir_mapping(_irreps_blocks_with_offsets(signature))


def _linear_pack(descriptor, base_offset):
    """One linear's slice of the packed array, offsets absolute."""

    segments = {
        segment["name"]: segment
        for segment in descriptor["runtime_parameters"]["segments"]
    }
    return {
        "input_dimension": int(descriptor["dimensions"]["input"]),
        "output_dimension": int(descriptor["dimensions"]["output"]),
        "input_blocks": descriptor["blocks"]["input"],
        "output_blocks": descriptor["blocks"]["output"],
        "instructions": descriptor["instructions"],
        "weight_offset": base_offset + int(segments["weight"]["offset"]),
        "weight_count": int(segments["weight"]["count"]),
        "bias_offset": base_offset + int(segments["bias"]["offset"]),
        "bias_count": int(segments["bias"]["count"]),
        "mask_offset": base_offset + int(segments["output_mask"]["offset"]),
        "mask_count": int(segments["output_mask"]["count"]),
        "parameter_count": int(descriptor["runtime_parameters"]["parameter_count"]),
    }


_NODE_LINEAR_ORDER = ("linear_up", "linear_res", "skip", "linear_1", "linear_2")


def node_program_pack(model_data, layer):
    """One layer's node-program pack, exactly like the renderer's layout."""

    program = _node_program_render_payload(model_data, layer)["node_program"]
    offset = 0
    linears = {}
    for name in _NODE_LINEAR_ORDER:
        packed = _linear_pack(program["linears"][name], offset)
        packed["instructions"] = [
            {**instruction, "path_weight": 1.0}
            for instruction in packed["instructions"]
        ]
        offset += packed["parameter_count"]
        linears[name] = packed
    product_linear = _linear_pack(program["product"]["linear"], offset)
    product_linear["instructions"] = [
        {**instruction, "path_weight": 1.0}
        for instruction in product_linear["instructions"]
    ]
    offset += product_linear["parameter_count"]
    tree = product_tree_payload(model_data, layer)
    tree_weights = np.ascontiguousarray(
        np.asarray(tree["weights"], dtype=np.float32).reshape(-1)
    )
    return {
        "linears": linears,
        "product_linear": product_linear,
        "product_tree": tree,
        "product_weights": tree_weights,
        "normalization_offset": offset,
        "parameter_count": offset + 2,
        "gate": {
            "output_dimension": int(program["gate"]["dimensions"]["irreps_out"]),
            "input_dimension": int(program["gate"]["dimensions"]["irreps_in"]),
            "scalar_blocks": [
                {"multiplicity": int(block["multiplicity"])}
                for block in program["gate"]["blocks"]["irreps_scalars"]
            ],
            "scalar_constants": [
                float(value)
                for value in program["gate"]["scalar_activation"]["constants"]
            ],
            "pairings": program["gate"]["pairing"],
            "gate_constants": [
                float(value)
                for value in program["gate"]["gate_activation"]["constants"]
            ],
        },
        "product": {
            "channels": int(program["product"]["dimensions"]["channels"]),
            "input_dimension": int(program["product"]["dimensions"]["input"]),
            "output_dimension": int(program["product"]["dimensions"]["output"]),
            "angular_layout": [
                int(entry["component_offset"])
                for entry in program["product"]["angular_layout"]
            ],
            "terms": [
                {
                    "degree": int(term["degree"]),
                    "angular_indices": [
                        int(value) for value in term["angular_indices"]
                    ],
                }
                for term in program["product"]["terms"]
            ],
            "components": [
                {
                    "output_component_offset": int(
                        component["output_component_offset"]
                    ),
                    "term_begin": int(component["term_begin"]),
                    "term_end": int(component["term_end"]),
                }
                for component in program["product"]["components"]
            ],
        },
    }


def density_path_value_count(pack):
    """Number of per-path forward values retained by the h reverse."""

    linear = pack["linears"]["linear_1"]
    return sum(
        int(linear["input_blocks"][int(path["input_block"])]["components"])
        * int(linear["output_blocks"][int(path["output_block"])]["multiplicity"])
        for path in linear["instructions"]
    )


def _readout_l0_block(descriptor):
    """The l = 0 (scalar) input block of a readout-layer descriptor."""

    blocks = [
        block
        for block in descriptor["blocks"]["input"]
        if int(block["components"]) == 1
    ]
    if len(blocks) != 1:
        raise ValueError(
            "MH1 composed readout needs exactly one l = 0 input block per layer"
        )
    return blocks[0]


def readout_pack(model_data):
    """Both layers' COMPOSED readout packs (M2.2).

    Layer 0's arena is `q = readout_1_weights_for_M0` `[CN]`; layer 1's is
    `U^T` `[CN][H]`, `V^T` `[CN][H]`, `B` `[T][H]`, optionally `Wmid` `[H][H]`
    and `bmid` `[H]` for the NonLinearBiasReadoutBlock, then `w2` `[H]` and the
    bare SiLU constant `c` `[1]`. The layer output widths are still the
    descriptor input dimensions (the full l-major M0/M1 buffers the readout
    reads).
    """

    payload = _readout_render_payload(model_data)
    linear0 = payload["readouts"][0]["descriptor"]["linear"]
    linear1 = payload["readouts"][1]["descriptor"]["linear_1"]
    has_mid = "linear_mid" in payload["readouts"][1]["descriptor"]
    cn = int(_readout_l0_block(linear0)["multiplicity"])
    hidden = int(linear1["dimensions"]["output"])
    species = int(payload["species"])
    if cn <= 0 or hidden <= 0 or species <= 0:
        raise ValueError("MH1 composed readout dimensions must be positive")
    layer1_count = (
        2 * cn * hidden
        + species * hidden
        + (hidden * hidden + hidden if has_mid else 0)
        + hidden
        + 1
    )
    return {
        "cn": cn,
        "hidden": hidden,
        "species": species,
        "has_mid": has_mid,
        "layers": [
            {
                "linear": {
                    "input_dimension": int(linear0["dimensions"]["input"]),
                    "output_dimension": int(linear0["dimensions"]["output"]),
                },
                "parameter_count": cn,
            },
            {
                "linear": {
                    "input_dimension": int(linear1["dimensions"]["input"]),
                    "output_dimension": int(linear1["dimensions"]["output"]),
                },
                "parameter_count": layer1_count,
            },
        ],
    }


def _pipeline_scalar_dtype(precision):
    """The NumPy dtype of one pipeline precision's scalar tables."""

    if precision == "float64":
        return np.dtype(np.float64)
    if precision == "float32":
        return np.dtype(np.float32)
    raise ValueError(f"MH1 precision must be float32 or float64; got {precision!r}")


def _fill_linear(parameters, pack, descriptor, *, reduced_weights=None, bias_scale=1.0):
    """Fill one linear's segments, casting model FP64 only at consumption.

    ``bias_scale`` carries the M2.4 fold's ``1/alpha`` for ``linear_1``, whose
    bias sits inside the normalization divide like its weights. The fold is
    applied in FP64 and cast once.
    """

    dtype = parameters.dtype
    weights = (
        descriptor["weight"]["values"] if reduced_weights is None else reduced_weights
    )
    parameters[pack["weight_offset"] : pack["weight_offset"] + pack["weight_count"]] = (
        np.asarray(weights, dtype=dtype)
    )
    if pack["bias_count"]:
        bias = np.asarray(descriptor["bias"]["values"], dtype=dtype)
        if bias_scale != 1.0:
            bias = (bias.astype(np.float64) * bias_scale).astype(dtype)
        parameters[pack["bias_offset"] : pack["bias_offset"] + pack["bias_count"]] = (
            bias
        )
    mask = np.asarray(descriptor["output_mask"]["values"], dtype=dtype)
    assert mask.size == pack["mask_count"]
    mapping = _mul_to_ir(descriptor["irreps_out"])
    ir_mul = np.empty_like(mask)
    ir_mul[mapping] = mask
    parameters[pack["mask_offset"] : pack["mask_offset"] + pack["mask_count"]] = ir_mul


def _monomial_key(tuple_index, degree, angular_dimension):
    remainder = tuple_index
    indices = [0] * degree
    for axis in range(degree - 1, -1, -1):
        indices[axis] = remainder % angular_dimension
        remainder //= angular_dimension
    return tuple(sorted(indices))


def _find_term(pack, component_index, degree, key):
    component = pack["components"][component_index]
    for index in range(component["term_begin"], component["term_end"]):
        term = pack["terms"][index]
        if term["degree"] == degree and tuple(term["angular_indices"]) == key:
            return index
    raise AssertionError(f"no contract term for {component_index}/{key}")


#: Label for the folded ``[terms][C]`` coefficient table. The node-program
#: renderer no longer reads it; the fold survives only because the packet
#: arena is still sized and populated for the monolith consumer. The
#: node-program product payload is :func:`product_tree_payload`.
FOLDED_PRODUCT_COEFFICIENTS_LEGACY = "folded-terms-runtime-v1"


def product_tree_payload(model_data, layer, *, precision="float32"):
    """The raw-tree product payload for one layer (the node-program route).

    The MH0 five-array shape (``products``/``coefficients``/``basis``/
    ``weights`` in upstream ``Tables`` plan order with an explicit
    ``plan_order``). This is the only product payload the node-program
    renderer consumes; the legacy folded table returned by
    :func:`packed_node_program_parameters` is not a fallback.
    """

    return project_product_tree(model_data, layer, precision=precision)


def _real_product_parameters(model_data, layer, *, precision="float32"):
    """The folded correlation coefficients, term-major x channels.

    LEGACY (``FOLDED_PRODUCT_COEFFICIENTS_LEGACY``): the composed
    ``[terms][C]`` table. The node-program route uses the raw tree from
    :func:`product_tree_payload`; this fold survives only to fill the packet
    arena that the monolith consumer still reads, and is never a fallback for
    the node-program product phase.

    The fold accumulates in double; the returned table follows the pipeline
    precision, so an FP64 route keeps the double fold and the FP32 route its
    historical float32 quantization.
    """

    product = model_data["products"][layer]
    pack = node_program_pack(model_data, layer)["product"]
    # The fold's angular axis is the summed component count (one per l
    # component, no multiplicity): the contract's own angular layout length.
    angular_dimension = len(pack["angular_layout"])
    contraction_blocks = _irreps_blocks_with_offsets(
        product["symmetric_contractions"]["irreps_out"]
    )
    assert len(contraction_blocks) == len(
        product["symmetric_contractions"]["contractions"]
    )
    channels = int(pack["channels"])
    coefficients = np.zeros(len(pack["terms"]) * channels, dtype=np.float64)
    component_index = 0
    for block_index, raw in enumerate(
        product["symmetric_contractions"]["contractions"]
    ):
        output_block = contraction_blocks[block_index]
        # The C++ fold's per-block width is the output component count
        # (2*l+1); the features axis is the block's multiplicity (channels).
        width = output_block["components"]
        channels = output_block["multiplicity"]
        correlation = int(raw["correlation"])
        weights_list = raw["weights"]
        weights_max = raw["weights_max"]
        for degree in range(1, correlation + 1):
            u = raw["u_tensors"][degree - 1]
            selected = (
                weights_max
                if degree == correlation
                else (weights_list[correlation - degree - 1])
            )
            u_values = np.asarray(u["values"], dtype=np.float64)
            parameters_count = int(u["shape"][-1])
            tuples = angular_dimension**degree
            weight_values = np.asarray(selected["values"], dtype=np.float64)
            weight_shape = selected["shape"]
            assert weight_shape[1:] == [parameters_count, channels]
            element_count = int(weight_shape[0])
            assert element_count == 1, "agnostic products only"
            for component in range(width):
                component_base = (
                    component * tuples * parameters_count if output_block["l"] else 0
                )
                for tuple_index in range(tuples):
                    u_base = component_base + tuple_index * parameters_count
                    window = u_values[u_base : u_base + parameters_count]
                    if not np.any(window != 0.0):
                        continue
                    key = _monomial_key(tuple_index, degree, angular_dimension)
                    term_index = _find_term(
                        pack, component_index + component, degree, key
                    )
                    # The agnostic contraction weights are shared across the
                    # degree's monomials: one (parameter, channel) table.
                    weight_base = 0
                    base = term_index * channels
                    # The monolith accumulates the U-times-weight products in
                    # double over the parameters, in serialization order.
                    coefficients[base : base + channels] += (
                        window.reshape(-1, 1)
                        * weight_values[
                            weight_base : weight_base + parameters_count * channels
                        ].reshape(parameters_count, channels)
                    ).sum(axis=0)
        component_index += width
    assert component_index == len(pack["components"])
    return coefficients.astype(_pipeline_scalar_dtype(precision))


def _reduced_model_arrays(model_data):
    """The model's reduced weight arrays, built once per parsed model.

    The reduction serializes and reduces the whole model, and one
    construction asks for it from several packing sites that all share the
    same frozen ``model_data`` identity, so a single-entry identity memo
    keeps the JSON round trip and the native reduction to one build. A
    different mapping replaces the entry. The returned arrays are shared:
    consumers only read them.
    """
    from . import symmetrix as native

    for data, reduced in _REDUCED_MODEL_MEMO:
        if data is model_data:
            return reduced
    reduced = native._mh1_reduce_model(json.dumps(model_data, separators=(",", ":")))
    _REDUCED_MODEL_MEMO[:] = [(model_data, reduced)]
    return reduced


_REDUCED_MODEL_MEMO: list = []


def node_species_index(model_data, node_types):
    """The exported species row for every node, through ``model_indices``.

    ``node_types`` are the graph's local (checkpoint) element indices. The
    reduced per-element tables are indexed by the exported species order
    (``atomic_numbers``); ``model_indices[t]`` is exported row ``t``'s model
    element, so a node binds the row whose model element equals its own and a
    reordered export still reads the right table without re-running the
    reduction. An out-of-range local type (or an element the export omits) is
    refused rather than clamped: a bad index would silently read another
    element's table.
    """

    indices = np.asarray(model_data["model_indices"], dtype=np.int64)
    types = np.asarray(node_types, dtype=np.int64)
    domain = np.asarray(
        model_data.get("model_atomic_numbers", model_data["model_indices"])
    ).size
    if types.size and (types.min() < 0 or types.max() >= domain):
        raise ValueError(
            "node_types contains a local element index outside the model's "
            "element range"
        )
    inverse = {int(model): row for row, model in enumerate(indices)}
    missing = [int(value) for value in types if int(value) not in inverse]
    if missing:
        raise ValueError(
            "node_types contains an element outside the exported species " "domain"
        )
    return np.asarray([inverse[int(value)] for value in types], dtype=np.int32)


def packed_node_program_parameters(
    model_data, layer, *, precision="float32", reduced_arrays=None
):
    """The packed node-program parameters from the model's reduced tensors.

    Ruling 23 order: ``[linear_up, linear_res, skip, linear_1, linear_2,
    product_linear, alpha, density_scale]``. The two closing scalars are the
    model's ``alpha`` and the fold's derived ``beta/alpha`` (M2.4 Task 4), so
    the emitted normalization is ``1/(1 + density_scale*density)`` and a
    bias-free model (``beta == 0``) carries an exact zero scale. ``linear_1``'s
    reduced weights already carry ``1/alpha``; its bias is folded here because
    the bias sits inside the divide. The product coefficients are the
    agnostic folded-correlation pack (term-major x channels), folded from
    the serialized U tensors and contraction weights exactly like the
    monolith's ``E3ProductBasis`` compile host loop (accumulate the
    U-times-weight products in double, one term per sorted monomial).
    """

    interaction = model_data["interactions"][layer]
    pack = node_program_pack(model_data, layer)
    dtype = _pipeline_scalar_dtype(precision)
    parameters = np.zeros(pack["parameter_count"], dtype=dtype)
    descriptors = {
        "linear_up": interaction["linear_up"],
        "linear_res": interaction["linear_res"],
        "skip": interaction["skip_tp"],
        "linear_1": interaction["linear_1"],
        "linear_2": interaction["linear_2"],
        "product_linear": model_data["products"][layer]["linear"],
    }
    if reduced_arrays is None:
        reduced_arrays = _reduced_model_arrays(model_data)
    raw_names = {
        "linear_up": "linear_up",
        "linear_res": "linear_res",
        "skip": "skip_tp",
        "linear_1": "linear_1",
        "linear_2": "linear_2",
        "product_linear": "product_linear",
    }
    inverse_alpha = 1.0 / float(interaction["alpha"])
    for name, descriptor in descriptors.items():
        pack_entry = pack["linears"].get(name, pack.get("product_linear"))
        weights = reduced_arrays[f"h{layer}.{raw_names[name]}.weights"]
        if layer == 1 and name == "linear_up":
            # M2.2: the h1 up interlude runs the composed `H1_weights`
            # (`W_lin0[L] @ W_up1[L]`), a drop-in replacement for the folded
            # layer-1 linear_up path weights (same block order and shapes).
            weights = reduced_arrays["H1_weights"]
        _fill_linear(
            parameters,
            pack_entry,
            descriptor,
            reduced_weights=weights,
            # linear_1 is inside the divide; every other linear is not.
            bias_scale=inverse_alpha if name == "linear_1" else 1.0,
        )
    parameters[int(pack["normalization_offset"])] = dtype.type(
        float(interaction["alpha"])
    )
    parameters[int(pack["normalization_offset"]) + 1] = dtype.type(
        float(reduced_arrays[f"h{layer}.density_scale"][0])
    )
    return parameters, _real_product_parameters(model_data, layer, precision=precision)


def _layer_output_width(model_data, layer):
    pack = node_program_pack(model_data, layer)
    return int(pack["product"]["output_dimension"])


def packed_readout_parameters(model_data, *, precision="float32"):
    """The model-static composed readout parameters (M2.2).

    Layer 0 carries ``q = readout_1_weights_for_M0``; layer 1 carries the
    transposed ``U``/``V`` tables, the species ``B`` table, optionally the
    ``linear_mid`` weight ``[H×H]`` and bias ``[H]`` for the
    ``NonLinearBiasReadoutBlock``, then ``readout_2_weights_2`` and the bare
    SiLU constant. Every table is model data (the reducer emits it once) and
    follows the pipeline precision; no composed table is rebuilt per evaluation.
    """

    pack = readout_pack(model_data)
    dtype = _pipeline_scalar_dtype(precision)
    reduced = _reduced_model_arrays(model_data)
    cn = int(pack["cn"])
    hidden = int(pack["hidden"])
    species = int(pack["species"])
    layer0 = np.asarray(reduced["readout_1_weights_for_M0"], dtype=dtype).reshape(cn)
    u_transposed = (
        np.asarray(reduced["U"], dtype=np.float64).reshape(hidden, cn).T.copy()
    )
    v_transposed = (
        np.asarray(reduced["V"], dtype=np.float64).reshape(hidden, cn).T.copy()
    )
    bias = np.asarray(reduced["B"], dtype=dtype).reshape(species, hidden)
    second = np.asarray(reduced["readout_2_weights_2"], dtype=dtype).reshape(hidden)
    constant = np.asarray(reduced["readout_2_scale_factor"], dtype=dtype).reshape(1)
    # Bias class: splice Wmid [H×H] then bmid [H] between B and w2.
    payload = _readout_render_payload(model_data)
    has_mid = "linear_mid" in payload["readouts"][1]["descriptor"]
    mid_parts: list[np.ndarray] = []
    if has_mid:
        readout1_def = model_data["readouts"][1]
        linear_mid = readout1_def["linear_mid"]
        wmid = np.asarray(linear_mid["weight"]["values"], dtype=dtype).reshape(
            hidden, hidden
        )
        bmid = np.asarray(linear_mid["bias"]["values"], dtype=dtype).reshape(hidden)
        mid_parts = [wmid.reshape(-1), bmid]
    layer1 = np.concatenate(
        (
            u_transposed.astype(dtype).reshape(-1),
            v_transposed.astype(dtype).reshape(-1),
            bias.reshape(-1),
            *mid_parts,
            second,
            constant,
        )
    )
    assert layer0.size == int(pack["layers"][0]["parameter_count"])
    assert layer1.size == int(pack["layers"][1]["parameter_count"])
    return pack, [layer0, layer1]


def readout_energy_scale(model_data, *, precision="float32"):
    """The model scale in the pipeline width: the readout's adjoint seed."""

    scalar = _pipeline_scalar_dtype(precision).type
    return float(scalar(model_data["scale_shift"]["scale"]["values"][0]))


def readout_tensors(
    parameters,
    layer_outputs,
    layer_output_width,
    *,
    energy_scale,
    node_species=None,
    precision="float32",
):
    """Readout launch tensors for one evaluation's layer outputs.

    ``node_species`` is the exported species row for every node (the composed
    ``B[species]`` index). ``energy_scale`` is retained for ABI compatibility;
    the composed tables carry the model scale themselves.
    """

    scalar = _pipeline_scalar_dtype(precision).type
    if node_species is None:
        raise ValueError("the composed readout needs the graph's exported species rows")
    return {
        "num_nodes": int(layer_outputs[0].size // layer_output_width),
        "energy_scale": float(scalar(energy_scale)),
        "node_species": np.ascontiguousarray(node_species, dtype=np.int32),
        "parameters": parameters,
        "layer_output": [np.ascontiguousarray(values) for values in layer_outputs],
    }


def packed_readout_tensors(
    model_data, layer_outputs, node_species, *, precision="float32"
):
    """Readout launch tensors with the model's own composed parameters."""

    pack, parameters = packed_readout_parameters(model_data, precision=precision)
    return pack, readout_tensors(
        parameters,
        layer_outputs,
        _layer_output_width(model_data, 0),
        energy_scale=readout_energy_scale(model_data, precision=precision),
        node_species=node_species,
        precision=precision,
    )


def _node_embedding_in_multiplicity(model_data):
    from .mh1_pipeline_topology import _irreps_blocks

    blocks = _irreps_blocks(model_data["node_embedding"]["irreps_in"], "irreps")
    return blocks[0][0]


def embedding_layer_input(model_data, node_types, *, precision="float32"):
    """The `e` interlude: one-hot attributes through the node embedding.

    The attributes are the native seam's one-hot projection; the embedding
    linear is the monolith v4 runtime's ``node_embedding`` entry (the one
    linear Ruling 23 excludes from the h pack because its only consumer is
    this interlude). The attributes, weights, and output follow ``precision``:
    an FP64 walk must not quantize the interlude through float32.
    """

    from . import symmetrix as native

    scalar = _pipeline_scalar_dtype(precision).type
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    model_indices = np.arange(
        int(
            np.asarray(model_data["node_embedding"]["weight"]["values"]).size
            // (_node_embedding_in_multiplicity(model_data))
        ),
        dtype=np.int32,
    )
    attrs = np.zeros((node_types.size, model_indices.size), dtype=scalar)
    attrs, elements = native._mh1_seam_embedding_attributes(
        np.asarray(node_types, dtype=np.int32), model_indices, attrs
    )
    assert np.array_equal(elements, model_indices[node_types])
    descriptor = model_data["node_embedding"]
    segments = _irreps_blocks_with_offsets(descriptor["irreps_out"])
    in_blocks = _irreps_blocks_with_offsets(descriptor["irreps_in"])
    weight = np.asarray(descriptor["weight"]["values"], dtype=scalar)
    instructions = descriptor["instructions"]
    mask_mul = np.asarray(descriptor["output_mask"]["values"], dtype=scalar)
    mapping = _mul_to_ir(descriptor["irreps_out"])
    mask_ir = np.empty_like(mask_mul)
    mask_ir[mapping] = mask_mul
    output_dimension = mask_mul.size
    weight_offsets = []
    offset = 0
    for path in instructions:
        weight_offsets.append(offset)
        offset += int(np.prod(path["path_shape"]))
    layer_input = np.empty(node_types.size * output_dimension, dtype=scalar)
    for node in range(node_types.size):
        row = attrs[node]
        output = np.zeros(output_dimension, dtype=scalar)
        for path, weight_offset in zip(instructions, weight_offsets):
            input_block = in_blocks[int(path["i_in"])]
            output_block = segments[int(path["i_out"])]
            path_weight = scalar(float(path["path_weight"]))
            for component in range(int(input_block["components"])):
                for target in range(int(output_block["multiplicity"])):
                    value = scalar(0)
                    for source in range(int(input_block["multiplicity"])):
                        weight_value = scalar(
                            weight[
                                weight_offset
                                + source * int(output_block["multiplicity"])
                                + target
                            ]
                        )
                        factor = scalar(
                            row[
                                int(input_block["offset"])
                                + component * int(input_block["multiplicity"])
                                + source
                            ]
                        )
                        value = scalar(
                            value + scalar(scalar(path_weight * weight_value) * factor)
                        )
                    index = (
                        int(output_block["offset"])
                        + component * int(output_block["multiplicity"])
                        + target
                    )
                    output[index] = scalar(output[index] + value)
        packed_base = 0
        for block in segments:
            multiplicity = int(block["multiplicity"])
            width = int(block["components"])
            for component in range(width):
                for channel in range(multiplicity):
                    index = int(block["offset"]) + component * multiplicity + channel
                    parameter_index = packed_base + channel * width + component
                    layer_input[node * output_dimension + index] = scalar(
                        output[index] * mask_ir[parameter_index]
                    )
            packed_base += multiplicity * width
    return layer_input


def interaction_layouts_for_model(model_data):
    """The per-interaction boundary permutation tables (Ruling 46)."""

    return {
        layer: interaction_layouts(
            _radial_render_payload(model_data, layer)["interaction"]
        )
        for layer in (0, 1)
    }


def _message_extents(interaction):
    """The message/conditioning interaction ABI's per-tensor extents."""

    dimensions = interaction["dimensions"]
    return {
        "channels": int(dimensions["channels"]),
        "input_1": int(dimensions["input_1"]),
        "input_2": int(dimensions["input_2"]),
        "output": int(dimensions["output"]),
        "weight": int(dimensions["weight"]),
    }


def _radial_extents(interaction):
    """The radial interaction ABI's per-tensor extents."""

    dimensions = interaction["dimensions"]
    channels = int(dimensions["channels"])
    return {
        "channels": channels,
        "edge_harmonics": int(dimensions["input_2"]),
        "source_harmonics": int(dimensions["input_1"]) // channels,
        "output_components": int(dimensions["output"]) // channels,
        "density_function": int(dimensions["weight"]),
    }


# --------------------------------------------------------------------------
# Per-bundle preparation: everything the walk derives from the MODEL
# --------------------------------------------------------------------------


class Mh1WalkPreparation:
    """Model-static walk preparation, built once per configured bundle.

    M4 Task 8 measured the pre-preparation walk at 512 nodes: 587 ms per
    evaluation, of which the stage launches were 24 ms. The rest was the walk
    re-deriving model-static stage material on every call — 15
    ``node_program_pack`` derivations, 8 ``_interaction_render_payload``
    derivations, the product-coefficient fold, the readout parameter fill, and
    the per-node linear transpose. None of that depends on the graph. One
    preparation per bundle moves it onto the configuration path, and the
    per-evaluation walk indexes these tables instead.

    The tables are read-only by contract: the walk indexes them and the launch
    bindings only read them, so one preparation can serve every evaluation of
    one configured model. ``embedding_layer_input`` is the single
    graph-dependent entry (its result depends on the graph's node types), so
    it is memoized here on the attribute array's bytes.
    """

    def __init__(self, model_data, *, precision="float32"):
        self.model_data = model_data
        self.precision = precision
        self.reduced_arrays = _reduced_model_arrays(model_data)
        dtype = _pipeline_scalar_dtype(precision)
        self.layouts = interaction_layouts_for_model(model_data)
        self.layers = []
        for layer in (0, 1):
            pack = node_program_pack(model_data, layer)
            parameters, product_parameters = packed_node_program_parameters(
                model_data,
                layer,
                precision=precision,
                reduced_arrays=self.reduced_arrays,
            )
            try:
                tree = product_tree_payload(model_data, layer, precision=precision)
            except ValueError:
                # Models outside the upstream tree plan cannot render the
                # forward product phase; the walk still prepares the other
                # stages, and the packet arena stays unbound.
                tree = None
            product_weights = (
                np.ascontiguousarray(
                    np.asarray(tree["weights"], dtype=dtype).reshape(-1)
                )
                if tree is not None
                else None
            )
            interaction_r = _radial_render_payload(model_data, layer)["interaction"]
            interaction_m = _message_render_payload(model_data, layer)["interaction"]
            mask_mul_ir = np.asarray(
                model_data["interactions"][layer]["conv_tp"]["output_mask"]["values"],
                dtype=dtype,
            )
            self.layers.append(
                {
                    "pack": pack,
                    "parameters": parameters,
                    "product_parameters": product_parameters,
                    "product_weights": product_weights,
                    "product_tree": (
                        {
                            "num_m": int(tree["num_m"]),
                            "num_values": int(tree["num_values"]),
                            "channels": int(tree["channels"]),
                            "species": len(tree["weights"]),
                        }
                        if tree is not None
                        else None
                    ),
                    "mask_ir_mul": mask_mul_ir[self.layouts[layer]["output"]].astype(
                        dtype
                    ),
                    "interaction_m": interaction_m,
                    "extents_m": _message_extents(interaction_m),
                    "interaction_r": interaction_r,
                    "messages_extent": int(interaction_r["dimensions"]["output"]),
                }
            )
        self.readout_pack, self.readout_parameters = packed_readout_parameters(
            model_data, precision=precision
        )
        self.layer_output_width = int(
            self.layers[0]["pack"]["product"]["output_dimension"]
        )
        self.energy_scale = readout_energy_scale(model_data, precision=precision)
        self._embedding_inputs: dict[bytes, np.ndarray] = {}
        self._reverse_panels = [None, None]

    def reverse_panels(self, layer):
        """Return this layer's model-static reverse GEMM panel arena."""
        if self._reverse_panels[layer] is None:
            tables = self.layers[layer]
            self._reverse_panels[layer] = reverse_panel_parameters(
                tables["pack"], tables["parameters"], dtype=self.precision
            )
        return self._reverse_panels[layer]

    def embedding(self, node_types):
        """The `e` interlude's output for these node types (memoized).

        The memo is bounded (``EMBEDDING_INPUT_CACHE_LIMIT``, oldest insertion
        evicted first): a composition sweep evaluates many distinct node-type
        assignments on one bundle, and the memo must not grow with the sweep.
        Eviction costs one re-derivation, never a wrong value.
        """

        types = np.ascontiguousarray(node_types, dtype=np.int32).reshape(-1)
        key = types.tobytes()
        cached = self._embedding_inputs.get(key)
        if cached is None:
            cached = embedding_layer_input(
                self.model_data, types, precision=self.precision
            )
            # The walk treats the layer input as read-only (every launch only
            # reads it and the layer loop rebinds instead of mutating), so
            # one array serves every evaluation of the same node types.
            if len(self._embedding_inputs) >= EMBEDDING_INPUT_CACHE_LIMIT:
                del self._embedding_inputs[next(iter(self._embedding_inputs))]
            self._embedding_inputs[key] = cached
        return cached

    def readout_pack_tensors(self, layer_outputs, node_species):
        """The readout pack and this evaluation's launch tensors."""

        return (
            self.readout_pack,
            readout_tensors(
                self.readout_parameters,
                layer_outputs,
                self.layer_output_width,
                energy_scale=self.energy_scale,
                node_species=node_species,
                precision=self.precision,
            ),
        )


def prepare_walk(model_data, *, precision="float32"):
    """One walk preparation for one configured bundle (see the class)."""

    return Mh1WalkPreparation(model_data, precision=precision)


def _reject_non_float32_python_walk(preparation):
    """Refuse an FP64 preparation in the float32 ctypes reference walk.

    The preparation's scalar tables and the evaluator-native pipeline run at
    ``precision``; the Python launch structs in this module are float32-only.
    A mismatch is a defect to report, never a silent downcast.
    """

    if preparation is None:
        return
    precision = getattr(preparation, "precision", "float32")
    if precision != "float32":
        raise Mh1PythonWalkPrecisionError(
            "the Python MH1 reference walk launches float32 activation "
            f"tensors; preparation precision={precision!r} is unsupported. "
            "Use the evaluator-native staged walk for FP64."
        )


# --------------------------------------------------------------------------
# Model-resident masked-transposed panels for the device reverse GEMMs
# --------------------------------------------------------------------------


def _reverse_panel_levels(blocks):
    """Group a projected block list into l-major slabs (ascending l)."""
    levels = []
    prefix = 0
    for index, block in enumerate(blocks):
        l = int(block["l"])
        components = int(block["components"])
        assert components == 2 * l + 1
        if not levels or levels[-1]["l"] != l:
            levels.append({"l": l, "components": components, "width": 0, "blocks": []})
        levels[-1]["width"] += int(block["multiplicity"])
        levels[-1]["blocks"].append(index)
        prefix += components * int(block["multiplicity"])
    return levels


def _reverse_panel_within(levels, blocks, block_index):
    """The channel base of a block inside its level row (0, 4, 8, ...)."""
    for level in levels:
        within = 0
        for candidate in level["blocks"]:
            if candidate == block_index:
                return level, within
            within += int(blocks[candidate]["multiplicity"])
    raise AssertionError((block_index, levels))


def reverse_panel_parameters(pack, parameters, *, dtype=None):
    """Build one raw transposed weight slab per l, ascending l and linear.

    The l-major reverse GEMM applies the output mask on its A load and never
    replicates the path weight or the component axis in B, so each panel is
    the plain ``W_out(l) x W_in(l)`` transpose of the raw weights: for every
    path routed to the level, ``panel[output_within + target,
    input_within + source] = weight[source, target]``. Linear order is the
    renderer's packed order (linear_up, linear_res, skip, linear_1, linear_2,
    product_linear); levels ascend in l.
    """

    scalar = np.dtype(np.float32 if dtype is None else dtype).type
    parameters = np.asarray(parameters, dtype=scalar)
    linears = [
        pack["linears"][name]
        for name in ("linear_up", "linear_res", "skip", "linear_1", "linear_2")
    ]
    linears.append(pack["product_linear"])
    panels = []
    for linear in linears:
        output_levels = _reverse_panel_levels(linear["output_blocks"])
        input_levels = _reverse_panel_levels(linear["input_blocks"])
        for level in output_levels:
            level_paths = [
                path
                for path in linear["instructions"]
                if int(linear["input_blocks"][int(path["input_block"])]["l"])
                == level["l"]
            ]
            if not level_paths:
                continue
            input_level = next(
                candidate for candidate in input_levels if candidate["l"] == level["l"]
            )
            panel = np.zeros((level["width"], input_level["width"]), dtype=scalar)
            for path in level_paths:
                input_block = linear["input_blocks"][int(path["input_block"])]
                output_block = linear["output_blocks"][int(path["output_block"])]
                inputs = int(input_block["multiplicity"])
                outputs = int(output_block["multiplicity"])
                _, output_within = _reverse_panel_within(
                    output_levels,
                    linear["output_blocks"],
                    int(path["output_block"]),
                )
                _, input_within = _reverse_panel_within(
                    input_levels,
                    linear["input_blocks"],
                    int(path["input_block"]),
                )
                weight_base = int(linear["weight_offset"]) + int(path["weight_offset"])
                weights = parameters[
                    weight_base : weight_base + inputs * outputs
                ].reshape(inputs, outputs)
                panel[
                    output_within : output_within + outputs,
                    input_within : input_within + inputs,
                ] = weights.T
            panels.append(panel.reshape(-1))
    if not panels:
        return np.empty(0, dtype=scalar)
    return np.concatenate(panels)


# --------------------------------------------------------------------------
# The NumPy linear transpose the reverse assembly folds with
# --------------------------------------------------------------------------


def _linear_reverse(linear, parameters, output_adjoint, accumulate=None, *, dtype=None):
    """Mirror of the emitted linear transpose (zero-init unless accumulating).

    The scalar spelling it replaces walked (path, component, source, target)
    in Python, i.e. one interpreter loop per node per linear — 110 ms per
    evaluation at 512 nodes (M4 Task 8 measurement). The vectorized form
    keeps the arithmetic IDENTICAL element by element: the same scalar
    multiply chain ``((path_weight * weight) * mask) * adjoint`` and the same
    sequential accumulation over ``target`` (the one association the emitted
    kernel's 64-bit-weight transpose also uses), only the independent
    ``component``/``source`` axes are vectorized. Proven bit-equal against the
    scalar reference in ``test_mh1_pipeline_walk_prepare.py``. ``dtype``
    defaults to the FP32 spelling; an FP64 caller passes its scalar so the
    transpose reads the widened parameter array (a float32 view would halve
    the weight stride).
    """

    scalar = np.dtype(np.float32 if dtype is None else dtype).type
    input_adjoint = (
        accumulate
        if accumulate is not None
        else np.zeros(int(linear["input_dimension"]), dtype=scalar)
    )
    mask_offset = int(linear["mask_offset"])
    for path in linear["instructions"]:
        input_block = linear["input_blocks"][int(path["input_block"])]
        output_block = linear["output_blocks"][int(path["output_block"])]
        input_multiplicity = int(input_block["multiplicity"])
        output_multiplicity = int(output_block["multiplicity"])
        width = int(input_block["components"])
        input_base = int(input_block["offset"])
        output_base = int(output_block["offset"])
        weight_offset = int(linear["weight_offset"]) + int(path["weight_offset"])
        path_weight = scalar(float(path["path_weight"]))
        packed_base = 0
        for block in linear["output_blocks"][: int(path["output_block"])]:
            packed_base += int(block["multiplicity"]) * int(block["components"])
        # weight[source, target] and mask[target, component], both read from
        # the same packed parameter array the emitted kernel reads.
        weight = np.asarray(
            parameters[
                weight_offset : weight_offset + input_multiplicity * output_multiplicity
            ],
            dtype=scalar,
        ).reshape(input_multiplicity, output_multiplicity)
        mask = np.asarray(
            parameters[
                mask_offset + packed_base : mask_offset
                + packed_base
                + output_multiplicity * width
            ],
            dtype=scalar,
        ).reshape(output_multiplicity, width)
        adjoint = np.asarray(
            output_adjoint[output_base : output_base + width * output_multiplicity],
            dtype=scalar,
        ).reshape(width, output_multiplicity)
        # term[component, source, target] = ((path_weight * weight) * mask)
        # * adjoint, all in the pipeline scalar in that order.
        term = scalar(path_weight * weight)[None, :, :] * mask.T[:, None, :]
        term = term * adjoint[:, None, :]
        value = np.zeros((width, input_multiplicity), dtype=scalar)
        for target in range(output_multiplicity):
            value = value + term[:, :, target]
        # input_adjoint[input_base + component * input_multiplicity + source]
        indices = (
            input_base
            + np.arange(width, dtype=np.int64)[:, None] * input_multiplicity
            + np.arange(input_multiplicity, dtype=np.int64)[None, :]
        )
        input_adjoint[indices] = input_adjoint[indices] + value
    return input_adjoint


# --------------------------------------------------------------------------
# The walk
# --------------------------------------------------------------------------


def validate_graph_state(graph_state):
    """Refuse an out-of-graph node index before an artifact reads it.

    The receiver CSR is the exclusive cumsum of ``num_neigh`` and a sender
    index (``sources``) is a NODE index the radial artifacts gather through.
    The monolith validates the same graph at ingestion ("MACE_Nonlinear
    Kokkos graph has an invalid edge index..."), but the staged walk reads
    the graph arrays directly, so an out-of-range sender used to gather past
    its node rows and surface as NaN energies instead of a refusal (M5 Task 9
    item C: the M4 fixture emitted senders 17..227 for graphs below 228
    nodes). Comparison-only checks — no NaN/Inf probe (R-M5.3).
    """

    nodes = int(graph_state["nodes"])
    edges = int(graph_state["edges"])
    counts = np.asarray(graph_state["num_neigh"])
    if counts.size != nodes:
        raise ValueError(f"graph num_neigh has {counts.size} entries for {nodes} nodes")
    if counts.size and int(counts.min()) < 0:
        raise ValueError("graph num_neigh must be non-negative")
    if int(counts.sum()) != edges:
        raise ValueError(
            "graph num_neigh sums to "
            f"{int(counts.sum())}, but the graph declares {edges} edges"
        )
    sources = np.asarray(graph_state["sources"])
    if sources.size != edges:
        raise ValueError(f"graph sources has {sources.size} entries for {edges} edges")
    if edges:
        lowest = int(sources.min())
        highest = int(sources.max())
        if lowest < 0 or highest >= nodes:
            raise ValueError(
                "graph source indices must lie in "
                f"[0, {nodes}), got [{lowest}, {highest}]"
            )


def walk_forward(
    graph_state,
    model_data,
    records,
    layouts,
    *,
    seed_scale=None,
    seed_deltas=None,
    message_deltas=None,
    density_deltas=None,
    preparation=None,
):
    """The self-chained forward walk; returns the per-layer state and energy.

    e -> up interlude -> r over the streamed blocks -> h -> readout, per
    layer, with the boundary projection of Rulings 46-47 (mul-ir <->
    ir_mul at the stage boundary, per-block accumulation in the oracle's
    streamed order, compacted spline species).

    ``graph_state`` is one mapping carrying the execution graph and the
    evaluator's own glue: nodes/edges counts, node/neigh types, receiver
    CSR (num_neigh), sources, radius, xyz, the per-edge harmonics (the
    evaluator's own compute_Y values, Ruling 45), the per-layer spline
    tables, and the global type vocabulary. The Task-5 boundary-seed
    experiment hooks (``seed_scale``/``seed_deltas``/``message_deltas``)
    perturb ONLY the boundary-seed tensors, never the launch code.

    ``density_deltas`` is a per-layer additive perturbation of the per-node
    density *after* radial-block accumulation: ``{layer: np.ndarray(num_nodes,
    dtype=np.float32)}``. Same pattern as ``message_deltas``: only the seed
    tensor is touched, never the launch code.

    ``preparation`` is the bundle's :class:`Mh1WalkPreparation` (M4 Task 8).
    When it is absent one is built here, which keeps the harness call sites
    working; the production calculator passes the one it prepared at bundle
    configuration, so the per-evaluation path never re-derives model data.
    """

    if preparation is None:
        preparation = prepare_walk(model_data)
    _reject_non_float32_python_walk(preparation)
    validate_graph_state(graph_state)
    global_types = graph_state["global_types"]
    num_nodes = int(graph_state["nodes"])
    num_neigh = np.asarray(graph_state["num_neigh"], dtype=np.int64)
    sources = np.asarray(graph_state["sources"], dtype=np.int64)
    radius = np.asarray(graph_state["radius"], dtype=np.float64)
    harmonics = np.asarray(graph_state["harmonics"], dtype=np.float32).reshape(
        graph_state["harmonics_extent"]
    )
    node_types = np.asarray(graph_state["node_types"], dtype=np.int32)
    neigh_types = np.asarray(graph_state["neigh_types"], dtype=np.int32)
    spline_node_types, spline_neigh_types = compact_spline_types(
        global_types, node_types, neigh_types
    )
    records = dict(records)

    layer_input = preparation.embedding(node_types)
    layer_outputs = []
    energies = np.zeros(num_nodes, dtype=np.float64)
    readout_record = records["readout"]
    # M2.1: the layer-0 per-element tables are indexed by the exported
    # species row; the h0 up/skip/residual values come from those rows rather
    # than from a linear_up/linear_res/skip producer.
    species = node_species_index(model_data, node_types)
    reduced = preparation.reduced_arrays
    table_rows = len(model_data["model_indices"])
    h0_pack = preparation.layers[0]["pack"]
    h0_up_width = int(h0_pack["linears"]["linear_up"]["output_dimension"])
    h0_up_rows = np.asarray(reduced["h0_up"], dtype=np.float32).reshape(
        table_rows, h0_up_width
    )
    h0_residual = np.asarray(reduced["h0_residual"], dtype=np.float32).reshape(
        table_rows, -1
    )
    states = []
    for layer in (0, 1):
        prepared = preparation.layers[layer]
        parameters = prepared["parameters"]
        h_record = records[f"h{layer}_forward"]
        h_pack = prepared["pack"]
        if layer == 0:
            up = np.ascontiguousarray(h0_up_rows[species].reshape(-1))
        else:
            h1_bias_rows = np.asarray(reduced["H1_bias"], dtype=np.float32).reshape(
                table_rows, -1
            )
            up = launch_up_interlude(
                h_record, h_pack, layer_input, parameters, h1_bias_rows, species
            )

        # The memoized ownership probe passes a sentinel arena; the stage
        # must leave every bit of its read-only up input untouched.
        message_dim = int(prepared["messages_extent"])
        mask_ir_mul = prepared["mask_ir_mul"]
        # The interlude's up output is the staged l-major layout the r
        # artifact consumes, so no boundary permutation applies here (unlike
        # the retained oracle `up`, which arrives in the monolith's mul-ir
        # order).
        probe_up = np.full_like(up, _SENTINEL)
        node_extra = (
            {
                "node_species": species,
                "h0_residual": h0_residual,
                "h0_residual_width": int(h0_residual.shape[1]),
            }
            if layer == 0
            else {"node_species": species}
        )
        launch_node_program_forward(
            h_record,
            h_pack,
            {
                "num_nodes": num_nodes,
                "parameters": parameters,
                "layer_input": layer_input,
                "messages": np.zeros(num_nodes * message_dim, dtype=np.float32),
                "node_density": np.zeros(num_nodes, dtype=np.float32),
            },
            up=probe_up,
            **node_extra,
        )

        # The Ruling-54 experiment: perturb the r boundary seed toward the
        # oracle's retained up (only the seed tensor; the launch code is
        # untouched).
        seeded_up = up
        if seed_deltas is not None and seed_scale:
            seeded_up = np.asarray(
                up.reshape(-1) + np.float32(seed_scale) * seed_deltas["up"][layer],
                dtype=np.float32,
            )
        messages = np.zeros(num_nodes * message_dim, dtype=np.float32)
        densities = np.zeros(num_nodes, dtype=np.float32)
        table = dict(graph_state["tables"][layer])
        table["_coefficients"] = np.asarray(table["coefficients"], dtype=np.float32)
        for block in receiver_blocks(num_neigh, STREAMED_EDGE_BLOCK_SIZE_HOST):
            edges = block["edge_indices"]
            r_outputs = _run_stage(
                "radial_forward",
                records[f"r{layer}_forward"],
                {
                    "num_nodes": int(num_nodes),
                    "num_edges": int(block["num_edges"]),
                    "active_type_count": len(global_types),
                    "edge_types": int(table["edge_types"]),
                    "intervals": int(table["intervals"]),
                    "functions": int(table["functions"]),
                    "h": float(table["h"]),
                    "x0": float(table["x0"]),
                },
                {
                    "node_types": spline_node_types,
                    "neigh_types": spline_neigh_types[edges],
                    "neigh_indices": sources[edges],
                    "radius": radius[edges],
                    "first_neigh": block["first_neigh"],
                    "num_neigh": block["num_neigh"],
                    "harmonics_values": np.ascontiguousarray(harmonics[edges]).reshape(
                        -1
                    ),
                    "neighbor_features": np.ascontiguousarray(seeded_up).reshape(-1),
                },
                {
                    "output_mask": mask_ir_mul,
                    "coefficients": table["_coefficients"],
                },
            )
            # Every block launch stores the whole l-major message tensor (zero
            # for receivers outside the block), so the per-block row sums are
            # the oracle's streamed order in the h stage's layout.
            messages += r_outputs["output"].reshape(-1)
            densities += r_outputs["node_density"]

        # h forward on the walk's own messages and densities consumes the
        # interlude's up read-only; launch_node_program_forward checks that
        # ownership directly. The Ruling-54 experiment perturbs the h
        # messages boundary seed the same way.
        seeded_messages = messages
        if message_deltas is not None and layer in message_deltas:
            # The self-gradient FD probe: an explicit additive perturbation
            # of the staged messages (the adjoint-under-test direction);
            # only the seed tensor is touched, never the launch code.
            seeded_messages = np.asarray(
                messages + message_deltas[layer], dtype=np.float32
            )
        elif seed_deltas is not None and seed_scale:
            seeded_messages = np.asarray(
                messages + np.float32(seed_scale) * seed_deltas["messages"][layer],
                dtype=np.float32,
            )
        seeded_densities = densities
        if density_deltas is not None and layer in density_deltas:
            seeded_densities = np.asarray(
                densities + density_deltas[layer], dtype=np.float32
            )
        h_forward = _run_stage(
            "node_program_forward",
            h_record,
            {"num_nodes": int(num_nodes)},
            {
                "layer_input": layer_input,
                "messages": seeded_messages,
                "node_density": seeded_densities,
                "up": up,
                **node_extra,
            },
            {
                "pack": h_pack,
                "parameters": parameters,
            },
        )
        layer_output = h_forward["layer_output"]
        layer_outputs.append(layer_output)
        layer_input = layer_output
        states.append(
            {
                "up": up,
                "messages": messages,
                "densities": densities,
                "pre_gate": h_forward["pre_gate"],
                "interaction_output": h_forward["interaction_output"],
            }
        )

    # One readout launch covers both layers (Ruling 3/34): the composed
    # `q`/`U`/`V`/`B` tables already carry the model scale, so the energy
    # contributions accumulate unscaled and the final tail adds the reduced
    # per-species `atomic_energy_shift` without scaling again.
    readout_pack_value, readout_tensors = preparation.readout_pack_tensors(
        layer_outputs, species
    )
    readout_outputs = _run_stage(
        "readout",
        readout_record,
        {
            "num_nodes": int(readout_tensors["num_nodes"]),
            "energy_scale": float(readout_tensors["energy_scale"]),
        },
        {
            "layer_output_0": layer_outputs[0],
            "layer_output_1": layer_outputs[1],
            "node_species": species,
        },
        {
            "readout_pack": readout_pack_value,
            "readout_parameters_0": readout_tensors["parameters"][0],
            "readout_parameters_1": readout_tensors["parameters"][1],
        },
    )
    energies_unscaled = readout_outputs["node_energies"]
    adjoint0 = readout_outputs["layer_output_adjoint_0"]
    adjoint1 = readout_outputs["layer_output_adjoint_1"]
    atomic = np.asarray(model_data["atomic_energies"]["values"], dtype=np.float64)
    shift = np.asarray(reduced["atomic_energy_shift"], dtype=np.float64).reshape(-1)
    scale = float(np.float32(model_data["scale_shift"]["scale"]["values"][0]))
    energies = (
        atomic[node_types]
        + shift[species]
        + np.asarray(energies_unscaled, dtype=np.float64)
    )
    return {
        "layer_outputs": layer_outputs,
        "energies": energies,
        "scale": scale,
        "shift": shift,
        "readout": {
            "pack": readout_pack_value,
            "tensors": readout_tensors,
            "adjoints": (adjoint0, adjoint1),
        },
        "states": states,
    }


def boundary_seed_deltas(states, graph_state, layouts):
    """The walk-vs-oracle deltas at the two live boundary seeds, per layer.

    The oracle's retained `up` and `messages` arrive in the monolith's
    mul-ir order; both are projected to the staged l-major layout (the
    domain the staged chain consumes them in) before the difference.
    """

    deltas = {"up": [], "messages": []}
    for layer in (0, 1):
        layer_state = graph_state["layers"][layer]
        up_oracle = to_lmajor(
            to_ir_mul(
                np.asarray(layer_state["up"], dtype=np.float32).reshape(
                    layer_state["up_extent"]
                ),
                layouts[layer]["input_1"],
            ),
            layouts[layer]["input_1_blocks"],
        )
        messages_oracle = to_lmajor(
            to_ir_mul(
                np.asarray(layer_state["messages"], dtype=np.float32).reshape(
                    layer_state["messages_extent"]
                ),
                layouts[layer]["output"],
            ),
            layouts[layer]["output_blocks"],
        )
        deltas["up"].append(up_oracle - states[layer]["up"])
        deltas["messages"].append(messages_oracle - states[layer]["messages"])
    return deltas


def _reverse_graph(graph_state):
    """The graph-wide receiver CSR the reverse artifacts consume, from the
    graph state: the receiver CSR is the graph's own edge order."""

    num_nodes = int(graph_state["nodes"])
    num_edges = int(graph_state["edges"])
    num_neigh = np.asarray(graph_state["num_neigh"], dtype=np.int64)
    sources = np.asarray(graph_state["sources"], dtype=np.int64)
    edge_receivers = np.repeat(np.arange(num_nodes, dtype=np.int64), num_neigh)
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "active_type_count": len(graph_state["global_types"]),
        # The reverse spline arms evaluate per-species-pair tables: the
        # types must be the graph's own (the placeholder zeros below were
        # exact only on the all-type-0 fixture graphs; any real system with
        # a species whose global id is not 0 took the wrong pair's spline
        # in the reverse).
        "node_types": np.asarray(graph_state["node_types"], dtype=np.int32),
        "neigh_types": np.asarray(graph_state["neigh_types"], dtype=np.int32),
        "neigh_indices": sources.astype(np.int32),
        "edge_receivers": edge_receivers.astype(np.int32),
        "radius": np.asarray(graph_state["radius"], dtype=np.float64),
        # The reverse edge arm's `coordinates_are_unit` ABI consumes the
        # UNIT direction vectors; the graph state carries the raw
        # displacement vectors (|xyz| = radius). The flat array must be
        # reshaped to (num_edges, 3) BEFORE the per-edge division: dividing
        # the flat array by radius[:, None] broadcasts row-wise (every
        # edge's xyz divided by radius[0]), so each edge's "unit" vector
        # would carry the scale radius[e]/radius[0] (the Task-5 review's
        # ~16/15 residual).
        "xyz": (
            np.asarray(graph_state["xyz"], dtype=np.float64).reshape(num_edges, 3)
            / np.asarray(graph_state["radius"], dtype=np.float64)[:, None]
        )
        .astype(np.float32)
        .reshape(-1),
    }


# The named-field launch adapters of every staged family. The walk launches
# through this dispatch table, so the production launches stay centralized
# by stage family.


def _recorded_width(value):
    """A captured width may arrive as a size-one array, not a Python int."""

    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"expected one width, got shape {array.shape}")
    return int(array.reshape(()))


def _launch_node_program_reverse_named(record, scalars, inputs, derived):
    previous, message_adjoint, up_adjoint, density_adjoint = (
        launch_node_program_reverse(
            record,
            derived["pack"],
            {
                "num_nodes": scalars["num_nodes"],
                "messages": inputs["messages"],
                "node_density": inputs["node_density"],
                "layer_output_adjoint": inputs["layer_output_adjoint"],
                "parameters": derived["parameters"],
            },
            inputs["up"],
            inputs["retained_pre_gate"],
            inputs["retained_interaction_output"],
            node_species=inputs.get("node_species"),
            h0_residual=inputs.get("h0_residual"),
            h0_residual_width=_recorded_width(inputs.get("h0_residual_width", 0)),
        )
    )
    return {
        "previous_layer_adjoint": previous,
        "message_adjoint": message_adjoint,
        "up_adjoint": up_adjoint,
        "density_adjoint": density_adjoint,
    }


def _launch_radial_reverse_named(record, scalars, inputs, derived):
    table = {
        name: scalars[name]
        for name in ("edge_types", "intervals", "functions", "h", "x0")
    }
    table["_coefficients"] = derived["coefficients"]
    graph = {
        "num_nodes": scalars["num_nodes"],
        "num_edges": scalars["num_edges"],
        "active_type_count": scalars["active_type_count"],
        **{
            name: inputs[name]
            for name in (
                "node_types",
                "neigh_types",
                "neigh_indices",
                "edge_receivers",
                "radius",
                "xyz",
            )
        },
    }
    source_adjoint, directed_forces = launch_radial_reverse(
        record,
        table,
        graph,
        {
            "output_adjoint": inputs["output_adjoint"],
            "output_mask": derived["output_mask"],
            "node_density_adjoint": inputs["node_density_adjoint"],
            "harmonics_values": inputs["harmonics_values"],
            "neighbor_features": inputs["neighbor_features"],
        },
        derived["interaction"],
    )
    return {"source_adjoint": source_adjoint, "directed_forces": directed_forces}


def _launch_node_program_forward_named(record, scalars, inputs, derived):
    up, layer_output, pre_gate, interaction_output = launch_node_program_forward(
        record,
        derived["pack"],
        {
            "num_nodes": scalars["num_nodes"],
            "parameters": derived["parameters"],
            "layer_input": inputs["layer_input"],
            "messages": inputs["messages"],
            "node_density": inputs["node_density"],
        },
        up=inputs["up"],
        node_species=inputs.get("node_species"),
        h0_residual=inputs.get("h0_residual"),
        h0_residual_width=_recorded_width(inputs.get("h0_residual_width", 0)),
        h0_skip_rows=inputs.get("h0_skip_rows"),
    )
    return {
        "up": up,
        "layer_output": layer_output,
        "pre_gate": pre_gate,
        "interaction_output": interaction_output,
    }


def _launch_radial_forward_named(record, scalars, inputs, derived):
    table = {
        name: scalars[name]
        for name in ("edge_types", "intervals", "functions", "h", "x0")
    }
    table["_coefficients"] = derived["coefficients"]
    graph = {
        "num_nodes": scalars["num_nodes"],
        "num_edges": scalars["num_edges"],
        "active_type_count": scalars["active_type_count"],
        **{
            name: inputs[name]
            for name in (
                "node_types",
                "neigh_types",
                "neigh_indices",
                "radius",
                "first_neigh",
                "num_neigh",
            )
        },
    }
    output, node_density = launch_radial_forward(
        record,
        table,
        graph,
        {
            "harmonics_values": inputs["harmonics_values"],
            "neighbor_features": inputs["neighbor_features"],
            "output_mask": derived["output_mask"],
        },
    )
    return {"output": output, "node_density": node_density}


def _launch_message_reverse_named(record, scalars, inputs, derived):
    graph = {
        "num_nodes": scalars["num_nodes"],
        "num_edges": scalars["num_edges"],
        "neigh_indices": inputs["neigh_indices"],
        "edge_receivers": inputs["edge_receivers"],
    }
    seeds = {
        "input_1": inputs["input_1"],
        "input_2": inputs["input_2"],
        "weights": inputs["weights"],
        "output_mask": inputs["output_mask"],
        "output_adjoint": inputs["output_adjoint"],
    }
    source_adjoint, weight_adjoint, harmonics_adjoint = launch_message_reverse(
        record, derived["interaction_m"], graph, seeds
    )
    return {
        "source_adjoint": source_adjoint,
        "weight_adjoint": weight_adjoint,
        "harmonics_adjoint": harmonics_adjoint,
    }


def _launch_readout_named(record, scalars, inputs, derived):
    pack = derived["readout_pack"]
    parameters = [
        derived["readout_parameters_0"],
        derived["readout_parameters_1"],
    ]
    tensors = {
        "num_nodes": scalars["num_nodes"],
        "energy_scale": scalars["energy_scale"],
        "parameters": parameters,
        "layer_output": [inputs["layer_output_0"], inputs["layer_output_1"]],
        # The composed readout indexes B[species]; walk_forward already derived
        # the exported species rows, so forward them instead of dropping them.
        "node_species": inputs["node_species"],
    }
    energies, adjoint0, adjoint1 = launch_readout(record, pack, tensors)
    return {
        "node_energies": energies,
        "layer_output_adjoint_0": adjoint0,
        "layer_output_adjoint_1": adjoint1,
    }


STAGE_LAUNCHERS = {
    "node_program_reverse": _launch_node_program_reverse_named,
    "radial_reverse": _launch_radial_reverse_named,
    "message_reverse": _launch_message_reverse_named,
    "readout": _launch_readout_named,
    "node_program_forward": _launch_node_program_forward_named,
    "radial_forward": _launch_radial_forward_named,
}


def _run_stage(family, record, scalars, inputs, derived):
    launcher = STAGE_LAUNCHERS[family]
    return launcher(record, scalars, inputs, derived)


def walk_reverse(graph_state, model_data, records, forward, *, preparation=None):
    """The self-chained reverse walk; returns the directed edge forces.

    The monolith's reverse order (mace_nonlinear_kokkos_impl.tpp:5344-6933)
    on the pair-spline path: per DESCENDING layer, the node reverse (post
    then pre in one staged launch), then the live spline R reverse - whose
    edge arm produces the directed forces directly and whose source arm
    accumulates the adjoint wrt `up`. The m reverse is launched with a ZERO
    output adjoint (Ruling 38 amended: the UVU contribution is superseded;
    the launch proves its three adjoints stay exactly zero). The
    conditioning (`c`) reverse has no live counterpart: the pair-spline
    path runs zero conditioning launches (Ruling 41) and its radial/cutoff
    adjoints are folded into the pair-spline tables the r reverse consumes
    (the density-adjoint force term is inside the r artifact, Ruling 14/15
    discipline: no adjoint the oracle does not write).

    The staged h reverse is ONE launch, so the pre-reverse's
    `linear_up`-transpose consumed only its own seam up adjoint; the r
    reverse's source adjoint is folded onto the previous-layer adjoint
    afterwards with the stage's own emitted `linear_up` transpose (the
    Task-3-proven float32 mirror) - the monolith accumulates both into the
    shared `up_adj` buffer before one transpose; the two spellings differ
    only in the Ruling-48 reassociation class.
    """

    if preparation is None:
        preparation = prepare_walk(model_data)
    _reject_non_float32_python_walk(preparation)
    validate_graph_state(graph_state)
    graph = _reverse_graph(graph_state)
    num_nodes = graph["num_nodes"]
    num_edges = graph["num_edges"]
    # The h0 density identity indexes the reduced residual table by the
    # exported species row of the graph's own (uncompacted) element types.
    species = node_species_index(model_data, graph_state["node_types"])
    reduced = preparation.reduced_arrays
    h0_residual = np.asarray(reduced["h0_residual"], dtype=np.float32).reshape(
        len(model_data["model_indices"]), -1
    )
    harmonics = np.asarray(graph_state["harmonics"], dtype=np.float32).reshape(
        graph_state["harmonics_extent"]
    )
    spline_node_types, spline_neigh_types = compact_spline_types(
        graph_state["global_types"], graph["node_types"], graph["neigh_types"]
    )
    graph["node_types"] = spline_node_types
    graph["neigh_types"] = spline_neigh_types
    records = dict(records)
    directed = np.zeros(3 * num_edges, dtype=np.float64)

    # The readout artifact's seeding (Rulings 34/36): the forward launch
    # already produced both layers' seeded adjoints.
    previous = forward["readout"]["adjoints"][1]
    readout_layer0_adjoint = forward["readout"]["adjoints"][0]
    reverse_states = []
    for layer in (1, 0):
        prepared = preparation.layers[layer]
        pack = prepared["pack"]
        parameters = prepared["parameters"]
        state = forward["states"][layer]
        mask_ir_mul = prepared["mask_ir_mul"]

        h_outputs = _run_stage(
            "node_program_reverse",
            records[f"h{layer}_reverse"],
            {"num_nodes": int(num_nodes)},
            {
                "messages": state["messages"],
                "node_density": state["densities"],
                "layer_output_adjoint": previous,
                "up": state["up"],
                "retained_pre_gate": state["pre_gate"],
                "retained_interaction_output": state["interaction_output"],
                **(
                    {
                        "node_species": species,
                        "h0_residual": h0_residual,
                        "h0_residual_width": int(h0_residual.shape[1]),
                    }
                    if layer == 0
                    else {"node_species": species}
                ),
            },
            {
                "pack": pack,
                "parameters": parameters,
            },
        )
        h_previous = h_outputs["previous_layer_adjoint"]
        message_adjoint = h_outputs["message_adjoint"]
        up_adjoint = h_outputs["up_adjoint"]
        density_adjoint = h_outputs["density_adjoint"]
        if layer == 0:
            # Ruling 24: the layer-0 reverse writes no up adjoint and no
            # previous layer - the artifact leaves both buffers at their
            # sentinel fill.
            assert (up_adjoint == _SENTINEL).all()
            assert (h_previous == _SENTINEL).all()
            up_adjoint = None
        reverse_states.append(
            {
                "layer": layer,
                "message_adjoint": message_adjoint,
                "up_adjoint": up_adjoint,
                "density_adjoint": density_adjoint,
            }
        )

        # The m reverse with a zero output adjoint: the superseded UVU
        # contribution must stay exactly zero in all three adjoints.
        interaction_m = prepared["interaction_m"]
        extents_m = prepared["extents_m"]
        m_outputs = _run_stage(
            "message_reverse",
            records[f"m{layer}_reverse"],
            {"num_nodes": int(num_nodes), "num_edges": int(num_edges)},
            {
                "neigh_indices": graph["neigh_indices"],
                "edge_receivers": graph["edge_receivers"],
                "input_1": np.zeros(num_nodes * extents_m["input_1"], dtype=np.float32),
                "input_2": np.zeros(num_edges * extents_m["input_2"], dtype=np.float32),
                "weights": np.zeros(num_edges * extents_m["weight"], dtype=np.float32),
                "output_mask": mask_ir_mul,
                "output_adjoint": np.zeros(
                    num_nodes * extents_m["output"], dtype=np.float32
                ),
            },
            {"interaction_m": interaction_m},
        )
        assert (m_outputs["source_adjoint"] == 0.0).all()
        assert (m_outputs["weight_adjoint"] == 0.0).all()
        assert (m_outputs["harmonics_adjoint"] == 0.0).all()

        # The live spline R reverse: per-node message and density adjoints
        # in, source (up) adjoint and directed edge forces out.
        interaction_r = prepared["interaction_r"]
        table = graph_state["tables"][layer]
        r_outputs = _run_stage(
            "radial_reverse",
            records[f"r{layer}_reverse"],
            {
                "num_nodes": int(graph["num_nodes"]),
                "num_edges": int(graph["num_edges"]),
                "active_type_count": int(graph["active_type_count"]),
                "edge_types": int(table["edge_types"]),
                "intervals": int(table["intervals"]),
                "functions": int(table["functions"]),
                "h": float(table["h"]),
                "x0": float(table["x0"]),
            },
            {
                "node_types": graph["node_types"],
                "neigh_types": graph["neigh_types"],
                "neigh_indices": graph["neigh_indices"],
                "edge_receivers": graph["edge_receivers"],
                "radius": graph["radius"],
                "xyz": graph["xyz"],
                "output_adjoint": message_adjoint,
                "node_density_adjoint": density_adjoint,
                "harmonics_values": np.ascontiguousarray(harmonics).reshape(-1),
                "neighbor_features": np.ascontiguousarray(state["up"]).reshape(-1),
            },
            {
                "interaction": interaction_r,
                "output_mask": mask_ir_mul,
                "coefficients": np.asarray(table["coefficients"], dtype=np.float32),
            },
        )
        source_adjoint = r_outputs["source_adjoint"]
        layer_forces = r_outputs["directed_forces"]
        directed += layer_forces

        if layer == 1:
            # The monolith accumulates the spline source adjoint into the
            # shared up-adjoint buffer BEFORE the node pre-reverse's single
            # linear_up transpose of (h seam + spline source). The staged h
            # reverse is ONE post+pre launch, so its previous-layer output
            # ALREADY contains the transpose of the h stage's own seam up
            # adjoint; only the r reverse's source adjoint is missing from
            # it. Folding (h + r) through a second transpose here would
            # double-count the h seam path (root cause of the Task-5
            # review's F1: the duplicated transpose corrupted the layer-0
            # seed, and the layer-0 r reverse - a correct adjoint of its
            # own inputs - produced forces anti-correlated with the
            # oracle, cos -0.93). Verified against finite differences:
            # d(walk energy)/d(layer-1 input) equals h_previous +
            # transpose(source_adjoint) alone.
            # Both tensors are staged l-major; the transpose runs on the
            # node-major ir_mul rows the emitted linear indexes.
            linear_up = pack["linears"]["linear_up"]
            source_rows = from_lmajor(
                np.asarray(source_adjoint, dtype=np.float32),
                linear_up["output_blocks"],
                num_nodes,
            )
            correction = to_lmajor(
                np.stack(
                    [
                        _linear_reverse(linear_up, parameters, source_rows[node])
                        for node in range(num_nodes)
                    ]
                ).astype(np.float32, copy=False),
                linear_up["input_blocks"],
            )
            # The readout seeds BOTH layers' output adjoints (Ruling 36
            # read_modify_write): the layer-0 output adjoint is the
            # readout's own layer-0 seeding PLUS the layer-1 chain's input
            # adjoint. The staged h reverse overwrites its previous-layer
            # buffer, so the caller owns the accumulate (verified against
            # finite differences: d(walk energy)/d(layer-0 output) =
            # readout_layer0_adjoint + h_previous + correction).
            previous = np.asarray(
                readout_layer0_adjoint + h_previous + correction,
                dtype=np.float32,
            )
        else:
            previous = None

    return {"directed": directed, "states": reverse_states}


def reduce_directed_forces(directed, num_nodes, neigh_indices, edge_receivers):
    """The monolith's force reduction: directed edge force on the source,
    minus on the receiver (reduce_node_forces, tpp:7313-7346)."""

    atom = np.zeros(3 * num_nodes, dtype=np.float64)
    for edge in range(len(edge_receivers)):
        source = int(neigh_indices[edge])
        receiver = int(edge_receivers[edge])
        for component in range(3):
            force = directed[3 * edge + component]
            atom[3 * source + component] += force
            atom[3 * receiver + component] -= force
    return atom


def walk_reductions(directed, sources, receivers, xyz_flat, *, num_nodes, volume=None):
    """The Python walk's reference reductions of its directed edge forces.

    This is the opt-out path's own association, kept bit-for-bit from before
    the native cutover (M6 Task 2 moved the production route onto the native
    chain's `reduce_node_forces` / `reduce_stress`): per component, the
    contribution is the source sum minus the receiver sum, each accumulated
    in ascending edge order (``np.bincount``). The stress, when a volume is
    given, is the monolith's ``reduce_stress`` virial of the same buffer.
    """

    forces = np.zeros((num_nodes, 3), dtype=np.float64)
    for component in range(3):
        forces[:, component] = np.bincount(
            sources, weights=directed[component::3], minlength=num_nodes
        ) - np.bincount(receivers, weights=directed[component::3], minlength=num_nodes)
    stress = None if volume is None else reduce_stress(directed, xyz_flat, volume)
    return forces, stress


def reduce_stress(directed, xyz_flat, volume):
    """The evaluator's own stress route, unchanged (Ruling 59b).

    The monolith's ``reduce_stress`` (tpp:7362-7396) is the ONLY stress the
    MH1 whole-module path provides: ``-directed_forces . xyz / volume``
    reduced per component in float64 from the per-edge force buffer.
    Sequence v3 has no virial stage and the chain invents none; the bundle
    path applies the same reduction to the walk's directed forces.
    """

    if not np.isfinite(volume) or not volume > 0.0:
        raise ValueError("MH-1 pipeline stress reduction requires a positive volume.")
    xyz = np.asarray(xyz_flat, dtype=np.float64).reshape(-1, 3)
    forces = np.asarray(directed, dtype=np.float64).reshape(-1, 3)
    if forces.shape[0] != xyz.shape[0]:
        raise ValueError(
            "MH-1 pipeline stress reduction inputs are inconsistent: "
            f"{forces.shape[0]} edge forces vs {xyz.shape[0]} edge vectors."
        )
    return (-1.0 / volume) * (forces.T @ xyz)
