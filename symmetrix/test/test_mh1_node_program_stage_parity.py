"""MH1 node-program stage numeric parity and ABI layout (M3 Task 3).

Proof obligations this file carries (the conditioning-family pattern, ledger
Rulings 5 and 22-24):

- the ctypes mirrors of the two node-program launch structs
  (``SymmetrixMh1NodeProgramForwardArgsV1`` / ``...ReverseArgsV1``) are
  checked against the packaged ABI header by compiling a probe that
  ``static_assert``s the C++ sizes and field offsets;
- the compiled ``h0``/``h1`` forward *and* reverse host stage artifacts -
  built through ``prepare_mh1_pipeline_stage_artifact(target="host")`` and
  executed through ctypes - agree with an independent NumPy reference of the
  same gated-residual node program on the qualified model: the forward
  compares the layer output and the two retained intermediates (``pre_gate``,
  ``interaction_output``); the reverse compares the message, up, and density
  adjoints and, for ``h1_reverse``, the accumulated previous-layer adjoint;
- the sm_120 targets of the same four stages compile through NVRTC;
- the rendered source is deterministic across fresh processes, without
  pinning renderer bytes to a fixed golden;
- a contract-varied shape renders, compiles, and executes through all four
  node-program stages against the same reference.

Semantics fixed by the whole-module oracle (M3 ledger Rulings 22-24) and the
upstream A/X/Tg reuse: the exported up interlude is the sole ``up`` producer;
the Host forward and ordered device phases consume it read-only, then run the
normalization seam's residual + inverse-scaled add_scaled linear_1, gate,
linear_2, skip, and product + skip add, retaining ``pre_gate`` and
``interaction_output``; the reverse CONSUMES the retained
``pre_gate`` and ``interaction_output`` (the forward launch is the h stage's
tape, so normalization/gate/linear_2 are not recomputed), runs the adjoint
chain (product reverse, linear_2 reverse, gate in place, linear_res reverse
BEFORE the density dot, the generated bias-then-path density-adjoint dot
accumulated into one scalar then written as ``-beta*dot/(norm*norm)``,
``pre_gate_adjoint /= norm``, linear_1 reverse), then the pre-reverse
writes: skip zeroes-then-accumulates the previous row and linear_up adds
onto that. The density dot takes the ``beta != 0`` branch; a gated model has
``beta == 0`` and the reverse writes ``density_adjoint`` as exact zero. M2.4
moved the bias-free layer-1 retained-seam dot out of the emitted density
phase and into ``normalize``, after the divide (same arithmetic, same
ascending order, same 128-lane tree), so ``h1_reverse`` exports 11 phases
and only the direct arm — layer 0, or a layer-1 residual that carries a
bias — still emits ``density``. At
layer 0 the reverse touches neither ``up_adjoint`` nor
``previous_layer_adjoint`` — the oracle computes no layer-0 up adjoint and
no previous layer exists. All six ir_mul linears use the artifact's own packed
parameters; device forward/reverse launches are ordered whole-node GEMM phases,
never a production monolithic fallback.

Determinism method mirrors ``test_mh1_conditioning_stage_parity`` (Ruling 5):
oracle energies digest binding, IEEE host JIT policy for the exactness arm,
two-launch byte determinism before any comparison, and fresh-process
re-render equality. The one transcendental spelling (``expf`` in the
gate's sigmoids) is mirrored through the same libm the host artifact links,
via ctypes, so the per-operation reference is bit-identical.

Render determinism matrix (``1`` = two fresh-process renders agree)::

    cell                  host  sm_120
    h0_forward            1     1
    h0_reverse            1     1
    h1_forward            1     1
    h1_reverse            1     1
"""

from __future__ import annotations

import ctypes
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from symmetrix.mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact
from symmetrix.mh1_pipeline_stages import (
    _node_program_render_payload,
    _product_tree_render_payload,
    get_stage_spec,
    render_mh1_pipeline_stage,
)

TEST_DIRECTORY = Path(__file__).resolve().parent
PACKAGE_DIRECTORY = TEST_DIRECTORY.parent / "source" / "symmetrix"
REPOSITORY_ROOT = TEST_DIRECTORY.parent.parent
ABI_HEADER = PACKAGE_DIRECTORY / "mh1_pipeline_abi.h"

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
VARIED_SHAPE = (12, 6, 8, 2, [7])
VARIED_SHAPES = (
    VARIED_SHAPE,
    (14, 6, 8, 2, [7]),
    (20, 6, 8, 2, [7]),
    (33, 16, 8, 2, [7]),
    (34, 16, 8, 2, [7]),
    (96, 16, 8, 2, [7]),
    (128, 16, 8, 2, [7]),
)
# N = 6 is the full six-row tile; N = 7 and N = 13 add a one-node tail block
# after one or two full blocks, so the channels-34 contract's reverse source
# widths (16 and 34: one whole 16-lane panel, and two whole panels plus a
# two-lane scalar tail) are exercised with a partial row block, not only at
# the block boundary.
VARIED_NODE_COUNTS = (6, 7, 13, 19)

NODE_PROGRAM_STAGES = (
    "h0_forward",
    "h0_reverse",
    "h1_forward",
    "h1_reverse",
)

# Packaged ABI header layout (the header text is the source; these are the
# recorded readings the ctypes mirrors and the C++ probe both assert).
EXPECTED_STRUCT_SIZES = {
    "SymmetrixMh1NodeProgramForwardArgsV1": 192,
    "SymmetrixMh1NodeProgramReverseArgsV1": 296,
}
EXPECTED_FIELD_OFFSETS = (
    ("SymmetrixMh1NodeProgramForwardArgsV1", "layer_input", 24),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "node_species", 56),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "h0_residual", 64),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "up", 80),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "layer_output", 104),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "up", 24),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "node_species", 64),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "h0_residual", 72),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "previous_layer_adjoint", 88),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "density_adjoint", 112),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "gated", 112),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "skip_block", 120),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "contracted", 128),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "residual_output", 136),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "product_weights", 144),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "product_num_m", 152),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "product_channels", 156),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "product_species", 160),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "tile_first", 168),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "tile_node_stride", 176),
    ("SymmetrixMh1NodeProgramForwardArgsV1", "tile_resident", 184),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "pre_gate_row", 120),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "gated", 128),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "interaction_row", 136),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "pre_gate_adjoint", 144),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "gated_adjoint", 152),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "interaction_adjoint", 160),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "contracted_adjoint", 168),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "up_input_adjoint", 176),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "density_path_values", 184),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "retained_pre_gate", 192),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "retained_interaction_output", 200),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "prepared_reverse_weights", 208),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "product_weights", 216),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "tile_first", 224),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "tile_node_stride", 232),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "tile_resident", 240),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "tile_pre_gate", 248),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "tile_interaction_output", 256),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "tile_residual_output", 264),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "full_previous_layer_adjoint", 272),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "full_message_adjoint", 280),
    ("SymmetrixMh1NodeProgramReverseArgsV1", "full_density_adjoint", 288),
)


def _native():
    import symmetrix

    return symmetrix


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


# --------------------------------------------------------------------------
# ctypes mirrors of the node-program ABI structs.
# --------------------------------------------------------------------------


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


_ABI_PROBE = """
#include "mh1_pipeline_abi.h"

#include <cstddef>
#include <iostream>
#include <type_traits>

static_assert(std::is_standard_layout_v<SymmetrixMh1NodeProgramForwardArgsV1>);
static_assert(std::is_standard_layout_v<SymmetrixMh1NodeProgramReverseArgsV1>);
static_assert(sizeof(SymmetrixMh1NodeProgramForwardArgsV1) == @@FORWARD@@);
static_assert(sizeof(SymmetrixMh1NodeProgramReverseArgsV1) == @@REVERSE@@);
@@OFFSETS@@

int main()
{
    std::cout << sizeof(SymmetrixMh1NodeProgramForwardArgsV1) << ' '
              << sizeof(SymmetrixMh1NodeProgramReverseArgsV1) << '\\n';
    std::cout << offsetof(SymmetrixMh1NodeProgramForwardArgsV1, layer_input)
              << ' '
              << offsetof(SymmetrixMh1NodeProgramForwardArgsV1, linear_parameters)
              << ' '
              << offsetof(SymmetrixMh1NodeProgramForwardArgsV1,
                          interaction_output) << '\\n';
    std::cout << offsetof(SymmetrixMh1NodeProgramReverseArgsV1,
                          layer_output_adjoint)
              << ' '
              << offsetof(SymmetrixMh1NodeProgramReverseArgsV1,
                          previous_layer_adjoint)
              << ' '
              << offsetof(SymmetrixMh1NodeProgramReverseArgsV1,
                          density_adjoint) << '\\n';
    return 0;
}
"""


def test_ctypes_mirrors_pin_the_packaged_abi_layout():
    assert (
        ctypes.sizeof(_NodeProgramForwardArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1NodeProgramForwardArgsV1"]
    )
    assert (
        ctypes.sizeof(_NodeProgramReverseArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1NodeProgramReverseArgsV1"]
    )
    # One drift-free copy: the ABI probe (`test_abi_header_declares_the_mirrored_layout`)
    # compiles the same EXPECTED_FIELD_OFFSETS table against the packaged header,
    # so the ctypes mirrors are checked against the single pinned source.
    mirrors = {
        "SymmetrixMh1NodeProgramForwardArgsV1": _NodeProgramForwardArgsV1,
        "SymmetrixMh1NodeProgramReverseArgsV1": _NodeProgramReverseArgsV1,
    }
    for struct_name, field, offset in EXPECTED_FIELD_OFFSETS:
        assert getattr(mirrors[struct_name], field).offset == offset, (
            struct_name,
            field,
        )


def test_abi_header_declares_the_mirrored_layout(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++").split()[0])
    if compiler is None:
        pytest.skip("a C++ compiler is required for the ABI layout probe")
    offset_asserts = "\n".join(
        f"static_assert(offsetof({name}, {field}) == {offset});"
        for name, field, offset in EXPECTED_FIELD_OFFSETS
    )
    source = tmp_path / "mh1_node_program_abi.cpp"
    executable = tmp_path / "mh1_node_program_abi"
    source.write_text(
        _ABI_PROBE.replace(
            "@@FORWARD@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1NodeProgramForwardArgsV1"]),
        )
        .replace(
            "@@REVERSE@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1NodeProgramReverseArgsV1"]),
        )
        .replace("@@OFFSETS@@", offset_asserts),
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-I",
            str(PACKAGE_DIRECTORY),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        [str(executable)], check=True, capture_output=True, text=True
    )
    sizes, forward_offsets, reverse_offsets = (
        [int(token) for token in line.split()]
        for line in result.stdout.strip().splitlines()
    )
    assert sizes == [
        EXPECTED_STRUCT_SIZES["SymmetrixMh1NodeProgramForwardArgsV1"],
        EXPECTED_STRUCT_SIZES["SymmetrixMh1NodeProgramReverseArgsV1"],
    ]
    assert forward_offsets == [
        _NodeProgramForwardArgsV1.layer_input.offset,
        _NodeProgramForwardArgsV1.linear_parameters.offset,
        _NodeProgramForwardArgsV1.interaction_output.offset,
    ]
    assert reverse_offsets == [
        _NodeProgramReverseArgsV1.layer_output_adjoint.offset,
        _NodeProgramReverseArgsV1.previous_layer_adjoint.offset,
        _NodeProgramReverseArgsV1.density_adjoint.offset,
    ]


# --------------------------------------------------------------------------
# NumPy reference: an independent mirror of the emitted node-program math.
#
# The gate sigmoid goes through the same libm ``expf`` the host artifact
# links (ctypes), so the per-operation float32 reference is bit-identical
# under the IEEE compile policy. Every helper mirrors the emitted statement
# order and float association op by op.
# --------------------------------------------------------------------------


_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.expf.restype = ctypes.c_float
_LIBM.expf.argtypes = [ctypes.c_float]


def _expf(value):
    return float(_LIBM.expf(ctypes.c_float(np.float32(value))))


def _sigmoid(value):
    """``Scalar(1) / (Scalar(1) + expf(-value))`` in emitted order."""
    exponential = np.float32(_expf(np.float32(-np.float32(value))))
    denominator = np.float32(np.float32(1.0) + exponential)
    return np.float32(np.float32(1.0) / denominator)


def _linear_forward(linear, parameters, input_row, *, bias=True, mask=True):
    """Mirror of the emitted ir_mul linear forward, op by op.

    ``bias=False, mask=False`` is the bare whole-node GEMM product: the
    emitted epilogue adds only the optional bias and skip slab, so the raw
    row a register-resident gate starts from carries neither the bias nor the
    mask.
    """
    output = np.zeros(int(linear["output_dimension"]), dtype=np.float32)
    for path in linear["instructions"]:
        input_block = linear["input_blocks"][int(path["input_block"])]
        output_block = linear["output_blocks"][int(path["output_block"])]
        input_multiplicity = int(input_block["multiplicity"])
        output_multiplicity = int(output_block["multiplicity"])
        width = int(input_block["components"])
        input_base = int(input_block["offset"])
        output_base = int(output_block["offset"])
        weight_offset = int(linear["weight_offset"]) + int(path["weight_offset"])
        path_weight = np.float32(float(path["path_weight"]))
        for component in range(width):
            for target in range(output_multiplicity):
                value = np.float32(0)
                for source in range(input_multiplicity):
                    weight = np.float32(
                        parameters[
                            weight_offset + source * output_multiplicity + target
                        ]
                    )
                    factor = np.float32(
                        input_row[input_base + component * input_multiplicity + source]
                    )
                    value = np.float32(
                        value + np.float32(np.float32(path_weight * weight) * factor)
                    )
                index = output_base + component * output_multiplicity + target
                output[index] = np.float32(output[index] + value)
    packed_base = 0
    for block in linear["output_blocks"]:
        multiplicity = int(block["multiplicity"])
        width = int(block["components"])
        output_base = int(block["offset"])
        for component in range(width):
            for channel in range(multiplicity):
                index = output_base + component * multiplicity + channel
                parameter_index = packed_base + channel * width + component
                value = output[index]
                # e3nn biases scalar (l=0) outputs only; the packed bias table
                # is indexed in the same mul_ir element order as the output.
                if bias and int(linear["bias_count"]) and int(block["l"]) == 0:
                    value = np.float32(
                        value
                        + np.float32(
                            parameters[int(linear["bias_offset"]) + parameter_index]
                        )
                    )
                output[index] = (
                    np.float32(
                        value
                        * np.float32(
                            parameters[int(linear["mask_offset"]) + parameter_index]
                        )
                    )
                    if mask
                    else value
                )
        packed_base += multiplicity * width
    return output


def _linear_reverse(linear, parameters, output_adjoint, accumulate=None):
    """Mirror of the emitted linear transpose (zero-init unless accumulating)."""
    input_adjoint = (
        accumulate
        if accumulate is not None
        else np.zeros(int(linear["input_dimension"]), dtype=np.float32)
    )
    for path in linear["instructions"]:
        input_block = linear["input_blocks"][int(path["input_block"])]
        output_block = linear["output_blocks"][int(path["output_block"])]
        input_multiplicity = int(input_block["multiplicity"])
        output_multiplicity = int(output_block["multiplicity"])
        width = int(input_block["components"])
        input_base = int(input_block["offset"])
        output_base = int(output_block["offset"])
        weight_offset = int(linear["weight_offset"]) + int(path["weight_offset"])
        path_weight = np.float32(float(path["path_weight"]))
        packed_base = 0
        for block in linear["output_blocks"][: int(path["output_block"])]:
            packed_base += int(block["multiplicity"]) * int(block["components"])
        for component in range(width):
            for source in range(input_multiplicity):
                value = np.float32(0)
                for target in range(output_multiplicity):
                    output_index = (
                        output_base + component * output_multiplicity + target
                    )
                    parameter_index = packed_base + target * width + component
                    weight = np.float32(
                        parameters[
                            weight_offset + source * output_multiplicity + target
                        ]
                    )
                    mask = np.float32(
                        parameters[int(linear["mask_offset"]) + parameter_index]
                    )
                    adjoint = np.float32(output_adjoint[output_index])
                    value = np.float32(
                        value
                        + np.float32(
                            np.float32(np.float32(path_weight * weight) * mask)
                            * adjoint
                        )
                    )
                index = input_base + component * input_multiplicity + source
                input_adjoint[index] = np.float32(input_adjoint[index] + value)
    return input_adjoint


def _gate_forward(gate, input_row):
    output = np.zeros(int(gate["output_dimension"]), dtype=np.float32)
    scalar_offset = 0
    for block, constant in zip(
        gate["scalar_blocks"], gate["scalar_constants"], strict=True
    ):
        multiplicity = int(block["multiplicity"])
        scale = np.float32(constant)
        for channel in range(multiplicity):
            value = np.float32(input_row[scalar_offset + channel])
            sigmoid = _sigmoid(value)
            output[scalar_offset + channel] = np.float32(
                np.float32(scale * value) * sigmoid
            )
        scalar_offset += multiplicity
    for pairing, constant in zip(gate["pairings"], gate["gate_constants"], strict=True):
        multiplicity = int(pairing["multiplicity"])
        width = int(pairing["component_width"])
        scale = np.float32(constant)
        for channel in range(multiplicity):
            gate_input = np.float32(input_row[int(pairing["gate_offset"]) + channel])
            sigmoid = _sigmoid(gate_input)
            gate_value = np.float32(scale * sigmoid)
            for component in range(width):
                gated = np.float32(
                    input_row[
                        int(pairing["gated_offset"])
                        + component * multiplicity
                        + channel
                    ]
                )
                output[
                    int(pairing["output_offset"]) + component * multiplicity + channel
                ] = np.float32(gated * gate_value)
    return output


def _gate_reverse(gate, input_row, output_adjoint):
    input_adjoint = np.zeros(int(gate["input_dimension"]), dtype=np.float32)
    scalar_offset = 0
    for block, constant in zip(
        gate["scalar_blocks"], gate["scalar_constants"], strict=True
    ):
        multiplicity = int(block["multiplicity"])
        scale = np.float32(constant)
        for channel in range(multiplicity):
            value = np.float32(input_row[scalar_offset + channel])
            sigmoid = _sigmoid(value)
            adjoint = np.float32(output_adjoint[scalar_offset + channel])
            tail = np.float32(
                np.float32(np.float32(value) * sigmoid)
                * np.float32(np.float32(1.0) - sigmoid)
            )
            input_adjoint[scalar_offset + channel] = np.float32(
                np.float32(adjoint * scale) * np.float32(np.float32(sigmoid) + tail)
            )
        scalar_offset += multiplicity
    for pairing, constant in zip(gate["pairings"], gate["gate_constants"], strict=True):
        multiplicity = int(pairing["multiplicity"])
        width = int(pairing["component_width"])
        scale = np.float32(constant)
        for channel in range(multiplicity):
            gate_input = np.float32(input_row[int(pairing["gate_offset"]) + channel])
            sigmoid = _sigmoid(gate_input)
            gate_value = np.float32(scale * sigmoid)
            gate_adjoint = np.float32(0)
            for component in range(width):
                input_index = (
                    int(pairing["gated_offset"]) + component * multiplicity + channel
                )
                output_index = (
                    int(pairing["output_offset"]) + component * multiplicity + channel
                )
                adjoint = np.float32(output_adjoint[output_index])
                input_adjoint[input_index] = np.float32(adjoint * gate_value)
                gate_adjoint = np.float32(
                    gate_adjoint
                    + np.float32(adjoint * np.float32(input_row[input_index]))
                )
            tail = np.float32(
                np.float32(np.float32(gate_adjoint * scale) * sigmoid)
                * np.float32(np.float32(1.0) - sigmoid)
            )
            input_adjoint[int(pairing["gate_offset"]) + channel] = tail
    return input_adjoint


def _product_contract(product, parameters, input_row):
    """The emitted contracted product before the output linear.

    The contracted tensor lives in the product linear's input irreps, which the
    renderer pins to ``product.output_dimension``; ``input_dimension`` is the
    angular feature width the tensor product consumes.
    """
    contracted = np.zeros(int(product["output_dimension"]), dtype=np.float32)
    for component in product["components"]:
        for channel in range(int(product["channels"])):
            value = np.float32(0)
            for term_index in range(
                int(component["term_begin"]), int(component["term_end"])
            ):
                term = product["terms"][term_index]
                coefficient = np.float32(
                    parameters[term_index * int(product["channels"]) + channel]
                )
                folded = coefficient
                for angular_index in term["angular_indices"]:
                    factor = np.float32(
                        input_row[
                            int(product["angular_layout"][angular_index]) + channel
                        ]
                    )
                    folded = np.float32(folded * factor)
                value = np.float32(value + folded)
            contracted[int(component["output_component_offset"]) + channel] = value
    return contracted


def _product_tree_forward(product, tree, weights, species, input_row):
    """Mirror of the emitted `tree_eval` for one node's channel row."""

    channels = int(tree["channels"])
    num_values = int(tree["num_values"])
    num_m = int(tree["num_m"])
    output_components = int(tree["output_components"])
    output = np.zeros(int(product["output_dimension"]), dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    for channel in range(channels):
        values = np.zeros(num_values, dtype=np.float32)
        for index in range(int(tree["input_components"])):
            values[index] = np.float32(
                input_row[int(product["angular_layout"][index]) + channel]
            )
        for (destination, left, right), coefficient in zip(
            tree["products"], tree["coefficients"], strict=True
        ):
            values[int(destination)] = np.float32(
                values[int(destination)]
                + np.float32(
                    np.float32(np.float32(coefficient) * values[int(left)])
                    * values[int(right)]
                )
            )
        sums = [[] for _ in range(output_components)]
        for entry_index, (output_start, value_start, width) in enumerate(tree["basis"]):
            weight = weights[(int(species) * num_m + entry_index) * channels + channel]
            for offset in range(int(width)):
                sums[int(output_start) + offset].append(
                    np.float32(weight * values[int(value_start) + offset])
                )
        for component in range(output_components):
            # Upstream `real out[NO] = {}`: start at +0 and add every term, so
            # an all-zero basis sum stays +0 instead of the first term's
            # signed zero.
            total = np.float32(0.0)
            for term in sums[component]:
                total = np.float32(total + term)
            output[
                int(product["components"][component]["output_component_offset"])
                + channel
            ] = total
    return output


def _product_tree_adjoint(product, tree, weights, species, input_row, output_adjoint):
    """Mirror of the emitted `tree_adjoint` for one node's channel row.

    Rebuilds the forward `values` tree exactly as `_product_tree_forward`, then
    applies the basis weights to the output adjoint and walks the products in
    reverse index order, matching `mace_foundation_cuda.hpp:508`.
    """

    channels = int(tree["channels"])
    num_values = int(tree["num_values"])
    num_m = int(tree["num_m"])
    input_components = int(tree["input_components"])
    input_adjoint = np.zeros(int(product["input_dimension"]), dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    for channel in range(channels):
        values = np.zeros(num_values, dtype=np.float32)
        for index in range(input_components):
            values[index] = np.float32(
                input_row[int(product["angular_layout"][index]) + channel]
            )
        for (destination, left, right), coefficient in zip(
            tree["products"], tree["coefficients"], strict=True
        ):
            values[int(destination)] = np.float32(
                values[int(destination)]
                + np.float32(
                    np.float32(np.float32(coefficient) * values[int(left)])
                    * values[int(right)]
                )
            )
        gv = np.zeros(num_values, dtype=np.float32)
        for entry_index, (output_start, value_start, width) in enumerate(tree["basis"]):
            weight = weights[(int(species) * num_m + entry_index) * channels + channel]
            for offset in range(int(width)):
                output_component = int(output_start) + offset
                gv[int(value_start) + offset] = np.float32(
                    gv[int(value_start) + offset]
                    + np.float32(
                        weight
                        * np.float32(
                            output_adjoint[
                                int(
                                    product["components"][output_component][
                                        "output_component_offset"
                                    ]
                                )
                                + channel
                            ]
                        )
                    )
                )
        for (destination, left, right), coefficient in reversed(
            list(zip(tree["products"], tree["coefficients"], strict=True))
        ):
            common = np.float32(np.float32(coefficient) * gv[int(destination)])
            gv[int(left)] = np.float32(
                gv[int(left)] + np.float32(common * values[int(right)])
            )
            gv[int(right)] = np.float32(
                gv[int(right)] + np.float32(common * values[int(left)])
            )
        for index in range(input_components):
            input_adjoint[int(product["angular_layout"][index]) + channel] = gv[index]
    return input_adjoint


def _add_scaled(linear, parameters, input_row, scale, output, post_scale=False):
    """Mirror of the v4 `_forward_add_scaled`: bias part, then masked paths.

    `post_scale` is the contract's one post-reduction scalar (h1 forward
    `linear_1`): the path weight and the normalization ride after the
    source reduction. Without it the emitted body keeps `(pw*W)` on the
    B load, per source. As in e3nn, a structural bias covers only the scalar
    (l=0) outputs.
    """
    if int(linear["bias_count"]):
        packed_base = 0
        for block in linear["output_blocks"]:
            multiplicity = int(block["multiplicity"])
            width = int(block["components"])
            output_base = int(block["offset"])
            if int(block["l"]) == 0:
                for component in range(width):
                    for channel in range(multiplicity):
                        parameter_index = packed_base + channel * width + component
                        contribution = np.float32(
                            np.float32(
                                scale
                                * np.float32(
                                    parameters[
                                        int(linear["bias_offset"]) + parameter_index
                                    ]
                                )
                            )
                            * np.float32(
                                parameters[int(linear["mask_offset"]) + parameter_index]
                            )
                        )
                        index = output_base + component * multiplicity + channel
                        output[index] = np.float32(output[index] + contribution)
            packed_base += multiplicity * width
    if post_scale:
        # The Host tile keeps one accumulator per output element across every
        # path of the level and applies the level's scalar once, after the
        # reduction. Mirror that association exactly: path order, ascending
        # sources into the shared accumulator, one scaled masked store.
        level_weights = {}
        pending = np.zeros_like(output)
        for path in linear["instructions"]:
            output_block_index = int(path["output_block"])
            level_weights.setdefault(
                output_block_index, np.float32(float(path["path_weight"]))
            )
            input_block = linear["input_blocks"][int(path["input_block"])]
            output_block = linear["output_blocks"][output_block_index]
            input_multiplicity = int(input_block["multiplicity"])
            output_multiplicity = int(output_block["multiplicity"])
            width = int(input_block["components"])
            input_base = int(input_block["offset"])
            output_base = int(output_block["offset"])
            weight_offset = int(linear["weight_offset"]) + int(path["weight_offset"])
            for component in range(width):
                for target in range(output_multiplicity):
                    output_index = (
                        output_base + component * output_multiplicity + target
                    )
                    for source in range(input_multiplicity):
                        weight = np.float32(
                            parameters[
                                weight_offset + source * output_multiplicity + target
                            ]
                        )
                        factor = np.float32(
                            input_row[
                                input_base + component * input_multiplicity + source
                            ]
                        )
                        pending[output_index] = np.float32(
                            pending[output_index]
                            + np.float32(np.float32(np.float32(1.0) * weight) * factor)
                        )
        packed_base = 0
        for block_index, block in enumerate(linear["output_blocks"]):
            multiplicity = int(block["multiplicity"])
            width = int(block["components"])
            output_base = int(block["offset"])
            level_weight = level_weights.get(block_index)
            if level_weight is not None:
                scaled_scale = np.float32(scale * level_weight)
                for component in range(width):
                    for target in range(multiplicity):
                        output_index = output_base + component * multiplicity + target
                        parameter_index = packed_base + target * width + component
                        contribution = np.float32(
                            np.float32(scaled_scale * pending[output_index])
                            * np.float32(
                                parameters[int(linear["mask_offset"]) + parameter_index]
                            )
                        )
                        output[output_index] = np.float32(
                            output[output_index] + contribution
                        )
            packed_base += multiplicity * width
        return output
    for path in linear["instructions"]:
        input_block = linear["input_blocks"][int(path["input_block"])]
        output_block = linear["output_blocks"][int(path["output_block"])]
        input_multiplicity = int(input_block["multiplicity"])
        output_multiplicity = int(output_block["multiplicity"])
        width = int(input_block["components"])
        input_base = int(input_block["offset"])
        output_base = int(output_block["offset"])
        weight_offset = int(linear["weight_offset"]) + int(path["weight_offset"])
        path_weight = np.float32(float(path["path_weight"]))
        packed_base = 0
        for block in linear["output_blocks"][: int(path["output_block"])]:
            packed_base += int(block["multiplicity"]) * int(block["components"])
        for component in range(width):
            for target in range(output_multiplicity):
                value = np.float32(0)
                for source in range(input_multiplicity):
                    weight = np.float32(
                        parameters[
                            weight_offset + source * output_multiplicity + target
                        ]
                    )
                    factor = np.float32(
                        input_row[input_base + component * input_multiplicity + source]
                    )
                    value = np.float32(
                        value + np.float32(np.float32(path_weight * weight) * factor)
                    )
                output_index = output_base + component * output_multiplicity + target
                parameter_index = packed_base + target * width + component
                contribution = np.float32(
                    np.float32(scale * value)
                    * np.float32(
                        parameters[int(linear["mask_offset"]) + parameter_index]
                    )
                )
                output[output_index] = np.float32(output[output_index] + contribution)
    return output


def _pregate_register_row(pack, raw_row, density, residual_row=None, parameters=None):
    """Mirror of the emitted register-resident pre-gate recipe.

    Layer 0's forward retains the raw ``linear_1`` product and no longer
    stores the scaled row, so the gate, the reverse gate and the retained-seam
    dot rebuild each element in a register as ``scale * raw``, then
    ``+= scale * bias`` on the scalar (l = 0) block, then ``+= residual`` over
    the l = 0 slab — the removed seam's statements on the same operands in the
    same order. Levels ``linear_1`` never writes start from exact zero.
    """

    linear_1 = pack["linears"]["linear_1"]
    if parameters is None:
        parameters = pack["parameters"]
    density_scale = np.float32(parameters[int(pack["normalization_offset"]) + 1])
    scale = np.float32(
        np.float32(1.0)
        / np.float32(np.float32(1.0) + np.float32(density_scale * np.float32(density)))
    )
    raw = np.asarray(raw_row, dtype=np.float32)
    written = {int(path["output_block"]) for path in linear_1["instructions"]}
    biased = int(linear_1["bias_count"]) != 0
    scaled = np.zeros(raw.shape, dtype=np.float32)
    packed_base = 0
    for block_index, block in enumerate(linear_1["output_blocks"]):
        multiplicity = int(block["multiplicity"])
        width = int(block["components"])
        output_base = int(block["offset"])
        for component in range(width):
            for channel in range(multiplicity):
                index = output_base + component * multiplicity + channel
                if block_index not in written:
                    continue
                scaled[index] = np.float32(scale * raw[index])
                if biased and int(block["l"]) == 0:
                    parameter_index = packed_base + channel * width + component
                    scaled[index] = np.float32(
                        scaled[index]
                        + np.float32(
                            scale
                            * np.float32(
                                parameters[
                                    int(linear_1["bias_offset"]) + parameter_index
                                ]
                            )
                        )
                    )
        packed_base += multiplicity * width
    if residual_row is not None:
        residual = np.asarray(residual_row, dtype=np.float32)
        extent = min(_h0_l0_extent(pack, "linear_res"), residual.size, scaled.size)
        scaled[:extent] = np.asarray(
            scaled[:extent] + residual[:extent], dtype=np.float32
        )
    return scaled


def _normalization_forward(pack, up_row, messages_row, density):
    """The v4 normalization seam: residual seeds the row, linear_1 add-scales.

    M2.4 Task 4 transcription: ``linear_1``'s arena weights and bias already
    carry ``1/alpha`` and the arena's second runtime scalar is ``beta/alpha``,
    so the seam divides by ``1 + density_scale*density`` and the expression
    is the same arithmetic the kernel emits. The FD oracle
    (``test_mh1_density_adjoint_fd.py``) is the authority for the identity.
    """
    parameters = pack["parameters"]
    pre_gate = _linear_forward(pack["linears"]["linear_res"], parameters, up_row)
    density_scale = np.float32(parameters[int(pack["normalization_offset"]) + 1])
    inverse_normalization = np.float32(
        np.float32(1.0)
        / np.float32(np.float32(1.0) + np.float32(density_scale * np.float32(density)))
    )
    _add_scaled(
        pack["linears"]["linear_1"],
        parameters,
        messages_row,
        inverse_normalization,
        pre_gate,
        post_scale=bool(pack["post_scale"]),
    )
    return pre_gate


def _node_forward(
    pack,
    layer_input_row,
    messages_row,
    density,
    *,
    h0=None,
    node=0,
    h1_bias=None,
    species=None,
):
    """Mirror of the emitted per-node forward, in the v4 phase order.

    ``h0`` selects the M2.1 layer-0 arm: the reduced residual table supplies
    the residual slab and the linear_res producer does not run. Layer 0 keeps
    the raw ``linear_1`` product as its ``pre_gate`` and rebuilds the scaled
    row in registers for the gate; layer 1 still stores the scaled seam. M2.2
    composes the product linear away for every layer - the product contract
    writes the layer output (M0/M1) directly - and adds the exported
    ``H1_bias[species]`` to the layer-1 up interlude's l = 0 slab.
    """

    linear_up = pack["linears"]["linear_up"]
    linear_2 = pack["linears"]["linear_2"]
    product = pack["product"]
    parameters = pack["parameters"]
    up_row = _linear_forward(linear_up, parameters, layer_input_row)
    if h0 is None:
        # M2.2: the h1 interlude runs `H1_weights @ M0 + H1_bias[species]` on
        # the l = 0 output level only.
        bias_width = _h0_l0_extent(pack, "linear_up")
        assert h1_bias is not None and species is not None
        up_row = np.array(up_row, dtype=np.float32, copy=True)
        for channel in range(bias_width):
            up_row[channel] = np.float32(
                up_row[channel] + np.float32(h1_bias[int(species[node])][channel])
            )
        pre_gate = _normalization_forward(pack, up_row, messages_row, density)
        gate_input = pre_gate
    else:
        # Layer 0 retains the raw `linear_1` product; the gate rebuilds the
        # scaled row in registers (no stored seam), and the reverse recomputes
        # it from this row.
        pre_gate = _linear_forward(
            pack["linears"]["linear_1"],
            parameters,
            messages_row,
            bias=False,
            mask=False,
        )
        gate_input = _pregate_register_row(
            pack,
            pre_gate,
            density,
            np.asarray(
                h0["residual"][int(species[node]) if species is not None else node],
                dtype=np.float32,
            ),
        )

    gated = _gate_forward(pack["gate"], gate_input)
    interaction_output = _linear_forward(linear_2, parameters, gated)
    layer_output = _product_tree_forward(
        product,
        pack["product_tree"],
        pack["product_weights"],
        int(species[node]) if species is not None else 0,
        interaction_output,
    )
    return up_row, layer_output, pre_gate, interaction_output


def _density_adjoint_dot(pack, messages_row, pre_gate_adjoint):
    """The v4 `_render_linear_forward_adjoint_dot`: bias part, then paths."""
    linear_1 = pack["linears"]["linear_1"]
    parameters = pack["parameters"]
    density_value = np.float32(0)
    if int(linear_1["bias_count"]):
        packed_base = 0
        for block in linear_1["output_blocks"]:
            multiplicity = int(block["multiplicity"])
            width = int(block["components"])
            output_base = int(block["offset"])
            if int(block["l"]) == 0:
                for component in range(width):
                    for channel in range(multiplicity):
                        output_index = output_base + component * multiplicity + channel
                        parameter_index = packed_base + channel * width + component
                        contribution = np.float32(
                            np.float32(
                                np.float32(pre_gate_adjoint[output_index])
                                * np.float32(
                                    parameters[
                                        int(linear_1["bias_offset"]) + parameter_index
                                    ]
                                )
                            )
                            * np.float32(
                                parameters[
                                    int(linear_1["mask_offset"]) + parameter_index
                                ]
                            )
                        )
                        density_value = np.float32(density_value + contribution)
            packed_base += multiplicity * width
    for path in linear_1["instructions"]:
        input_block = linear_1["input_blocks"][int(path["input_block"])]
        output_block = linear_1["output_blocks"][int(path["output_block"])]
        input_multiplicity = int(input_block["multiplicity"])
        output_multiplicity = int(output_block["multiplicity"])
        width = int(input_block["components"])
        input_base = int(input_block["offset"])
        output_base = int(output_block["offset"])
        weight_offset = int(linear_1["weight_offset"]) + int(path["weight_offset"])
        path_weight = np.float32(float(path["path_weight"]))
        packed_base = 0
        for block in linear_1["output_blocks"][: int(path["output_block"])]:
            packed_base += int(block["multiplicity"]) * int(block["components"])
        for component in range(width):
            for target in range(output_multiplicity):
                value = np.float32(0)
                for source in range(input_multiplicity):
                    weight = np.float32(
                        parameters[
                            weight_offset + source * output_multiplicity + target
                        ]
                    )
                    factor = np.float32(
                        messages_row[
                            input_base + component * input_multiplicity + source
                        ]
                    )
                    value = np.float32(
                        value + np.float32(np.float32(path_weight * weight) * factor)
                    )
                output_index = output_base + component * output_multiplicity + target
                parameter_index = packed_base + target * width + component
                contribution = np.float32(
                    np.float32(np.float32(pre_gate_adjoint[output_index]) * value)
                    * np.float32(
                        parameters[int(linear_1["mask_offset"]) + parameter_index]
                    )
                )
                density_value = np.float32(density_value + contribution)
    return density_value


def _node_reverse(
    pack,
    messages_row,
    density,
    output_adjoint_row,
    previous_adjoint_row,
    layer_zero,
    retained_pre_gate,
    retained_interaction_output,
    *,
    seam_density=False,
    write_up_adjoint=False,
    up_row=None,
    h0_residual_row=None,
    species=0,
):
    """Mirror of the emitted per-node reverse, in the v4 phase order.

    ``retained_interaction_output`` replaces the linear_2 recompute, and layer
    1's ``retained_pre_gate`` is the stored scaled seam. Layer 0 retains the
    raw product instead, so its scaled row is rebuilt here with the forward's
    register recipe before the gate reverse and the seam dot.

    The density dot consumes the pre-divide adjoint ``G``, so its bias and
    path terms share the footing
    ``-density_scale * (dot(G, bias) + dot(G, linear_1(messages))) / n**2``
    with the M2.4 fold's ``n = 1 + density_scale*density`` and linear_1's
    arena weights already carrying ``1/alpha``.
    Equivalently, with the post-divide ``message_adjoint`` computed below,
    ``-density_scale * (dot(G, bias) + n * dot(messages, message_adjoint))
    / n**2``.
    """
    product = pack["product"]
    parameters = pack["parameters"]
    # post_reverse: the retained interaction row feeds the product reverse.
    # M2.2: the product linear is composed away, so the retained output adjoint
    # IS the contracted adjoint the contraction reverse consumes.
    interaction_row = retained_interaction_output
    contracted_adjoint = np.asarray(output_adjoint_row, dtype=np.float32)
    input_adjoint = _product_tree_adjoint(
        product,
        pack["product_tree"],
        pack["product_weights"],
        species,
        interaction_row,
        contracted_adjoint,
    )
    gated_adjoint = _linear_reverse(
        pack["linears"]["linear_2"], parameters, input_adjoint
    )
    if layer_zero:
        # Layer 0's retained row is the raw product: rebuild the scaled row the
        # forward gate consumed, which the dot also multiplies.
        gate_input = _pregate_register_row(
            pack, retained_pre_gate, density, h0_residual_row
        )
    else:
        gate_input = np.asarray(retained_pre_gate, dtype=np.float32)
    # The gate reverse consumes a copy of the scaled row in place.
    pre_gate_adjoint = np.array(gate_input, dtype=np.float32, copy=True)
    pre_gate_adjoint = _gate_reverse(pack["gate"], pre_gate_adjoint, gated_adjoint)
    density_scale = np.float32(parameters[int(pack["normalization_offset"]) + 1])
    normalization = np.float32(
        np.float32(1.0) + np.float32(density_scale * np.float32(density))
    )
    if layer_zero:
        # M2.1: layer 0 has no residual producer at all, so the Host body
        # writes no up adjoint. Its density arm is the direct one (M2.3);
        # only the device arm takes the retained seam above.
        up_adjoint = None
    else:
        up_adjoint = _linear_reverse(
            pack["linears"]["linear_res"], parameters, pre_gate_adjoint
        )
    if layer_zero and seam_density:
        # M2.4 device arm only: layer 0's density identity subtracts
        # <G/n, h0_residual[species]> from the retained seam directly. The
        # Host body still takes the direct arm (M2.3 ruling), so its callers
        # leave ``seam_density`` false.
        if density_scale != np.float32(0):
            divided = np.asarray(pre_gate_adjoint / normalization, dtype=np.float32)
            extent = _h0_l0_extent(pack, "linear_res")
            residual_row = (
                np.zeros(extent, dtype=np.float32)
                if h0_residual_row is None
                else np.asarray(h0_residual_row, dtype=np.float32)[:extent]
            )
            # Mirror the emitted serial accumulate: the retained-seam dot
            # over the whole pre_gate row, then the residual subtraction over
            # the l=0 slab, element by element in ascending l-major order.
            dot_sum = np.float32(0)
            retained = np.asarray(gate_input, dtype=np.float32)
            for column in range(divided.size):
                dot_sum = np.float32(
                    dot_sum + np.float32(divided[column] * retained[column])
                )
            for column in range(extent):
                dot_sum = np.float32(
                    dot_sum - np.float32(divided[column] * residual_row[column])
                )
            density_adjoint = np.float32(-density_scale * dot_sum)
        else:
            # A gated model: the reverse writes exact zero, no dot.
            density_adjoint = np.float32(0)
    elif density_scale != np.float32(0) and seam_density:
        # M2.4 retained seam: <G/n, pre_gate_row> - <W_res^T G, up>/n. The
        # residual transpose excludes its bias by construction, so this arm
        # is only selected when linear_res.bias_count == 0.
        divided = np.asarray(pre_gate_adjoint / normalization, dtype=np.float32)
        seam = np.float32(
            np.dot(divided, np.asarray(retained_pre_gate, dtype=np.float32))
        )
        seam = np.float32(
            seam
            - np.float32(
                np.dot(np.asarray(up_adjoint, dtype=np.float32), up_row) / normalization
            )
        )
        density_adjoint = np.float32(-density_scale * seam)
    elif density_scale != np.float32(0):
        density_value = _density_adjoint_dot(pack, messages_row, pre_gate_adjoint)
        density_adjoint = np.float32(
            np.float32(-density_scale * density_value)
            / np.float32(np.float32(normalization) * np.float32(normalization))
        )
    else:
        # A gated model: the reverse writes exact zero, no dot.
        density_adjoint = np.float32(0)
    res_width = int(pack["linears"]["linear_res"]["output_dimension"])
    for column in range(res_width):
        pre_gate_adjoint[column] = np.float32(pre_gate_adjoint[column] / normalization)
    message_adjoint = _linear_reverse(
        pack["linears"]["linear_1"], parameters, pre_gate_adjoint
    )
    if layer_zero:
        return message_adjoint, up_adjoint, density_adjoint, None
    # M2.2: the h1 skip is folded into the composed tables, so the
    # `add_previous` phase COPIES the linear_up input adjoint into the
    # previous-layer arena (no skip transpose, no accumulation onto it).
    previous = np.array(
        _linear_reverse(pack["linears"]["linear_up"], parameters, up_adjoint),
        dtype=np.float32,
        copy=True,
    )
    return message_adjoint, up_adjoint, density_adjoint, previous


def _h0_l0_extent(pack, name):
    """The contiguous l=0 slab extent of one packed linear's output."""

    return sum(
        int(block["multiplicity"]) * int(block["components"])
        for block in pack["linears"][name]["output_blocks"]
        if int(block["l"]) == 0
    )


def _h0_tables(pack, tensors, *, dtype=np.float32, up=None):
    """Per-node M2.1 tables for the synthetic stage fixtures.

    The stage edits under test consume one table row per exported species;
    these fixtures give every node its own row (an identity ``model_indices``
    map), so the rows can carry exactly what the old in-stage producers
    computed for that node. The reduced table's width is its production width:
    the scalar channels for skip, the full residual slab for the residual
    table (the renderer reads its l=0 prefix).
    """

    num_nodes = int(tensors["num_nodes"])
    parameters = np.asarray(tensors["parameters"], dtype=np.float32)
    up_width = int(pack["linears"]["linear_up"]["output_dimension"])
    layer_input_width = int(pack["linears"]["skip"]["input_dimension"])
    layer_inputs = _gather_lmajor(
        tensors["layer_input"],
        pack["linears"]["skip"]["input_blocks"],
        num_nodes,
        layer_input_width,
    )
    if up is None:
        up_rows = np.stack(
            [
                _linear_forward(pack["linears"]["linear_up"], parameters, row)
                for row in layer_inputs
            ]
        )
    else:
        up_rows = np.asarray(up, dtype=np.float32).reshape(num_nodes, up_width)
    residual_rows = np.stack(
        [
            _linear_forward(pack["linears"]["linear_res"], parameters, row)
            for row in up_rows
        ]
    )
    skip_width = _h0_l0_extent(pack, "skip")
    skip_rows = np.stack(
        [
            _linear_forward(pack["linears"]["skip"], parameters, row)[:skip_width]
            for row in layer_inputs
        ]
    )
    return {
        "up": up_rows.astype(dtype).reshape(-1),
        "residual": residual_rows.astype(dtype),
        "skip": skip_rows.astype(dtype),
        "species": np.asarray(tensors["node_species"], dtype=np.int32),
        "residual_width": int(pack["linears"]["linear_res"]["output_dimension"]),
    }


def _h0_skip_arena(pack, h0, num_nodes, output_dimension, *, dtype=np.float32):
    """The artifact's `skip_block` arena for the M2.1 layer-0 seam.

    The product epilogue adds the skip slab through
    ``mh1_node_program_block_add_loop(product.output_levels, "output", "skip")``:
    each level's slab is node-contiguous at ``nodes * prefix + node * extent``
    (the product output arena's own layout), not a flat node-major row. The h0
    skip table carries only the l=0 scalar channels, so every other level
    stays zero.
    """

    rows = np.zeros((num_nodes, output_dimension), dtype=dtype)
    skip_width = int(h0["skip"].shape[1])
    rows[:, :skip_width] = h0["skip"]
    return _scatter_lmajor(
        rows, pack["product_linear"]["output_blocks"], output_dimension
    )


def _h0_forward_enabled(pack):
    """True for a pack whose layer-0 up is all-scalar (the M2.1 table seam)."""

    return int(pack.get("layer", -1)) == 0 or all(
        int(block["l"]) == 0 for block in pack["linears"]["linear_up"]["output_blocks"]
    )


def _reference_forward(pack, tensors):
    """Mirror of the node-owned forward walk: computes up in-slot."""
    num_nodes = int(tensors["num_nodes"])
    layer_input_width = int(pack["linears"]["skip"]["input_dimension"])
    up_dimension = int(pack["linears"]["linear_up"]["output_dimension"])
    message_dimension = int(pack["linears"]["linear_1"]["input_dimension"])
    output_dimension = int(pack["product"]["output_dimension"])
    res_dimension = int(pack["linears"]["linear_res"]["output_dimension"])
    interaction_dimension = int(pack["linears"]["linear_2"]["output_dimension"])
    up = np.zeros((num_nodes, up_dimension), dtype=np.float32)
    layer_output = np.zeros((num_nodes, output_dimension), dtype=np.float32)
    pre_gate = np.zeros((num_nodes, res_dimension), dtype=np.float32)
    interaction_output = np.zeros((num_nodes, interaction_dimension), dtype=np.float32)
    layer_inputs = _gather_lmajor(
        tensors["layer_input"],
        pack["linears"]["skip"]["input_blocks"],
        num_nodes,
        layer_input_width,
    )
    messages = _gather_lmajor(
        tensors["messages"],
        pack["linears"]["linear_1"]["input_blocks"],
        num_nodes,
        message_dimension,
    )
    h0 = _h0_tables(pack, tensors) if _h0_forward_enabled(pack) else None
    for node in range(num_nodes):
        node_up, row, node_pre_gate, node_interaction = _node_forward(
            pack,
            layer_inputs[node],
            messages[node],
            np.float32(tensors["node_density"][node]),
            h0=h0,
            node=node,
            h1_bias=tensors.get("h1_bias"),
            species=tensors.get("node_species"),
        )
        up[node] = node_up
        layer_output[node] = row
        pre_gate[node] = node_pre_gate
        interaction_output[node] = node_interaction
    return (
        _scatter_lmajor(
            up, pack["linears"]["linear_up"]["output_blocks"], up_dimension
        ),
        _scatter_lmajor(
            layer_output, pack["product_linear"]["output_blocks"], output_dimension
        ),
        _scatter_lmajor(
            pre_gate, pack["linears"]["linear_res"]["output_blocks"], res_dimension
        ),
        _scatter_lmajor(
            interaction_output,
            pack["linears"]["linear_2"]["output_blocks"],
            interaction_dimension,
        ),
    )


def _reference_reverse(
    pack,
    tensors,
    pre_gate,
    interaction_output,
    layer_zero,
    *,
    seam_density=False,
    write_up_adjoint=False,
    up=None,
):
    """Mirror of the node-owned reverse walk over the retained forward seam.

    ``seam_density`` mirrors the device arm (M2.4): the density dot runs on
    the retained pre_gate row and the residual transpose. The Host body still
    computes the direct arm, so its callers keep the default.
    """
    num_nodes = int(tensors["num_nodes"])
    output_dimension = int(pack["product"]["output_dimension"])
    message_dimension = int(pack["linears"]["linear_1"]["input_dimension"])
    up_dimension = int(pack["linears"]["linear_up"]["output_dimension"])
    res_dimension = int(pack["linears"]["linear_res"]["output_dimension"])
    interaction_dimension = int(pack["linears"]["linear_2"]["output_dimension"])
    message_adjoint = np.zeros((num_nodes, message_dimension), dtype=np.float32)
    up_adjoint = np.zeros((num_nodes, up_dimension), dtype=np.float32)
    density_adjoint = np.zeros(num_nodes, dtype=np.float32)
    # The previous-layer adjoint width is the layer_input width (the skip
    # linear's input dimension), matching the stage ABI's tensor.
    previous_width = int(pack["linears"]["skip"]["input_dimension"])
    previous_adjoint = (
        None
        if layer_zero
        else np.full((num_nodes, previous_width), np.float32(777.0), dtype=np.float32)
    )
    messages = _gather_lmajor(
        tensors["messages"],
        pack["linears"]["linear_1"]["input_blocks"],
        num_nodes,
        message_dimension,
    )
    output_adjoints = _gather_lmajor(
        tensors["layer_output_adjoint"],
        pack["product_linear"]["output_blocks"],
        num_nodes,
        output_dimension,
    )
    pre_gate_rows = _gather_lmajor(
        np.ascontiguousarray(pre_gate),
        pack["linears"]["linear_res"]["output_blocks"],
        num_nodes,
        res_dimension,
    )
    interaction_rows = _gather_lmajor(
        np.ascontiguousarray(interaction_output),
        pack["linears"]["linear_2"]["output_blocks"],
        num_nodes,
        interaction_dimension,
    )
    up_rows = (
        _gather_lmajor(
            np.ascontiguousarray(up),
            pack["linears"]["linear_up"]["output_blocks"],
            num_nodes,
            up_dimension,
        )
        if seam_density
        else None
    )
    h0 = None
    if layer_zero:
        # Layer 0's density identity subtracts the reduced residual row, whose
        # values are linear_res(up) of the forward's own table.
        h0 = _h0_tables(pack, tensors, up=up)
    for node in range(num_nodes):
        message_row, node_up_adjoint, density_value, previous_row = _node_reverse(
            pack,
            messages[node],
            np.float32(tensors["node_density"][node]),
            output_adjoints[node],
            None if previous_adjoint is None else previous_adjoint[node],
            layer_zero,
            pre_gate_rows[node],
            interaction_rows[node],
            seam_density=seam_density,
            write_up_adjoint=write_up_adjoint,
            up_row=None if up_rows is None else up_rows[node],
            h0_residual_row=None if h0 is None else h0["residual"][node],
            species=int(tensors["node_species"][node]),
        )
        message_adjoint[node] = message_row
        if node_up_adjoint is not None:
            up_adjoint[node] = node_up_adjoint
        density_adjoint[node] = density_value
        if previous_row is not None:
            previous_adjoint[node] = previous_row
    message_adjoint = _scatter_lmajor(
        message_adjoint, pack["linears"]["linear_1"]["input_blocks"], message_dimension
    )
    up_adjoint = _scatter_lmajor(
        up_adjoint, pack["linears"]["linear_up"]["output_blocks"], up_dimension
    )
    if layer_zero:
        # The device layer-0 reverse now writes up_adjoint for the retained
        # seam; the Host body leaves it at the caller's sentinel, so callers
        # choose which arm they compare against.
        return message_adjoint, up_adjoint, density_adjoint, None
    previous_adjoint = _scatter_lmajor(
        previous_adjoint, pack["linears"]["skip"]["input_blocks"], previous_width
    )
    return message_adjoint, up_adjoint, density_adjoint, previous_adjoint


# --------------------------------------------------------------------------
# Pack extraction and tensor fixtures: the renderer's own packing (Ruling 23)
# with deterministic synthetic values. The packed parameters, product
# coefficients, and node tensors are launch tensors of the stage ABI, so the
# fixtures own them directly; the oracle binding below anchors the model
# identity (Ruling 5).
# --------------------------------------------------------------------------


_NODE_LINEAR_ORDER = ("linear_up", "linear_res", "skip", "linear_1", "linear_2")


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


def _node_layers_of(data, layer):
    """One layer's node-program pack, exactly like the renderer's layout."""
    program = copy.deepcopy(_node_program_render_payload(data, layer)["node_program"])
    # Staged h bodies consume FP64-pre-folded weights with unit descriptor
    # scales.  Synthetic parameters are already valid reduced weights.
    for linear in program["linears"].values():
        for instruction in linear["instructions"]:
            instruction["path_weight"] = 1.0
    for instruction in program["product"]["linear"]["instructions"]:
        instruction["path_weight"] = 1.0
    offset = 0
    linears = {}
    for name in _NODE_LINEAR_ORDER:
        packed = _linear_pack(program["linears"][name], offset)
        offset += packed["parameter_count"]
        linears[name] = packed
    product_linear = _linear_pack(program["product"]["linear"], offset)
    offset += product_linear["parameter_count"]
    from symmetrix.mh1_pipeline_walk import product_tree_payload

    tree = product_tree_payload(data, layer)
    return {
        "linears": linears,
        "product_linear": product_linear,
        "product_tree": tree,
        "product_weights": np.ascontiguousarray(
            np.asarray(tree["weights"], dtype=np.float32).reshape(-1)
        ),
        "layer": int(layer),
        "normalization_offset": offset,
        "parameter_count": offset + 2,
        # The contract's one post-reduction scalar armed only the h1 forward
        # `linear_1`; layer 0 keeps the per-source `(pw*B)` spelling.
        "post_scale": layer != 0,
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


def _lmajor_levels_of(blocks):
    levels = []
    prefix = 0
    for index, block in enumerate(blocks):
        l = int(block["l"])
        if not levels or levels[-1]["l"] != l:
            levels.append(
                {
                    "l": l,
                    "q": 2 * l + 1,
                    "W": 0,
                    "prefix": prefix,
                    "blocks": [],
                }
            )
        level = levels[-1]
        level["W"] += int(block["multiplicity"])
        level["blocks"].append(index)
        prefix += (2 * l + 1) * int(block["multiplicity"])
    return levels


def _lmajor_block_within(levels, blocks, block_index):
    """The block's channel base inside its level row, in l-major order.

    Node-major order is block-major (all of one block's components, then the
    next block) while an l-major level row is channel-major across the level's
    blocks, so a level with several blocks cannot recover this base from the
    block's node-major offset.
    """
    for level in levels:
        within = 0
        for candidate in level["blocks"]:
            if candidate == block_index:
                return level, within
            within += int(blocks[candidate]["multiplicity"])
    raise AssertionError((block_index, blocks))


def _gather_lmajor(values, blocks, num_nodes, dimension):
    """One node-major row per node, gathered from an l-major arena.

    The arena holds one slab per level, so the reviewed address is
    ``N*prefix(l) + (node*(2l+1)+m)*W(l) + within`` (the nodes multiplier is
    part of the slab base, not just the node stride).
    """
    levels = _lmajor_levels_of(blocks)
    rows = np.zeros((num_nodes, dimension), dtype=values.dtype)
    for node in range(num_nodes):
        for block_index, block in enumerate(blocks):
            level, within = _lmajor_block_within(levels, blocks, block_index)
            multiplicity = int(block["multiplicity"])
            for component in range(level["q"]):
                source = (
                    num_nodes * level["prefix"]
                    + (node * level["q"] + component) * level["W"]
                    + within
                )
                target = int(block["offset"]) + component * multiplicity
                rows[node, target : target + multiplicity] = values[
                    source : source + multiplicity
                ]
    return rows


def _scatter_lmajor(rows, blocks, dimension):
    """The l-major arena of node-major rows (the comparison layout).

    The inverse of :func:`_gather_lmajor`: each level's rows start at
    ``num_nodes * prefix``, so a slab's nodes are contiguous inside it.
    """
    levels = _lmajor_levels_of(blocks)
    num_nodes = rows.shape[0]
    values = np.zeros(num_nodes * dimension, dtype=rows.dtype)
    for node in range(num_nodes):
        for block_index, block in enumerate(blocks):
            level, within = _lmajor_block_within(levels, blocks, block_index)
            multiplicity = int(block["multiplicity"])
            for component in range(level["q"]):
                target = (
                    num_nodes * level["prefix"]
                    + (node * level["q"] + component) * level["W"]
                    + within
                )
                source = int(block["offset"]) + component * multiplicity
                values[target : target + multiplicity] = rows[
                    node, source : source + multiplicity
                ]
    return values


def _synthetic_tensors(rng, pack, num_nodes):
    """Deterministic launch tensors for one node-program stage.

    Segments outside the pack's declared ``parameter_count`` belong to
    linears a truncated contract does not own, so they are skipped rather
    than indexing past the parameter array; every in-range segment keeps the
    exact draw order it had before.
    """
    parameters = rng.standard_normal(pack["parameter_count"]).astype(np.float32)

    def fill(offset, count, sample):
        offset = int(offset)
        count = int(count)
        end = min(offset + count, parameters.size)
        if count <= 0 or end <= offset:
            return
        parameters[offset:end] = sample(end - offset)

    for linear in list(pack["linears"].values()) + [pack["product_linear"]]:
        fill(
            linear["weight_offset"],
            linear["weight_count"],
            lambda count: rng.standard_normal(count).astype(np.float32),
        )
        if linear["bias_count"]:
            fill(
                linear["bias_offset"],
                linear["bias_count"],
                lambda count: rng.standard_normal(count).astype(np.float32),
            )
        fill(
            linear["mask_offset"],
            linear["mask_count"],
            lambda count: np.ones(count, dtype=np.float32),
        )
    normalization = int(pack["normalization_offset"])
    if normalization + 1 < parameters.size:
        # The arena's closing pair: the model's alpha and the M2.4 fold's
        # derived density_scale = beta/alpha, which every normalization reads
        # as `1 + density_scale*density`. The drawn linear_1 weights are the
        # model's raw weights and are folded here by alpha, in FP64 like the
        # reducer, so the arena is exactly the fold of one raw model. Both
        # scalars are nonzero, so the density adjoint arm is live.
        alpha = np.float32(rng.uniform(0.8, 1.2))
        beta = np.float32(rng.uniform(0.8, 1.2))
        parameters[normalization] = alpha
        parameters[normalization + 1] = np.float32(np.float64(beta) / np.float64(alpha))
        linear_1 = pack["linears"]["linear_1"]
        start = int(linear_1["weight_offset"])
        end = start + int(linear_1["weight_count"])
        parameters[start:end] = (
            parameters[start:end].astype(np.float64) / np.float64(alpha)
        ).astype(np.float32)
    skip_dimension = int(pack["linears"]["skip"]["input_dimension"])
    message_dimension = int(pack["linears"]["linear_1"]["input_dimension"])
    output_dimension = int(pack["product"]["output_dimension"])
    term_count = len(pack["product"]["terms"])
    # M2.2: the layer-1 up interlude adds the exported `H1_bias[T][C_l0]` row.
    # These fixtures give every node its own species row (an identity export
    # map), exactly like `_h0_tables`, so the row can carry what the composed
    # bias contributes per node.
    up_bias_width = _h0_l0_extent(pack, "linear_up")
    # The fixtures give every node its own exported species row (an identity
    # model_indices map), which the per-node h0 tables and the reverse seam
    # assume. The reduced model ships fewer tree rows than the fixture has
    # nodes, so tile the tree's species axis to the node count; `product_
    # species` then equals `num_nodes` and every node indexes a valid row.
    tree = copy.deepcopy(pack["product_tree"])
    weights = np.asarray(tree["weights"], dtype=np.float32)
    if weights.shape[0] < num_nodes:
        repeats = -(-num_nodes // weights.shape[0])
        weights = np.tile(weights, (repeats,) + (1,) * (weights.ndim - 1))[:num_nodes]
        tree["weights"] = weights
        pack["product_tree"] = tree
        pack["product_weights"] = np.ascontiguousarray(weights.reshape(-1))
    return {
        "num_nodes": num_nodes,
        "node_species": np.arange(num_nodes, dtype=np.int32),
        "h1_bias": rng.standard_normal((num_nodes, up_bias_width)).astype(np.float32),
        "parameters": parameters,
        "product_parameters": rng.standard_normal(
            term_count * int(pack["product"]["channels"])
        ).astype(np.float32),
        "layer_input": rng.standard_normal(num_nodes * skip_dimension).astype(
            np.float32
        ),
        "messages": rng.standard_normal(num_nodes * message_dimension).astype(
            np.float32
        ),
        "node_density": rng.standard_normal(num_nodes).astype(np.float32),
        "layer_output_adjoint": rng.standard_normal(
            num_nodes * output_dimension
        ).astype(np.float32),
    }


_POINTER_TYPES = {
    np.dtype(np.int32): ctypes.POINTER(ctypes.c_int32),
    np.dtype(np.float32): ctypes.POINTER(ctypes.c_float),
}


def _pointer(values, ctype=ctypes.POINTER(ctypes.c_float)):
    pointee = getattr(ctype, "_type_", None)
    if isinstance(pointee, type):
        width = np.asarray(values).dtype.itemsize
        assert width == ctypes.sizeof(pointee), (
            "test_mh1_node_program_stage_parity.py _pointer: dtype width "
            f"{width} != ctypes width {ctypes.sizeof(pointee)}"
        )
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


def _abi_pointer(values):
    """One launch tensor as the ABI struct field takes it.

    The FP32 header declares its arenas as `const float*` and the FP64 header
    widens the same fields to `const void*`; the struct layout is one pointer
    either way, so the launch pointer is spelled as the FP32 pointer type and
    the artifact reads through its own Scalar. The dtype is still checked, so a
    float32 artifact can never be handed a float64 buffer.
    """
    array = np.ascontiguousarray(values)
    assert array.dtype in (np.dtype(np.float32), np.dtype(np.float64)), array.dtype
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), array


def _run_up_interlude(record, pack, tensors, dtype=np.float32):
    """Produce the sole-owner ``up`` input with the artifact's interlude.

    M2.2: the exported interlude is ``H1_weights @ layer_input +
    H1_bias[species]`` (the packed ``linear_up`` slot already carries the
    composed weights), so the launch takes the bias table and the exported
    species rows before the output arena.
    """
    num_nodes = int(tensors["num_nodes"])
    up_dimension = int(pack["linears"]["linear_up"]["output_dimension"])
    up = np.full(num_nodes * up_dimension, 777.0, dtype=dtype)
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
    layer_input, keep_input = _abi_pointer(tensors["layer_input"])
    parameters, keep_parameters = _abi_pointer(tensors["parameters"])
    h1_bias, keep_bias = _abi_pointer(tensors["h1_bias"])
    species = np.ascontiguousarray(tensors["node_species"], dtype=np.int32)
    up_pointer, keep_up = _abi_pointer(up)
    entry(
        layer_input,
        parameters,
        h1_bias,
        species.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        up_pointer,
        ctypes.c_int32(num_nodes),
    )
    return up, (keep_input, keep_parameters, keep_bias, species, keep_up)


def _run_forward_stage(record, pack, tensors, dtype=np.float32, up=None):
    """Launch one compiled forward stage over interlude-produced ``up``.

    Returns (up, layer_output, pre_gate, interaction_output, keeps). Passing
    ``up`` exercises the stage's read-only input ownership directly. Layer 0
    has no up interlude: its up, residual, and skip rows come from the M2.1
    reduced tables (here, one row per node).
    """
    num_nodes = int(tensors["num_nodes"])
    output_dimension = int(pack["product"]["output_dimension"])
    res_dimension = int(pack["linears"]["linear_res"]["output_dimension"])
    interaction_dimension = int(pack["linears"]["linear_2"]["output_dimension"])
    layer = int(get_stage_spec(record["stage"]).layer)
    h0 = _h0_tables(pack, tensors, dtype=dtype, up=up) if layer == 0 else None
    if up is None:
        if h0 is not None:
            up = h0["up"]
            interlude_keeps = ()
        else:
            up, interlude_keeps = _run_up_interlude(record, pack, tensors, dtype)
    else:
        interlude_keeps = ()
    layer_output = np.full(num_nodes * output_dimension, 777.0, dtype=dtype)
    pre_gate = np.full(num_nodes * res_dimension, 777.0, dtype=dtype)
    interaction_output = np.full(num_nodes * interaction_dimension, 777.0, dtype=dtype)
    gated = np.full(
        num_nodes * int(pack["gate"]["output_dimension"]), 777.0, dtype=dtype
    )
    if h0 is not None:
        skip_block = _h0_skip_arena(pack, h0, num_nodes, output_dimension, dtype=dtype)
    else:
        skip_block = np.full(num_nodes * output_dimension, 777.0, dtype=dtype)
    contracted = np.full(
        num_nodes * int(pack["product_linear"]["input_dimension"]),
        777.0,
        dtype=dtype,
    )
    # Layer 1's register-resident gate reads `linear_res`' whole-node product
    # from its own row; layer 0's residual is the reduced table.
    residual_output = np.full(num_nodes * res_dimension, 777.0, dtype=dtype)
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
        ("product_weights", np.ascontiguousarray(pack["product_weights"], dtype=dtype)),
    ):
        pointer, keep = _abi_pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    args.product_num_m = int(pack["product_tree"]["num_m"])
    args.product_channels = int(pack["product_tree"]["channels"])
    args.product_species = len(pack["product_tree"]["weights"])
    species = np.ascontiguousarray(tensors["node_species"], dtype=np.int32)
    args.node_species = species.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    keeps.append(species)
    if h0 is not None:
        pointer, keep = _abi_pointer(
            np.ascontiguousarray(h0["residual"], dtype=dtype).reshape(-1)
        )
        args.h0_residual = pointer
        args.h0_residual_width = int(h0["residual_width"])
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
        pointer, keep = _abi_pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    entry_stage = (
        "h0_forward_unfactored" if record["stage"] == "h0_forward" else record["stage"]
    )
    entry = getattr(_library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [ctypes.POINTER(_NodeProgramForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    return (
        up,
        layer_output,
        pre_gate,
        interaction_output,
        interlude_keeps + tuple(keeps),
    )


def _float64_tensors(tensors):
    """The same launch tensors in the FP64 artifact's Scalar width."""
    return {
        key: (
            np.ascontiguousarray(value, dtype=np.float64)
            if isinstance(value, np.ndarray) and value.dtype.kind == "f"
            else value
        )
        for key, value in tensors.items()
    }


def _run_float64_forward_stage(record, pack, tensors):
    return _run_forward_stage(record, pack, _float64_tensors(tensors), dtype=np.float64)


def _run_reverse_stage(
    record,
    pack,
    tensors,
    up,
    retained_pre_gate,
    retained_interaction_output,
    dtype=np.float32,
    previous_seed=777.0,
    capture=None,
):
    """Launch one compiled reverse stage.

    The seed adjoint and the forward-retained `pre_gate` /
    `interaction_output` seam come from the caller; the adjoint outputs are
    fresh, and `previous_layer_adjoint` starts at a sentinel so the declared
    zero-then-accumulate overwrite is observable (layer 1). The full-stage
    adjoint arenas (`pre_gate_adjoint`, `gated_adjoint`,
    `interaction_adjoint`, `contracted_adjoint`, `up_input_adjoint`) are the
    Host schedule's phase state, so every one of them arrives at a sentinel
    the helpers must overwrite before reading it.
    """
    num_nodes = int(tensors["num_nodes"])
    # The previous-layer adjoint is the adjoint wrt this layer's input — the
    # previous layer's output — so its width is the skip linear's input
    # dimension (the layer_input width), not this layer's output width.
    previous_width = int(pack["linears"]["skip"]["input_dimension"])
    message_dimension = int(pack["linears"]["linear_1"]["input_dimension"])
    up_dimension = int(pack["linears"]["linear_up"]["output_dimension"])
    res_dimension = int(pack["linears"]["linear_res"]["output_dimension"])
    gated_dimension = int(pack["gate"]["output_dimension"])
    interaction_dimension = int(pack["linears"]["linear_2"]["output_dimension"])
    output_dimension = int(pack["product"]["output_dimension"])
    layer = int(get_stage_spec(record["stage"]).layer)
    previous = np.full(num_nodes * previous_width, previous_seed, dtype=dtype)
    message_adjoint = np.full(num_nodes * message_dimension, 777.0, dtype=dtype)
    up_adjoint = np.full(num_nodes * up_dimension, 777.0, dtype=dtype)
    density_adjoint = np.full(num_nodes, 777.0, dtype=dtype)
    pre_gate_adjoint = np.full(num_nodes * res_dimension, 777.0, dtype=dtype)
    gated_adjoint = np.full(num_nodes * gated_dimension, 777.0, dtype=dtype)
    interaction_adjoint = np.full(num_nodes * interaction_dimension, 777.0, dtype=dtype)
    contracted_adjoint = np.full(num_nodes * output_dimension, 777.0, dtype=dtype)
    up_input_adjoint = np.full(num_nodes * previous_width, 777.0, dtype=dtype)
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
        ("product_weights", np.asarray(pack["product_weights"], dtype=dtype)),
        ("retained_pre_gate", retained_pre_gate),
        ("retained_interaction_output", retained_interaction_output),
    ):
        pointer, keep = _abi_pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    species = np.ascontiguousarray(tensors["node_species"], dtype=np.int32)
    args.node_species = species.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    keeps.append(species)
    if layer == 0:
        h0 = _h0_tables(pack, tensors, dtype=dtype, up=up)
        pointer, keep = _abi_pointer(
            np.ascontiguousarray(h0["residual"], dtype=dtype).reshape(-1)
        )
        args.h0_residual = pointer
        args.h0_residual_width = int(h0["residual_width"])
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
        pointer, keep = _abi_pointer(values)
        setattr(args, field, pointer)
        keeps.append(keep)
    entry_stage = (
        "h0_reverse_unfactored" if record["stage"] == "h0_reverse" else record["stage"]
    )
    entry = getattr(_library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [ctypes.POINTER(_NodeProgramReverseArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    if capture is not None:
        capture["interaction_adjoint"] = interaction_adjoint.copy()
    return message_adjoint, up_adjoint, density_adjoint, previous, tuple(keeps)


def _run_float64_reverse_stage(
    record, pack, tensors, up, retained_pre_gate, retained_interaction_output
):
    return _run_reverse_stage(
        record,
        pack,
        _float64_tensors(tensors),
        up,
        retained_pre_gate,
        retained_interaction_output,
        dtype=np.float64,
    )


def _run_device_up_interlude(record, pack, tensors, *, precision="float32"):
    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk

    dtype = np.dtype(precision)
    num_nodes = int(tensors["num_nodes"])
    up_width = int(pack["linears"]["linear_up"]["output_dimension"])
    walker = Mh1DeviceWalk({record["stage"]: record}, precision=precision)
    try:
        layer_input = walker._alloc(
            np.ascontiguousarray(tensors["layer_input"], dtype=dtype)
        )
        parameters = walker._alloc(
            np.ascontiguousarray(tensors["parameters"], dtype=dtype)
        )
        up = walker._alloc(np.full(num_nodes * up_width, 777, dtype=dtype))
        h1_bias = walker._alloc(np.ascontiguousarray(tensors["h1_bias"], dtype=dtype))
        species = walker._alloc(
            np.ascontiguousarray(tensors["node_species"], dtype=np.int32)
        )
        walker._launch_up_interlude(
            record, layer_input, parameters, h1_bias, species, up, num_nodes
        )
        walker._sync()
        return walker._copy_out(up, np.empty(num_nodes * up_width, dtype=dtype))
    finally:
        walker.close()


def _run_device_forward_pair(record, stage, pack, tensors, *, precision="float32"):
    """Run forward phases and the test-only monolith on identical inputs."""
    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk, _NODE_PROGRAM_THREADS

    dtype = np.dtype(precision)
    num_nodes = int(tensors["num_nodes"])
    up_width = int(pack["linears"]["linear_up"]["output_dimension"])
    res_width = int(pack["linears"]["linear_res"]["output_dimension"])
    gated_width = int(pack["gate"]["output_dimension"])
    interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
    output_width = int(pack["product"]["output_dimension"])
    walker = Mh1DeviceWalk({stage: record}, precision=precision)
    try:
        layer = int(get_stage_spec(stage).layer)
        h0 = _h0_tables(pack, tensors, dtype=dtype) if layer == 0 else None
        read_only = {
            "layer_input": tensors["layer_input"],
            "messages": tensors["messages"],
            "node_density": tensors["node_density"],
            "parameters": tensors["parameters"],
            "product_parameters": tensors["product_parameters"],
        }
        read_ptrs = {
            name: walker._alloc(np.ascontiguousarray(values, dtype=dtype))
            for name, values in read_only.items()
        }
        # The fixture binds the tiled native tree directly (the host reference
        # uses the same arrays), so the device args carry its weights, plan
        # shape, and the identity per-node species map from `tensors`.
        tree = pack["product_tree"]
        node_species_host = np.ascontiguousarray(
            np.asarray(tensors["node_species"], dtype=np.int32)
        )
        read_ptrs["product_weights"] = walker._alloc(
            np.ascontiguousarray(pack["product_weights"], dtype=dtype)
        )
        read_ptrs["product_num_m"] = int(tree["num_m"])
        read_ptrs["product_channels"] = int(tree["channels"])
        read_ptrs["product_species"] = len(tree["weights"])
        if h0 is not None:
            up_host = np.ascontiguousarray(h0["up"], dtype=dtype)
            up_ptr = walker._alloc(up_host)
            walker._sync()
            original_up = walker._copy_out(up_ptr, np.empty_like(up_host))
            read_ptrs["node_species"] = walker._alloc(node_species_host)
            read_ptrs["h0_residual"] = walker._alloc(
                np.ascontiguousarray(h0["residual"], dtype=dtype).reshape(-1)
            )
            read_ptrs["h0_residual_width"] = int(h0["residual_width"])
        else:
            up_ptr = walker._alloc(np.full(num_nodes * up_width, 777, dtype=dtype))
            bias_ptr = walker._alloc(
                np.ascontiguousarray(tensors["h1_bias"], dtype=dtype)
            )
            species_ptr = walker._alloc(node_species_host)
            read_ptrs["node_species"] = species_ptr
            walker._launch_up_interlude(
                record,
                read_ptrs["layer_input"],
                read_ptrs["parameters"],
                bias_ptr,
                species_ptr,
                up_ptr,
                num_nodes,
            )
            walker._sync()
            original_up = walker._copy_out(
                up_ptr, np.empty(num_nodes * up_width, dtype=dtype)
            )

        def invoke(phased):
            if h0 is not None:
                # Same l-major arena as the host fixture: the epilogue adds
                # skip through the product output's levels, not flat rows.
                skip_block = _h0_skip_arena(
                    pack, h0, num_nodes, output_width, dtype=dtype
                )
            else:
                skip_block = np.full(num_nodes * output_width, 777, dtype=dtype)
            arrays = {
                "pre_gate": np.full(num_nodes * res_width, 777, dtype=dtype),
                "interaction_output": np.full(
                    num_nodes * interaction_width, 777, dtype=dtype
                ),
                "layer_output": np.full(num_nodes * output_width, 777, dtype=dtype),
                "gated": np.full(num_nodes * gated_width, 777, dtype=dtype),
                "skip_block": skip_block,
                "contracted": np.full(num_nodes * output_width, 777, dtype=dtype),
                # Layer 1's register gate reads `linear_res`' whole-node
                # product from its own row; layer 0's residual is the reduced
                # table and binds nothing.
                "residual_output": (
                    np.full(num_nodes * res_width, 777, dtype=dtype)
                    if stage != "h0_forward"
                    else None
                ),
            }
            pointers = dict(read_ptrs)
            pointers.update(
                {name: walker._alloc(values) for name, values in arrays.items()}
            )
            pointers["up"] = up_ptr
            if phased:
                walker._node_program_forward(record, num_nodes, pointers)
            else:
                args = walker._node_program_forward_args(record, num_nodes, pointers)
                entry_stage = (
                    "h0_forward_unfactored" if stage == "h0_forward" else stage
                )
                walker._launch(
                    walker._function(record, f"symmetrix_mh1_{entry_stage}".encode()),
                    walker._params(walker._struct_buffer(args)),
                    num_nodes,
                    threads=_NODE_PROGRAM_THREADS,
                )
            walker._sync()
            result = {
                name: walker._copy_out(pointers[name], values)
                for name, values in arrays.items()
                if name
                in ("pre_gate", "interaction_output", "layer_output", "skip_block")
            }
            result["up"] = walker._copy_out(up_ptr, np.empty_like(original_up))
            return result

        return original_up, invoke(True), invoke(False)
    finally:
        walker.close()


def _reverse_device_pointers(
    walker,
    record,
    stage,
    pack,
    tensors,
    up,
    retained_pre_gate,
    retained_interaction_output,
    *,
    precision="float32",
):
    """Allocate one reverse launch's arenas; return (pointers, host arrays).

    Every call allocates fresh device buffers, so the phased and monolithic
    invocations of ``_run_device_reverse_pair`` never share mutated state.
    The returned host arrays are the copy-out templates.
    """
    from symmetrix.mh1_pipeline_walk import (
        density_path_value_count,
        reverse_panel_parameters,
    )

    dtype = np.dtype(precision)
    num_nodes = int(tensors["num_nodes"])
    previous_width = int(pack["linears"]["skip"]["input_dimension"])
    message_width = int(pack["linears"]["linear_1"]["input_dimension"])
    up_width = int(pack["linears"]["linear_up"]["output_dimension"])
    res_width = int(pack["linears"]["linear_res"]["output_dimension"])
    gated_width = int(pack["gate"]["output_dimension"])
    interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
    output_width = int(pack["product"]["output_dimension"])
    density_path_width = density_path_value_count(pack)
    parameters = np.asarray(tensors["parameters"], dtype=dtype)
    panels = reverse_panel_parameters(pack, parameters, dtype=dtype)
    read_only = {
        "up": up,
        "messages": tensors["messages"],
        "node_density": tensors["node_density"],
        "layer_output_adjoint": tensors["layer_output_adjoint"],
        "parameters": parameters,
        "product_parameters": tensors["product_parameters"],
        "product_weights": np.asarray(pack["product_weights"], dtype=dtype),
        "retained_pre_gate": retained_pre_gate,
        "retained_interaction_output": retained_interaction_output,
    }
    pointers = {
        name: walker._alloc(np.ascontiguousarray(values, dtype=dtype))
        for name, values in read_only.items()
    }
    pointers["node_species"] = walker._alloc(
        np.ascontiguousarray(tensors["node_species"], dtype=np.int32)
    )
    arrays = {
        "previous": np.full(num_nodes * previous_width, 777, dtype=dtype),
        "message_adjoint": np.full(num_nodes * message_width, 777, dtype=dtype),
        "up_adjoint": np.full(num_nodes * up_width, 777, dtype=dtype),
        "density_adjoint": np.full(num_nodes, 777, dtype=dtype),
        "pre_gate_row": np.zeros(num_nodes * res_width, dtype=dtype),
        "gated": np.zeros(num_nodes * gated_width, dtype=dtype),
        "interaction_row": np.zeros(num_nodes * interaction_width, dtype=dtype),
        "pre_gate_adjoint": np.zeros(num_nodes * res_width, dtype=dtype),
        "gated_adjoint": np.zeros(num_nodes * gated_width, dtype=dtype),
        "interaction_adjoint": np.zeros(num_nodes * interaction_width, dtype=dtype),
        "contracted_adjoint": np.zeros(num_nodes * output_width, dtype=dtype),
        "up_input_adjoint": np.zeros(num_nodes * previous_width, dtype=dtype),
        "density_path_values": np.full(
            num_nodes * density_path_width, 313, dtype=dtype
        ),
    }
    pointers.update({name: walker._alloc(values) for name, values in arrays.items()})
    pointers["prepared_reverse_weights"] = walker._alloc(panels)
    pointers["prepared_reverse_weights_count"] = panels.size
    if int(get_stage_spec(stage).layer) == 0:
        h0 = _h0_tables(pack, tensors, dtype=dtype, up=up)
        pointers["h0_residual"] = walker._alloc(
            np.ascontiguousarray(h0["residual"], dtype=dtype).reshape(-1)
        )
        pointers["h0_residual_width"] = int(h0["residual_width"])
    return pointers, arrays


def _run_device_reverse_pair(
    record,
    stage,
    pack,
    tensors,
    up,
    retained_pre_gate,
    retained_interaction_output,
    *,
    precision="float32",
):
    """Run the phase sequence and declared monolithic entry on equal inputs."""
    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk, _NODE_PROGRAM_THREADS

    num_nodes = int(tensors["num_nodes"])
    walker = Mh1DeviceWalk({stage: record}, precision=precision)
    try:

        def invoke(phased):
            pointers, arrays = _reverse_device_pointers(
                walker,
                record,
                stage,
                pack,
                tensors,
                up,
                retained_pre_gate,
                retained_interaction_output,
                precision=precision,
            )
            if phased:
                walker._node_program_reverse(record, num_nodes, pointers)
            else:
                args = walker._node_program_reverse_args(record, num_nodes, pointers)
                entry_stage = (
                    "h0_reverse_unfactored" if stage == "h0_reverse" else stage
                )
                walker._launch(
                    walker._function(record, f"symmetrix_mh1_{entry_stage}".encode()),
                    walker._params(walker._struct_buffer(args)),
                    num_nodes,
                    threads=_NODE_PROGRAM_THREADS,
                )
            walker._sync()
            return {
                name: walker._copy_out(pointers[name], values)
                for name, values in arrays.items()
                if name
                in (
                    "previous",
                    "message_adjoint",
                    "up_adjoint",
                    "density_adjoint",
                    "density_path_values",
                    "interaction_adjoint",
                    "contracted_adjoint",
                )
            }

        return invoke(True), invoke(False)
    finally:
        walker.close()


# --------------------------------------------------------------------------
# Qualified-model fixtures: the oracle binding (Ruling 5) and the host stage
# artifacts built for the same model.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qualified_model(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-node-program-parity")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


@pytest.fixture(scope="module")
def oracle_binding(qualified_model):
    """Bind the fixtures to the oracle run (Ruling 5).

    The whole-module MH1 evaluator is run twice on the Task-2 graph; its
    ``node_energies`` digest must equal the token the Task-2 suite recorded -
    energies are bit-stable, so the whole-module path these stage fixtures
    are bound against is pinned before any stage span is compared.
    """
    _mace()
    if _native()._backend_build_info()["backend"] == "hip":
        # HIP stage parity is against the independent NumPy references below.
        # This generalized model's whole-module stability fixture is not a
        # qualified HIP route, and its digest is not consumed by any assertion.
        return {"energies_digest": ""}
    from test_mh1 import _mh1_sparse_multiblock_graph

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, path = qualified_model

    def evaluate(evaluator, graph):
        evaluator.compute_node_energies_forces(*graph)
        return sha256(
            np.array(evaluator.node_energies, copy=True).tobytes()
        ).hexdigest()

    task_two_graph = _mh1_sparse_multiblock_graph(1024, 512)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    first = evaluate(evaluator, task_two_graph)
    second = evaluate(evaluator, task_two_graph)
    assert first == second, "evaluator energies must be bit-stable (Ruling 5)"

    del evaluator
    return {"energies_digest": first}


@pytest.fixture(scope="module")
def host_jit_ieee():
    previous = os.environ.get("SYMMETRIX_JIT_HOST_FP_MODE")
    os.environ["SYMMETRIX_JIT_HOST_FP_MODE"] = "ieee"
    try:
        yield "ieee"
    finally:
        if previous is None:
            os.environ.pop("SYMMETRIX_JIT_HOST_FP_MODE", None)
        else:
            os.environ["SYMMETRIX_JIT_HOST_FP_MODE"] = previous


@pytest.fixture(scope="module")
def stage_records(qualified_model, host_jit_ieee, tmp_path_factory):
    data, _ = qualified_model
    cache_root = tmp_path_factory.mktemp("mh1-node-program-stage-cache")
    cache_root.chmod(0o700)
    return {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in NODE_PROGRAM_STAGES
    }


@pytest.fixture(scope="module")
def node_program_setup(qualified_model, oracle_binding, stage_records):
    data, _ = qualified_model
    return {
        "records": stage_records,
        "packs": [_node_layers_of(data, layer) for layer in (0, 1)],
        "data": data,
    }


@pytest.fixture(scope="module")
def device_node_records(qualified_model, tmp_path_factory):
    _mace()
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device node-program execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    from test_mh1 import _mh1_sparse_multiblock_graph

    data, path = qualified_model
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    try:
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(1024, 512))
        from mh1_stage_set_utils import device_stage_target

        staged_target = device_stage_target()

        cache_root = tmp_path_factory.mktemp("mh1-node-device-cache")
        return {
            stage: prepare_mh1_pipeline_stage_artifact(
                data,
                stage,
                target=staged_target,
                cache_root=str(cache_root),
                evaluator=evaluator,
            )
            for stage in NODE_PROGRAM_STAGES
        }
    finally:
        del evaluator


@pytest.fixture(scope="module")
def device_float64_forward_records(qualified_model, tmp_path_factory):
    _mace()
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device FP64 forward execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    from test_mh1 import _mh1_sparse_multiblock_graph

    data, path = qualified_model
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    try:
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(1024, 512))
        cache_root = tmp_path_factory.mktemp("mh1-node-forward-fp64-device-cache")
        return {
            stage: prepare_mh1_pipeline_stage_artifact(
                data,
                stage,
                target="sm_120",
                cache_root=str(cache_root),
                evaluator=evaluator,
                precision="float64",
            )
            for stage in ("h0_forward", "h1_forward")
        }
    finally:
        del evaluator


def _stage_case(setup, stage, seed, num_nodes=6):
    layer = int(get_stage_spec(stage).layer)
    assert stage.startswith(f"h{layer}_")
    pack = dict(setup["packs"][layer])
    rng = np.random.default_rng(seed)
    tensors = _synthetic_tensors(rng, pack, num_nodes=num_nodes)
    # The reference helpers read the launch arrays off the pack; the runners
    # pass them from the tensors dict.
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    # The tree's species axis must cover every fixture node: `node_species` is
    # the identity map 0..num_nodes-1 (the per-node h0 tables assume it), while
    # the reduced model ships fewer species rows. Tile the rows so the forward
    # tree indexes a valid, identical row per node; the reverse tables keep the
    # identity mapping they were built with.
    tree = copy.deepcopy(pack["product_tree"])
    weights = np.asarray(tree["weights"], dtype=np.float32)
    if weights.shape[0] < num_nodes:
        repeats = -(-num_nodes // weights.shape[0])
        weights = np.tile(weights, (repeats,) + (1,) * (weights.ndim - 1))[:num_nodes]
        tree["weights"] = weights
        pack["product_tree"] = tree
        pack["product_weights"] = np.ascontiguousarray(weights.reshape(-1))
        # Direct `_node_layers_of` callers keep the modulo species (the
        # reduced tree has fewer rows than the fixture has nodes); the
        # stage-case packs above expand the rows, so every node gets its own
        # identity row and the h0 tables/reverse reference stay per-node.
        tensors["node_species"] = np.arange(num_nodes, dtype=np.int32)
    return pack, tensors


def _assert_bit_identical(actual, expected, label):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.tobytes() == expected.tobytes(), (
        f"{label} is not bit-identical to the reference: "
        f"{int(np.count_nonzero(actual != expected))} of {actual.size} "
        f"elements differ, max |delta| = "
        f"{float(np.max(np.abs(actual - expected), initial=0.0))}"
    )


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_forward_product_output_is_bitwise_to_the_raw_tree_reference(
    node_program_setup, stage
):
    """The emitted `tree_eval` is bitwise to the Task 0 raw-tree reference."""

    pack, tensors = _stage_case(node_program_setup, stage, 41, 7)
    _up, layer_output, _pre_gate, _interaction, _keeps = _run_forward_stage(
        node_program_setup["records"][stage], pack, tensors
    )
    expected = _reference_forward(pack, tensors)
    _assert_bit_identical(
        np.asarray(layer_output, dtype=np.float32).view(np.uint32),
        np.asarray(expected[1], dtype=np.float32).view(np.uint32),
        f"{stage} tree product",
    )


def test_zero_input_forward_tree_is_positive_zero_at_m0_entry13(
    host_jit_ieee, tmp_path
):
    """All-zero product input stays +0 where first-term init gave -0.

    M0 basis entry 13 is the first term for output components 1-3 and reads a
    mixed-sign weight row; the native M0 row 13 has 23 exact zeros and both
    signs. Upstream `tree_eval` zeroes `out` before accumulating, so an
    all-zero basis sum is +0, not the first term's signed zero.
    """

    _mace()
    from test_mh1 import _make_generalized_mh1

    # l_max=3 gives the real M0 plan (29 basis entries); the 8-channel width
    # keeps the stage-compile cost down.
    _, data = _make_generalized_mh1((8, 4, 8, 3, [7, 9]))
    cache_root = tmp_path / "zero-input-tree-cache"
    cache_root.mkdir(mode=0o700)
    record = prepare_mh1_pipeline_stage_artifact(
        data, "h0_forward", target="host", cache_root=str(cache_root)
    )
    setup = {
        "records": {"h0_forward": record},
        "packs": [_node_layers_of(data, 0)],
        "data": data,
    }
    pack, tensors = _stage_case(setup, "h0_forward", 59, 1)
    tree = pack["product_tree"]
    basis = [tuple(int(value) for value in entry) for entry in tree["basis"]]
    assert basis[13] == (1, 1, 3), basis[13]
    assert all(entry[0] == 0 for entry in basis[:13]), basis[:13]
    native = np.load(Path(__file__).with_name("data") / "mh1_product_tree_native.npz")[
        "M0"
    ][13]
    assert int(np.count_nonzero(native == 0)) == 23
    assert np.any(native < 0) and np.any(native > 0)

    # Zero linear_2's path weights (there is no bias) so the product phase
    # reads a zero gated-feature row. Its zero sign depends on the GEMM order,
    # so learn the row first and then align the three output-1 weights to it.
    linear_2 = pack["linears"]["linear_2"]
    parameters = np.array(tensors["parameters"], dtype=np.float32, copy=True)
    start = int(linear_2["weight_offset"])
    parameters[start : start + int(linear_2["weight_count"])] = np.float32(0.0)
    assert int(linear_2["bias_count"]) == 0
    tensors = dict(tensors)
    tensors["parameters"] = parameters
    weights_shape = (
        len(tree["weights"]),
        int(tree["num_m"]),
        int(tree["channels"]),
    )
    weights = np.zeros(weights_shape, dtype=np.float32)
    pack["product_weights"] = np.ascontiguousarray(weights.reshape(-1))
    _up, _layer_output, _pre_gate, interaction, _keeps = _run_forward_stage(
        record, pack, tensors
    )
    assert not np.any(interaction), "the product input must be an exact zero row"

    num_nodes = int(tensors["num_nodes"])
    assert num_nodes == 1
    interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
    species = np.asarray(tensors["node_species"], dtype=np.int32)
    row = _gather_lmajor(
        interaction,
        pack["linears"]["linear_2"]["output_blocks"],
        num_nodes,
        interaction_width,
    )[0]

    def _zero_row_values():
        """The plan's `values` for this zero row, per channel."""

        values = np.zeros(
            (int(tree["channels"]), int(tree["num_values"])), dtype=np.float32
        )
        for channel in range(values.shape[0]):
            for index in range(int(tree["input_components"])):
                values[channel, index] = np.float32(
                    row[int(pack["product"]["angular_layout"][index]) + channel]
                )
        for (destination, left, right), coefficient in zip(
            tree["products"], tree["coefficients"], strict=True
        ):
            values[:, int(destination)] = np.float32(
                values[:, int(destination)]
                + np.float32(
                    np.float32(np.float32(coefficient) * values[:, int(left)])
                    * values[:, int(right)]
                )
            )
        return values

    values = _zero_row_values()
    # Every basis entry contributing to M0 output 1 (entry 13 is the first)
    # gets the sign that makes its contribution a negative zero. All of them
    # then sum to -0 under a first-term initialization, while the
    # zero-initialized sum is +0.
    for entry, (output_start, value_slot, _width) in enumerate(basis):
        if output_start != 1:
            continue
        weights[:, entry, :] = np.where(
            np.signbit(values[:, value_slot]),
            np.float32(1.0),
            np.float32(-1.0),
        )
    pack["product_weights"] = np.ascontiguousarray(weights.reshape(-1))
    first = weights[int(species[0]), 13, :] * values[:, basis[13][1]]
    assert np.all(np.signbit(first)), "the first contribution must be -0"

    _up, layer_output, _pre_gate, _interaction, _keeps = _run_forward_stage(
        record, pack, tensors
    )
    expected = _product_tree_forward(
        pack["product"],
        tree,
        pack["product_weights"],
        int(species[0]),
        row,
    )
    assert not np.signbit(expected).any(), "the zero-initialized sum is +0"
    _assert_bit_identical(
        np.asarray(layer_output, dtype=np.float32).view(np.uint32),
        np.asarray(expected, dtype=np.float32).view(np.uint32),
        "h0_forward zero-input M0 basis entry 13",
    )


@pytest.mark.parametrize("num_nodes", [7, 13])
@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_device_forward_matches_reference_and_monolithic_entry(
    node_program_setup, device_node_records, stage, num_nodes
):
    """Phased GEMMs preserve up ownership, output coverage, and row tails."""
    pack, tensors = _stage_case(node_program_setup, stage, 116, num_nodes)
    interlude_up, phased, monolithic = _run_device_forward_pair(
        device_node_records[stage], stage, pack, tensors
    )
    expected = _reference_forward(pack, tensors)
    _assert_close(interlude_up, expected[0], f"{stage} interlude up", 2.0e-4)
    for name, wanted in zip(
        ("up", "layer_output", "pre_gate", "interaction_output"), expected, strict=True
    ):
        _assert_close(phased[name], wanted, f"{stage} phased {name}", 2.0e-4)
        _assert_close(
            phased[name], monolithic[name], f"{stage} phase/monolithic {name}", 2.0e-4
        )
        _assert_bit_identical(
            phased["up"], interlude_up, f"{stage} phased up ownership"
        )
        _assert_bit_identical(
            monolithic["up"], interlude_up, f"{stage} monolithic up ownership"
        )


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_device_forward_product_output_is_bitwise_to_the_raw_tree_reference(
    device_node_records, node_program_setup, stage
):
    """The device `tree_eval` is bitwise to the NumPy mirror of the same plan.

    The mirror is self-consistent with the emitter; the independent evidence
    is the Task 0 addendum (MH0 file order == register tree == literal
    upstream port) plus the lockstep/end-to-end checks.
    """

    pack, tensors = _stage_case(node_program_setup, stage, 43, 11)
    _interlude_up, phased, _monolithic = _run_device_forward_pair(
        device_node_records[stage], stage, pack, tensors
    )
    # The device forward's GEMM phases are not bitwise to NumPy (cuBLAS
    # accumulates in its own order), so an end-to-end comparison can never be
    # raw-uint32 equal. The raw product contract is about the product phase:
    # feed the device's own interaction_output into the same raw-tree mirror
    # the host capture uses, and compare the emitted tree bitwise. The
    # adjacent close-tolerance test covers the full chain.
    num_nodes = int(tensors["num_nodes"])
    interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
    output_width = int(pack["product"]["output_dimension"])
    species = np.asarray(tensors["node_species"], dtype=np.int32)
    interaction_rows = _gather_lmajor(
        np.asarray(phased["interaction_output"], dtype=np.float32),
        pack["linears"]["linear_2"]["output_blocks"],
        num_nodes,
        interaction_width,
    )
    expected = np.concatenate(
        [
            _product_tree_forward(
                pack["product"],
                pack["product_tree"],
                pack["product_weights"],
                int(species[node]),
                interaction_rows[node],
            )
            for node in range(num_nodes)
        ]
    )
    actual_rows = _gather_lmajor(
        np.asarray(phased["layer_output"], dtype=np.float32),
        pack["product_linear"]["output_blocks"],
        num_nodes,
        output_width,
    )
    _assert_bit_identical(
        np.ascontiguousarray(actual_rows, dtype=np.float32).reshape(-1).view(np.uint32),
        np.asarray(expected, dtype=np.float32).view(np.uint32),
        f"{stage} device tree product",
    )


def _raw_tree_adjoint_expected(pack, tensors, interaction):
    """Per-node raw-tree adjoint rows for the product input tensor."""

    num_nodes = int(tensors["num_nodes"])
    interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
    output_width = int(pack["product"]["output_dimension"])
    species = np.asarray(tensors["node_species"], dtype=np.int32)
    interaction_rows = _gather_lmajor(
        np.asarray(interaction, dtype=np.float32),
        pack["linears"]["linear_2"]["output_blocks"],
        num_nodes,
        interaction_width,
    )
    output_adjoints = _gather_lmajor(
        np.asarray(tensors["layer_output_adjoint"], dtype=np.float32),
        pack["product_linear"]["output_blocks"],
        num_nodes,
        output_width,
    )
    return np.concatenate(
        [
            _product_tree_adjoint(
                pack["product"],
                pack["product_tree"],
                pack["product_weights"],
                int(species[node]),
                interaction_rows[node],
                output_adjoints[node],
            )
            for node in range(num_nodes)
        ]
    )


def _flat_product_adjoint_rows(pack, values, num_nodes):
    interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
    return _gather_lmajor(
        np.asarray(values, dtype=np.float32),
        pack["linears"]["linear_2"]["output_blocks"],
        num_nodes,
        interaction_width,
    ).reshape(-1)


@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_reverse_product_output_is_bitwise_to_the_raw_tree_reference(
    node_program_setup, stage
):
    """The emitted `tree_adjoint` is bitwise to the raw-tree reference."""

    pack, tensors = _stage_case(node_program_setup, stage, 47, 9)
    up, _layer_output, pre_gate, interaction = _reference_forward(pack, tensors)
    capture = {}
    _run_reverse_stage(
        node_program_setup["records"][stage],
        pack,
        tensors,
        up,
        pre_gate,
        interaction,
        capture=capture,
    )
    expected = _raw_tree_adjoint_expected(pack, tensors, interaction)
    actual = _flat_product_adjoint_rows(
        pack, capture["interaction_adjoint"], int(tensors["num_nodes"])
    )
    _assert_bit_identical(
        np.asarray(actual, dtype=np.float32).view(np.uint32),
        np.asarray(expected, dtype=np.float32).view(np.uint32),
        f"{stage} tree adjoint",
    )


@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_device_reverse_product_output_is_bitwise_to_the_raw_tree_reference(
    device_node_records, node_program_setup, stage
):
    """The device `tree_adjoint` is bitwise to the NumPy mirror of its plan."""

    pack, tensors = _stage_case(node_program_setup, stage, 109, 9)
    up, _layer_output, pre_gate, interaction = _reference_forward(pack, tensors)
    phased, _monolithic = _run_device_reverse_pair(
        device_node_records[stage], stage, pack, tensors, up, pre_gate, interaction
    )
    expected = _raw_tree_adjoint_expected(pack, tensors, interaction)
    actual = _flat_product_adjoint_rows(
        pack, phased["interaction_adjoint"], int(tensors["num_nodes"])
    )
    _assert_bit_identical(
        np.asarray(actual, dtype=np.float32).view(np.uint32),
        np.asarray(expected, dtype=np.float32).view(np.uint32),
        f"{stage} device tree adjoint",
    )


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_device_float64_forward_matches_reference_and_monolithic_entry(
    node_program_setup, device_float64_forward_records, stage
):
    """The scalar FP64 GEMM arm covers the same phases and direct arenas."""
    pack, tensors = _stage_case(node_program_setup, stage, 118, 7)
    interlude_up, phased, monolithic = _run_device_forward_pair(
        device_float64_forward_records[stage], stage, pack, tensors, precision="float64"
    )
    expected = _reference_forward(pack, tensors)
    _assert_close(interlude_up, expected[0], f"{stage} FP64 interlude up", 2.0e-4)
    for name, wanted in zip(
        ("up", "layer_output", "pre_gate", "interaction_output"), expected, strict=True
    ):
        _assert_close(phased[name], wanted, f"{stage} FP64 phased {name}", 2.0e-4)
        _assert_close(
            phased[name],
            monolithic[name],
            f"{stage} FP64 phase/monolithic {name}",
            2.0e-4,
        )
    _assert_bit_identical(phased["up"], interlude_up, f"{stage} FP64 phased up")
    _assert_bit_identical(monolithic["up"], interlude_up, f"{stage} FP64 monolithic up")


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_device_forward_nonzero_linear_1_bias_matches_reference_and_monolithic_entry(
    qualified_model, tmp_path, monkeypatch, precision
):
    """A biased linear_1 phased forward applies the bias once on device."""
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device forward execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, model_path = qualified_model
    payload = _node_program_render_payload(data, 0, with_product_tree=True)
    pack = _node_layers_of(data, 0)
    tensors = _synthetic_tensors(np.random.default_rng(189), pack, num_nodes=7)
    bias_count, bias_offset = _insert_linear_bias(payload, pack, "linear_1")

    def synthetic_payload(_data, actual_layer, **_kwargs):
        assert actual_layer == 0
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            "h0_forward",
            target="sm_120",
            cache_root=str(tmp_path / "cache"),
            evaluator=evaluator,
            precision=precision,
        )
    finally:
        del evaluator

    dtype = np.dtype(precision)
    bias = np.linspace(-0.75, 1.25, bias_count, dtype=dtype)
    tensors["parameters"] = np.insert(tensors["parameters"], bias_offset, bias).astype(
        dtype
    )
    for packed_linear in [*pack["linears"].values(), pack["product_linear"]]:
        tensors["parameters"][
            int(packed_linear["mask_offset"]) : int(packed_linear["mask_offset"])
            + int(packed_linear["mask_count"])
        ] = dtype.type(1.0)
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    expected = _reference_forward(pack, tensors)
    interlude_up, phased, monolithic = _run_device_forward_pair(
        record, "h0_forward", pack, tensors, precision=precision
    )
    for name, wanted in zip(
        ("up", "layer_output", "pre_gate", "interaction_output"), expected, strict=True
    ):
        _assert_close(
            phased[name], wanted, f"{precision} h0 biased phased {name}", 2.0e-4
        )
        _assert_close(
            monolithic[name],
            wanted,
            f"{precision} h0 biased monolithic {name}",
            2.0e-4,
        )
    _assert_bit_identical(
        phased["up"], interlude_up, f"{precision} h0 biased phased up ownership"
    )
    _assert_bit_identical(
        monolithic["up"], interlude_up, f"{precision} h0 biased monolithic up ownership"
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_device_up_interlude_covers_multiple_levels_and_finalize_channels(
    qualified_model, tmp_path, monkeypatch, precision
):
    """One descriptor per l preserves path order; finalize owns every channel."""

    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device up interlude execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, model_path = qualified_model
    payload = _node_program_render_payload(data, 1)
    linear = payload["node_program"]["linears"]["linear_up"]
    # The l-major contract emits one descriptor per l in ascending order.
    # Raw path weights are folded before launch and cannot affect the unit
    # descriptor scales; a full bias/mask segment proves finalize ownership.
    linear["instructions"][1]["path_weight"] = 0.75
    segments = {
        segment["name"]: segment for segment in linear["runtime_parameters"]["segments"]
    }
    # A structural linear biases its scalar (l=0) outputs only; the mask
    # segment stays declared and output-wide but is never read.
    scalar_outputs = sum(
        int(block["multiplicity"])
        for block in linear["blocks"]["output"]
        if int(block["l"]) == 0
    )
    bias_offset = int(segments["weight"]["count"])
    mask_offset = bias_offset + scalar_outputs
    output_dimension = int(linear["dimensions"]["output"])
    segments["bias"].update(offset=bias_offset, count=scalar_outputs)
    segments["output_mask"].update(offset=mask_offset, count=output_dimension)
    linear["runtime_parameters"]["parameter_count"] = mask_offset + output_dimension

    def synthetic_payload(_data, layer, **_kwargs):
        assert layer == 1
        payload["product_tree"] = _product_tree_render_payload(_data, layer)
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            "h1_forward",
            target="sm_120",
            cache_root=str(tmp_path / "cache"),
            evaluator=evaluator,
            precision=precision,
        )
    finally:
        del evaluator

    pack = _node_layers_of(data, 1)
    packed_up = pack["linears"]["linear_up"]
    packed_up["bias_count"] = scalar_outputs
    packed_up["bias_offset"] = bias_offset
    packed_up["mask_offset"] = mask_offset
    packed_up["mask_count"] = output_dimension
    packed_up["parameter_count"] = mask_offset + output_dimension
    pack["parameter_count"] = mask_offset + output_dimension
    dtype = np.dtype(precision)
    tensors = _synthetic_tensors(np.random.default_rng(120), pack, num_nodes=13)
    tensors["layer_input"] = tensors["layer_input"].astype(dtype)
    tensors["parameters"] = tensors["parameters"].astype(dtype)
    pack["parameters"] = tensors["parameters"]
    actual = _run_device_up_interlude(record, pack, tensors, precision=precision)
    input_dimension = int(packed_up["input_dimension"])
    input_rows = _gather_lmajor(
        tensors["layer_input"],
        packed_up["input_blocks"],
        int(tensors["num_nodes"]),
        input_dimension,
    )
    expected_rows = np.stack(
        [
            _linear_forward(
                packed_up,
                tensors["parameters"],
                input_rows[node],
            )
            for node in range(int(tensors["num_nodes"]))
        ]
    )
    bias_width = _h0_l0_extent(pack, "linear_up")
    for node in range(int(tensors["num_nodes"])):
        species = int(tensors["node_species"][node])
        for channel in range(bias_width):
            expected_rows[node, channel] += tensors["h1_bias"][species][channel]
    expected = _scatter_lmajor(
        expected_rows,
        packed_up["output_blocks"],
        int(packed_up["output_dimension"]),
    )
    _assert_close(actual, expected, f"{precision} l-major up interlude", 2.0e-4)


def test_device_forward_uncovered_skip_channels_use_definition_order_bias_mask(
    qualified_model, tmp_path, monkeypatch
):
    """An uncovered multiplicity-8 block still applies every channel's epilogue."""
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device forward execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, _ = qualified_model
    payload = _node_program_render_payload(data, 0, with_product_tree=True)
    skip = payload["node_program"]["linears"]["skip"]
    segments = {
        segment["name"]: segment for segment in skip["runtime_parameters"]["segments"]
    }
    scalar_outputs = sum(
        int(block["multiplicity"])
        for block in skip["blocks"]["output"]
        if int(block["l"]) == 0
    )
    bias_offset = int(segments["weight"]["count"])
    mask_offset = bias_offset + scalar_outputs
    output_dimension = int(skip["dimensions"]["output"])
    segments["bias"].update(offset=bias_offset, count=scalar_outputs)
    segments["output_mask"]["offset"] = mask_offset
    skip["runtime_parameters"]["parameter_count"] = mask_offset + output_dimension

    def synthetic_payload(_data, layer, **_kwargs):
        assert layer == 0
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    _, qualified_path = qualified_model
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(qualified_path))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            "h0_forward",
            target="sm_120",
            cache_root=str(tmp_path / "cache"),
            evaluator=evaluator,
        )
    finally:
        del evaluator

    pack = _node_layers_of(data, 0)
    tensors = _synthetic_tensors(np.random.default_rng(119), pack, num_nodes=7)
    packed_skip = pack["linears"]["skip"]
    tensors["parameters"][
        packed_skip["bias_offset"] : packed_skip["bias_offset"] + scalar_outputs
    ] = np.linspace(-70.0, 90.0, scalar_outputs)
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    _, phased, monolithic = _run_device_forward_pair(
        record, "h0_forward", pack, tensors
    )
    expected = _reference_forward(pack, tensors)
    expected_skip = _scatter_lmajor(
        np.stack(
            [
                _linear_forward(
                    packed_skip,
                    tensors["parameters"],
                    tensors["layer_input"][
                        node * int(packed_skip["input_dimension"]) : (node + 1)
                        * int(packed_skip["input_dimension"])
                    ],
                )
                for node in range(int(tensors["num_nodes"]))
            ]
        ),
        packed_skip["output_blocks"],
        int(packed_skip["output_dimension"]),
    )
    _assert_close(
        phased["skip_block"], expected_skip, "uncovered skip finalized channels", 2.0e-4
    )
    _assert_close(
        monolithic["skip_block"],
        expected_skip,
        "uncovered skip monolithic channels",
        2.0e-4,
    )
    for name, wanted in zip(
        ("up", "layer_output", "pre_gate", "interaction_output"), expected, strict=True
    ):
        _assert_close(phased[name], wanted, f"uncovered skip phased {name}", 2.0e-4)
        _assert_close(
            phased[name], monolithic[name], f"uncovered skip monolithic {name}", 2.0e-4
        )


@pytest.mark.parametrize("num_nodes", [7, 13])
@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_device_reverse_matches_reference_and_monolithic_entry(
    node_program_setup, device_node_records, stage, num_nodes
):
    """Phased GEMMs preserve the adjoint arenas, tails, and layer-0 writes."""
    pack, tensors = _stage_case(node_program_setup, stage, 117, num_nodes)
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    phased, monolithic = _run_device_reverse_pair(
        device_node_records[stage],
        stage,
        pack,
        tensors,
        up,
        pre_gate,
        interaction,
    )
    layer_zero = stage == "h0_reverse"
    expected = _reference_reverse(
        pack,
        tensors,
        pre_gate,
        interaction,
        layer_zero,
        seam_density=layer_zero,
        up=up,
    )
    names = ("previous", "message_adjoint", "up_adjoint", "density_adjoint")
    reference = (
        None if layer_zero else expected[3],
        expected[0],
        None if layer_zero else expected[1],
        expected[2],
    )
    for name, wanted in zip(names, reference, strict=True):
        if wanted is None:
            assert np.all(phased[name] == 777)
            assert np.all(monolithic[name] == 777)
            continue
        _assert_close(phased[name], wanted, f"{stage} phased {name}", 2.0e-4)
        _assert_close(
            phased[name], monolithic[name], f"{stage} phase/monolithic {name}", 2.0e-4
        )
    if layer_zero:
        assert np.all(phased["previous"] == 777)
    for result in (phased, monolithic):
        assert np.all(result["density_path_values"] == 313)


def _insert_linear_bias(payload, pack, biased_linear):
    """Add a distinct bias segment to one linear's payload and serial pack.

    The renderer derives every later packed offset from the runtime segment
    layout; the independent serial pack below applies the identical
    insertion. Callers create their tensors before this mutation: their
    parameter count is that of the pre-bias pack.
    """
    payload_linear = payload["node_program"]["linears"][biased_linear]
    segments = {
        segment["name"]: segment
        for segment in payload_linear["runtime_parameters"]["segments"]
    }
    linear = pack["linears"][biased_linear]
    bias_count = sum(
        int(block["multiplicity"])
        for block in linear["output_blocks"]
        if int(block["l"]) == 0
    )
    bias_offset = int(linear["mask_offset"])
    assert int(linear["bias_count"]) == 0
    assert segments["bias"]["count"] == 0
    segments["bias"]["count"] = bias_count
    segments["output_mask"]["offset"] += bias_count
    payload_linear["runtime_parameters"]["parameter_count"] += bias_count
    linear["bias_count"] = bias_count
    linear["bias_offset"] = bias_offset
    linear["mask_offset"] += bias_count
    linear["parameter_count"] += bias_count
    for later in [*pack["linears"].values(), pack["product_linear"]]:
        if later is linear:
            continue
        for field in ("weight_offset", "bias_offset", "mask_offset"):
            if later[field] >= bias_offset:
                later[field] += bias_count
    pack["normalization_offset"] += bias_count
    pack["parameter_count"] += bias_count
    return bias_count, bias_offset


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("biased_linear", ["linear_1", "linear_res"])
@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_device_reverse_nonzero_density_linear_bias_matches_reference_and_monolithic_entry(
    qualified_model, tmp_path, monkeypatch, stage, precision, biased_linear
):
    """Density handles linear_1 and residual bias in both device entries."""
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device reverse execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, model_path = qualified_model
    layer = int(get_stage_spec(stage).layer)
    payload = _node_program_render_payload(data, layer)
    pack = _node_layers_of(data, layer)
    tensors = _synthetic_tensors(np.random.default_rng(181), pack, num_nodes=13)
    bias_count, bias_offset = _insert_linear_bias(payload, pack, biased_linear)

    def synthetic_payload(_data, actual_layer, **_kwargs):
        assert actual_layer == layer
        payload["product_tree"] = _product_tree_render_payload(_data, actual_layer)
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            stage,
            target="sm_120",
            cache_root=str(tmp_path / "cache"),
            evaluator=evaluator,
            precision=precision,
        )
    finally:
        del evaluator

    dtype = np.dtype(precision)
    bias = np.linspace(-0.75, 1.25, bias_count, dtype=dtype)
    tensors["parameters"] = np.insert(tensors["parameters"], bias_offset, bias).astype(
        dtype
    )
    for packed_linear in [*pack["linears"].values(), pack["product_linear"]]:
        tensors["parameters"][
            int(packed_linear["mask_offset"]) : int(packed_linear["mask_offset"])
            + int(packed_linear["mask_count"])
        ] = dtype.type(1.0)
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    phased, monolithic = _run_device_reverse_pair(
        record,
        stage,
        pack,
        tensors,
        up,
        pre_gate,
        interaction,
        precision=precision,
    )
    layer_zero = stage == "h0_reverse"
    # The reduced h0 residual table includes any residual bias, so layer 0
    # always takes the retained seam and has no up-adjoint producer.
    seam = layer_zero
    expected = _reference_reverse(
        pack,
        tensors,
        pre_gate,
        interaction,
        layer_zero,
        seam_density=seam,
        write_up_adjoint=False,
        up=up,
    )
    references = {
        "previous": None if layer_zero else expected[3],
        "message_adjoint": expected[0],
        "up_adjoint": None if layer_zero else expected[1],
        "density_adjoint": expected[2],
    }
    for label, result in (("phased", phased), ("monolithic", monolithic)):
        for name, wanted in references.items():
            if wanted is None:
                assert np.all(result[name] == 777)
            else:
                _assert_close(
                    result[name],
                    wanted,
                    f"{precision} {stage} nonzero-bias {label} {name}",
                    2.0e-4,
                )
        assert np.all(result["density_path_values"] == 313)


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_host_forward_biased_linear_1_compiles_and_matches_reference(
    qualified_model, tmp_path, monkeypatch, stage
):
    """A biased linear_1 host forward compiles and applies the bias once."""
    data, _ = qualified_model
    layer = int(get_stage_spec(stage).layer)
    payload = _node_program_render_payload(data, layer)
    payload_linear = payload["node_program"]["linears"]["linear_1"]
    segments = {
        segment["name"]: segment
        for segment in payload_linear["runtime_parameters"]["segments"]
    }
    pack = _node_layers_of(data, layer)
    linear = pack["linears"]["linear_1"]
    bias_count = sum(
        int(block["multiplicity"])
        for block in linear["output_blocks"]
        if int(block["l"]) == 0
    )
    bias_offset = int(linear["mask_offset"])
    assert int(linear["bias_count"]) == 0
    assert segments["bias"]["count"] == 0
    segments["bias"]["count"] = bias_count
    segments["output_mask"]["offset"] += bias_count
    payload_linear["runtime_parameters"]["parameter_count"] += bias_count
    linear["bias_count"] = bias_count
    linear["bias_offset"] = bias_offset
    linear["mask_offset"] += bias_count
    linear["parameter_count"] += bias_count
    for later in [*pack["linears"].values(), pack["product_linear"]]:
        if later is linear:
            continue
        for field in ("weight_offset", "bias_offset", "mask_offset"):
            if later[field] >= bias_offset:
                later[field] += bias_count
    pack["normalization_offset"] += bias_count
    pack["parameter_count"] += bias_count

    def synthetic_payload(_data, actual_layer, **_kwargs):
        assert actual_layer == layer
        payload["product_tree"] = _product_tree_render_payload(_data, actual_layer)
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    record = prepare_mh1_pipeline_stage_artifact(
        data, stage, target="host", cache_root=str(tmp_path / "cache")
    )
    tensors = _synthetic_tensors(np.random.default_rng(187), pack, num_nodes=7)
    bias = np.linspace(-0.75, 1.25, bias_count, dtype=np.float32)
    tensors["parameters"] = np.insert(tensors["parameters"], bias_offset, bias).astype(
        np.float32
    )
    for packed_linear in [*pack["linears"].values(), pack["product_linear"]]:
        tensors["parameters"][
            int(packed_linear["mask_offset"]) : int(packed_linear["mask_offset"])
            + int(packed_linear["mask_count"])
        ] = np.float32(1.0)
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    expected = _reference_forward(pack, tensors)
    _up, layer_output, pre_gate, interaction, _keeps = _run_forward_stage(
        record, pack, tensors, up=expected[0]
    )
    for name, actual, wanted in (
        ("layer_output", layer_output, expected[1]),
        ("pre_gate", pre_gate, expected[2]),
        ("interaction_output", interaction, expected[3]),
    ):
        _assert_close(actual, wanted, f"biased linear_1 host {stage} {name}", 2.0e-4)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_reverse_permuted_angular_layout_matches_serial_host_and_device(
    qualified_model, host_jit_ieee, tmp_path, monkeypatch, stage, precision
):
    """Raw angular offsets, not their permutation slots, own final adjoints."""
    symmetrix = _native()
    data, model_path = qualified_model
    layer = int(get_stage_spec(stage).layer)
    payload = _node_program_render_payload(data, layer)
    pack = _node_layers_of(data, layer)
    product = pack["product"]
    channels = int(product["channels"])
    permutation = [5, 1, 7, 0, 8, 3, 6, 2, 4]
    canonical_layout = product["angular_layout"]
    permuted_layout = [canonical_layout[index] for index in permutation]
    assert any(
        offset != angular * channels for angular, offset in enumerate(permuted_layout)
    )
    for entry, offset in zip(
        payload["node_program"]["product"]["angular_layout"],
        permuted_layout,
        strict=True,
    ):
        entry["component_offset"] = offset
    product["angular_layout"] = permuted_layout

    def synthetic_payload(_data, actual_layer, **_kwargs):
        assert actual_layer == layer
        payload["product_tree"] = _product_tree_render_payload(_data, actual_layer)
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    # A raw-slot accumulator plus a linear final store can hide the ownership
    # bug through a double permutation. Pin each angular slot's declared raw
    # destination as well as checking the launched numerical equivalence.
    device_source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:permuted-layout",
        target="sm_120",
    )
    angular_levels = _lmajor_levels_of(pack["linears"]["linear_2"]["output_blocks"])
    for angular, offset in enumerate(permuted_layout):
        level = next(
            candidate
            for candidate in angular_levels
            if candidate["prefix"]
            <= offset
            < candidate["prefix"] + candidate["q"] * candidate["W"]
        )
        local = offset - level["prefix"]
        component = local // level["W"]
        within = local % level["W"]
        destination = (
            "(input_adjoint + static_cast<std::int64_t>(nodes) * "
            f"{level['prefix']} + (static_cast<std::int64_t>(node) * "
            f"{level['q']} + {component}) * {level['W']}"
        )
        if within:
            destination += f" + {within}"
        destination += f")[channel] = gv[{angular}];"
        assert destination in device_source, (angular, offset, destination)
    host_record = prepare_mh1_pipeline_stage_artifact(
        data,
        stage,
        target="host",
        cache_root=str(tmp_path / "host-cache"),
        precision=precision,
    )

    tensors = _synthetic_tensors(np.random.default_rng(191), pack, num_nodes=7)
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    dtype = np.dtype(precision)
    launch_tensors = tensors if dtype == np.float32 else _float64_tensors(tensors)
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    up_launch = np.asarray(up, dtype=dtype)
    pre_gate_launch = np.asarray(pre_gate, dtype=dtype)
    interaction_launch = np.asarray(interaction, dtype=dtype)
    host_message, host_up, host_density, host_previous, _ = _run_reverse_stage(
        host_record,
        pack,
        launch_tensors,
        up_launch,
        pre_gate_launch,
        interaction_launch,
        dtype=dtype,
    )
    host = {
        "message_adjoint": host_message,
        "up_adjoint": host_up,
        "density_adjoint": host_density,
        "previous": host_previous,
    }

    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        device_results = []
    else:
        if not symmetrix._kokkos_is_initialized():
            symmetrix._init_kokkos()
        evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
        try:
            device_record = prepare_mh1_pipeline_stage_artifact(
                data,
                stage,
                target="sm_120",
                cache_root=str(tmp_path / "device-cache"),
                evaluator=evaluator,
                precision=precision,
            )
        finally:
            del evaluator
        device_results = list(
            zip(
                ("phased", "monolithic"),
                _run_device_reverse_pair(
                    device_record,
                    stage,
                    pack,
                    launch_tensors,
                    up_launch,
                    pre_gate_launch,
                    interaction_launch,
                    precision=precision,
                ),
                strict=True,
            )
        )

    host_expected = _reference_reverse(pack, tensors, pre_gate, interaction, layer == 0)
    # Both h0 reverse entries consume the reduced residual table and leave
    # up_adjoint untouched; h1 retains the residual transpose producer.
    device_expected = _reference_reverse(
        pack,
        tensors,
        pre_gate,
        interaction,
        layer == 0,
        seam_density=layer == 0,
        write_up_adjoint=False,
        up=up,
    )
    host_references = {
        "previous": host_expected[3] if layer else None,
        "message_adjoint": host_expected[0],
        "up_adjoint": host_expected[1] if layer else None,
        "density_adjoint": host_expected[2],
    }
    device_references = {
        "previous": None if layer == 0 else device_expected[3],
        "message_adjoint": device_expected[0],
        "up_adjoint": None if layer == 0 else device_expected[1],
        "density_adjoint": device_expected[2],
    }
    for label, result in [("host", host), *device_results]:
        references = host_references if label == "host" else device_references
        for name, wanted in references.items():
            if wanted is None:
                assert np.all(result[name] == 777)
                continue
            _assert_close(
                result[name],
                wanted,
                f"{precision} {stage} permuted-layout {label} {name}",
                2.0e-4,
            )
            if label != "host" and not (layer == 0 and name == "up_adjoint"):
                _assert_close(
                    result[name],
                    host[name],
                    f"{precision} {stage} raw-offset Host/{label} {name}",
                    2.0e-4,
                )
        if label != "host":
            assert np.all(result["density_path_values"] == 313)


@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_device_reverse_density_is_repeatable(
    node_program_setup, device_node_records, stage
):
    """The fixed target ownership and reduction tree are launch-repeatable."""
    pack, tensors = _stage_case(node_program_setup, stage, 173, 13)
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    first_phased, first_monolithic = _run_device_reverse_pair(
        device_node_records[stage], stage, pack, tensors, up, pre_gate, interaction
    )
    second_phased, second_monolithic = _run_device_reverse_pair(
        device_node_records[stage], stage, pack, tensors, up, pre_gate, interaction
    )
    names = ("previous", "message_adjoint", "up_adjoint", "density_adjoint")
    for first, second in (
        (first_phased, second_phased),
        (first_monolithic, second_monolithic),
    ):
        for name in names:
            _assert_bit_identical(first[name], second[name], f"repeat {stage} {name}")
        _assert_bit_identical(
            first["density_path_values"],
            np.full_like(first["density_path_values"], 313),
            f"untouched {stage} path values",
        )


@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_device_density_phase_is_block_cooperative(node_program_setup, stage):
    """The gate and normalization phases reduce the retained-seam dot."""
    source = render_mh1_pipeline_stage(
        node_program_setup["data"],
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )

    def kernel(marker):
        start = source.index(marker)
        return source[start : source.index("\n}\n\n", start) + 3]

    monolithic = kernel(f'extern "C" __global__ void symmetrix_mh1_{stage}(')
    assert "density_path_values" not in monolithic
    # M2.4: a bias-free residual emits no density kernel at all (on either
    # layer). Each warp contributes one partial sum to the block.
    assert not re.search(
        rf"symmetrix_mh1_{stage}_phase\d+_density\b", source
    ), "a bias-free residual must emit no density phase"
    if stage == "h0_reverse":
        # M2.1: layer 0 has no residual producer; normalize and the retained
        # seam dot are inside the gate phase, and the density identity reads
        # the reduced h0_residual table instead of a transpose output.
        assert not re.search(
            r"symmetrix_mh1_h0_reverse_phase\d+_(normalize|linear_res_gemm)\b",
            source,
        )
        # M2.2 phase list: product_contract, linear_2_gemm, gate, linear_1_gemm
        gate = kernel("symmetrix_mh1_h0_reverse_phase2_gate")
        assert "mh1_node_program_linear_res_reverse(" not in gate
        assert "args->h0_residual" in gate
        assert "const Scalar ba_scaled = ba * scale;" in gate
        assert "__shared__ Scalar mh1_dot_warps[32];" in gate
        assert "h0_residual_row" in gate
        assert "pre_gate_row" in gate
        assert "up_adjoint_row" not in gate
        assert "messages_row" not in gate
        assert "parameter_base" not in gate
        return
    # M2.2 h1_reverse: product_contract, linear_2_gemm, gate, linear_res_gemm,
    # normalize (index 4), linear_1_gemm, linear_up_gemm, add_previous.
    normalize = kernel(f"symmetrix_mh1_{stage}_phase4_normalize")
    # The phased gate scales the pre-gate adjoint before the residual
    # transpose. Normalize restores the up adjoint and adds its correction.
    gate = kernel("symmetrix_mh1_h1_reverse_phase2_gate")
    assert "pre_gate_row" in gate
    assert "dot_sum += ba_scaled" in gate
    assert "-density_scale * total_dot" in gate
    assert "up_adjoint_row[offset] = u_adj * normalization;" in normalize
    assert "up_dot += u_adj * up_row[offset];" in normalize
    assert "density_adjoint[node] += density_scale * total_up;" in normalize
    # The monolithic kernel still combines both terms before the reduction.
    assert "dot_sum += adj * pre_gate_row[offset];" in monolithic
    assert (
        "dot_sum -= (up_adjoint_row[offset] * up_row[offset]) * inv_norm;" in monolithic
    )
    for body, partial, accumulator in (
        (monolithic, "mh1_dot_warps", "dot_sum"),
        (gate, "mh1_dot_warps", "dot_sum"),
        (normalize, "mh1_up_warps", "up_dot"),
    ):
        assert f"__shared__ Scalar {partial}[32];" in body
        assert f"__shfl_down_sync(mh1_warp_mask, {accumulator}, off)" in body
        assert f"{partial}[mh1_warp] = {accumulator};" in body
        assert f"+= {partial}[w];" in body
    for body in (gate, normalize):
        assert "messages_row" not in body
        assert "parameter_base" not in body


def _module_phase_names(record):
    """The compiled module's ``_phase_names_v1`` in artifact order."""
    from cuda.bindings import driver as cu

    stage = record["stage"]
    err, module = cu.cuModuleLoadData(Path(record["path"]).read_bytes())
    assert int(err) == 0
    try:
        entry_stage = "h0_reverse_unfactored" if stage == "h0_reverse" else stage
        stem = f"symmetrix_mh1_{entry_stage}"

        def constant(name, dtype, count):
            err, address, size = cu.cuModuleGetGlobal(module, name.encode())
            assert int(err) == 0, name
            values = np.empty(count, dtype=dtype)
            assert size == values.nbytes, name
            assert int(cu.cuMemcpyDtoH(values, address, size)[0]) == 0
            return values

        count = int(constant(f"{stem}_phase_count_v1", np.int32, 1)[0])
        return [
            name.decode().rstrip("\0")
            for name in constant(f"{stem}_phase_names_v1", np.dtype("S64"), count)
        ]
    finally:
        assert int(cu.cuModuleUnload(module)[0]) == 0


def test_m24_h0_reverse_exports_no_density_phase(device_node_records):
    """M2.2: h0_reverse exports four phases with no separate density phase.

    The reduced residual table feeds the retained-seam dot in the fused gate,
    so neither a ``linear_res_gemm`` nor a ``normalize`` phase is exported.
    """
    names = _module_phase_names(device_node_records["h0_reverse"])
    assert "density" not in names
    assert "linear_res_gemm" not in names
    assert "normalize" not in names
    assert names == [
        "product_contract",
        "linear_2_gemm",
        "gate",
        "linear_1_gemm",
    ]


def test_m24_h0_reverse_computes_the_residual_adjoint_in_the_gate(
    node_program_setup, device_node_records
):
    """M2.1: the layer-0 gate folds the retained-seam dot from the table.

    Layer 0 has no residual producer, so ``up_adjoint`` stays at the caller's
    sentinel while the gate kernel divides G and folds the density dot.
    """
    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk

    stage = "h0_reverse"
    record = device_node_records[stage]
    pack, tensors = _stage_case(node_program_setup, stage, 227, 13)
    num_nodes = int(tensors["num_nodes"])
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    walker = Mh1DeviceWalk({stage: record})
    try:
        pointers, arrays = _reverse_device_pointers(
            walker, record, stage, pack, tensors, up, pre_gate, interaction
        )
        kinds, _panels, names = walker._reverse_phase_metadata(record)
        stop = names.index("gate")
        args = walker._node_program_reverse_args(record, num_nodes, pointers)
        parameters = walker._params(walker._struct_buffer(args))
        for index in range(stop + 1):
            walker._launch_node_phase(
                record,
                index,
                kinds[index],
                names[index],
                args,
                parameters,
                num_nodes,
                entry_stage="h0_reverse_unfactored",
            )
        walker._sync()
        up_adjoint = walker._copy_out(pointers["up_adjoint"], arrays["up_adjoint"])
        density = walker._copy_out(
            pointers["density_adjoint"], arrays["density_adjoint"]
        )
    finally:
        walker.close()
    # No residual producer survives on layer 0: the gate leaves the sentinel
    # untouched and folds the table's retained-seam dot.
    assert np.all(up_adjoint == 777)
    assert np.all(density != 777)
    assert np.any(density != 0.0)


def test_m22_h0_residual_bias_stays_in_the_reduced_seam(
    qualified_model, tmp_path, monkeypatch
):
    """A biased layer-0 residual remains in the reduced retained seam.

    M2.2's per-species residual table includes the original residual bias, so
    the seam identity is complete without a residual transpose or direct
    density phase.
    """
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device reverse execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, model_path = qualified_model
    stage = "h0_reverse"
    layer = 0
    payload = _node_program_render_payload(data, layer)
    pack = _node_layers_of(data, layer)
    bias_count, _bias_offset = _insert_linear_bias(payload, pack, "linear_res")
    assert bias_count > 0

    def synthetic_payload(_data, actual_layer, **_kwargs):
        assert actual_layer == layer
        payload["product_tree"] = _product_tree_render_payload(_data, actual_layer)
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            stage,
            target="sm_120",
            cache_root=str(tmp_path / "cache"),
            evaluator=evaluator,
        )
    finally:
        del evaluator

    names = _module_phase_names(record)
    assert names == [
        "product_contract",
        "linear_2_gemm",
        "gate",
        "linear_1_gemm",
    ]

    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:biased-residual",
        target="sm_120",
    )
    gate = source[source.index("symmetrix_mh1_h0_reverse_phase2_gate") :]
    assert "h0_residual_row" in gate[: gate.index("\n}\n\n")]


def test_m24_h1_reverse_exports_no_density_phase(device_node_records):
    """M2.4: h1_reverse exports 8 phases, and the dot rides in normalize."""
    from cuda.bindings import driver as cu

    record = device_node_records["h1_reverse"]
    err, module = cu.cuModuleLoadData(Path(record["path"]).read_bytes())
    assert int(err) == 0
    try:
        stem = "symmetrix_mh1_h1_reverse"

        def constant(name, dtype, count):
            err, address, size = cu.cuModuleGetGlobal(module, name.encode())
            assert int(err) == 0, name
            values = np.empty(count, dtype=dtype)
            assert size == values.nbytes, name
            assert int(cu.cuMemcpyDtoH(values, address, size)[0]) == 0
            return values

        count = int(constant(f"{stem}_phase_count_v1", np.int32, 1)[0])
        assert count == 8
        names = [
            name.decode().rstrip("\0")
            for name in constant(f"{stem}_phase_names_v1", np.dtype("S64"), count)
        ]
        assert "density" not in names
        assert names == [
            "product_contract",
            "linear_2_gemm",
            "gate",
            "linear_res_gemm",
            "normalize",
            "linear_1_gemm",
            "linear_up_gemm",
            "add_previous",
        ]
    finally:
        assert int(cu.cuModuleUnload(module)[0]) == 0


@pytest.mark.parametrize(
    "stage", ["h0_forward", "h1_forward", "h0_reverse", "h1_reverse"]
)
def test_m24_normalization_loads_no_beta(qualified_model, stage):
    """M2.4: no emitted body reads beta; the fold's scalar replaces it.

    The body text is the renderer's own device source for the stage, so this
    asserts on exactly what the SM120 artifact compiles: every normalization
    is `1 + density_scale*density`, and neither the normalization nor the
    density-adjoint expression names alpha or beta. The FD oracle
    (``test_mh1_density_adjoint_fd.py``) is the arithmetic authority; this
    test pins the shape of the emitted contract.
    """

    data, _ = qualified_model
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:fold",
        target="sm_120",
    )
    code_lines = [
        line for line in source.splitlines() if not line.lstrip().startswith("//")
    ]
    code = "\n".join(code_lines)
    assert "density_scale" in code, f"{stage} does not read the derived scalar"
    assert re.search(r"\bbeta\b", code) is None, [
        line.strip() for line in code_lines if re.search(r"\bbeta\b", line)
    ]
    assert re.search(r"\balpha\b", code) is None, [
        line.strip() for line in code_lines if re.search(r"\balpha\b", line)
    ]
    assert re.search(
        r"Scalar\(1\)\s*\+\s*density_scale \* density", code
    ), f"{stage} is unfactored"


def _biased_h1_payload(data, monkeypatch):
    """The layer-1 render payload with both residual-path biases present."""
    payload = _node_program_render_payload(data, 1)
    pack = _node_layers_of(data, 1)
    _insert_linear_bias(payload, pack, "linear_1")
    _insert_linear_bias(payload, pack, "linear_res")

    def synthetic_payload(_data, layer, **_kwargs):
        assert layer == 1
        payload["product_tree"] = _product_tree_render_payload(_data, layer)
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_node_program_render_payload", synthetic_payload
    )
    return payload


def test_h1_forward_gate_rebuilds_the_scaled_row_in_registers(
    qualified_model, monkeypatch
):
    """Layer 1's forward gate is register-resident; its seam launch is gone.

    The layer-1 residual enters `pre_gate` unscaled, so the rebuild scales the
    raw `linear_1` product, adds `scale * b1`, adds `linear_res`' bias with no
    scale, adds the residual GEMM's own row last — the seam's statements and
    the accumulate's position on the same operands in the same order — and
    stores the resulting scaled row back to `pre_gate`, which the reverse
    still reads as its retained tape. The render is also the source of the
    launch contract: the device walk's layer-1 tuple names exactly these five
    phases, so the emission and the selection cannot drift apart.
    """
    from symmetrix.mh1_pipeline_device import _FORWARD_PHASE_SUFFIXES

    data, _ = qualified_model
    _biased_h1_payload(data, monkeypatch)
    source = render_mh1_pipeline_stage(
        data,
        "h1_forward",
        variant="baseline",
        artifact_id="h1_forward:register-gate",
        target="sm_120",
    )

    assert "seam_finalize" not in source
    names = re.search(
        r"symmetrix_mh1_h1_forward_phase_names_v1\[\d+\]\[64\] = \{([^}]*)\};",
        source,
    )
    assert names is not None
    emitted = (
        "linear_1_gemm",
        "linear_res_gemm",
        "gate",
        "linear_2_gemm",
        "product_contract",
    )
    assert re.findall(r'"([^"]+)"', names.group(1)) == list(emitted)

    # The launch is a call; the rebuild lives in the always-inlined helper the
    # gate phase runs, so the operand order is read there.
    assert (
        "mh1_node_program_gate_forward_register(\n"
        "        args, pre_gate, gated, node, nodes, density, linear_parameters);"
        in source
    )
    body = source[source.index("void mh1_node_program_gate_forward_register(") :]
    body = body[: body.index("\n}\n\n")]
    assert "residual_output" in body
    # The scale multiply is a rounding barrier, not a plain `scale * raw`: the
    # seam stored that product to `pre_gate` before the residual GEMM added its
    # row, so the FP32 device route must not contract the pair into one FMA.
    # FP64 compiles with --fmad=false, so its overload keeps the plain
    # product; the intrinsic is the FP32 route's sole barrier.
    assert "static inline float mh1_node_program_round_mul(" in source
    assert "return __fmul_rn(left, right);" in source
    assert (
        "static inline double mh1_node_program_round_mul(\n"
        "    double left, double right)\n"
        "{\n"
        "    return left * right;\n"
        "}"
    ) in source
    markers = (
        "Scalar value = mh1_node_program_round_mul(scale, (pre_gate + ",
        "value += mh1_node_program_round_mul(scale, linear_parameters[",
        "value += linear_parameters[",
        "value += (residual_output + ",
        ")[channel] = value;",
    )
    positions = [body.index(marker) for marker in markers]
    assert positions == sorted(positions), [
        (marker, position) for marker, position in zip(markers, positions)
    ]

    # The residual GEMM keeps its own row: a zero-initialised product, not an
    # accumulate onto a stored seam.
    residual = re.search(
        r"symmetrix_mh1_h1_forward_phase1_linear_res_gemm_desc_v1\[\] = \{(.*?)\};",
        source,
        re.S,
    )
    assert residual is not None
    descriptors = [
        [int(value) for value in re.findall(r"-?\d+", row)]
        for row in residual.group(1).split("},")
        if row.strip()
    ]
    assert descriptors
    for descriptor in descriptors:
        assert descriptor[10] == 0, descriptor  # accumulate
        assert descriptor[12] == 0, descriptor  # finalize
    if (
        _native()._mh1_cublas_available()
        and _native()._kokkos_default_execution_space() == "Cuda"
    ):
        assert "symmetrix_mh1_h1_forward_phase1_linear_res_gemm_bind_v1[3]" in source

    assert _FORWARD_PHASE_SUFFIXES[1] == emitted


def test_the_native_tree_renders_both_product_phases(
    qualified_model,
):
    """Forward h0/h1 render `tree_eval`; the reverse renders `tree_adjoint`."""

    data, _ = qualified_model
    for target in ("sm_120", "host"):
        for stage in ("h0_forward", "h1_forward"):
            source = render_mh1_pipeline_stage(
                data,
                stage,
                variant="baseline",
                artifact_id=f"{stage}:baseline",
                target=target,
            )
            body = source[source.index(f"// MH1 {stage} stage body") :]
            assert "SYMMETRIX_MH1_TREE_MUL" in body, (stage, target)
            assert "product_weights[(static_cast<long long>(species) * " in body
            assert "folded_correlation" not in body, (stage, target)
            # Upstream `real out[NO] = {}`: the accumulator starts at +0 and
            # every basis term is added, so an all-zero sum cannot inherit the
            # first term's signed zero.
            assert "Scalar result_0 = Scalar(0);" in body, (stage, target)
            first_add = body.split("Scalar result_0 = Scalar(0);", 1)[1].splitlines()[1]
            assert "SYMMETRIX_MH1_TREE_ADD(result_0" in first_add, (
                stage,
                target,
                first_add,
            )
        for stage in ("h0_reverse", "h1_reverse"):
            source = render_mh1_pipeline_stage(
                data,
                stage,
                variant="baseline",
                artifact_id=f"{stage}:baseline",
                target=target,
            )
            body = source[source.index(f"// MH1 {stage} stage body") :]
            assert "product_weights[(static_cast<long long>(species) * " in body, (
                stage,
                target,
            )
            assert "Scalar values[" in body, (stage, target)
            assert "Scalar gv[" in body, (stage, target)
            assert "const Scalar s_" in body, (stage, target)
            assert "coefficients[" not in body, (stage, target)
            assert "folded_correlation" not in body, (stage, target)


def test_m24_h1_reverse_normalize_writes_density_adjoint(
    node_program_setup, device_node_records
):
    """The normalize launch alone leaves a nonzero density_adjoint (M2.4)."""
    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk

    stage = "h1_reverse"
    record = device_node_records[stage]
    pack, tensors = _stage_case(node_program_setup, stage, 211, 13)
    num_nodes = int(tensors["num_nodes"])
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    walker = Mh1DeviceWalk({stage: record})
    try:
        pointers, arrays = _reverse_device_pointers(
            walker, record, stage, pack, tensors, up, pre_gate, interaction
        )
        kinds, _panels, names = walker._reverse_phase_metadata(record)
        stop = names.index("normalize")
        args = walker._node_program_reverse_args(record, num_nodes, pointers)
        parameters = walker._params(walker._struct_buffer(args))
        for index in range(stop + 1):
            walker._launch_node_phase(
                record, index, kinds[index], names[index], args, parameters, num_nodes
            )
        walker._sync()
        density = walker._copy_out(
            pointers["density_adjoint"], arrays["density_adjoint"]
        )
    finally:
        walker.close()
    assert np.all(density != 777)  # normalize wrote the arena
    assert np.any(density != 0.0)  # the retained-seam dot ran there


def test_reverse_panel_layout_matches_the_emitted_arena(node_program_setup):
    """Panels are one raw W^T slab per l in ascending linear/l order."""
    from symmetrix.mh1_pipeline_walk import reverse_panel_parameters

    pack, tensors = _stage_case(node_program_setup, "h1_reverse", 101)
    parameters = tensors["parameters"]
    linears = [
        pack["linears"][name]
        for name in ("linear_up", "linear_res", "skip", "linear_1", "linear_2")
    ]
    linears.append(pack["product_linear"])
    expected = []
    for linear in linears:
        output_levels = _lmajor_levels_of(linear["output_blocks"])
        input_levels = _lmajor_levels_of(linear["input_blocks"])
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
            panel = np.zeros((level["W"], input_level["W"]), dtype=np.float32)
            for path in level_paths:
                input_block = linear["input_blocks"][int(path["input_block"])]
                output_block = linear["output_blocks"][int(path["output_block"])]
                inputs = int(input_block["multiplicity"])
                outputs = int(output_block["multiplicity"])
                _, output_within = _lmajor_block_within(
                    output_levels,
                    linear["output_blocks"],
                    int(path["output_block"]),
                )
                _, input_within = _lmajor_block_within(
                    input_levels,
                    linear["input_blocks"],
                    int(path["input_block"]),
                )
                weight_base = int(linear["weight_offset"]) + int(path["weight_offset"])
                weights = parameters[
                    weight_base : weight_base + inputs * outputs
                ].reshape(inputs, outputs)
                # Raw transposed weights: the mask rides on the GEMM's A
                # load and the path weight is not replicated in B.
                panel[
                    output_within : output_within + outputs,
                    input_within : input_within + inputs,
                ] = weights.T
            expected.append(panel.reshape(-1))
    expected = np.concatenate(expected) if expected else np.empty(0, dtype=np.float32)
    actual = reverse_panel_parameters(pack, parameters)
    assert actual.dtype == np.float32
    assert actual.shape == expected.shape
    _assert_bit_identical(actual, expected, "raw per-l reverse panels")


def test_host_stage_artifacts_are_built_for_every_node_program_stage(
    stage_records,
):
    for stage, record in stage_records.items():
        assert record["stage"] == stage
        assert record["target"] == "host"
        assert record["variant"] == "baseline"
        assert Path(record["path"]).is_file()
        assert (
            record["so_sha256"] == sha256(Path(record["path"]).read_bytes()).hexdigest()
        )


@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_host_stage_execution_is_bit_deterministic(node_program_setup, stage):
    pack, tensors = _stage_case(node_program_setup, stage, 11)
    record = node_program_setup["records"][stage]
    if stage.endswith("_forward"):
        first = _run_forward_stage(record, pack, tensors)[:4]
        second = _run_forward_stage(record, pack, tensors)[:4]
        for first_span, second_span in zip(first, second, strict=True):
            assert first_span.tobytes() == second_span.tobytes()
        return
    forward = _run_forward_stage(
        node_program_setup["records"][stage.replace("_reverse", "_forward")],
        pack,
        tensors,
    )
    first = _run_reverse_stage(
        record, pack, tensors, forward[0], forward[2], forward[3]
    )[:4]
    second = _run_reverse_stage(
        record, pack, tensors, forward[0], forward[2], forward[3]
    )[:4]
    for first_span, second_span in zip(first, second, strict=True):
        assert first_span is None or first_span.tobytes() == second_span.tobytes()


@pytest.mark.parametrize(
    "stage", [s for s in NODE_PROGRAM_STAGES if s.endswith("_forward")]
)
def test_forward_stage_matches_the_numpy_reference(node_program_setup, stage):
    pack, tensors = _stage_case(node_program_setup, stage, 11)
    up, layer_output, pre_gate, interaction_output, _ = _run_forward_stage(
        node_program_setup["records"][stage], pack, tensors
    )
    reference_up, reference_output, reference_pre_gate, reference_interaction = (
        _reference_forward(pack, tensors)
    )
    _assert_bit_identical(up, reference_up, f"{stage} up")
    _assert_bit_identical(layer_output, reference_output, f"{stage} layer output")
    _assert_bit_identical(pre_gate, reference_pre_gate, f"{stage} pre_gate")
    _assert_bit_identical(
        interaction_output, reference_interaction, f"{stage} interaction output"
    )


@pytest.mark.parametrize(
    "stage", [s for s in NODE_PROGRAM_STAGES if s.endswith("_reverse")]
)
def test_reverse_stage_matches_the_numpy_reference(node_program_setup, stage):
    pack, tensors = _stage_case(node_program_setup, stage, 11)
    records = node_program_setup["records"]
    layer_zero = int(get_stage_spec(stage).layer) == 0
    # The reverse consumes the forward's retained `up`, so the walk launches
    # the layer's forward stage first.
    forward = _run_forward_stage(
        records[stage.replace("_reverse", "_forward")], pack, tensors
    )
    message_adjoint, up_adjoint, density_adjoint, previous, _ = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )
    reference = _reference_reverse(pack, tensors, forward[2], forward[3], layer_zero)
    _assert_bit_identical(message_adjoint, reference[0], f"{stage} message adjoint")
    _assert_bit_identical(density_adjoint, reference[2], f"{stage} density adjoint")
    if layer_zero:
        # The oracle computes no layer-0 up adjoint and has no previous
        # layer: both buffers must keep exactly the caller's sentinel.
        _assert_bit_identical(
            up_adjoint, np.full_like(up_adjoint, 777.0), f"{stage} up sentinel"
        )
        _assert_bit_identical(
            previous, np.full_like(previous, 777.0), f"{stage} sentinel"
        )
        return
    _assert_bit_identical(up_adjoint, reference[1], f"{stage} up adjoint")
    _assert_bit_identical(
        previous,
        reference[3],
        f"{stage} previous-layer adjoint accumulation",
    )


@pytest.mark.parametrize(
    "stage", [s for s in NODE_PROGRAM_STAGES if s.endswith("_reverse")]
)
def test_reverse_stage_consumes_the_retained_forward_seam(node_program_setup, stage):
    """The reverse reads the retained rows; it never recomputes the seam.

    The forward inputs stay untouched while the retained `pre_gate` and
    `interaction_output` are perturbed, so a reverse that recomputed
    normalization/gate/linear_2 from `up`/`messages` would return the
    baseline. The tampered run must follow the reference built from the
    tampered rows and differ from the baseline.
    """
    pack, tensors = _stage_case(node_program_setup, stage, 17)
    records = node_program_setup["records"]
    layer_zero = int(get_stage_spec(stage).layer) == 0
    forward = _run_forward_stage(
        records[stage.replace("_reverse", "_forward")], pack, tensors
    )
    baseline = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )[:3]
    pre_gate = np.array(forward[2], dtype=np.float32)
    pre_gate = np.asarray(pre_gate + np.float32(0.25), dtype=np.float32)
    interaction = np.asarray(
        np.array(forward[3], dtype=np.float32) * np.float32(1.5), dtype=np.float32
    )
    tampered = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], pre_gate, interaction
    )[:3]
    reference = _reference_reverse(pack, tensors, pre_gate, interaction, layer_zero)
    _assert_bit_identical(
        tampered[0], reference[0], f"{stage} tampered message adjoint"
    )
    _assert_bit_identical(
        tampered[2], reference[2], f"{stage} tampered density adjoint"
    )
    assert (
        tampered[0].tobytes() != baseline[0].tobytes()
    ), f"{stage} ignored the retained seam; the reverse recomputed it"


def test_reverse_stage_reuses_retained_state_across_evaluations(
    node_program_setup,
):
    """Repeated and changed-position evaluations use the current retained rows.

    One forward launch feeds two reverse launches bit-identically; a second
    forward at a moved layer input produces a new retained seam, and the
    reverse consumes THOSE rows (the previous evaluation's seam is stale).
    """
    stage = "h1_reverse"
    records = node_program_setup["records"]
    pack, tensors = _stage_case(node_program_setup, stage, 19)
    forward = _run_forward_stage(records["h1_forward"], pack, tensors)
    first = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )[:4]
    second = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )[:4]
    for first_span, second_span in zip(first, second, strict=True):
        assert first_span is None or first_span.tobytes() == second_span.tobytes()

    moved = dict(tensors)
    moved["layer_input"] = np.asarray(
        tensors["layer_input"] + np.float32(0.125), dtype=np.float32
    )
    moved_forward = _run_forward_stage(records["h1_forward"], pack, moved)
    assert moved_forward[2].tobytes() != forward[2].tobytes()
    moved_result = _run_reverse_stage(
        records[stage],
        pack,
        moved,
        moved_forward[0],
        moved_forward[2],
        moved_forward[3],
    )[:4]
    reference = _reference_reverse(
        pack, moved, moved_forward[2], moved_forward[3], False
    )
    for actual, expected in zip(moved_result, reference, strict=True):
        _assert_bit_identical(actual, expected, f"{stage} changed-position output")
    assert moved_result[0].tobytes() != first[0].tobytes()


@pytest.mark.parametrize(
    "stage", [s for s in NODE_PROGRAM_STAGES if s.endswith("_reverse")]
)
@pytest.mark.parametrize(
    "density_scale", [0.0, 0.75], ids=["gated-beta-0", "density-beta-0.75"]
)
def test_reverse_stage_takes_the_beta_density_branch(
    node_program_setup, stage, density_scale
):
    """The density dot is guarded on the derived `density_scale`.

    A gated contract has beta == 0, hence density_scale == 0, where the whole
    adjoint dot is dead work; the reverse then writes `density_adjoint` as
    exact (+0) zero. A nonzero density_scale takes the dot branch and the
    parity holds bit-for-bit.
    """
    pack, tensors = _stage_case(node_program_setup, stage, 23)
    tensors["parameters"][int(pack["normalization_offset"]) + 1] = np.float32(
        density_scale
    )
    records = node_program_setup["records"]
    layer_zero = int(get_stage_spec(stage).layer) == 0
    forward = _run_forward_stage(
        records[stage.replace("_reverse", "_forward")], pack, tensors
    )
    message, up_adjoint, density, previous, _ = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )
    reference = _reference_reverse(pack, tensors, forward[2], forward[3], layer_zero)
    _assert_bit_identical(
        message, reference[0], f"{stage} density_scale={density_scale} message"
    )
    _assert_bit_identical(
        density, reference[2], f"{stage} density_scale={density_scale} density"
    )
    if density_scale == 0.0:
        assert (
            density.tobytes() == np.zeros_like(density).tobytes()
        ), "density_scale == 0 must write exact-zero density adjoints (no signed zero)"
    else:
        assert np.any(density != 0.0), "nonzero scale must take the density-dot branch"


def test_h1_reverse_overwrites_the_previous_layer_buffer(node_program_setup):
    """The previous-layer write is a copy, empirically.

    M2.2 folds the h1 skip into the composed tables, so the ``add_previous``
    phase COPIES ``linear_up``'s input adjoint into the previous-layer arena.
    The buffer arrives as the caller's sentinel and the launch REPLACES it:
    two launches into fresh sentinel buffers agree bit-for-bit, and a launch
    whose buffer started at zero (same nonzero adjoint input) gives the same
    result — it is a write, not an accumulation onto the caller's value.
    """
    stage = "h1_reverse"
    pack, tensors = _stage_case(node_program_setup, stage, 13)
    records = node_program_setup["records"]
    forward = _run_forward_stage(records["h1_forward"], pack, tensors)
    first = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )[3]
    second = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )[3]
    assert first.tobytes() == second.tobytes()
    zero_seed = dict(tensors)
    zero_seed_forward = _run_forward_stage(records["h1_forward"], pack, tensors)
    zero_result = _run_reverse_stage(
        records[stage],
        pack,
        zero_seed,
        zero_seed_forward[0],
        zero_seed_forward[2],
        zero_seed_forward[3],
        previous_seed=0.0,
    )[3]
    assert zero_result.tobytes() == first.tobytes()


# --------------------------------------------------------------------------
# Host node-block register tile (upstream `MACEFoundation::products()`
# schedule): six node/component rows x 16 columns in FP32, three rows in FP64,
# scalar column tails. The row-tail cases pin the block boundary and the
# `active_rows` clamp; the instrumented counter pins the weight-panel reuse
# the schedule exists for (one panel load per row block forward, one pack per
# (path, component, panel) for the whole reverse stage) — a scheme a per-node
# or per-block reverse emitter cannot satisfy, and not a source-text
# assertion. The reverse row access is base + node * stride, so its panel
# pack hoists clear out of the row-block loop.
# --------------------------------------------------------------------------

HOST_TILE_ROWS_FP32 = 6
HOST_TILE_ROWS_FP64 = 3
HOST_TILE_LANES = 16
ROW_TAIL_NODE_COUNTS = (1, 5, 6, 7, 13)
# The channels-34 contract: node-program output multiplicities 34 and 102 and
# reverse source widths 16 and 34, i.e. more than one 16-lane panel in both
# directions (the channels-8 qualified contract only reaches the scalar tails
# on the reverse source axis).
WIDE_TILE_SHAPE = (34, 16, 8, 2, [7])


@pytest.mark.parametrize("num_nodes", ROW_TAIL_NODE_COUNTS)
@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_node_block_row_tails_match_the_numpy_reference(
    node_program_setup, stage, num_nodes
):
    """Node counts around the 6-row tile boundary stay bit-identical.

    N = 1 and N = 5 exercise a partial first block (the tile broadcasts the
    last valid row and stores only `active_rows`); N = 7 and N = 13 exercise a
    one-node tail block after a full one. The IEEE policy is bitwise, so a
    stale row, a column written past the block, or a reordered reduction shows
    up as a byte difference.
    """
    pack, tensors = _stage_case(node_program_setup, stage, 31, num_nodes)
    records = node_program_setup["records"]
    layer_zero = int(get_stage_spec(stage).layer) == 0
    label = f"{stage} N={num_nodes}"
    if stage.endswith("_forward"):
        up, layer_output, pre_gate, interaction_output, _ = _run_forward_stage(
            records[stage], pack, tensors
        )
        reference = _reference_forward(pack, tensors)
        _assert_bit_identical(up, reference[0], f"{label} up")
        _assert_bit_identical(layer_output, reference[1], f"{label} layer output")
        _assert_bit_identical(pre_gate, reference[2], f"{label} pre_gate")
        _assert_bit_identical(
            interaction_output, reference[3], f"{label} interaction output"
        )
        return
    forward = _run_forward_stage(
        records[stage.replace("_reverse", "_forward")], pack, tensors
    )
    message_adjoint, up_adjoint, density_adjoint, previous, _ = _run_reverse_stage(
        records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )
    reference = _reference_reverse(pack, tensors, forward[2], forward[3], layer_zero)
    _assert_bit_identical(message_adjoint, reference[0], f"{label} message adjoint")
    _assert_bit_identical(density_adjoint, reference[2], f"{label} density adjoint")
    if layer_zero:
        _assert_bit_identical(
            up_adjoint, np.full_like(up_adjoint, 777.0), f"{label} up sentinel"
        )
        _assert_bit_identical(
            previous, np.full_like(previous, 777.0), f"{label} previous sentinel"
        )
        return
    _assert_bit_identical(up_adjoint, reference[1], f"{label} up adjoint")
    _assert_bit_identical(previous, reference[3], f"{label} previous adjoint")


@pytest.mark.parametrize("stage", ["h1_forward"])
def test_forward_up_interlude_is_bit_identical_to_the_reference(
    node_program_setup, stage
):
    """The layer-1 interlude is the sole producer of the reference ``up``.

    Layer 0 has no interlude since M2.1; its up is the reduced table gather
    pinned by ``test_mh1_h0_table_integration``.
    """
    pack, tensors = _stage_case(node_program_setup, stage, 37, 13)
    record = node_program_setup["records"][stage]
    up, _ = _run_up_interlude(record, pack, tensors)
    reference = _reference_forward(pack, tensors)
    _assert_bit_identical(up, reference[0], f"{stage} up interlude")


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_forward_stage_leaves_up_untouched(node_program_setup, stage):
    """A stage that recomputes or writes ``up`` violates sole ownership."""
    pack, tensors = _stage_case(node_program_setup, stage, 38, 13)
    up = np.full(
        int(tensors["num_nodes"])
        * int(pack["linears"]["linear_up"]["output_dimension"]),
        777.0,
        dtype=np.float32,
    )
    original = up.copy()
    _run_forward_stage(node_program_setup["records"][stage], pack, tensors, up=up)
    _assert_bit_identical(up, original, f"{stage} read-only up")


@pytest.fixture(scope="module")
def fast_math_records(qualified_model, host_jit_ieee, tmp_path_factory):
    """Host artifacts under the default (fast-math) policy.

    The IEEE fixture keeps the bitwise arm; this arm builds the SAME stages
    with the resolved default policy so the schedule is checked where the
    compiler may contract and reassociate.
    """
    data, _ = qualified_model
    previous = os.environ.pop("SYMMETRIX_JIT_HOST_FP_MODE", None)
    try:
        cache_root = tmp_path_factory.mktemp("mh1-node-program-fast-cache")
        cache_root.chmod(0o700)
        return {
            stage: prepare_mh1_pipeline_stage_artifact(
                data, stage, target="host", cache_root=str(cache_root)
            )
            for stage in ("h0_forward", "h1_forward", "h0_reverse", "h1_reverse")
        }
    finally:
        if previous is not None:
            os.environ["SYMMETRIX_JIT_HOST_FP_MODE"] = previous


def _assert_close(actual, expected, label, tolerance):
    """Compare two float32 spans with a documented reassociation tolerance."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    scale = float(np.max(np.abs(expected), initial=0.0))
    difference = float(np.max(np.abs(actual - expected), initial=0.0))
    assert np.allclose(actual, expected, rtol=tolerance, atol=tolerance * scale), (
        f"{label} exceeds the fast-math reassociation tolerance "
        f"({tolerance:g}, reference scale {scale:g}): max |delta| = {difference:g}"
    )


def test_fast_math_stage_matches_the_reference_within_the_reassociation_tolerance(
    node_program_setup, fast_math_records
):
    """Forward and reverse under the default Host policy.

    `-ffast-math` may contract and reassociate the tile's per-element sum, so
    the gate is a conservative float32 reassociation envelope, not bitwise
    equality. The widest per-output reduction in the node program is 35 terms
    (the product angular contract) and the widest linear reduction is 21, so
    the deterministic accumulation bound is about 60 * 2^-24 ~ 3.6e-6; the
    2e-4 gate leaves roughly 56x headroom for compiler reassociation while
    still catching a wrong row, mask, or path order. The IEEE arm above keeps
    the exactness contract; the task-3d report, section 7.2, derives the bound.
    """
    pack, tensors = _stage_case(node_program_setup, "h1_forward", 41, 7)
    up, layer_output, pre_gate, interaction_output, _ = _run_forward_stage(
        fast_math_records["h1_forward"], pack, tensors
    )
    reference = _reference_forward(pack, tensors)
    tolerance = 2.0e-4
    _assert_close(up, reference[0], "h1_forward fast-math up", tolerance)
    _assert_close(
        layer_output, reference[1], "h1_forward fast-math layer output", tolerance
    )
    _assert_close(pre_gate, reference[2], "h1_forward fast-math pre_gate", tolerance)
    _assert_close(
        interaction_output,
        reference[3],
        "h1_forward fast-math interaction output",
        tolerance,
    )
    message_adjoint, up_adjoint, density_adjoint, previous, _ = _run_reverse_stage(
        fast_math_records["h1_reverse"], pack, tensors, up, pre_gate, interaction_output
    )
    expected = _reference_reverse(pack, tensors, pre_gate, interaction_output, False)
    _assert_close(
        message_adjoint, expected[0], "h1_reverse fast-math message adjoint", tolerance
    )
    _assert_close(
        density_adjoint, expected[2], "h1_reverse fast-math density", tolerance
    )
    _assert_close(up_adjoint, expected[1], "h1_reverse fast-math up adjoint", tolerance)
    _assert_close(
        previous, expected[3], "h1_reverse fast-math previous adjoint", tolerance
    )


def test_fast_math_h0_reverse_matches_the_reference_within_tolerance(
    node_program_setup, fast_math_records
):
    """The fast-math h0 arm carries the same reassociation envelope.

    The bitwise reverse capture is IEEE-host-only; this arm pins the default
    host policy's behavior on the layer-0 tree adjoint without claiming
    bitwise equality for it.
    """

    pack, tensors = _stage_case(node_program_setup, "h0_forward", 59, 7)
    up, _output, pre_gate, interaction_output, _ = _run_forward_stage(
        fast_math_records["h0_forward"], pack, tensors
    )
    reference = _reference_forward(pack, tensors)
    tolerance = 2.0e-4
    _assert_close(up, reference[0], "h0_forward fast-math up", tolerance)
    _assert_close(pre_gate, reference[2], "h0_forward fast-math pre_gate", tolerance)
    _assert_close(
        interaction_output,
        reference[3],
        "h0_forward fast-math interaction output",
        tolerance,
    )
    message_adjoint, _up_adjoint, density_adjoint, _previous, _ = _run_reverse_stage(
        fast_math_records["h0_reverse"],
        pack,
        tensors,
        up,
        pre_gate,
        interaction_output,
    )
    expected = _reference_reverse(pack, tensors, pre_gate, interaction_output, True)
    _assert_close(
        message_adjoint, expected[0], "h0_reverse fast-math message adjoint", tolerance
    )
    _assert_close(
        density_adjoint, expected[2], "h0_reverse fast-math density", tolerance
    )


@pytest.fixture(scope="module")
def float64_stage_records(qualified_model, host_jit_ieee, tmp_path_factory):
    data, _ = qualified_model
    cache_root = tmp_path_factory.mktemp("mh1-node-program-float64-cache")
    cache_root.chmod(0o700)
    return {
        stage: prepare_mh1_pipeline_stage_artifact(
            data,
            stage,
            target="host",
            cache_root=str(cache_root),
            precision="float64",
        )
        for stage in NODE_PROGRAM_STAGES
    }


@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_float64_node_block_tile_matches_the_float32_reference(
    node_program_setup, float64_stage_records, stage
):
    """The FP64 artifact runs the 3-row tile and the same arithmetic.

    N = 2 * 3 + 1 makes the FP64 tile a 3 + 3 + 1 block sequence. The stage
    computes in double over the float32 launch values, so it must agree with
    the float32 per-op reference within that reference's own rounding.
    """
    pack, tensors = _stage_case(
        node_program_setup, stage, 47, 2 * HOST_TILE_ROWS_FP64 + 1
    )
    layer_zero = int(get_stage_spec(stage).layer) == 0
    tolerance = 1.0e-4
    if stage.endswith("_forward"):
        up, layer_output, pre_gate, interaction_output, _ = _run_float64_forward_stage(
            float64_stage_records[stage], pack, tensors
        )
        assert up.dtype == np.float64
        reference = _reference_forward(pack, tensors)
        _assert_close(up, reference[0], f"{stage} float64 up", tolerance)
        _assert_close(
            layer_output, reference[1], f"{stage} float64 layer output", tolerance
        )
        _assert_close(pre_gate, reference[2], f"{stage} float64 pre_gate", tolerance)
        _assert_close(
            interaction_output,
            reference[3],
            f"{stage} float64 interaction output",
            tolerance,
        )
        return
    forward = _run_float64_forward_stage(
        float64_stage_records[stage.replace("_reverse", "_forward")], pack, tensors
    )
    (
        message_adjoint,
        up_adjoint,
        density_adjoint,
        previous,
        _,
    ) = _run_float64_reverse_stage(
        float64_stage_records[stage], pack, tensors, forward[0], forward[2], forward[3]
    )
    assert message_adjoint.dtype == np.float64
    reference = _reference_reverse(pack, tensors, forward[2], forward[3], layer_zero)
    _assert_close(
        message_adjoint, reference[0], f"{stage} float64 message adjoint", tolerance
    )
    _assert_close(
        density_adjoint, reference[2], f"{stage} float64 density adjoint", tolerance
    )
    if layer_zero:
        _assert_close(
            up_adjoint,
            np.full_like(up_adjoint, 777.0),
            f"{stage} float64 up sentinel",
            0.0,
        )
        _assert_close(
            previous,
            np.full_like(previous, 777.0),
            f"{stage} float64 previous sentinel",
            0.0,
        )
        return
    _assert_close(up_adjoint, reference[1], f"{stage} float64 up adjoint", tolerance)
    _assert_close(
        previous, reference[3], f"{stage} float64 previous adjoint", tolerance
    )


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_float64_forward_stage_leaves_up_untouched(
    node_program_setup, float64_stage_records, stage
):
    """The FP64 stage also treats the interlude's arena as read-only."""
    pack, tensors = _stage_case(node_program_setup, stage, 48, 7)
    tensors = _float64_tensors(tensors)
    up = np.full(
        int(tensors["num_nodes"])
        * int(pack["linears"]["linear_up"]["output_dimension"]),
        777.0,
        dtype=np.float64,
    )
    original = up.copy()
    _run_forward_stage(
        float64_stage_records[stage], pack, tensors, dtype=np.float64, up=up
    )
    _assert_bit_identical(up, original, f"{stage} FP64 read-only up")


def _host_linear_panel_count(pack, stage):
    """Weight panels the emitted Host schedule loads, from the contract.

    Forward: `width * floor(targets / 16)` panel loads per row block.
    Reverse: the same count over the source axis, but for ALL rows at once
    (the transposed panel is packed once per (path, component, panel)).
    """
    forward = stage.endswith("_forward")
    # M2.2 surviving weighted phases only: the h1 skip and the product linear
    # were folded into the composed tables (no tile panel remains). The
    # forward up producer moved out of the node program into the up interlude,
    # but `_run_forward_stage` launches that interlude from the SAME
    # instrumented library, so its `linear_up_forward_rows` tiles increment the
    # forward panel counter once per six-row row block exactly like the node
    # body's linear_res/linear_1/linear_2 tiles (84 = 80 + 4 on the wide arm).
    names = ["linear_res", "linear_1", "linear_2", "linear_up"]
    panels = 0
    for name in names:
        linear = pack["linears"][name]
        for path in linear["instructions"]:
            input_block = linear["input_blocks"][int(path["input_block"])]
            output_block = linear["output_blocks"][int(path["output_block"])]
            lanes = (
                int(output_block["multiplicity"])
                if forward
                else int(input_block["multiplicity"])
            )
            panels += int(input_block["components"]) * (lanes // HOST_TILE_LANES)
    return panels


def _instrumented_artifact(model, stage, cache_root):
    """Render and compile one Host stage with the tile counter enabled."""
    from symmetrix import jit

    source = render_mh1_pipeline_stage(
        model,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="host",
    )
    policy = jit.resolve_host_jit_policy(jit._compiler_argv(None))
    result = jit.prepare_jit_artifact(
        source,
        abi={"tag": "mh1-tile-counter", "abi_version": 1},
        build={"schema": "symmetrix.mh1.tile-counter-test", "version": 1},
        cache_root=cache_root,
        cxx_flags=(*policy.flags, "-fopenmp", "-DSYMMETRIX_MH1_TILE_COUNTER"),
        artifact_name=f"mh1_tile_counter_{stage}",
    )
    assert result.available, result.diagnostics
    return {"stage": stage, "path": str(result.artifact_path)}


def test_host_tile_reuses_the_weight_panel_across_the_row_block(tmp_path_factory):
    """The compiled schedule loads one weight panel per row block.

    The Host tile is built with `-DSYMMETRIX_MH1_TILE_COUNTER`, whose counter
    increments once per panel load (forward) and once per panel pack
    (reverse). A per-node emitter increments the forward counter
    `N * width * floor(targets / 16)` times and re-reads the transposed weight
    matrix (with the mask) inside every lane expression per row; the register
    tile loads one panel per row block forward, and the reverse now addresses
    rows as `base + node * stride`, so one masked, transposed panel pack
    serves the whole stage (the counter does not move with `N`).

    The arm uses the channels-34 contract, whose reverse source widths
    (16 and 34) cross one 16-lane panel, so both counter arms are non-vacuous.
    """
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, wide = _make_generalized_mh1(WIDE_TILE_SHAPE)
    setup = {"packs": [_node_layers_of(wide, layer) for layer in (0, 1)]}
    cache_root = tmp_path_factory.mktemp("mh1-tile-counter")
    cache_root.chmod(0o700)
    forward_record = _instrumented_artifact(wide, "h1_forward", cache_root)
    reverse_record = _instrumented_artifact(wide, "h1_reverse", cache_root)
    forward_panels = ctypes.c_ulonglong.in_dll(
        _library(forward_record), "symmetrix_mh1_forward_tile_panels"
    )
    reverse_packs = ctypes.c_ulonglong.in_dll(
        _library(reverse_record), "symmetrix_mh1_reverse_panel_packs"
    )
    expected_forward_panels = None
    for num_nodes in (6, 12, 13):
        pack, tensors = _stage_case(setup, "h1_forward", 43, num_nodes)
        if expected_forward_panels is None:
            expected_forward_panels = _host_linear_panel_count(pack, "h1_forward")
            assert (
                expected_forward_panels > 0
            ), "the counter arm needs at least one full 16-lane weight panel"
        forward_panels.value = 0
        _run_forward_stage(forward_record, pack, tensors)
        blocks = -(-num_nodes // HOST_TILE_ROWS_FP32)
        assert forward_panels.value == blocks * expected_forward_panels, (
            f"h1_forward N={num_nodes} loaded {forward_panels.value} weight "
            f"panels; the {HOST_TILE_ROWS_FP32}-row tile needs "
            f"{blocks * expected_forward_panels} (per-node emission would "
            f"need {num_nodes * expected_forward_panels})"
        )
        if num_nodes == 6:
            assert forward_panels.value * HOST_TILE_ROWS_FP32 == (
                num_nodes * expected_forward_panels
            ), "a 6-row block must load each panel exactly once"
    expected_reverse_packs = None
    for num_nodes in (6, 12, 13):
        pack, tensors = _stage_case(setup, "h1_reverse", 43, num_nodes)
        if expected_reverse_packs is None:
            expected_reverse_packs = _host_linear_panel_count(pack, "h1_reverse")
            assert (
                expected_reverse_packs > 0
            ), "the counter arm needs at least one packed 16-lane weight panel"
        forward = _run_forward_stage(forward_record, pack, tensors)
        reverse_packs.value = 0
        _run_reverse_stage(
            reverse_record, pack, tensors, forward[0], forward[2], forward[3]
        )
        assert reverse_packs.value == expected_reverse_packs, (
            f"h1_reverse N={num_nodes} packed {reverse_packs.value} weight "
            f"panels; the panel pack hoists out of the row-block loop, so one "
            f"pack per (path, component, panel) serves the whole stage "
            f"({expected_reverse_packs} packs), not one per row block or row"
        )


# --------------------------------------------------------------------------
# Contract-varied shape: rendered, compiled, and executed through the
# node-program stages.
# --------------------------------------------------------------------------


@pytest.fixture(
    scope="module",
    params=VARIED_SHAPES,
    ids=[f"channels-{shape[0]}" for shape in VARIED_SHAPES],
)
def varied_setup(host_jit_ieee, tmp_path_factory, request):
    _mace()
    from test_mh1 import _make_generalized_mh1

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1(request.param)
    directory = tmp_path_factory.mktemp("mh1-node-program-varied")
    path = directory / "varied.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    # One evaluation on the Task-2 graph keeps the evaluator's CUDA JIT warm
    # for the NVRTC arm; energies are not compared here (the varied model has
    # no recorded oracle token).
    from test_mh1 import _mh1_sparse_multiblock_graph

    if symmetrix._backend_build_info()["backend"] != "hip":
        evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(1024, 512))
        del evaluator
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    records = {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in NODE_PROGRAM_STAGES
    }
    return {
        "records": records,
        "packs": [_node_layers_of(data, layer) for layer in (0, 1)],
        "data": data,
        "path": path,
    }


@pytest.fixture(scope="module", params=["float32", "float64"])
def varied_device_up_case(varied_setup, tmp_path_factory, request):
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device up interlude execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(varied_setup["path"]))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            varied_setup["data"],
            "h1_forward",
            target="sm_120",
            cache_root=str(tmp_path_factory.mktemp("mh1-varied-up-device-cache")),
            evaluator=evaluator,
            precision=request.param,
        )
    finally:
        del evaluator
    return {"record": record, "precision": request.param}


@pytest.mark.parametrize("num_nodes", [7, 13, 19])
def test_device_up_interlude_matches_numpy_across_shapes_and_precisions(
    varied_setup, varied_device_up_case, num_nodes
):
    """FP32 vector/scalar and FP64 scalar arms cover channel and row tails."""

    pack, tensors = _stage_case(varied_setup, "h1_forward", 121, num_nodes)
    precision = varied_device_up_case["precision"]
    dtype = np.dtype(precision)
    tensors["layer_input"] = tensors["layer_input"].astype(dtype)
    tensors["parameters"] = tensors["parameters"].astype(dtype)
    pack["parameters"] = tensors["parameters"]
    actual = _run_device_up_interlude(
        varied_device_up_case["record"], pack, tensors, precision=precision
    )
    expected = _reference_forward(pack, tensors)[0]
    _assert_close(
        actual,
        expected,
        f"{precision} channels-{pack['linears']['linear_up']['input_dimension']} "
        f"N={num_nodes} up",
        2.0e-4,
    )


@pytest.fixture(scope="module")
def varied_device_reverse_record(varied_setup, tmp_path_factory):
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device reverse execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    from test_mh1 import _mh1_sparse_multiblock_graph

    evaluator = symmetrix.MACENonlinearKokkosFloat(str(varied_setup["path"]))
    try:
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(1024, 512))
        return prepare_mh1_pipeline_stage_artifact(
            varied_setup["data"],
            "h1_reverse",
            target="sm_120",
            cache_root=str(tmp_path_factory.mktemp("mh1-varied-device-cache")),
            evaluator=evaluator,
        )
    finally:
        del evaluator


@pytest.mark.parametrize(
    "linear_name",
    ("linear_1", "linear_2", "product_linear"),
)
def test_renderer_rejects_incomplete_linear_output_coverage(
    qualified_model, linear_name
):
    """Every phased linear must own every output column it finalizes."""
    data, _ = qualified_model
    payload = _node_program_render_payload(data, 0)
    program = payload["node_program"]
    linear = (
        program["product"]["linear"]
        if linear_name == "product_linear"
        else program["linears"][linear_name]
    )
    removed = linear["instructions"].pop()
    weight = next(
        segment
        for segment in linear["runtime_parameters"]["segments"]
        if segment["name"] == "weight"
    )
    weight["count"] -= int(removed["path_shape"][0]) * int(removed["path_shape"][1])
    with pytest.raises(ValueError, match="linear output is not covered by its paths"):
        _native()._render_mh1_stage_source(
            "h0_forward", "baseline", payload, "sm_120", "float32"
        )


def test_varied_shape_renders_all_node_program_stages(varied_setup):
    data = varied_setup["data"]
    gated_dimensions = {
        int(varied_setup["packs"][layer]["gate"]["output_dimension"])
        for layer in (0, 1)
    }
    # A channel delta against the qualified model: (8, 4, ...) and (12, 6,
    # ...) project different gate widths; the stage bodies specialize to all
    # of it.
    assert len(gated_dimensions) == 1
    for stage in NODE_PROGRAM_STAGES:
        source = render_mh1_pipeline_stage(
            data,
            stage,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            target="host",
        )
        assert f"symmetrix_mh1_{stage}" in source
    for stage, record in varied_setup["records"].items():
        assert Path(record["path"]).is_file()


@pytest.mark.parametrize("num_nodes", VARIED_NODE_COUNTS)
@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_varied_shape_stage_matches_the_numpy_reference(varied_setup, stage, num_nodes):
    """Every contract-varied shape stays bit-identical at the row tails.

    The channels-34 contract crosses the 16-lane panel on both axes; crossing
    it with N = 7 and N = 13 (one full block plus a one-node tail, and two full
    blocks plus a one-node tail) makes the reverse register-panel path and the
    partial-block broadcast meet in one numerical assertion. N = 6 keeps the
    pre-existing full-block coverage.
    """
    pack, tensors = _stage_case(varied_setup, stage, 23, num_nodes)
    record = varied_setup["records"][stage]
    layer_zero = int(get_stage_spec(stage).layer) == 0
    if stage.endswith("_forward"):
        up, layer_output, pre_gate, interaction_output, _ = _run_forward_stage(
            record, pack, tensors
        )
        reference_up, reference_output, reference_pre_gate, reference_interaction = (
            _reference_forward(pack, tensors)
        )
        _assert_bit_identical(up, reference_up, f"{stage} up")
        _assert_bit_identical(layer_output, reference_output, f"{stage} layer output")
        _assert_bit_identical(pre_gate, reference_pre_gate, f"{stage} pre_gate")
        _assert_bit_identical(
            interaction_output, reference_interaction, f"{stage} interaction output"
        )
        return
    forward = _run_forward_stage(
        varied_setup["records"][stage.replace("_reverse", "_forward")],
        pack,
        tensors,
    )
    message_adjoint, up_adjoint, density_adjoint, previous, _ = _run_reverse_stage(
        record, pack, tensors, forward[0], forward[2], forward[3]
    )
    reference = _reference_reverse(pack, tensors, forward[2], forward[3], layer_zero)
    _assert_bit_identical(message_adjoint, reference[0], f"{stage} message adjoint")
    _assert_bit_identical(density_adjoint, reference[2], f"{stage} density adjoint")
    if layer_zero:
        _assert_bit_identical(
            up_adjoint, np.full_like(up_adjoint, 777.0), f"{stage} up sentinel"
        )
        _assert_bit_identical(
            previous, np.full_like(previous, 777.0), f"{stage} sentinel"
        )
        return
    _assert_bit_identical(up_adjoint, reference[1], f"{stage} up adjoint")
    _assert_bit_identical(previous, reference[3], f"{stage} previous-layer adjoint")


@pytest.mark.parametrize(
    "density_scale", [0.0, 0.75], ids=["gated-beta-0", "density-beta-0.75"]
)
def test_varied_shape_reverse_takes_the_beta_branch(varied_setup, density_scale):
    """The contract-varied shape follows the same retained-seam/scale contract."""
    stage = "h1_reverse"
    pack, tensors = _stage_case(varied_setup, stage, 29)
    tensors["parameters"][int(pack["normalization_offset"]) + 1] = np.float32(
        density_scale
    )
    record = varied_setup["records"][stage]
    forward = _run_forward_stage(varied_setup["records"]["h1_forward"], pack, tensors)
    message, _up_adjoint, density, previous, _ = _run_reverse_stage(
        record, pack, tensors, forward[0], forward[2], forward[3]
    )
    reference = _reference_reverse(pack, tensors, forward[2], forward[3], False)
    _assert_bit_identical(
        message, reference[0], f"{stage} density_scale={density_scale} message"
    )
    _assert_bit_identical(
        density, reference[2], f"{stage} density_scale={density_scale} density"
    )
    _assert_bit_identical(
        previous, reference[3], f"{stage} density_scale={density_scale} previous"
    )
    if density_scale == 0.0:
        assert density.tobytes() == np.zeros_like(density).tobytes()


@pytest.mark.parametrize(
    "density_scale",
    [0.0, 0.75, 1.0],
    ids=["gated-beta-0", "density-beta-0.75", "density-beta-1"],
)
@pytest.mark.parametrize("num_nodes", [7, 13])
def test_varied_shape_device_reverse_takes_beta_branch_at_row_tails(
    varied_setup, varied_device_reverse_record, num_nodes, density_scale
):
    pack, tensors = _stage_case(varied_setup, "h1_reverse", 131, num_nodes)
    tensors["parameters"][int(pack["normalization_offset"]) + 1] = np.float32(
        density_scale
    )
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    phased, monolithic = _run_device_reverse_pair(
        varied_device_reverse_record,
        "h1_reverse",
        pack,
        tensors,
        up,
        pre_gate,
        interaction,
    )
    expected = _reference_reverse(pack, tensors, pre_gate, interaction, False)
    for name, wanted in zip(
        ("previous", "message_adjoint", "up_adjoint", "density_adjoint"),
        (expected[3], expected[0], expected[1], expected[2]),
        strict=True,
    ):
        _assert_close(phased[name], wanted, f"varied phased {name}", 2.0e-4)
        _assert_close(
            phased[name], monolithic[name], f"varied phase/monolithic {name}", 2.0e-4
        )
    if density_scale == 0.0:
        assert (
            phased["density_adjoint"].tobytes()
            == np.zeros_like(phased["density_adjoint"]).tobytes()
        )


@pytest.mark.parametrize("num_nodes", [7, 13, 19])
def test_varied_shape_python_fold_reuses_linear_up_gemm(
    varied_setup, varied_device_reverse_record, num_nodes
):
    """The fold packet writes the direct NumPy transpose for every GEMM arm."""

    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk
    from symmetrix.mh1_pipeline_walk import reverse_panel_parameters

    pack, tensors = _stage_case(varied_setup, "h1_reverse", 149, num_nodes)
    linear = pack["linears"]["linear_up"]
    source_width = int(linear["output_dimension"])
    input_width = int(linear["input_dimension"])
    rng = np.random.default_rng(151 + num_nodes)
    source = rng.standard_normal(num_nodes * source_width).astype(np.float32)
    parameters = tensors["parameters"]
    panels = reverse_panel_parameters(pack, parameters)
    walker = Mh1DeviceWalk({"h1_reverse": varied_device_reverse_record})
    try:
        source_ptr = walker._alloc(source)
        panels_ptr = walker._alloc(panels)
        parameters_ptr = walker._alloc(parameters)
        correction_ptr = walker._alloc(
            np.full(num_nodes * input_width, 777, dtype=np.float32)
        )
        walker._launch_fold(
            varied_device_reverse_record,
            source_ptr,
            panels_ptr,
            correction_ptr,
            num_nodes,
            parameters_ptr,
        )
        walker._sync()
        actual = walker._copy_out(
            correction_ptr, np.empty(num_nodes * input_width, dtype=np.float32)
        )
    finally:
        walker.close()
    source_rows = _gather_lmajor(
        source, linear["output_blocks"], num_nodes, source_width
    )
    expected = _scatter_lmajor(
        np.stack(
            [
                _linear_reverse(linear, parameters, source_rows[node])
                for node in range(num_nodes)
            ]
        ),
        linear["input_blocks"],
        input_width,
    )
    # Unit-alpha reduced weights no longer shrink this accumulation by the raw
    # path factor.  Keep a strict FP32-only bound for cuBLAS FMA/reassociation;
    # the official model E/F/S tolerances are independent and unchanged.
    tolerance = 16 * np.finfo(np.float32).eps
    np.testing.assert_allclose(
        actual, expected, rtol=tolerance, atol=tolerance, err_msg="direct fold GEMM"
    )


def test_python_fold_zeroes_inputs_uncovered_by_linear_up_paths(
    qualified_model, tmp_path, monkeypatch
):
    """An uncovered input stays at the correction allocation's exact zero."""

    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device fold execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, qualified_path = qualified_model
    payload = _node_program_render_payload(data, 1)
    linear = payload["node_program"]["linears"]["linear_up"]
    removed = linear["instructions"].pop()
    weight_count = int(removed["path_shape"][0]) * int(removed["path_shape"][1])
    weight = next(
        segment
        for segment in linear["runtime_parameters"]["segments"]
        if segment["name"] == "weight"
    )
    weight["count"] -= weight_count
    linear["runtime_parameters"]["parameter_count"] -= weight_count

    def synthetic_payload(_data, layer, **_kwargs):
        assert layer == 1
        payload["product_tree"] = _product_tree_render_payload(_data, layer)
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(qualified_path))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            "h1_reverse",
            target="sm_120",
            cache_root=str(tmp_path / "cache"),
            evaluator=evaluator,
        )
    finally:
        del evaluator

    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk
    from symmetrix.mh1_pipeline_walk import reverse_panel_parameters

    pack = _node_layers_of(data, 1)
    tensors = _synthetic_tensors(np.random.default_rng(157), pack, num_nodes=7)
    packed_linear = pack["linears"]["linear_up"]
    packed_linear["instructions"].pop()
    source_width = int(packed_linear["output_dimension"])
    input_width = int(packed_linear["input_dimension"])
    covered = {
        int(packed_linear["input_blocks"][int(path["input_block"])]["offset"]) + offset
        for path in packed_linear["instructions"]
        for offset in range(
            int(packed_linear["input_blocks"][int(path["input_block"])]["multiplicity"])
            * int(packed_linear["input_blocks"][int(path["input_block"])]["components"])
        )
    }
    uncovered = sorted(set(range(input_width)) - covered)
    assert uncovered
    source = (
        np.random.default_rng(163).standard_normal(7 * source_width).astype(np.float32)
    )
    parameters = tensors["parameters"]
    panels = reverse_panel_parameters(pack, parameters)
    walker = Mh1DeviceWalk({"h1_reverse": record})
    try:
        source_ptr = walker._alloc(source)
        panels_ptr = walker._alloc(panels)
        parameters_ptr = walker._alloc(parameters)
        correction_ptr = walker._empty(np.float32, 7 * input_width)
        walker._launch_fold(
            record, source_ptr, panels_ptr, correction_ptr, 7, parameters_ptr
        )
        walker._sync()
        actual_arena = walker._copy_out(
            correction_ptr, np.empty(7 * input_width, dtype=np.float32)
        )
    finally:
        walker.close()
    actual = _gather_lmajor(actual_arena, packed_linear["input_blocks"], 7, input_width)
    source_rows = _gather_lmajor(
        source, packed_linear["output_blocks"], 7, source_width
    )
    expected = np.stack(
        [
            _linear_reverse(packed_linear, parameters, source_rows[node])
            for node in range(7)
        ]
    )
    tolerance = 8 * np.finfo(np.float32).eps
    np.testing.assert_allclose(
        actual, expected, rtol=tolerance, atol=tolerance, err_msg="uncovered fold"
    )
    assert np.all(actual[:, uncovered] == 0)


# --------------------------------------------------------------------------
# Cross-process rendered-source determinism.

_RENDER_SCRIPT = """
import json
import sys
from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage
model = json.load(open(sys.argv[1]))
source = render_mh1_pipeline_stage(
    model, sys.argv[2], variant="baseline",
    artifact_id=sys.argv[2] + ":baseline", target=sys.argv[3])
sys.stdout.write(source)
"""


def _render_in_subprocess(model_path, stage, target):
    environment = dict(os.environ)
    return subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT, str(model_path), stage, target],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(REPOSITORY_ROOT),
    )


def _recorded_digest(model_path, stage, target):
    from test_mh1_conditioning_stage_parity import _source_lineage_digest

    result = _render_in_subprocess(model_path, stage, target)
    assert result.returncode == 0, result.stderr
    assert "symmetrix_mh1_" + stage in result.stdout
    return _source_lineage_digest(result.stdout)


@pytest.mark.parametrize("target", ["sm_120", "host"])
@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_rendered_source_is_deterministic_across_processes(
    qualified_model, stage, target
):
    """Cross-process re-render equality, without pinning renderer bytes."""
    _, path = qualified_model
    if target == "sm_120":
        build = _native()._backend_build_info()
        if build["backend"] != "cuda" or not _native()._mh1_cublas_available():
            pytest.skip("the armed SM120 recording requires CUDA with cuBLAS")
    first = _recorded_digest(path, stage, target)
    second = _recorded_digest(path, stage, target)
    assert first == second


_GEMM_DESCRIPTOR_DTYPE = np.dtype([("fields", "<i4", (14,)), ("path_weight", "<f4")])


@pytest.mark.parametrize("kind", (2, 3))
def test_no_tpl_admission_refuses_armed_phase_with_backend_name(kind):
    """An already-armed artifact cannot silently fall back to its SIMT kernel."""

    symmetrix = _native()
    if symmetrix._mh1_cublas_available():
        pytest.skip("requires a build without the active backend BLAS")
    descriptor = np.zeros(1, dtype=_GEMM_DESCRIPTOR_DTYPE)
    descriptor["fields"][0] = [0, 2, 0, 0, 2, 0, 1, 2, 2, 0, 0, 0, int(kind == 3), 0]
    descriptor["path_weight"][0] = 1.0
    executor = symmetrix._Mh1CublasPhaseExecutor()
    try:
        with pytest.raises(RuntimeError) as caught:
            executor.run(descriptor.tobytes(), kind, "no_tpl_phase", 1, 1, 1, 1, 0)
    finally:
        executor.reset()
    message = str(caught.value)
    assert "no_tpl_phase" in message
    backend = str(symmetrix._backend_build_info()["backend"])
    if backend == "hip":
        assert "HIP" in message and "rocBLAS" in message
    else:
        assert "CUDA" in message and "cuBLAS" in message


def _expected_forward_gemm_waves(
    linear,
    *,
    zero_init,
    add_skip=False,
    finalize=True,
):
    """Contract-derived l-major forward descriptors, one per input level.

    ``linear`` is a packed linear (absolute parameter offsets), so ``fields``
    is the renderer's 14-integer ``Mh1GemmDesc`` body in emission order:
    a_prefix, a_width, a_within, c_prefix, c_width, c_within, rows_per_node,
    k, n, b_off, accumulate, bias_off, finalize, add_skip. Levels ascend in l;
    each carries its own first-path weight, so
    no synthetic output tiles or waves are built.
    """
    inputs = _lmajor_levels(linear["input_blocks"], "forward")
    outputs = {
        level["l"]: level
        for level in _lmajor_levels(linear["output_blocks"], "forward")
    }
    by_input = {}
    for instruction in linear["instructions"]:
        block = linear["input_blocks"][int(instruction["input_block"])]
        by_input.setdefault(int(block["l"]), []).append(instruction)
    fields = []
    weights = []
    for level in inputs:
        instructions = by_input.get(level["l"], [])
        if not instructions:
            continue
        output = outputs[level["l"]]
        first = instructions[0]
        weights_in_level = {1.0}
        output_block_index = int(first["output_block"])
        packed_base = sum(
            int(block["multiplicity"]) * int(block["components"])
            for block in linear["output_blocks"][:output_block_index]
        )
        bias_off = (
            int(linear["bias_offset"]) + packed_base
            if int(linear["bias_count"]) and level["l"] == 0
            else -1
        )
        fields.append(
            [
                level["prefix"],
                level["row_width"],
                0,
                output["prefix"],
                output["row_width"],
                0,
                level["rows_per_node"],
                level["row_width"],
                output["row_width"],
                int(linear["weight_offset"]) + int(first["weight_offset"]),
                int(not zero_init),
                bias_off,
                int(finalize and (bias_off >= 0 or add_skip)),
                int(add_skip),
            ]
        )
        weights.append(np.float32(weights_in_level.pop()))
    expected = np.empty(len(fields), dtype=_GEMM_DESCRIPTOR_DTYPE)
    if fields:
        expected["fields"] = fields
        expected["path_weight"] = weights
    return [expected]


def _assert_forward_device_exports(record, data, stage):
    from cuda.bindings import driver as cu
    from symmetrix.mh1_pipeline_device import _FORWARD_PHASE_SUFFIXES

    layer = int(get_stage_spec(stage).layer)
    pack = _node_layers_of(data, layer)
    linears = pack["linears"]
    # Device forward order (M2.1): layer 0 runs linear_1 -> the fused
    # normalized gate (seam finalize + gate in one phase) -> linear_2 ->
    # product; layer 1 runs linear_1 -> its residual GEMM (its own row, beta
    # 0) -> the same register gate -> linear_2 -> product.
    settings = {
        "linear_1_gemm": (linears["linear_1"], True),
        "linear_2_gemm": (linears["linear_2"], True),
        "product_linear_gemm": (pack["product_linear"], True),
    }
    if layer != 0:
        # `linear_res_gemm` owns the residual row: the forward arms it with
        # C = `residual_output` and `zero_init` true (accumulate 0), because the
        # register gate adds the product last instead of accumulating it onto a
        # stored seam. The pre-gate expectation of beta 1 belonged to the design
        # where this GEMM read-modify-wrote `pre_gate`.
        settings["linear_res_gemm"] = (linears["linear_res"], True)
        settings["skip_gemm"] = (linears["skip"], True)
    # FP32 sm_120 routes the armed GEMMs to cuBLAS (kind 2, kind 3 with the
    # bias epilogue); every other GEMM stays on the SIMT kind.
    armed_kinds = {"linear_1_gemm": 2, "linear_2_gemm": 3}
    if layer != 0:
        armed_kinds["linear_res_gemm"] = 2
    descriptor_waves = {}
    for suffix, (linear, zero_init) in settings.items():
        descriptor_waves[suffix] = _expected_forward_gemm_waves(
            linear,
            zero_init=zero_init,
            add_skip=suffix == "product_linear_gemm",
            finalize=suffix not in ("linear_res_gemm", "linear_1_gemm", "skip_gemm"),
        )

    err, module = cu.cuModuleLoadData(Path(record["path"]).read_bytes())
    assert int(err) == 0
    try:
        metadata_stage = "h0_forward_unfactored" if stage == "h0_forward" else stage
        stem = f"symmetrix_mh1_{metadata_stage}"

        def constant(name, dtype, count=1):
            err, address, size = cu.cuModuleGetGlobal(module, name.encode())
            assert int(err) == 0, name
            assert size == np.dtype(dtype).itemsize * count
            values = np.empty(count, dtype=dtype)
            assert int(cu.cuMemcpyDtoH(values, address, size)[0]) == 0
            return values

        phases = []
        for base in _FORWARD_PHASE_SUFFIXES[layer]:
            if base not in descriptor_waves:
                phases.append((base, None, 0))
                continue
            for wave, expected in enumerate(descriptor_waves[base]):
                suffix = base if wave == 0 else f"{base}_wave{wave}"
                kind = armed_kinds.get(base, 1)
                if kind == 3 and not np.any(expected["fields"][:, 12]):
                    kind = 2  # bias-free linear_2 wave: plain cuBLAS product
                phases.append((suffix, expected, kind))
        suffixes = tuple(suffix for suffix, _, _ in phases)
        assert int(constant(f"{stem}_phase_count_v1", np.int32)[0]) == len(suffixes)
        np.testing.assert_array_equal(
            constant(f"{stem}_phase_kind_v1", np.int32, len(suffixes)),
            [kind for _, _, kind in phases],
        )
        names = constant(f"{stem}_phase_names_v1", np.dtype("S64"), len(suffixes))
        assert [name.decode().rstrip("\0") for name in names] == list(suffixes)
        assert (
            int(cu.cuModuleGetGlobal(module, f"{stem}_panel_count_v1".encode())[0]) != 0
        )
        for index, (suffix, expected, _kind) in enumerate(phases):
            err, _function = cu.cuModuleGetFunction(
                module, f"{stem}_phase{index}_{suffix}".encode()
            )
            assert int(err) == 0, (stage, index, suffix)
            if expected is None:
                continue
            name = f"{stem}_phase{index}_{suffix}_desc_v1"
            err, address, size = cu.cuModuleGetGlobal(module, name.encode())
            assert int(err) == 0, name
            assert size == expected.size * _GEMM_DESCRIPTOR_DTYPE.itemsize
            raw = np.empty(size, dtype=np.uint8)
            assert int(cu.cuMemcpyDtoH(raw, address, size)[0]) == 0
            actual = np.frombuffer(raw.tobytes(), dtype=_GEMM_DESCRIPTOR_DTYPE)
            np.testing.assert_array_equal(actual["fields"], expected["fields"])
            np.testing.assert_array_equal(
                actual["path_weight"], expected["path_weight"]
            )

        if layer == 0:
            # M2.1: layer 0 exports no up interlude.
            err, _address, _size = cu.cuModuleGetGlobal(
                module, f"{stem}_up_interlude_count_v1".encode()
            )
            assert int(err) != 0
            return
        up_waves = _expected_forward_gemm_waves(
            linears["linear_up"],
            zero_init=True,
            finalize=False,
        )
        up_phases = [("init", 0, None)]
        up_phases.extend(
            (
                "gemm" if wave == 0 else f"gemm_wave{wave}",
                2,
                expected,
            )
            for wave, expected in enumerate(up_waves)
        )
        up_phases.append(("finalize", 0, None))
        up_stem = f"{stem}_up_interlude"
        up_count = len(up_phases)
        assert int(constant(f"{up_stem}_count_v1", np.int32)[0]) == up_count
        np.testing.assert_array_equal(
            constant(f"{up_stem}_kind_v1", np.int32, up_count),
            [kind for _suffix, kind, _expected in up_phases],
        )
        up_names = constant(f"{up_stem}_names_v1", np.dtype("S64"), up_count)
        assert [name.decode().rstrip("\0") for name in up_names] == [
            suffix for suffix, _kind, _expected in up_phases
        ]
        for suffix, _kind, expected in up_phases:
            phase_stem = f"{up_stem}_{suffix}"
            err, _function = cu.cuModuleGetFunction(module, phase_stem.encode())
            assert int(err) == 0, (stage, suffix)
            if expected is None:
                continue
            name = f"{phase_stem}_desc_v1"
            err, address, size = cu.cuModuleGetGlobal(module, name.encode())
            assert int(err) == 0, name
            assert size == expected.size * _GEMM_DESCRIPTOR_DTYPE.itemsize
            raw = np.empty(size, dtype=np.uint8)
            assert int(cu.cuMemcpyDtoH(raw, address, size)[0]) == 0
            actual = np.frombuffer(raw.tobytes(), dtype=_GEMM_DESCRIPTOR_DTYPE)
            np.testing.assert_array_equal(actual["fields"], expected["fields"])
            np.testing.assert_array_equal(
                actual["path_weight"], expected["path_weight"]
            )
            assert np.all(actual["fields"][:, 2] == 0)  # a_within
            assert np.all(actual["fields"][:, 7] > 0)  # k
            assert np.all(actual["fields"][:, 12] == 0)  # finalize
    finally:
        assert int(cu.cuModuleUnload(module)[0]) == 0


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_official_omat_forward_descriptors_compile_through_nvrtc(stage, tmp_path):
    """The full official contract fits NVRTC's per-constant 64-KiB limit."""
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("official device-target compilation needs a CUDA build")
    official = (
        Path.home() / "tmp/tree-export-20261205/mace-mh-1-omat_pbe-s1024-tree.json"
    )
    if not official.is_file():
        pytest.skip("the official omat_pbe XL export is not installed")
    data = json.loads(official.read_text())
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    descriptor_blocks = re.findall(
        r"__constant__ Mh1GemmDesc (\w+_desc_v1)\[\] = \{\n(.*?)\n\};",
        source,
        flags=re.DOTALL,
    )
    assert descriptor_blocks
    for name, body in descriptor_blocks:
        entries = re.findall(r"^\s*\{([^{}]+)\},$", body, flags=re.MULTILINE)
        assert entries, name
        for entry in entries:
            fields = [field.strip() for field in entry.split(",")]
            assert len(fields) == 15, (stage, name, entry)
            assert int(fields[7]) > 0, (stage, name, "synthetic zero-k descriptor")
        metadata_bytes = len(entries) * _GEMM_DESCRIPTOR_DTYPE.itemsize
        assert metadata_bytes <= 0x10000, (stage, name, metadata_bytes)

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(official))
    try:
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            stage,
            target="sm_120",
            cache_root=str(tmp_path / "official-cache"),
            evaluator=evaluator,
        )
    finally:
        del evaluator
    assert Path(record["path"]).is_file()

    layer = int(get_stage_spec(stage).layer)
    if layer == 0:
        # Layer 0 consumes its reduced table and exports no up interlude.
        return
    pack = _node_layers_of(data, layer)
    tensors = _synthetic_tensors(np.random.default_rng(122), pack, num_nodes=3)
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    actual = _run_device_up_interlude(record, pack, tensors)
    expected = _reference_forward(pack, tensors)[0]
    _assert_close(actual, expected, f"official {stage} up interlude", 2.0e-4)


def test_device_targets_compile_through_nvrtc(qualified_model, tmp_path):
    _mace()
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device-target compilation needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, path = qualified_model
    cache_root = tmp_path / "device-cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    try:
        evaluator.set_streamed_edges("direct")
        from test_mh1 import _mh1_sparse_multiblock_graph

        evaluator.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(1024, 512))
        for stage in NODE_PROGRAM_STAGES:
            record = prepare_mh1_pipeline_stage_artifact(
                data,
                stage,
                target="sm_120",
                cache_root=str(cache_root),
                evaluator=evaluator,
            )
            assert record["target"] == "sm_120"
            assert Path(record["path"]).is_file()
            assert len(record["cubin_sha256"]) == 64
            if stage.endswith("_reverse"):
                from cuda.bindings import driver as cu
                from symmetrix.mh1_pipeline_device import _REVERSE_PHASE_SUFFIXES

                layer = int(get_stage_spec(stage).layer)
                suffixes = _REVERSE_PHASE_SUFFIXES[layer]
                # FP32 sm_120: linear_2/linear_1/linear_res/linear_up are
                # cuBLAS phases (kind 2); product_contract/gate/normalize and
                # add_previous stay SIMT (0). M2.2 exports four h0 phases and
                # eight h1 phases; neither emits a separate density phase.
                expected_kinds = (
                    [0, 2, 0, 2] if layer == 0 else [0, 2, 0, 2, 0, 2, 2, 0]
                )
                err, module = cu.cuModuleLoadData(Path(record["path"]).read_bytes())
                assert int(err) == 0
                try:
                    entry_stage = (
                        "h0_reverse_unfactored" if stage == "h0_reverse" else stage
                    )
                    stem = f"symmetrix_mh1_{entry_stage}"

                    def constant(name, count=1):
                        err, address, size = cu.cuModuleGetGlobal(module, name.encode())
                        assert int(err) == 0, name
                        assert size == 4 * count
                        values = np.empty(count, dtype=np.int32)
                        assert int(cu.cuMemcpyDtoH(values, address, size)[0]) == 0
                        return values

                    assert int(constant(f"{stem}_phase_count_v1")[0]) == len(suffixes)
                    np.testing.assert_array_equal(
                        constant(f"{stem}_phase_kind_v1", len(suffixes)),
                        expected_kinds,
                    )
                    err, address, size = cu.cuModuleGetGlobal(
                        module, f"{stem}_phase_names_v1".encode()
                    )
                    assert int(err) == 0
                    assert size == 64 * len(suffixes)
                    exported_names = np.empty(len(suffixes), dtype=np.dtype("S64"))
                    assert int(cu.cuMemcpyDtoH(exported_names, address, size)[0]) == 0
                    assert [
                        name.decode().rstrip("\0") for name in exported_names
                    ] == list(suffixes)

                    def gemm_constant(name, expected):
                        err, address, size = cu.cuModuleGetGlobal(module, name.encode())
                        assert int(err) == 0, name
                        dtype = _GEMM_DESCRIPTOR_DTYPE
                        assert size == expected.size * dtype.itemsize
                        raw = np.empty(size, dtype=np.uint8)
                        assert int(cu.cuMemcpyDtoH(raw, address, size)[0]) == 0
                        actual = np.frombuffer(raw.tobytes(), dtype=dtype)
                        np.testing.assert_array_equal(
                            actual["fields"], expected["fields"]
                        )
                        np.testing.assert_array_equal(
                            actual["path_weight"], expected["path_weight"]
                        )

                    pack = _node_layers_of(data, layer)
                    descriptor_sets = {}
                    panel_offset = 0
                    for name, linear in zip(
                        (
                            "linear_up_gemm",
                            "linear_res_gemm",
                            "skip_gemm",
                            "linear_1_gemm",
                            "linear_2_gemm",
                            "product_linear_gemm",
                        ),
                        (
                            pack["linears"]["linear_up"],
                            pack["linears"]["linear_res"],
                            pack["linears"]["skip"],
                            pack["linears"]["linear_1"],
                            pack["linears"]["linear_2"],
                            pack["product_linear"],
                        ),
                        strict=True,
                    ):
                        expected, panel_offset = _expected_reverse_descriptors(
                            linear, panel_offset
                        )
                        descriptor_sets[name] = expected
                    assert int(constant(f"{stem}_panel_count_v1")[0]) == panel_offset
                    for index, suffix in enumerate(suffixes):
                        err, _function = cu.cuModuleGetFunction(
                            module, f"{stem}_phase{index}_{suffix}".encode()
                        )
                        assert int(err) == 0, (stage, index, suffix)
                        if suffix in descriptor_sets:
                            expected = descriptor_sets[suffix]
                            gemm_constant(
                                f"{stem}_phase{index}_{suffix}_desc_v1", expected
                            )
                finally:
                    assert int(cu.cuModuleUnload(module)[0]) == 0
            else:
                _assert_forward_device_exports(record, data, stage)
    finally:
        del evaluator


# --------------------------------------------------------------------------
# 5E-1A l-major foundation: descriptor, phase-count, and panel contracts.
#
# These read the rendered sm_120 bytes without compiling (the descriptor
# arrays are the stage's model-static metadata, exactly as the parent's
# load-time host mirror will consume them). Every expectation is derived
# from the projected v4 blocks by an independent implementation of
#   addr = N*prefix(l) + (node*(2l+1)+m)*width(l) + j
# below, never from the renderer's helpers.
# --------------------------------------------------------------------------


def _lmajor_levels(blocks, role):
    levels = []
    prefix = 0
    for block in blocks:
        l = int(block["l"])
        assert int(block["components"]) == 2 * l + 1
        if not levels or levels[-1]["l"] != l:
            levels.append(
                {
                    "l": l,
                    "rows_per_node": 2 * l + 1,
                    "row_width": 0,
                    "prefix": prefix,
                }
            )
        levels[-1]["row_width"] += int(block["multiplicity"])
        prefix += (2 * l + 1) * int(block["multiplicity"])
    return levels


def _expected_reverse_descriptors(linear, panel_offset):
    """Contract-derived reverse descriptors and the next panel offset.

    ``linear`` is a packed linear (absolute parameter offsets). Each active
    output level emits one descriptor backed by a raw
    ``W_out(l) x W_in(l)`` panel shared by every angular row, so ``b_off``
    is that panel's start and the mask indexes the parameter pack by the
    original output ``(target, m)`` — never the panel's weights.
    """
    outputs = _lmajor_levels(linear["output_blocks"], "reverse")
    inputs = {
        level["l"]: level for level in _lmajor_levels(linear["input_blocks"], "reverse")
    }
    by_output = {}
    for instruction in linear["instructions"]:
        block = linear["output_blocks"][int(instruction["output_block"])]
        by_output.setdefault(int(block["l"]), []).append(instruction)
    fields = []
    weights = []
    for level in outputs:
        instructions = by_output.get(level["l"], [])
        if not instructions:
            continue
        input_level = inputs[level["l"]]
        level_weights = {1.0}
        fields.append(
            [
                level["prefix"],
                level["row_width"],
                0,
                input_level["prefix"],
                input_level["row_width"],
                0,
                level["rows_per_node"],
                level["row_width"],
                input_level["row_width"],
                panel_offset,
                0,
                -1,
                0,
                0,
            ]
        )
        weights.append(np.float32(level_weights.pop()))
        panel_offset += level["row_width"] * input_level["row_width"]
    expected = np.empty(len(fields), dtype=_GEMM_DESCRIPTOR_DTYPE)
    if fields:
        expected["fields"] = fields
        expected["path_weight"] = weights
    return expected, panel_offset


def _node_program_linears(data, layer):
    payload = _node_program_render_payload(data, layer)
    program = payload["node_program"]
    linears = dict(program["linears"])
    linears["product_linear"] = program["product"]["linear"]
    return linears


def _rendered_descriptor_arrays(source):
    arrays = {}
    for name, body in re.findall(
        r"__constant__ Mh1GemmDesc (\w+_desc_v1)\[\] = \{\n(.*?)\n\};",
        source,
        flags=re.DOTALL,
    ):
        entries = []
        for entry in re.findall(r"^\s*\{([^{}]+)\},$", body, flags=re.MULTILINE):
            fields = [field.strip() for field in entry.split(",")]
            assert len(fields) == 15, (name, entry)
            numeric = [int(field) for field in fields[:-1]]
            weight = float(fields[-1].replace("Scalar(", "").rstrip(")"))
            entries.append((numeric, weight))
        arrays[name] = entries
    return arrays


def _rendered_int_array(source, name):
    match = re.search(
        r"__constant__ int " + re.escape(name) + r"\[\d+\] = \{([^}]*)\};",
        source,
    )
    assert match is not None, name
    return [int(value) for value in match.group(1).split(",") if value.strip()]


def _expected_forward_lmajor(layers, name):
    linear = layers[name]
    inputs = _lmajor_levels(linear["blocks"]["input"], name)
    outputs = {
        level["l"]: level for level in _lmajor_levels(linear["blocks"]["output"], name)
    }
    by_input = {}
    for instruction in linear["instructions"]:
        block = linear["blocks"]["input"][int(instruction["input_block"])]
        by_input.setdefault(int(block["l"]), []).append(instruction)
    expected = []
    for level in inputs:
        instructions = by_input.get(level["l"], [])
        if not instructions:
            continue
        output = outputs[level["l"]]
        weights = {1.0}
        expected.append(
            {
                "l": level["l"],
                "rows_per_node": level["rows_per_node"],
                "a_prefix": level["prefix"],
                "a_width": level["row_width"],
                "c_prefix": output["prefix"],
                "c_width": output["row_width"],
                "k": level["row_width"],
                "n": output["row_width"],
                "path_weight": weights.pop(),
            }
        )
    return expected


def _expected_reverse_lmajor(layers, name):
    linear = layers[name]
    outputs = _lmajor_levels(linear["blocks"]["output"], name)
    inputs = {
        level["l"]: level for level in _lmajor_levels(linear["blocks"]["input"], name)
    }
    by_output = {}
    for instruction in linear["instructions"]:
        block = linear["blocks"]["output"][int(instruction["output_block"])]
        by_output.setdefault(int(block["l"]), []).append(instruction)
    expected = []
    for level in outputs:
        instructions = by_output.get(level["l"], [])
        if not instructions:
            continue
        input_level = inputs[level["l"]]
        weights = {1.0}
        output_blocks = {
            int(instruction["output_block"]) for instruction in instructions
        }
        assert len(output_blocks) == 1
        expected.append(
            {
                "l": level["l"],
                "rows_per_node": level["rows_per_node"],
                "a_prefix": level["prefix"],
                "a_width": level["row_width"],
                "c_prefix": input_level["prefix"],
                "c_width": input_level["row_width"],
                "k": level["row_width"],
                "n": input_level["row_width"],
                "path_weight": weights.pop(),
            }
        )
    return expected


def _assert_descriptors_match(descriptors, expected):
    assert len(descriptors) == len(expected)
    for (fields, weight), want in zip(descriptors, expected, strict=True):
        (
            a_prefix,
            a_width,
            a_within,
            c_prefix,
            c_width,
            c_within,
            rows_per_node,
            k,
            n,
            _b_off,
            _accumulate,
            _bias,
            _finalize,
            _add_skip,
        ) = fields
        assert a_prefix == want["a_prefix"], (want["l"], "a_prefix")
        assert a_width == want["a_width"], (want["l"], "a_width")
        assert a_within == 0
        assert c_prefix == want["c_prefix"], (want["l"], "c_prefix")
        assert c_width == want["c_width"], (want["l"], "c_width")
        assert c_within == 0
        assert rows_per_node == want["rows_per_node"]
        assert k == want["k"]
        assert n == want["n"]
        assert weight == pytest.approx(want["path_weight"])


@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_lmajor_forward_descriptor_counts_and_address_metadata(qualified_model, stage):
    data, _ = qualified_model
    layer = int(get_stage_spec(stage).layer)
    layers = _node_program_linears(data, layer)
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    arrays = _rendered_descriptor_arrays(source)
    metadata_stage = "h0_forward_unfactored" if stage == "h0_forward" else stage
    suffixes = re.findall(
        rf"__constant__ char symmetrix_mh1_{metadata_stage}_phase_names_v1\[\d+\]\[64\] = \{{([^}}]*)\}};",
        source,
    )[0]
    names = re.findall(r'"([^"]+)"', suffixes)
    if stage == "h0_forward":
        assert "seam_finalize" not in names, names
    assert len(names) == len(set(names)), names
    # M2.2 composes the product linear into the consumers, so both layers end
    # at `product_contract`; only h1_forward keeps the residual GEMM.
    counts = _rendered_int_array(
        source, f"symmetrix_mh1_{metadata_stage}_phase_desc_count_v1"
    )
    assert len(counts) == len(names)
    phase_linears = {
        "linear_res_gemm": "linear_res",
        "linear_1_gemm": "linear_1",
        "linear_2_gemm": "linear_2",
    }
    seen = set()
    for index, name in enumerate(names):
        if name not in phase_linears:
            assert counts[index] == 0, name
            continue
        seen.add(name)
        expected = _expected_forward_lmajor(layers, phase_linears[name])
        descriptors = arrays[
            f"symmetrix_mh1_{metadata_stage}_phase{index}_{name}_desc_v1"
        ]
        assert counts[index] == len(expected), name
        _assert_descriptors_match(descriptors, expected)
        if phase_linears[name] in ("linear_1", "linear_res"):
            # Both producers open a row with beta 0 and no epilogue: linear_1
            # opens pre_gate, and layer 1's linear_res opens its own residual
            # row. The register-resident gate then adds `scale * b1`, the
            # unscaled `b_res`, and that row last, in the seam's order.
            assert all(
                fields[10] == 0 and fields[12] == 0 for fields, _ in descriptors
            ), (stage, name)
    # Layer 0's reduced tables replace the in-stage linear_res producer, so
    # only h1_forward renders that phase.
    expected_seen = set(phase_linears)
    if stage == "h0_forward":
        expected_seen -= {"linear_res_gemm"}
    assert seen == expected_seen


@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_lmajor_reverse_descriptors_share_one_panel_per_l(qualified_model, stage):
    data, _ = qualified_model
    layer = int(get_stage_spec(stage).layer)
    layers = _node_program_linears(data, layer)
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    arrays = _rendered_descriptor_arrays(source)
    metadata_stage = "h0_reverse_unfactored" if stage == "h0_reverse" else stage
    suffixes = re.findall(
        rf"__constant__ char symmetrix_mh1_{metadata_stage}_phase_names_v1\[\d+\]\[64\] = \{{([^}}]*)\}};",
        source,
    )[0]
    names = re.findall(r'"([^"]+)"', suffixes)
    counts = _rendered_int_array(
        source, f"symmetrix_mh1_{metadata_stage}_phase_desc_count_v1"
    )
    assert len(counts) == len(names)
    assert not [name for name in names if "_wave" in name], names
    assert len(names) == (4 if stage == "h0_reverse" else 8)
    expected_panel_count = sum(
        level["row_width"]
        * next(
            input_level["row_width"]
            for input_level in _lmajor_levels(linear["blocks"]["input"], name)
            if input_level["l"] == level["l"]
        )
        for name, linear in layers.items()
        for level in _lmajor_levels(linear["blocks"]["output"], name)
        if any(
            int(linear["blocks"]["output"][int(instruction["output_block"])]["l"])
            == level["l"]
            for instruction in linear["instructions"]
        )
    )
    panel_match = re.search(
        r"__constant__ int symmetrix_mh1_"
        + metadata_stage
        + r"_panel_count_v1 = (\d+);",
        source,
    )
    assert panel_match is not None
    assert int(panel_match.group(1)) == expected_panel_count
    phase_linears = {
        "product_linear_gemm": "product_linear",
        "linear_2_gemm": "linear_2",
        "linear_res_gemm": "linear_res",
        "linear_1_gemm": "linear_1",
        "skip_gemm": "skip",
        "linear_up_gemm": "linear_up",
    }
    seen = set()
    for index, name in enumerate(names):
        linear_name = phase_linears.get(name)
        if linear_name is None:
            assert counts[index] == 0, name
            continue
        seen.add(linear_name)
        expected = _expected_reverse_lmajor(layers, linear_name)
        descriptors = arrays[
            f"symmetrix_mh1_{metadata_stage}_phase{index}_{name}_desc_v1"
        ]
        assert counts[index] == len(expected), name
        _assert_descriptors_match(descriptors, expected)
        assert all(fields[11] == -1 for fields, _ in descriptors)
    assert seen


def test_same_l_paths_targeting_two_output_blocks_are_rejected(qualified_model):
    """The fused KxN descriptor needs exactly one output block per active l."""

    data, _ = qualified_model
    payload = _node_program_render_payload(data, 1)
    linear = payload["node_program"]["linears"]["linear_1"]
    blocks = linear["blocks"]["output"]
    # Duplicate the l=0 output block next to itself, then route the second
    # l=0 instruction to the duplicate: two output blocks for one l would
    # make the fused KxN weight/mask slabs mix unrelated targets.
    original = dict(blocks[0])
    duplicate = dict(original)
    duplicate["offset"] = int(original["offset"]) + int(original["multiplicity"]) * int(
        original["components"]
    )
    blocks.insert(1, duplicate)
    linear["output_written"].insert(1, True)
    linear["dimensions"]["output"] = int(linear["dimensions"]["output"]) + (
        int(original["multiplicity"]) * int(original["components"])
    )
    l0 = [
        index
        for index, instruction in enumerate(linear["instructions"])
        if int(linear["blocks"]["input"][int(instruction["input_block"])]["l"]) == 0
    ]
    assert len(l0) >= 2
    linear["instructions"][l0[1]]["output_block"] = 1
    for instruction in linear["instructions"]:
        if int(instruction["output_block"]) > 1:
            instruction["output_block"] = int(instruction["output_block"]) + 1
    symmetrix = _native()
    with pytest.raises(
        ValueError,
        match="(one output block per l|path_shape is inconsistent with its blocks)",
    ):
        symmetrix._render_mh1_stage_source(
            "h1_forward", "baseline", payload, "sm_120", "float32"
        )


def test_multipath_linear_up_multiple_output_blocks_are_rejected(qualified_model):
    """linear_up carries the same one-output-block-per-active-l contract.

    The up interlude's init/finalize bodies walk every output block of a level
    and the fused KxN descriptor holds one output block per active l, so a
    multi-path linear_up routed to two output blocks of the same l must be
    rejected rather than silently mixing unrelated targets in one slab. The
    qualified model never needs the widened form; this pins the rejection.
    """

    data, _ = qualified_model
    payload = _node_program_render_payload(data, 0)
    linear = payload["node_program"]["linears"]["linear_up"]
    input_blocks = linear["blocks"]["input"]
    output_blocks = linear["blocks"]["output"]
    original_input = dict(input_blocks[0])
    original_output = dict(output_blocks[0])
    original_path = dict(linear["instructions"][0])
    assert int(original_input["multiplicity"]) == 8
    assert int(original_output["multiplicity"]) == 4
    assert original_input["l"] == original_output["l"] == 0
    half_inputs = int(original_input["multiplicity"]) // 2
    half_outputs = int(original_output["multiplicity"]) // 2
    # Split the single l=0 input/output block pair into two blocks of the same
    # l and route one path to each. Both declared extents stay unchanged; only
    # the path split makes the level multi-path with two output blocks.
    input_blocks[0].update({"multiplicity": half_inputs})
    input_blocks.append(
        dict(
            original_input,
            index=len(input_blocks),
            multiplicity=half_inputs,
            offset=int(original_input["offset"]) + half_inputs,
        )
    )
    linear["output_written"].append(True)
    output_blocks[0].update({"multiplicity": half_outputs})
    output_blocks.append(
        dict(
            original_output,
            index=len(output_blocks),
            multiplicity=half_outputs,
            offset=int(original_output["offset"]) + half_outputs,
        )
    )
    linear["instructions"][0].update(
        {
            "input_block": 0,
            "output_block": 0,
            "path_shape": [half_inputs, half_outputs],
        }
    )
    linear["instructions"].append(
        dict(
            original_path,
            index=len(linear["instructions"]),
            input_block=1,
            output_block=1,
            path_shape=[half_inputs, half_outputs],
        )
    )
    weight_count = half_inputs * half_outputs * len(linear["instructions"])
    for segment in linear["runtime_parameters"]["segments"]:
        if segment["name"] == "weight":
            segment["count"] = weight_count
    symmetrix = _native()
    with pytest.raises(
        ValueError,
        match="paths target different output blocks",
    ):
        symmetrix._render_mh1_stage_source(
            "h0_forward", "baseline", payload, "sm_120", "float32"
        )


def test_nonuniform_multipath_path_weight_is_folded_to_unit_scale(qualified_model):
    data, _ = qualified_model
    payload = _node_program_render_payload(data, 1)
    payload["product_tree"] = _product_tree_render_payload(data, 1)
    instructions = payload["node_program"]["linears"]["linear_1"]["instructions"]
    l0 = [
        instruction
        for instruction in instructions
        if int(
            payload["node_program"]["linears"]["linear_1"]["blocks"]["input"][
                int(instruction["input_block"])
            ]["l"]
        )
        == 0
    ]
    assert len(l0) > 1
    symmetrix = _native()
    baseline = symmetrix._render_mh1_stage_source(
        "h1_forward", "baseline", payload, "sm_120", "float32"
    )
    l0[0]["path_weight"] = 0.5
    l0[1]["path_weight"] = 0.25
    source = symmetrix._render_mh1_stage_source(
        "h1_forward", "baseline", payload, "sm_120", "float32"
    )
    assert source == baseline


# --------------------------------------------------------------------------
# 5E-2 slice A: generation-time output-mask resolution (steering F).
# --------------------------------------------------------------------------


def _payload_linears(payload):
    program = payload["node_program"]
    linears = dict(program["linears"])
    linears["product_linear"] = program["product"]["linear"]
    return linears


def _unwritten_l0_skip_model(data):
    """The layer-1 skip with its only instruction removed.

    Its sole output block is an l=0 block, so an unwritten residual is
    `bias * mask`: admissible only when that product is exactly zero.
    """

    model = copy.deepcopy(data)
    linear = model["interactions"][1]["skip_tp"]
    match = re.fullmatch(r"(\d+)x0e", linear["irreps_out"].replace(" ", ""))
    assert match is not None, linear["irreps_out"]
    scalar = int(match.group(1))
    linear["instructions"] = []
    linear["weight"] = {"shape": [0], "values": []}
    linear["bias"] = {"shape": [scalar], "values": [0.0] * scalar}
    return model, linear


def test_projector_resolves_every_output_block_from_the_model(qualified_model):
    """`output_written` is the instruction target set, one flag per block."""

    data, _ = qualified_model
    saw_unwritten = False
    for layer in (0, 1):
        payload = _node_program_render_payload(data, layer)
        for name, linear in _payload_linears(payload).items():
            targets = {
                int(instruction["output_block"])
                for instruction in linear["instructions"]
            }
            assert linear["output_written"] == [
                index in targets for index in range(len(linear["blocks"]["output"]))
            ], (layer, name)
            saw_unwritten = saw_unwritten or not all(linear["output_written"])
    assert saw_unwritten, "the qualified model must exercise an unwritten block"


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0000001, float("nan")])
def test_projector_refuses_a_written_block_with_a_nonunit_mask(qualified_model, value):
    data, _ = qualified_model
    model = copy.deepcopy(data)
    model["interactions"][0]["linear_res"]["output_mask"]["values"][0] = value
    with pytest.raises(ValueError) as error:
        _node_program_render_payload(model, 0)
    message = str(error.value)
    assert "interactions[0].linear_res.output_mask block 0 element 0" in message
    assert repr(value) in message


def test_projector_names_the_offending_block_independently(qualified_model):
    data, _ = qualified_model
    payload = _node_program_render_payload(data, 1)
    linear = payload["node_program"]["linears"]["linear_res"]
    blocks = linear["blocks"]["output"]
    index = max(
        position for position, written in enumerate(linear["output_written"]) if written
    )
    offset = int(blocks[index]["offset"])
    model = copy.deepcopy(data)
    model["interactions"][1]["linear_res"]["output_mask"]["values"][offset] = 0.25
    with pytest.raises(ValueError) as error:
        _node_program_render_payload(model, 1)
    assert (
        f"interactions[1].linear_res.output_mask block {index} element {offset}"
        in str(error.value)
    )


@pytest.mark.parametrize("mask", [0.0, 1.0])
def test_projector_admits_an_unwritten_l_gt_zero_block(qualified_model, mask):
    """An unwritten l>0 block is bias-free, so its mask value cannot matter."""

    data, _ = qualified_model
    found = None
    for layer in (0, 1):
        payload = _node_program_render_payload(data, layer)
        for name, linear in _payload_linears(payload).items():
            for index, (block, written) in enumerate(
                zip(linear["blocks"]["output"], linear["output_written"])
            ):
                if not written and int(block["l"]) > 0:
                    found = (layer, name, index, block)
    assert found is not None, "the qualified model has no unwritten l>0 block"
    layer, name, index, block = found
    model = copy.deepcopy(data)
    definition = (
        model["interactions"][layer][name if name != "skip" else "skip_tp"]
        if name != "product_linear"
        else model["products"][layer]["linear"]
    )
    offset = int(block["offset"])
    extent = int(block["multiplicity"]) * int(block["components"])
    definition["output_mask"]["values"][offset : offset + extent] = [mask] * extent
    resolved = _node_program_render_payload(model, layer)
    linear = _payload_linears(resolved)[name]
    assert linear["output_written"][index] is False


def test_projector_refuses_a_nonzero_unwritten_scalar_bias(qualified_model):
    data, _ = qualified_model
    model, linear = _unwritten_l0_skip_model(data)
    linear["bias"]["values"] = [1.0] * len(linear["bias"]["values"])
    with pytest.raises(ValueError, match="unwritten output"):
        _node_program_render_payload(model, 1)


def test_projector_admits_an_unwritten_scalar_block_with_zero_bias(qualified_model):
    data, _ = qualified_model
    model, _linear = _unwritten_l0_skip_model(data)
    resolved = _node_program_render_payload(model, 1)
    assert resolved["node_program"]["linears"]["skip"]["output_written"] == [False]


def test_renderer_rejects_a_missing_or_malformed_output_resolution(qualified_model):
    data, _ = qualified_model
    payload = _node_program_render_payload(data, 0)
    linears = payload["node_program"]["linears"]
    native = _native()

    missing = copy.deepcopy(payload)
    missing["node_program"]["linears"]["linear_res"].pop("output_written")
    with pytest.raises(ValueError, match="output_written"):
        native._render_mh1_stage_source(
            "h0_forward", "baseline", missing, "host", "float32"
        )

    short = copy.deepcopy(payload)
    short["node_program"]["linears"]["linear_res"]["output_written"] = linears[
        "linear_res"
    ]["output_written"][:-1]
    with pytest.raises(ValueError, match="output_written"):
        native._render_mh1_stage_source(
            "h0_forward", "baseline", short, "host", "float32"
        )

    non_boolean = copy.deepcopy(payload)
    non_boolean["node_program"]["linears"]["linear_res"]["output_written"][0] = 1
    with pytest.raises(ValueError, match="output_written"):
        native._render_mh1_stage_source(
            "h0_forward", "baseline", non_boolean, "host", "float32"
        )


@pytest.mark.parametrize("target", ["host", "sm_120"])
@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_rendered_h_stage_body_has_no_mask_load(qualified_model, stage, target):
    """The projector resolved every mask, so no emitted h body loads one.

    The packaged ABI header inlined ahead of the body still declares the
    shared launch structs' ``output_mask`` pointer (the brief forbids changing
    those structs), so the assertion is over the renderer's own body.
    """

    data, _ = qualified_model
    payload = _node_program_render_payload(
        data,
        int(get_stage_spec(stage).layer),
        with_product_tree=True,
    )
    body = _native()._render_mh1_stage_source(
        stage, "baseline", payload, target, "float32"
    )
    # CUDA shuffle participation is independent of the projected output mask.
    if target == "sm_120":
        body = re.sub(r"\b(?:mh1_warp_mask|__activemask)\b", "", body)
    assert "mask" not in body.lower(), stage


# --------------------------------------------------------------------------
# M2.3 RED: density inside gate/product reverse (G5 — Task 5B ruling).
# Tests must FAIL before the renderer change and pass after.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_m23_reverse_phase_list_has_no_copy_pre_gate(qualified_model, stage):
    """copy_pre_gate must be absent; gate reads retained_pre_gate directly."""
    data, _ = qualified_model
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    names = re.findall(
        r"__constant__ char \w+_phase_names_v1\[\d+\]\[64\] = \{([^}]*)\};",
        source,
    )
    assert names, "no phase_names_v1 constant in source"
    phase_names = re.findall(r'"([^"]+)"', names[0])
    assert "copy_pre_gate" not in phase_names, phase_names


@pytest.mark.parametrize("stage", ["h1_reverse"])
def test_m23_reverse_phase_list_has_normalize_before_linear_1(qualified_model, stage):
    """normalize precedes linear_1_gemm; M2.4 folded the seam dot into it.

    M2.3 placed a separate ``density`` phase after ``linear_1_gemm``; M2.4
    moved the retained-seam dot into ``normalize`` (same arithmetic, same
    order), so h1 now exports no ``density`` phase at all.
    """
    data, _ = qualified_model
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    names = re.findall(
        r"__constant__ char \w+_phase_names_v1\[\d+\]\[64\] = \{([^}]*)\};",
        source,
    )
    assert names, "no phase_names_v1 constant in source"
    phase_names = re.findall(r'"([^"]+)"', names[0])
    assert "normalize" in phase_names, phase_names
    assert "density" not in phase_names, phase_names
    n_idx = phase_names.index("normalize")
    l1_indices = [i for i, n in enumerate(phase_names) if n == "linear_1_gemm"]
    assert l1_indices, "linear_1_gemm missing"
    l1_first = l1_indices[0]
    assert (
        n_idx < l1_first
    ), f"normalize at {n_idx} must precede linear_1_gemm at {l1_first}"


def test_m24_h0_reverse_gate_fuses_residual_reverse_and_normalize(
    qualified_model,
):
    """M2.1: the gate kernel carries layer-0's whole retained-seam dot.

    Layer 0 has no residual producer at all now; the gate's normalize state
    divides G and folds `<G/n, pre_gate_row> - <G/n, h0_residual_row>`,
    keeping h0_reverse at 4 phases.
    """
    data, _ = qualified_model
    source = render_mh1_pipeline_stage(
        data,
        "h0_reverse",
        variant="baseline",
        artifact_id="h0_reverse:baseline",
        target="sm_120",
    )
    names = re.findall(
        r"__constant__ char \w+_phase_names_v1\[\d+\]\[64\] = \{([^}]*)\};",
        source,
    )
    assert names, "no phase_names_v1 constant in source"
    phase_names = re.findall(r'"([^"]+)"', names[0])
    assert "density" not in phase_names, phase_names
    assert "normalize" not in phase_names, phase_names
    assert "linear_res_gemm" not in phase_names, phase_names
    gate_idx = phase_names.index("gate")
    assert gate_idx < phase_names.index("linear_1_gemm")
    marker = f"symmetrix_mh1_h0_reverse_phase{gate_idx}_gate"
    assert marker in source, f"{marker} not found in source"
    start = source.index(marker)
    gate_body = source[start : source.index("\n}\n\n", start) + 3]
    assert "mh1_node_program_linear_res_reverse(" not in gate_body
    assert "__shared__ Scalar mh1_dot_warps[32];" in gate_body
    assert "const Scalar ba_scaled = ba * scale;" in gate_body
    assert "h0_residual_row" in gate_body
    assert "up_adjoint_row" not in gate_body


@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_m23_reverse_phase_count_is_h0_four_h1_eight(qualified_model, stage):
    """Phase count is 4 (h0) / 8 (h1) after the M2.2 composed tables."""
    data, _ = qualified_model
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    names = re.findall(
        r"__constant__ char \w+_phase_names_v1\[\d+\]\[64\] = \{([^}]*)\};",
        source,
    )
    assert names, "no phase_names_v1 constant in source"
    phase_names = re.findall(r'"([^"]+)"', names[0])
    expected = 4 if stage == "h0_reverse" else 8
    assert len(phase_names) == expected, (stage, phase_names)


@pytest.mark.parametrize(
    ("stage", "normalize_phase"),
    [("h1_reverse", 4)],
)
def test_m23_normalize_phase_divides_pre_gate_adjoint_and_writes_bias_density(
    qualified_model, stage, normalize_phase
):
    """normalize divides pre_gate_adjoint by normalization; writes bias partial."""
    data, _ = qualified_model
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    marker = f"symmetrix_mh1_{stage}_phase{normalize_phase}_normalize"
    assert marker in source, f"{marker} not found"
    start = source.index(marker)
    end = source.index("\n}\n\n", start) + 3
    body = source[start:end]
    assert "pre_gate_adjoint" in body
    assert "density_adjoint" in body
    assert "normalization" in body


def test_m23_density_adjoint_via_transpose_identity_matches_reference(
    node_program_setup, device_node_records
):
    """h1: ``density_adjoint = -density_scale * dot(messages, message_adjoint) / n``.

    ``G`` is the pre-divide adjoint and ``message_adjoint`` is post-divide.
    This fixture has zero ``linear_1`` bias, leaving only the path term. h0
    left this list because M2.4 Task 3 moved it to the retained-seam identity,
    which does not read message_adjoint; that arm is pinned by the Richardson
    FD oracle and ``test_device_density_phase_is_block_cooperative``. The
    M2.4 fold makes ``n = 1 + density_scale*density`` and ``linear_1`` in the
    arena already carry ``1/alpha``, so the identity uses the derived scalar.
    """
    stage = "h1_reverse"
    pack, tensors = _stage_case(node_program_setup, stage, 173, 13)
    normalization_offset = int(pack["normalization_offset"])
    # Read the derived scalar from the synthetic parameter array —
    # _synthetic_tensors draws both closing scalars from uniform(0.8, 1.2), so
    # the density arm is live. Using data["interactions"] would give the
    # QUALIFIED_SHAPE model's beta=0 and mismatch the kernel.
    density_scale = float(tensors["parameters"][normalization_offset + 1])
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    phased, monolithic = _run_device_reverse_pair(
        device_node_records[stage], stage, pack, tensors, up, pre_gate, interaction
    )
    num_nodes = int(tensors["num_nodes"])
    node_density = np.asarray(tensors["node_density"], dtype=np.float32)
    normalization = np.float32(1.0) + np.float32(density_scale) * node_density
    # messages and message_adjoint are L-major: level l occupies a contiguous
    # [num_nodes * rows_per_node * row_width] slab before level l+1.
    # A flat reshape to [num_nodes, message_width] is wrong for multi-level layouts.
    # Compute the per-node inner product by summing each level's slab.
    messages = np.asarray(tensors["messages"], dtype=np.float32)
    input_blocks = pack["linears"]["linear_1"]["input_blocks"]

    def _dot_lmajor(msg_arr, madj_arr):
        """L-major per-node dot: sum over all level slabs."""
        d = np.zeros(num_nodes, dtype=np.float64)
        for level in _lmajor_levels_of(input_blocks):
            prefix = int(level["prefix"])
            extent = int(level["q"]) * int(level["W"])
            start = num_nodes * prefix
            sm = msg_arr[start : start + num_nodes * extent].reshape(num_nodes, extent)
            sa = madj_arr[start : start + num_nodes * extent].reshape(num_nodes, extent)
            d += np.sum(sm * sa, axis=1)
        return d.astype(np.float32)

    # Phased: message_adjoint = linear_1^T(G/N); dot = dot(m, linear_1^T(G/N)) = dot(linear_1(m), G/N)
    # density_adjoint = -density_scale * dot(m, m_adj) / N (the /N collapses with the normalization^-1 below)
    phased_madj = np.asarray(phased["message_adjoint"], dtype=np.float32)
    expected_phased = (
        -np.float32(density_scale) * _dot_lmajor(messages, phased_madj) / normalization
    )
    _assert_close(
        phased["density_adjoint"],
        expected_phased,
        f"{stage} phased transpose-identity density_adjoint",
        2.0e-4,
    )
    # Monolithic uses G (before /N) so its message_adjoint = linear_1^T(G); same identity holds
    # because: density_adjoint = -density_scale * dot(G, linear_1(m)) / N^2
    #        = -density_scale * dot(m, linear_1^T(G)) / N^2
    # But its message_adjoint is linear_1^T(G/N) (normalize runs first in the monolithic device
    # kernel too), so the same formula applies — verify against its own message_adjoint.
    mono_madj = np.asarray(monolithic["message_adjoint"], dtype=np.float32)
    expected_mono = (
        -np.float32(density_scale) * _dot_lmajor(messages, mono_madj) / normalization
    )
    _assert_close(
        monolithic["density_adjoint"],
        expected_mono,
        f"{stage} monolithic transpose-identity density_adjoint",
        2.0e-4,
    )


def _m4_phase_names(data, entry_stage):
    stage = entry_stage.removesuffix("_unfactored")
    source = render_mh1_pipeline_stage(
        data,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:baseline",
        target="sm_120",
    )
    match = re.search(
        rf"__constant__ char symmetrix_mh1_{entry_stage}_phase_names_v1"
        rf"\[\d+\]\[64\] = \{{([^}}]*)\}};",
        source,
    )
    assert match is not None, entry_stage
    return tuple(re.findall(r'"([^"]+)"', match.group(1)))


def test_m42_factored_h0_phase_semantics_drop_seam_and_linear_1(qualified_model):
    """Layer 0's gate is register-resident, so neither entry keeps the seam.

    Factored h0 exports the gate, the interaction GEMM and the product
    contract; the legacy entry prepends its own `linear_1_gemm`. Asserting the
    exact tuples catches a reintroduced `seam_finalize` in either entry, which
    is the regression the register-resident gate would otherwise hide.
    """

    data, _ = qualified_model
    factored = _m4_phase_names(data, "h0_forward")
    unfactored = _m4_phase_names(data, "h0_forward_unfactored")
    assert factored == ("gate", "linear_2_gemm", "product_contract")
    assert unfactored == (
        "linear_1_gemm",
        "gate",
        "linear_2_gemm",
        "product_contract",
    )
    for names in (factored, unfactored):
        assert "seam_finalize" not in names
        assert "linear_res_gemm" not in names


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_m42_h0_projection_matches_numpy_with_contiguous_level_strides(
    qualified_model, node_program_setup, tmp_path, precision
):
    """A wrong Q operand, level base, or output stride changes real numbers."""

    from symmetrix.mh1_pipeline_walk import (
        launch_l0_radial_forward,
        project_l0_pre_gate,
    )
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, graph, harmonics = _factored_case(data, [0, 1], precision=precision)
    launch_record = prepare_mh1_pipeline_stage_artifact(
        data,
        "r0_forward",
        target="host",
        cache_root=str(tmp_path),
        precision=precision,
    )
    launch_l0_radial_forward(launch_record, graph, harmonics, prepared)
    pack = node_program_setup["packs"][0]
    actual = project_l0_pre_gate(prepared, pack)
    assert actual is prepared["pre_gate"]
    assert actual.flags.c_contiguous
    nodes = int(graph["num_nodes"])
    for level, q in enumerate(prepared["Q"]):
        rows = 2 * level + 1
        width = q.shape[1]
        phi_begin, phi_end = prepared["level_offsets"][level : level + 2]
        assert phi_end - phi_begin == nodes * rows * prepared["K0"]
        out_begin, out_end = prepared["pre_gate_offsets"][level : level + 2]
        assert out_end - out_begin == nodes * rows * width
        phi = prepared["phi0"][phi_begin:phi_end].reshape(nodes * rows, -1)
        expected = phi @ np.asarray(q, dtype=actual.dtype)
        np.testing.assert_allclose(
            actual[out_begin:out_end].reshape(nodes * rows, width),
            expected,
            rtol=2e-5 if precision == "float32" else 2e-13,
            atol=2e-6 if precision == "float32" else 2e-13,
        )


def test_m42_gapped_h0_projection_selects_named_legacy_fallback(
    qualified_model, node_program_setup
):
    """A gapped Phi0 layout must run legacy h0, never a strided projection."""

    from symmetrix.mh1_pipeline_walk import (
        launch_l0_node_forward,
        launch_node_program_forward,
    )
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, _graph, _harmonics = _factored_case(data, [0, 1])
    prepared["level_offsets"] = prepared["level_offsets"].copy()
    prepared["level_offsets"][1:] += 1
    pack, tensors = _stage_case(node_program_setup, "h0_forward", 1701, 7)
    h0 = _h0_tables(pack, tensors)
    kwargs = {
        "up": h0["up"],
        "node_species": h0["species"],
        "h0_residual": h0["residual"],
        "h0_residual_width": h0["residual_width"],
        "h0_skip_rows": h0["skip"],
    }
    expected = launch_node_program_forward(
        node_program_setup["records"]["h0_forward"], pack, tensors, **kwargs
    )
    actual = launch_l0_node_forward(
        node_program_setup["records"]["h0_forward"],
        pack,
        tensors,
        prepared,
        **kwargs,
    )
    assert prepared["fallback"].startswith(
        "h0_forward_unfactored: factored h0 requires contiguous"
    )
    for observed, wanted in zip(actual, expected, strict=True):
        _assert_bit_identical(observed, wanted, "named legacy h0 fallback")


def _m4_projected_h0_reference(
    pack, tensors, raw_pre_gate, h0, dtype, include_skip=False
):
    """Independent seam/gate/linear_2/product oracle after Phi0 @ Q."""

    nodes = int(tensors["num_nodes"])
    linear_1 = pack["linears"]["linear_1"]
    linear_2 = pack["linears"]["linear_2"]
    raw_rows = _gather_lmajor(
        raw_pre_gate,
        linear_1["output_blocks"],
        nodes,
        int(linear_1["output_dimension"]),
    )
    parameters = np.asarray(tensors["parameters"], dtype=dtype)
    pre_rows = np.zeros((nodes, int(linear_1["output_dimension"])), dtype=dtype)
    interaction_rows = np.zeros((nodes, int(linear_2["output_dimension"])), dtype=dtype)
    output_rows = np.zeros(
        (nodes, int(pack["product"]["output_dimension"])), dtype=dtype
    )
    for node in range(nodes):
        residual_row = np.asarray(h0["residual"][h0["species"][node]], dtype=np.float32)
        pre_rows[node] = raw_rows[node].astype(dtype)
        gate_input = _pregate_register_row(
            pack,
            raw_rows[node],
            tensors["node_density"][node],
            residual_row,
            parameters=tensors["parameters"],
        )
        gated = _gate_forward(pack["gate"], gate_input).astype(dtype)
        interaction_rows[node] = _linear_forward(
            linear_2, parameters.astype(np.float32), gated.astype(np.float32)
        ).astype(dtype)
        output_rows[node] = _product_contract(
            pack["product"], pack["product_parameters"], interaction_rows[node]
        ).astype(dtype)
        if include_skip:
            skip = np.asarray(h0["skip"][h0["species"][node]], dtype=dtype)
            output_rows[node, : skip.size] += skip
    return (
        np.asarray(h0["up"], dtype=dtype),
        _scatter_lmajor(
            output_rows,
            pack["product_linear"]["output_blocks"],
            int(pack["product"]["output_dimension"]),
        ),
        _scatter_lmajor(
            pre_rows,
            linear_1["output_blocks"],
            int(linear_1["output_dimension"]),
        ),
        _scatter_lmajor(
            interaction_rows,
            linear_2["output_blocks"],
            int(linear_2["output_dimension"]),
        ),
    )


def _m4_h0_stage_inputs(data, prepared, graph, precision):
    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation

    walk = Mh1WalkPreparation(data, precision=precision)
    pack = prepared["_h0_pack"]
    pack["product_parameters"] = walk.layers[0]["product_parameters"]
    species = np.asarray(graph["node_types"], dtype=np.int32)
    rows = len(data["model_indices"])
    reduced = walk.reduced_arrays
    up_width = int(pack["linears"]["linear_up"]["output_dimension"])
    residual = np.asarray(
        reduced["h0_residual"], dtype=_pipeline_dtype(precision)
    ).reshape(rows, -1)
    h0 = {
        "up": np.asarray(reduced["h0_up"], dtype=_pipeline_dtype(precision))
        .reshape(rows, up_width)[species]
        .reshape(-1),
        "residual": residual,
        "skip": np.asarray(
            reduced["h0_skip"], dtype=_pipeline_dtype(precision)
        ).reshape(rows, -1),
        "species": species,
        "residual_width": int(residual.shape[1]),
    }
    tensors = {
        "num_nodes": int(graph["num_nodes"]),
        "parameters": walk.layers[0]["parameters"],
        "product_parameters": walk.layers[0]["product_parameters"],
        "layer_input": walk.embedding(graph["node_types"]),
        "messages": np.zeros(0, dtype=_pipeline_dtype(precision)),
        "node_density": prepared["density"],
    }
    return pack, tensors, h0


def _pipeline_dtype(precision):
    return np.dtype(np.float64 if precision == "float64" else np.float32)


def test_m42_gapped_fp64_fallback_preserves_precision_and_output_canaries(
    qualified_model, node_program_setup, tmp_path, monkeypatch
):
    """Legacy fallback must allocate FP64 outputs without suppressing fallback."""

    from symmetrix import mh1_pipeline_walk as walk
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, _graph, _harmonics = _factored_case(data, [0, 1], precision="float64")
    prepared["level_offsets"] = prepared["level_offsets"].copy()
    prepared["level_offsets"][1:] += 1
    pack, tensors = _stage_case(node_program_setup, "h0_forward", 1703, 7)
    tensors = {
        key: value.astype(np.float64)
        if isinstance(value, np.ndarray) and value.dtype == np.dtype(np.float32)
        else value
        for key, value in tensors.items()
    }
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    record = prepare_mh1_pipeline_stage_artifact(
        data,
        "h0_forward",
        target="host",
        cache_root=str(tmp_path),
        precision="float64",
    )
    h0 = _h0_tables(pack, tensors, dtype=np.float64)
    kwargs = {
        "up": h0["up"],
        "node_species": h0["species"],
        "h0_residual": h0["residual"],
        "h0_residual_width": h0["residual_width"],
        "h0_skip_rows": h0["skip"],
    }
    expected = _run_forward_stage(record, pack, tensors, dtype=np.float64, up=h0["up"])[
        :4
    ]

    guarded = []
    original_full = walk.np.full
    original_zeros = walk.np.zeros

    def guarded_allocation(original, shape, *args, **kwargs):
        size = int(shape)
        storage = original(3 * size, *args, **kwargs)
        guarded.append((storage, size))
        return storage[size : 2 * size]

    monkeypatch.setattr(
        walk.np,
        "full",
        lambda shape, *args, **kwargs: guarded_allocation(
            original_full, shape, *args, **kwargs
        ),
    )
    monkeypatch.setattr(
        walk.np,
        "zeros",
        lambda shape, *args, **kwargs: guarded_allocation(
            original_zeros, shape, *args, **kwargs
        ),
    )
    actual = walk.launch_l0_node_forward(record, pack, tensors, prepared, **kwargs)
    for storage, size in guarded:
        expected_guard = original_full(size, walk._SENTINEL, dtype=storage.dtype)
        if np.count_nonzero(storage[:size]) == 0:
            expected_guard.fill(0)
        np.testing.assert_array_equal(storage[:size], expected_guard)
        np.testing.assert_array_equal(storage[2 * size :], expected_guard)
    assert prepared["fallback"].startswith("h0_forward_unfactored:")
    assert prepared["factored_h0_fallback_count"] == 1
    for observed, wanted in zip(actual, expected, strict=True):
        assert observed.dtype == np.dtype(np.float64)
        _assert_bit_identical(observed, wanted, "FP64 named legacy h0 fallback")


def test_m42_factored_h0_retains_seam_gate_linear_2_and_product(
    qualified_model, tmp_path
):
    from symmetrix.mh1_pipeline_walk import (
        launch_l0_node_forward,
        launch_l0_radial_forward,
        project_l0_pre_gate,
    )
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    precision = "float32"
    prepared, graph, harmonics = _factored_case(data, [0, 1], precision=precision)
    r0_record = prepare_mh1_pipeline_stage_artifact(
        data,
        "r0_forward",
        target="host",
        cache_root=str(tmp_path / "r0"),
        precision=precision,
    )
    h0_record = prepare_mh1_pipeline_stage_artifact(
        data,
        "h0_forward",
        target="host",
        cache_root=str(tmp_path / "h0"),
        precision=precision,
    )
    launch_l0_radial_forward(r0_record, graph, harmonics, prepared)
    raw = project_l0_pre_gate(prepared, prepared["_h0_pack"]).copy()
    pack, tensors, h0 = _m4_h0_stage_inputs(data, prepared, graph, precision)
    actual = launch_l0_node_forward(
        h0_record,
        pack,
        tensors,
        prepared,
        up=h0["up"],
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
        h0_skip_rows=h0["skip"][h0["species"]],
    )
    expected = _m4_projected_h0_reference(
        pack, tensors, raw, h0, _pipeline_dtype(precision)
    )
    for observed, wanted, name in zip(
        (actual[2], actual[3], actual[1], actual[0]),
        (expected[2], expected[3], expected[1], expected[0]),
        ("pre_gate", "interaction", "output", "up"),
        strict=True,
    ):
        np.testing.assert_allclose(
            observed,
            wanted,
            rtol=3e-5 if precision == "float32" else 3e-13,
            atol=3e-6 if precision == "float32" else 3e-13,
            err_msg=name,
        )
    assert prepared["factored_h0_forward_launch_count"] == 2
    assert prepared["factored_h0_fallback_count"] == 0


def test_m43_factored_h0_reverse_phase_tuple_omits_only_linear_1(qualified_model):
    """Factored h0 stops at pre_gate_adjoint; legacy retains its transpose."""

    data, _ = qualified_model
    assert _m4_phase_names(data, "h0_reverse") == (
        "product_contract",
        "linear_2_gemm",
        "gate",
    )
    assert _m4_phase_names(data, "h0_reverse_unfactored") == (
        "product_contract",
        "linear_2_gemm",
        "gate",
        "linear_1_gemm",
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_m43_phi0_adjoint_matches_independent_numpy_q_transpose(
    qualified_model, precision
):
    """A transposed operand, wrong level base, or wrong K0 fails numerically."""

    from symmetrix.mh1_pipeline_walk import project_l0_phi0_adjoint
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, graph, _harmonics = _factored_case(data, [0, 1], precision=precision)
    dtype = _pipeline_dtype(precision)
    nodes = int(graph["num_nodes"])
    rng = np.random.default_rng(4301)
    pre_gate_adjoint = np.ascontiguousarray(
        rng.standard_normal(prepared["pre_gate"].size), dtype=dtype
    )
    prepared["dphi0"].fill(777)
    actual = project_l0_phi0_adjoint(prepared, prepared["_h0_pack"], pre_gate_adjoint)
    assert actual is prepared["dphi0"]
    for level, q_transpose in enumerate(prepared["Q_transpose"]):
        rows = 2 * level + 1
        width = prepared["Q"][level].shape[1]
        in_begin, in_end = prepared["pre_gate_offsets"][level : level + 2]
        out_begin, out_end = prepared["level_offsets"][level : level + 2]
        adjoint = pre_gate_adjoint[in_begin:in_end].reshape(nodes * rows, width)
        expected = adjoint @ np.asarray(q_transpose, dtype=dtype)
        np.testing.assert_allclose(
            actual[out_begin:out_end].reshape(nodes * rows, prepared["K0"]),
            expected,
            rtol=2e-5 if precision == "float32" else 2e-13,
            atol=2e-6 if precision == "float32" else 2e-13,
        )


def test_m43_factored_h0_reverse_parity_and_no_message_adjoint(
    qualified_model, node_program_setup, tmp_path
):
    """The factored seam matches legacy density without emitting d(messages)."""
    if _native()._backend_build_info()["backend"] == "hip":
        pytest.skip(
            "the legacy radial oracle requires the whole-module CUDA/host route"
        )

    from symmetrix.mh1_pipeline_walk import (
        Mh1WalkPreparation,
        launch_l0_node_forward,
        launch_l0_node_reverse,
        launch_l0_radial_forward,
        launch_node_program_forward,
        launch_node_program_reverse,
        launch_radial_forward,
    )
    from symmetrix.mh1_pipeline_stages import _radial_render_payload
    from test_mh1_radial_stage_parity import (
        _factored_case,
        _synthetic_tensors,
        _two_species_graph,
    )

    data, model_path = qualified_model
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    pack, tensors, h0 = _m4_h0_stage_inputs(data, prepared, graph, "float32")
    rng = np.random.default_rng(4302)
    tensors["layer_output_adjoint"] = np.ascontiguousarray(
        rng.standard_normal(
            int(pack["product"]["output_dimension"]) * graph["num_nodes"]
        ),
        dtype=np.float32,
    )
    tensors["parameters"] = tensors["parameters"].copy()
    tensors["parameters"][int(pack["normalization_offset"]) + 1] = np.float32(0.0788)
    pack["parameters"] = tensors["parameters"]
    r0_record = prepare_mh1_pipeline_stage_artifact(
        data, "r0_forward", target="host", cache_root=str(tmp_path / "r0")
    )
    h0_forward_record = prepare_mh1_pipeline_stage_artifact(
        data, "h0_forward", target="host", cache_root=str(tmp_path / "h0-forward")
    )
    launch_l0_radial_forward(r0_record, graph, harmonics, prepared)

    # Phi0 is the factored radial basis, not the legacy convolution output.
    # Produce the latter with the retained radial entry on the identical
    # graph/harmonics and the same per-species up rows used by factored Q.
    native = _native()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    evaluator = native.MACENonlinearKokkosFloat(str(model_path))
    if native._backend_build_info()["backend"] != "hip":
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_two_species_graph())
    radial_table = dict(evaluator.mh1_pair_spline_fixture_tables()["layers"][0])
    radial_table["_coefficients"] = np.asarray(
        radial_table["coefficients"], dtype=np.float32
    )
    del evaluator
    legacy_graph = dict(graph)
    counts = np.asarray(
        [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
    )
    legacy_graph["num_neigh"] = counts
    legacy_graph["first_neigh"] = np.concatenate(
        ([np.int32(0)], np.cumsum(counts, dtype=np.int32))
    ).astype(np.int32)
    interaction = _radial_render_payload(data, 0)["interaction"]
    radial_tensors = _synthetic_tensors(np.random.default_rng(4305), interaction, graph)
    radial_tensors["harmonics_values"] = harmonics
    radial_tensors["neighbor_features"] = h0["up"]
    radial_tensors["output_mask"] = Mh1WalkPreparation(data).layers[0]["mask_ir_mul"]
    legacy_messages, legacy_density = launch_radial_forward(
        r0_record, radial_table, legacy_graph, radial_tensors
    )
    np.testing.assert_allclose(
        prepared["density"], legacy_density, rtol=3e-5, atol=3e-6
    )
    (
        forward_up,
        _output,
        retained_pre_gate,
        retained_interaction,
    ) = launch_l0_node_forward(
        h0_forward_record,
        pack,
        tensors,
        prepared,
        up=h0["up"],
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
        h0_skip_rows=h0["skip"][h0["species"]],
    )
    legacy_forward_tensors = dict(tensors)
    legacy_forward_tensors["messages"] = legacy_messages
    (
        _legacy_up,
        _legacy_output,
        legacy_pre_gate,
        legacy_interaction,
    ) = launch_node_program_forward(
        h0_forward_record,
        pack,
        legacy_forward_tensors,
        up=h0["up"],
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
        h0_skip_rows=h0["skip"][h0["species"]],
    )
    np.testing.assert_allclose(retained_pre_gate, legacy_pre_gate, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(
        retained_interaction, legacy_interaction, rtol=3e-5, atol=3e-6
    )
    record = prepare_mh1_pipeline_stage_artifact(
        data, "h0_reverse", target="host", cache_root=str(tmp_path / "h0-reverse")
    )
    # Both reverse entries consume the same factored forward tape; the legacy
    # direct density arm additionally reads its matched convolution messages.
    legacy_tensors = dict(tensors)
    legacy_tensors["messages"] = legacy_messages
    legacy = launch_node_program_reverse(
        record,
        pack,
        legacy_tensors,
        forward_up,
        retained_pre_gate,
        retained_interaction,
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
    )
    previous, message, up, density, dphi0 = launch_l0_node_reverse(
        record,
        pack,
        tensors,
        prepared,
        forward_up,
        retained_pre_gate,
        retained_interaction,
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
    )
    assert dphi0 is prepared["dphi0"]
    assert np.all(previous == 777)
    assert np.all(message == 777)
    assert np.all(up == 777)
    # The Host legacy entry uses the direct density arm; the factored entry
    # must use the algebraically identical retained-seam identity.
    np.testing.assert_allclose(density, legacy[3], rtol=3e-5, atol=3e-6)


def test_m43_h0_reverse_descriptor_stays_legacy(node_program_setup):
    """Native admission keeps the independent legacy h0 reverse entry."""

    import json

    record = node_program_setup["records"]["h0_reverse"]
    library = _library(record)
    assert getattr(library, "symmetrix_mh1_h0_reverse") is not None
    assert getattr(library, "symmetrix_mh1_h0_reverse_unfactored") is not None
    address = ctypes.addressof(
        ctypes.c_char.in_dll(library, "symmetrix_mh1_stage_descriptor_v1")
    )
    descriptor = json.loads(ctypes.string_at(address))
    assert descriptor["entry_points"] == ["symmetrix_mh1_h0_reverse_unfactored"]


def test_m43_gapped_h0_reverse_selects_named_legacy_fallback(
    qualified_model, node_program_setup, tmp_path
):
    """Unsupported reverse strides retain all legacy adjoints and name fallback."""

    from symmetrix.mh1_pipeline_walk import (
        launch_l0_node_reverse,
        launch_node_program_reverse,
    )
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, graph, _harmonics = _factored_case(data, [0, 1])
    prepared["level_offsets"] = prepared["level_offsets"].copy()
    prepared["level_offsets"][1:] += 1
    pack, tensors = _stage_case(node_program_setup, "h0_reverse", 4304, 6)
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    record = prepare_mh1_pipeline_stage_artifact(
        data, "h0_reverse", target="host", cache_root=str(tmp_path)
    )
    h0 = _h0_tables(pack, tensors)
    expected = launch_node_program_reverse(
        record,
        pack,
        tensors,
        up,
        pre_gate,
        interaction,
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
    )
    actual = launch_l0_node_reverse(
        record,
        pack,
        tensors,
        prepared,
        up,
        pre_gate,
        interaction,
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
    )
    assert actual[-1] is None
    assert prepared["fallback"].startswith(
        "h0_reverse_unfactored: factored h0 requires contiguous"
    )
    for observed, wanted in zip(actual[:4], expected, strict=True):
        _assert_bit_identical(observed, wanted, "legacy h0 reverse fallback")


def test_m43_gapped_fp64_h0_reverse_fallback_preserves_precision_and_canaries(
    qualified_model, node_program_setup, tmp_path, monkeypatch
):
    """A gapped FP64 reverse must select legacy and still compute FP64 adjoints."""

    from symmetrix import mh1_pipeline_walk as walk
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, _graph, _harmonics = _factored_case(data, [0, 1], precision="float64")
    prepared["level_offsets"] = prepared["level_offsets"].copy()
    prepared["level_offsets"][1:] += 1
    pack, tensors = _stage_case(node_program_setup, "h0_reverse", 4306, 6)
    tensors = {
        key: value.astype(np.float64)
        if isinstance(value, np.ndarray) and value.dtype == np.dtype(np.float32)
        else value
        for key, value in tensors.items()
    }
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    record = prepare_mh1_pipeline_stage_artifact(
        data,
        "h0_reverse",
        target="host",
        cache_root=str(tmp_path),
        precision="float64",
    )
    h0 = _h0_tables(pack, tensors, dtype=np.float64)
    rng = np.random.default_rng(4307)
    res_width = int(pack["linears"]["linear_res"]["output_dimension"])
    interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
    nodes = int(tensors["num_nodes"])
    up = h0["up"]
    pre_gate = np.ascontiguousarray(
        rng.standard_normal(nodes * res_width), dtype=np.float64
    )
    interaction = np.ascontiguousarray(
        rng.standard_normal(nodes * interaction_width), dtype=np.float64
    )
    kwargs = {
        "node_species": h0["species"],
        "h0_residual": h0["residual"],
        "h0_residual_width": h0["residual_width"],
    }
    expected = walk.launch_node_program_reverse(
        record,
        pack,
        tensors,
        up,
        pre_gate,
        interaction,
        precision="float64",
        return_pre_gate_adjoint=True,
        **kwargs,
    )

    guarded = []
    original_full = walk.np.full
    original_zeros = walk.np.zeros

    def guarded_allocation(original, shape, *args, **kwargs):
        size = int(shape)
        storage = original(3 * size, *args, **kwargs)
        guarded.append((storage, size))
        return storage[size : 2 * size]

    monkeypatch.setattr(
        walk.np,
        "full",
        lambda shape, *args, **kwargs: guarded_allocation(
            original_full, shape, *args, **kwargs
        ),
    )
    monkeypatch.setattr(
        walk.np,
        "zeros",
        lambda shape, *args, **kwargs: guarded_allocation(
            original_zeros, shape, *args, **kwargs
        ),
    )
    actual = walk.launch_l0_node_reverse(
        record, pack, tensors, prepared, up, pre_gate, interaction, **kwargs
    )
    assert guarded, "the legacy reverse allocated no precision-driven arenas"
    for storage, size in guarded:
        assert storage.dtype == np.dtype(np.float64)
        expected_guard = original_full(size, walk._SENTINEL, dtype=storage.dtype)
        if np.count_nonzero(storage[:size]) == 0:
            expected_guard.fill(0)
        np.testing.assert_array_equal(storage[:size], expected_guard)
        np.testing.assert_array_equal(storage[2 * size :], expected_guard)
    assert prepared["fallback"].startswith(
        "h0_reverse_unfactored: factored h0 requires contiguous"
    )
    assert prepared["factored_h0_fallback_count"] == 1
    assert actual[-1] is None
    for observed, wanted in zip(actual[:4], expected[:4], strict=True):
        assert observed.dtype == np.dtype(np.float64)
        _assert_bit_identical(observed, wanted, "FP64 named legacy h0 reverse fallback")
    assert expected[4].dtype == np.dtype(np.float64)


def test_m43_fp64_factored_h0_reverse_runs_and_projects_qt(qualified_model, tmp_path):
    """Supported Host/FP64 reverse computes dPhi0 instead of refusing."""

    from symmetrix.mh1_pipeline_walk import (
        launch_l0_node_forward,
        launch_l0_node_reverse,
        launch_l0_radial_forward,
        launch_node_program_reverse,
    )
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, graph, harmonics = _factored_case(data, [0, 1], precision="float64")
    r0_record = prepare_mh1_pipeline_stage_artifact(
        data,
        "r0_forward",
        target="host",
        cache_root=str(tmp_path / "r0"),
        precision="float64",
    )
    h0_record = prepare_mh1_pipeline_stage_artifact(
        data,
        "h0_forward",
        target="host",
        cache_root=str(tmp_path / "h0"),
        precision="float64",
    )
    launch_l0_radial_forward(r0_record, graph, harmonics, prepared)
    pack, tensors, h0 = _m4_h0_stage_inputs(data, prepared, graph, "float64")
    rng = np.random.default_rng(4308)
    nodes = int(graph["num_nodes"])
    tensors["layer_output_adjoint"] = np.ascontiguousarray(
        rng.standard_normal(int(pack["product"]["output_dimension"]) * nodes),
        dtype=np.float64,
    )
    forward_up, _output, pre_gate, interaction = launch_l0_node_forward(
        h0_record,
        pack,
        tensors,
        prepared,
        up=h0["up"],
        node_species=h0["species"],
        h0_residual=h0["residual"],
        h0_residual_width=h0["residual_width"],
        h0_skip_rows=h0["skip"][h0["species"]],
    )
    record = prepare_mh1_pipeline_stage_artifact(
        data,
        "h0_reverse",
        target="host",
        cache_root=str(tmp_path / "reverse"),
        precision="float64",
    )
    kwargs = {
        "node_species": h0["species"],
        "h0_residual": h0["residual"],
        "h0_residual_width": h0["residual_width"],
    }
    expected = launch_node_program_reverse(
        record,
        pack,
        tensors,
        forward_up,
        pre_gate,
        interaction,
        factored=True,
        return_pre_gate_adjoint=True,
        precision="float64",
        **kwargs,
    )
    actual = launch_l0_node_reverse(
        record,
        pack,
        tensors,
        prepared,
        forward_up,
        pre_gate,
        interaction,
        **kwargs,
    )
    assert "fallback" not in prepared
    assert prepared["factored_h0_fallback_count"] == 0
    assert prepared["factored_h0_reverse_projection_count"] == 1
    for observed, wanted in zip(actual[:4], expected[:4], strict=True):
        assert observed.dtype == np.dtype(np.float64)
        _assert_bit_identical(observed, wanted, "FP64 factored h0 reverse")
    wanted_dphi0 = np.zeros_like(prepared["dphi0"])
    pre_gate_adjoint = expected[4]
    assert pre_gate_adjoint.dtype == np.dtype(np.float64)
    for level, q_transpose in enumerate(prepared["Q_transpose"]):
        rows = 2 * level + 1
        width = prepared["Q"][level].shape[1]
        in_begin, in_end = prepared["pre_gate_offsets"][level : level + 2]
        out_begin, out_end = prepared["level_offsets"][level : level + 2]
        wanted_dphi0[out_begin:out_end] = (
            pre_gate_adjoint[in_begin:in_end].reshape(nodes * rows, width)
            @ np.asarray(q_transpose, dtype=np.float64)
        ).reshape(-1)
    assert actual[4] is prepared["dphi0"]
    assert actual[4].dtype == np.dtype(np.float64)
    np.testing.assert_allclose(actual[4], wanted_dphi0, rtol=2e-13, atol=2e-13)


def test_m43_device_factored_h0_reverse_projects_qt_without_linear_1(
    qualified_model, node_program_setup, device_node_records
):
    """Real SM120 h0 phases omit linear_1 and cuBLAS produces dPhi0."""

    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, graph, _harmonics = _factored_case(data, [0, 1])
    pack, tensors = _stage_case(node_program_setup, "h0_reverse", 4303, 6)
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    expected = _reference_reverse(
        pack, tensors, pre_gate, interaction, True, seam_density=True, up=up
    )
    record = device_node_records["h0_reverse"]
    walker = Mh1DeviceWalk({"h0_reverse": record})
    try:
        pointers, arrays = _reverse_device_pointers(
            walker, record, "h0_reverse", pack, tensors, up, pre_gate, interaction
        )
        device_prepared = walker.prepare_l0_radial_forward(prepared)
        dphi0_pointer = walker.launch_l0_node_reverse(
            record, 6, pointers, device_prepared
        )
        walker._sync()
        assert dphi0_pointer == device_prepared["dphi0_ptr"]
        pre_gate_adjoint = walker._copy_out(
            pointers["pre_gate_adjoint"], arrays["pre_gate_adjoint"]
        )
        actual = walker._copy_out(
            device_prepared["dphi0_ptr"], device_prepared["dphi0_out"]
        )
        message = walker._copy_out(
            pointers["message_adjoint"], arrays["message_adjoint"]
        )
        density = walker._copy_out(
            pointers["density_adjoint"], arrays["density_adjoint"]
        )
        assert np.all(message == 777)
        _assert_close(density, expected[2], "factored SM120 h0 density", 2e-4)
        assert walker.factored_h0_reverse_projection_count == 1
        assert walker.factored_h0_fallback_count == 0
        assert not any(
            key[0] == "h0_reverse" and b"linear_1_gemm" in key[1]
            for key in walker._functions
        )
        assert any(
            b"symmetrix_mh1_h0_reverse_phase" in key[1] for key in walker._functions
        )
        assert not any(
            b"symmetrix_mh1_h0_reverse_unfactored_phase" in key[1]
            for key in walker._functions
        )
    finally:
        walker.close()
    for level, q_transpose in enumerate(prepared["Q_transpose"]):
        rows = 2 * level + 1
        width = prepared["Q"][level].shape[1]
        in_begin, in_end = prepared["pre_gate_offsets"][level : level + 2]
        out_begin, out_end = prepared["level_offsets"][level : level + 2]
        wanted = pre_gate_adjoint[in_begin:in_end].reshape(
            6 * rows, width
        ) @ np.asarray(q_transpose, dtype=np.float32)
        np.testing.assert_allclose(
            actual[out_begin:out_end].reshape(6 * rows, prepared["K0"]),
            wanted,
            rtol=3e-5,
            atol=3e-6,
        )


def test_m43_device_gapped_h0_reverse_selects_named_legacy_fallback(
    qualified_model, node_program_setup, device_node_records
):
    """Real SM120 gapped reverse runs the legacy entry, skips Q^T, names fallback."""

    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk
    from test_mh1_radial_stage_parity import _factored_case

    data, _ = qualified_model
    prepared, _graph, _harmonics = _factored_case(data, [0, 1])
    prepared["level_offsets"] = prepared["level_offsets"].copy()
    prepared["level_offsets"][1:] += 1
    pack, tensors = _stage_case(node_program_setup, "h0_reverse", 4309, 6)
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    record = device_node_records["h0_reverse"]
    fallback = Mh1DeviceWalk({"h0_reverse": record})
    legacy = Mh1DeviceWalk({"h0_reverse": record})
    try:
        pointers, arrays = _reverse_device_pointers(
            fallback, record, "h0_reverse", pack, tensors, up, pre_gate, interaction
        )
        dphi0 = fallback.launch_l0_node_reverse(record, 6, pointers, prepared)
        fallback._sync()
        assert dphi0 is None
        assert prepared["fallback"].startswith(
            "h0_reverse_unfactored: factored h0 requires contiguous"
        )
        assert fallback.factored_h0_fallback_count == 1
        assert fallback.factored_h0_reverse_projection_count == 0
        assert any(
            b"symmetrix_mh1_h0_reverse_unfactored_phase" in key[1]
            for key in fallback._functions
        )
        assert not any(
            b"symmetrix_mh1_h0_reverse_phase" in key[1] for key in fallback._functions
        )
        legacy_pointers, legacy_arrays = _reverse_device_pointers(
            legacy, record, "h0_reverse", pack, tensors, up, pre_gate, interaction
        )
        legacy._node_program_reverse(record, 6, legacy_pointers, factored=False)
        legacy._sync()
        names = (
            "previous",
            "message_adjoint",
            "up_adjoint",
            "density_adjoint",
            "pre_gate_adjoint",
        )
        for name in names:
            observed = fallback._copy_out(pointers[name], arrays[name])
            wanted = legacy._copy_out(legacy_pointers[name], legacy_arrays[name])
            np.testing.assert_array_equal(
                observed, wanted, err_msg=f"gapped SM120 h0 reverse {name}"
            )
    finally:
        fallback.close()
        legacy.close()


@pytest.mark.hip
def test_hip_rocblas_node_phases_match_simt(tmp_path_factory):
    from test_mh1_pipeline_forward import (
        _assert_factored_matches_legacy as assert_forward_close,
        _bundle_evaluator,
        _execute_precision,
        _graph,
    )
    from test_mh1_pipeline_reverse import (
        _assert_factored_matches_legacy as assert_reverse_close,
        _device_harmonics_reverse,
        _device_reverse_case,
        _factored_pair,
    )
    from symmetrix.mh1_pipeline_artifact import mh1_stage_fingerprint

    holder = _device_reverse_case(
        tmp_path_factory,
        precision="float32",
        evaluator_class=_native().MACENonlinearKokkosFloat,
    )
    simt_evaluator = None
    try:
        target = str(
            _native()._execution_device_execution_environment()["architecture"]
        )
        cache_root = tmp_path_factory.mktemp("hip-simt-node-phases")
        replacements = {}
        for stage in NODE_PROGRAM_STAGES:
            fingerprint = mh1_stage_fingerprint(
                stage,
                variant="baseline",
                model_data=holder["data"],
                target=target,
                precision="float32",
            )
            source = render_mh1_pipeline_stage(
                holder["data"],
                stage,
                variant="baseline",
                artifact_id=f"{stage}:baseline",
                stage_fingerprint=fingerprint["digest"],
                target=target,
                precision="float32",
            )
            simt_source = source.replace(
                "#define MH1_GEMM_CUBLAS 1", "#define MH1_GEMM_CUBLAS 0"
            )
            assert simt_source != source, stage
            replacements[stage] = prepare_mh1_pipeline_stage_artifact(
                holder["data"],
                stage,
                target=target,
                precision="float32",
                cache_root=str(cache_root),
                source_override=simt_source,
                evaluator=holder["evaluator"],
            )
        simt_evaluator = _bundle_evaluator(
            holder,
            replacements,
            evaluator_class=_native().MACENonlinearKokkosFloat,
            model_path=holder["model_path"],
        )
        simt_holder = {**holder, "evaluator": simt_evaluator}
        graph = _graph("hip-rocblas-vs-simt", 1024, 64)
        harmonics = _device_harmonics_reverse(graph)

        blas_forward, _, _ = _execute_precision(
            holder["evaluator"],
            holder,
            graph,
            precision="float32",
            harmonics=harmonics,
        )
        simt_forward, _, _ = _execute_precision(
            simt_evaluator,
            holder,
            graph,
            precision="float32",
            harmonics=harmonics,
        )
        assert_forward_close(simt_forward, blas_forward, dtype=np.float32)

        blas_reverse, _, _, _ = _factored_pair(
            holder,
            graph,
            forward_factored=False,
            request_factored=False,
            harmonics=harmonics,
        )
        simt_reverse, _, _, _ = _factored_pair(
            simt_holder,
            graph,
            forward_factored=False,
            request_factored=False,
            harmonics=harmonics,
        )
        assert_reverse_close(
            simt_reverse, blas_reverse, "hip-rocblas-vs-simt", precision="float32"
        )
    finally:
        del simt_evaluator
        evaluator = holder["evaluator"]
        holder.clear()
        del evaluator


def test_hip_batched_gemm_node_phases_match_rocblas(tmp_path_factory, monkeypatch):
    """The batched-GEMM kernel arm matches the rocBLAS arm end to end.

    The upstream v0.3.x sub-threshold dispatch runs a call's kind-2/3
    descriptors as one custom batched kernel per <= 32 descriptors below the
    tile-count threshold. The threshold environment is read once per
    executor (operator-module load or factored-l0 bind), so each arm's env is
    held while its evaluator is built and first run: the library-forced and
    kernel-forced evaluators of the same prepared bundle run different arms
    of the same contract. Forward and the factored reverse (the l0
    transpose entry included) must agree within the FP32 reassociation
    policy, exactly like the rocBLAS-versus-SIMT comparison above.
    """
    from test_mh1_pipeline_forward import (
        _assert_factored_matches_legacy as assert_forward_close,
        _bundle_evaluator,
        _execute_precision,
        _graph,
    )
    from test_mh1_pipeline_reverse import (
        _assert_factored_matches_legacy as assert_reverse_close,
        _device_harmonics_reverse,
        _device_reverse_case,
        _factored_pair,
    )

    threshold = "SYMMETRIX_MH1_GEMM_TILE_THRESHOLD"
    huge = str(1 << 40)
    monkeypatch.setenv(threshold, "0")
    holder = _device_reverse_case(
        tmp_path_factory,
        precision="float32",
        evaluator_class=_native().MACENonlinearKokkosFloat,
    )
    kernel_evaluator = None
    try:
        monkeypatch.setenv(threshold, huge)
        kernel_evaluator = _bundle_evaluator(
            holder,
            {},
            evaluator_class=_native().MACENonlinearKokkosFloat,
            model_path=holder["model_path"],
        )
        kernel_holder = {**holder, "evaluator": kernel_evaluator}
        graph = _graph("hip-batched-gemm-vs-rocblas", 1024, 64)
        harmonics = _device_harmonics_reverse(graph)

        # Hold each arm's env while its evaluator first runs: executors may
        # freeze at module load or at the first evaluation.
        monkeypatch.setenv(threshold, "0")
        blas_forward, _, _ = _execute_precision(
            holder["evaluator"],
            holder,
            graph,
            precision="float32",
            harmonics=harmonics,
        )
        blas_reverse, _, _, _ = _factored_pair(
            holder,
            graph,
            forward_factored=False,
            request_factored=False,
            harmonics=harmonics,
        )
        monkeypatch.setenv(threshold, huge)
        kernel_forward, _, _ = _execute_precision(
            kernel_evaluator,
            holder,
            graph,
            precision="float32",
            harmonics=harmonics,
        )
        kernel_reverse, _, _, _ = _factored_pair(
            kernel_holder,
            graph,
            forward_factored=False,
            request_factored=False,
            harmonics=harmonics,
        )
        monkeypatch.delenv(threshold, raising=False)

        assert_forward_close(kernel_forward, blas_forward, dtype=np.float32)
        assert_reverse_close(
            kernel_reverse,
            blas_reverse,
            "hip-batched-gemm-vs-rocblas",
            precision="float32",
        )
    finally:
        del kernel_evaluator
        evaluator = holder["evaluator"]
        holder.clear()
        del evaluator


if __name__ == "__main__":
    _mace()
    from test_mh1 import _make_generalized_mh1
    from test_mh1_conditioning_stage_parity import _source_lineage_digest

    _, model = _make_generalized_mh1(QUALIFIED_SHAPE)
    print("ORACLE_SHA256 = {")
    for target in ("host", "sm_120"):
        for stage in NODE_PROGRAM_STAGES:
            source = render_mh1_pipeline_stage(
                model,
                stage,
                variant="baseline",
                artifact_id=f"{stage}:baseline",
                target=target,
            )
            print(f'    ("{stage}", "{target}"): "{_source_lineage_digest(source)}",')
    print("}")
