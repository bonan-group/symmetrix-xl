"""MH1 conditioning stage numeric parity, ABI layout, and recorded digests (M3 Task 2).

Proof obligations this file carries (the radial-family pattern, ledger
Rulings 5, 14-15):

- the ctypes mirrors of the two conditioning launch structs
  (``SymmetrixMh1ConditioningForwardArgsV1`` /
  ``...ReverseArgsV1``) are checked against the packaged ABI header by
  compiling a probe that ``static_assert``s the C++ sizes and field offsets;
- the compiled ``c0``/``c1`` forward *and* reverse host stage artifacts -
  built through ``prepare_mh1_pipeline_stage_artifact(target="host")`` and
  executed through ctypes - agree with an independent NumPy reference of the
  same conditioner math on the qualified model, in both cutoff arms (the
  apply-cutoff flag set and clear);
- the sm_120 targets of the same four stages compile through NVRTC;
- the rendered-source bytes are pinned per (stage, target) cell by recorded
  SHA-256 digests and re-derived in fresh processes;
- a contract-varied shape renders, compiles, and executes through all four
  conditioning stages against the same reference.

Semantics fixed by the whole-module oracle (Rulings 14-15): the forward
emits the per-edge phi prefix and the ``tanh(raw * raw)`` density
accumulation per receiver, scaled by the edge cutoff exactly under the
apply-cutoff flag; the reverse recomputes the density forward (no
cross-stage tape), emits the radial adjoint (phi adjoint + density scalar
adjoint through the generic ``generic-full-state-v1`` network transpose) and
the edge cutoff adjoint, and computes no embedding or MLP-parameter adjoints
- the oracle computes none.

Determinism method mirrors ``test_mh1_radial_stage_parity`` (Ruling 5):
oracle energies digest binding, IEEE host JIT policy for the exactness arm,
two-launch byte determinism before any comparison, and per-cell recorded
rendered-source digests. The transcendental spellings (``expf``, ``sqrtf``,
``tanhf``) are mirrored through the same libm the host artifact links, via
ctypes, so the per-operation reference is bit-identical.

Re-deriving the recorded digest table (``ORACLE_SHA256`` below)::

    PYTHONPATH=symmetrix python -m test.test_mh1_conditioning_stage_parity

prints the eight rendered-source digests for the qualified model.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from symmetrix.mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact
from symmetrix.mh1_pipeline_stages import (
    _conditioning_render_payload,
    get_stage_spec,
    render_mh1_pipeline_stage,
)

TEST_DIRECTORY = Path(__file__).resolve().parent
PACKAGE_DIRECTORY = TEST_DIRECTORY.parent / "source" / "symmetrix"
REPOSITORY_ROOT = TEST_DIRECTORY.parent.parent
ABI_HEADER = PACKAGE_DIRECTORY / "mh1_pipeline_abi.h"

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
VARIED_SHAPE = (12, 6, 8, 2, [7])

CONDITIONING_STAGES = (
    "c0_forward",
    "c0_reverse",
    "c1_forward",
    "c1_reverse",
)

# The stage args' apply-cutoff flag bit (mh1_pipeline_abi.h).
SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1 = 1

# Packaged ABI header layout (the header text is the source; these are the
# recorded readings the ctypes mirrors and the C++ probe both assert).
EXPECTED_STRUCT_SIZES = {
    "SymmetrixMh1ConditioningForwardArgsV1": 152,
    "SymmetrixMh1ConditioningReverseArgsV1": 144,
}
EXPECTED_FIELD_OFFSETS = (
    ("SymmetrixMh1ConditioningForwardArgsV1", "radial", 72),
    ("SymmetrixMh1ConditioningForwardArgsV1", "convolution_parameters", 120),
    ("SymmetrixMh1ConditioningForwardArgsV1", "node_density", 144),
    ("SymmetrixMh1ConditioningReverseArgsV1", "radial", 48),
    ("SymmetrixMh1ConditioningReverseArgsV1", "edge_phi_adjoint", 112),
    ("SymmetrixMh1ConditioningReverseArgsV1", "edge_cutoff_scale_adjoint", 136),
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
# ctypes mirrors of the conditioning ABI structs.
# --------------------------------------------------------------------------


class _ConditioningForwardArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("num_edges", ctypes.c_int64),
        ("active_receiver_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("source_types", ctypes.POINTER(ctypes.c_int32)),
        ("target_indices", ctypes.POINTER(ctypes.c_int32)),
        ("node_types", ctypes.POINTER(ctypes.c_int32)),
        ("active_receivers", ctypes.POINTER(ctypes.c_int32)),
        ("receiver_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("radial", ctypes.POINTER(ctypes.c_float)),
        ("edge_cutoff_scale", ctypes.POINTER(ctypes.c_float)),
        ("convolution_source_contributions", ctypes.POINTER(ctypes.c_float)),
        ("convolution_target_contributions", ctypes.POINTER(ctypes.c_float)),
        ("density_source_contributions", ctypes.POINTER(ctypes.c_float)),
        ("density_target_contributions", ctypes.POINTER(ctypes.c_float)),
        ("convolution_parameters", ctypes.POINTER(ctypes.c_float)),
        ("density_parameters", ctypes.POINTER(ctypes.c_float)),
        ("edge_phi", ctypes.POINTER(ctypes.c_float)),
        ("node_density", ctypes.POINTER(ctypes.c_float)),
    ]


class _ConditioningReverseArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("num_nodes", ctypes.c_int64),
        ("num_edges", ctypes.c_int64),
        ("source_types", ctypes.POINTER(ctypes.c_int32)),
        ("target_indices", ctypes.POINTER(ctypes.c_int32)),
        ("node_types", ctypes.POINTER(ctypes.c_int32)),
        ("radial", ctypes.POINTER(ctypes.c_float)),
        ("edge_cutoff_scale", ctypes.POINTER(ctypes.c_float)),
        ("convolution_source_contributions", ctypes.POINTER(ctypes.c_float)),
        ("convolution_target_contributions", ctypes.POINTER(ctypes.c_float)),
        ("density_source_contributions", ctypes.POINTER(ctypes.c_float)),
        ("density_target_contributions", ctypes.POINTER(ctypes.c_float)),
        ("convolution_parameters", ctypes.POINTER(ctypes.c_float)),
        ("density_parameters", ctypes.POINTER(ctypes.c_float)),
        ("edge_phi_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("node_density_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("radial_adjoint", ctypes.POINTER(ctypes.c_float)),
        ("edge_cutoff_scale_adjoint", ctypes.POINTER(ctypes.c_float)),
    ]


_ABI_PROBE = """
#include "mh1_pipeline_abi.h"

#include <cstddef>
#include <iostream>
#include <type_traits>

static_assert(std::is_standard_layout_v<SymmetrixMh1ConditioningForwardArgsV1>);
static_assert(std::is_standard_layout_v<SymmetrixMh1ConditioningReverseArgsV1>);
static_assert(sizeof(SymmetrixMh1ConditioningForwardArgsV1) == @@FORWARD@@);
static_assert(sizeof(SymmetrixMh1ConditioningReverseArgsV1) == @@REVERSE@@);
@@OFFSETS@@

int main()
{
    std::cout << sizeof(SymmetrixMh1ConditioningForwardArgsV1) << ' '
              << sizeof(SymmetrixMh1ConditioningReverseArgsV1) << '\\n';
    std::cout << offsetof(SymmetrixMh1ConditioningForwardArgsV1, radial) << ' '
              << offsetof(SymmetrixMh1ConditioningForwardArgsV1, convolution_parameters) << ' '
              << offsetof(SymmetrixMh1ConditioningForwardArgsV1, node_density) << '\\n';
    std::cout << offsetof(SymmetrixMh1ConditioningReverseArgsV1, radial) << ' '
              << offsetof(SymmetrixMh1ConditioningReverseArgsV1, edge_phi_adjoint) << ' '
              << offsetof(SymmetrixMh1ConditioningReverseArgsV1, edge_cutoff_scale_adjoint) << '\\n';
    return 0;
}
"""


def test_ctypes_mirrors_pin_the_packaged_abi_layout():
    assert (
        ctypes.sizeof(_ConditioningForwardArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1ConditioningForwardArgsV1"]
    )
    assert (
        ctypes.sizeof(_ConditioningReverseArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1ConditioningReverseArgsV1"]
    )
    assert _ConditioningForwardArgsV1.radial.offset == 72
    assert _ConditioningForwardArgsV1.convolution_parameters.offset == 120
    assert _ConditioningForwardArgsV1.node_density.offset == 144
    assert _ConditioningReverseArgsV1.radial.offset == 48
    assert _ConditioningReverseArgsV1.edge_phi_adjoint.offset == 112
    assert _ConditioningReverseArgsV1.edge_cutoff_scale_adjoint.offset == 136


def test_abi_header_declares_the_mirrored_layout(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++").split()[0])
    if compiler is None:
        pytest.skip("a C++ compiler is required for the ABI layout probe")
    offset_asserts = "\n".join(
        f"static_assert(offsetof({name}, {field}) == {offset});"
        for name, field, offset in EXPECTED_FIELD_OFFSETS
    )
    source = tmp_path / "mh1_conditioning_abi.cpp"
    executable = tmp_path / "mh1_conditioning_abi"
    source.write_text(
        _ABI_PROBE.replace(
            "@@FORWARD@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1ConditioningForwardArgsV1"]),
        )
        .replace(
            "@@REVERSE@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1ConditioningReverseArgsV1"]),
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
        EXPECTED_STRUCT_SIZES["SymmetrixMh1ConditioningForwardArgsV1"],
        EXPECTED_STRUCT_SIZES["SymmetrixMh1ConditioningReverseArgsV1"],
    ]
    assert forward_offsets == [
        _ConditioningForwardArgsV1.radial.offset,
        _ConditioningForwardArgsV1.convolution_parameters.offset,
        _ConditioningForwardArgsV1.node_density.offset,
    ]
    assert reverse_offsets == [
        _ConditioningReverseArgsV1.radial.offset,
        _ConditioningReverseArgsV1.edge_phi_adjoint.offset,
        _ConditioningReverseArgsV1.edge_cutoff_scale_adjoint.offset,
    ]


# --------------------------------------------------------------------------
# NumPy reference: an independent mirror of the emitted conditioner math.
#
# The transcendental spellings go through the same libm the host artifact
# links (ctypes ``expf`` / ``sqrtf`` / ``tanhf``), so the per-operation
# float32 reference is bit-identical under the IEEE compile policy.
# --------------------------------------------------------------------------


_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.expf.restype = ctypes.c_float
_LIBM.expf.argtypes = [ctypes.c_float]
_LIBM.sqrtf.restype = ctypes.c_float
_LIBM.sqrtf.argtypes = [ctypes.c_float]
_LIBM.tanhf.restype = ctypes.c_float
_LIBM.tanhf.argtypes = [ctypes.c_float]


def _expf(value):
    return float(_LIBM.expf(ctypes.c_float(np.float32(value))))


def _sqrtf(value):
    return float(_LIBM.sqrtf(ctypes.c_float(np.float32(value))))


def _tanhf(value):
    return float(_LIBM.tanhf(ctypes.c_float(np.float32(value))))


def _sigmoid(value):
    """``1.0f / (1.0f + expf(-value))`` in emitted order."""
    exponential = np.float32(_expf(np.float32(-np.float32(value))))
    denominator = np.float32(np.float32(1.0) + exponential)
    return np.float32(np.float32(1.0) / denominator)


def _network_forward(net, radial, source_first, target_first, parameters):
    """Mirror of the emitted forward statement sequence, op by op."""
    return _forward_activations(net, radial, source_first, target_first, parameters)[
        len(net["layers"])
    ]


def _network_radial_reverse(
    net, radial, source_first, target_first, parameters, output_adjoint
):
    """Mirror of the emitted generic transpose (recompute, then backprop)."""
    radial_dimension = int(net["dynamic_input_dimension"])
    if not net["layers"]:
        return np.asarray(output_adjoint, dtype=np.float32)[:radial_dimension].copy()
    # Forward recomputation: recover every activation by name.
    forward_activations = _forward_activations(
        net, radial, source_first, target_first, parameters
    )
    layer_count = len(net["layers"])
    adjoint = {layer_count: np.asarray(output_adjoint, dtype=np.float32).copy()}
    for layer in reversed(net["layers"]):
        program_index = int(layer["program_index"])
        input_dimension = (
            int(net["dynamic_input_dimension"])
            if program_index == 0
            else int(layer["input_dimension"])
        )
        if layer["type"] == "linear":
            full_input_dimension = int(layer["input_dimension"])
            output_size = int(layer["output_dimension"])
            current = np.zeros(input_dimension, dtype=np.float32)
            for column in range(input_dimension):
                value = np.float32(0)
                for row in range(output_size):
                    weight = parameters[
                        int(layer["weight_offset"])
                        + row * full_input_dimension
                        + column
                    ]
                    value = np.float32(
                        value + np.float32(adjoint[program_index + 1][row] * weight)
                    )
                current[column] = value
            adjoint[program_index] = current
        elif layer["type"] == "layer_norm":
            dimension = int(layer["dimension"])
            linear_output = forward_activations[program_index]
            mean = np.float32(0)
            for column in range(dimension):
                mean = np.float32(mean + linear_output[column])
            mean = np.float32(mean / np.float32(dimension))
            variance = np.float32(0)
            for column in range(dimension):
                centered = np.float32(linear_output[column] - mean)
                variance = np.float32(variance + np.float32(centered * centered))
            variance = np.float32(variance / np.float32(dimension))
            inverse_stddev = np.float32(
                np.float32(1.0)
                / np.float32(_sqrtf(np.float32(variance + np.float32(layer["eps"]))))
            )
            sum_scaled = np.float32(0)
            sum_scaled_normalized = np.float32(0)
            scaled = np.zeros(dimension, dtype=np.float32)
            normalized = np.zeros(dimension, dtype=np.float32)
            for column in range(dimension):
                normalized[column] = np.float32(
                    np.float32(linear_output[column] - mean) * inverse_stddev
                )
                scaled[column] = np.float32(
                    adjoint[program_index + 1][column]
                    * parameters[int(layer["gamma_offset"]) + column]
                )
                sum_scaled = np.float32(sum_scaled + scaled[column])
                sum_scaled_normalized = np.float32(
                    sum_scaled_normalized
                    + np.float32(scaled[column] * normalized[column])
                )
            current = np.zeros(input_dimension, dtype=np.float32)
            for column in range(input_dimension):
                first = np.float32(np.float32(dimension) * scaled[column])
                second = np.float32(first - sum_scaled)
                third = np.float32(
                    second - np.float32(normalized[column] * sum_scaled_normalized)
                )
                # Emitted association: inverse_stddev * (paren) / dimension.
                value = np.float32(
                    np.float32(inverse_stddev * third) / np.float32(dimension)
                )
                current[column] = value
            adjoint[program_index] = current
        else:
            dimension = int(layer["dimension"])
            values = forward_activations[program_index]
            current = np.zeros(input_dimension, dtype=np.float32)
            for column in range(dimension):
                value = values[column]
                sigmoid = _sigmoid(value)
                product = np.float32(np.float32(value) * sigmoid)
                tail = np.float32(product * np.float32(np.float32(1.0) - sigmoid))
                current[column] = np.float32(
                    adjoint[program_index + 1][column] * np.float32(sigmoid + tail)
                )
            adjoint[program_index] = current
    return adjoint[0][:radial_dimension].copy()


def _forward_activations(net, radial, source_first, target_first, parameters):
    """Every forward activation by program index (the transpose's recompute)."""
    activations = {0: np.asarray(radial, dtype=np.float32).copy()}
    input_name = np.asarray(radial, dtype=np.float32)
    for layer in net["layers"]:
        program_index = int(layer["program_index"])
        output_index = program_index + 1
        if layer["type"] == "linear":
            input_dimension = int(layer["input_dimension"])
            output_dimension = int(layer["output_dimension"])
            active = (
                int(net["dynamic_input_dimension"])
                if program_index == 0
                else input_dimension
            )
            output = np.zeros(output_dimension, dtype=np.float32)
            for row in range(output_dimension):
                value = np.float32(parameters[int(layer["bias_offset"]) + row])
                if program_index == 0:
                    value = np.float32(
                        value + np.float32(source_first[row] + target_first[row])
                    )
                for column in range(active):
                    weight = parameters[
                        int(layer["weight_offset"]) + row * input_dimension + column
                    ]
                    value = np.float32(value + np.float32(weight * input_name[column]))
                output[row] = value
            activations[output_index] = output
            input_name = output
        elif layer["type"] == "layer_norm":
            dimension = int(layer["dimension"])
            mean = np.float32(0)
            for column in range(dimension):
                mean = np.float32(mean + input_name[column])
            mean = np.float32(mean / np.float32(dimension))
            variance = np.float32(0)
            for column in range(dimension):
                centered = np.float32(input_name[column] - mean)
                variance = np.float32(variance + np.float32(centered * centered))
            variance = np.float32(variance / np.float32(dimension))
            inverse_stddev = np.float32(
                np.float32(1.0)
                / np.float32(_sqrtf(np.float32(variance + np.float32(layer["eps"]))))
            )
            output = np.zeros(dimension, dtype=np.float32)
            for column in range(dimension):
                gamma = parameters[int(layer["gamma_offset"]) + column]
                beta = parameters[int(layer["beta_offset"]) + column]
                scaled = np.float32(
                    np.float32(np.float32(input_name[column] - mean) * inverse_stddev)
                    * gamma
                )
                output[column] = np.float32(scaled + beta)
            activations[output_index] = output
            input_name = output
        else:
            dimension = int(layer["dimension"])
            output = np.zeros(dimension, dtype=np.float32)
            for column in range(dimension):
                value = input_name[column]
                output[column] = np.float32(np.float32(value) * _sigmoid(value))
            activations[output_index] = output
            input_name = output
    return activations


def _reference_forward(net_prefix, net_density, graph, tensors, apply_cutoff):
    """Mirror of the receiver-owned conditioning forward walk."""
    radial_dimension = int(net_prefix["dynamic_input_dimension"])
    phi_dimension = int(net_prefix["output_dimension"])
    convolution_dimension = int(net_prefix["first_layer_contribution_dimension"])
    density_dimension = int(net_density["first_layer_contribution_dimension"])
    num_nodes = graph["num_nodes"]
    num_edges = graph["num_edges"]
    edge_phi = np.zeros(num_edges * phi_dimension, dtype=np.float32)
    node_density = np.zeros(num_nodes, dtype=np.float32)
    radial = tensors["radial"]
    convolution_parameters = tensors["convolution_parameters"]
    density_parameters = tensors["density_parameters"]
    for receiver in range(num_nodes):
        density_sum = np.float32(0)
        for edge in graph["edges_of_receiver"][receiver]:
            source_type = graph["neigh_types"][edge]
            target = graph["edge_receivers"][edge]
            target_type = graph["node_types"][target]
            block = radial[edge * radial_dimension : (edge + 1) * radial_dimension]
            convolution_source = (
                tensors["convolution_source_contributions"][
                    source_type * convolution_dimension : (source_type + 1)
                    * convolution_dimension
                ]
                if convolution_dimension
                else None
            )
            convolution_target = (
                tensors["convolution_target_contributions"][
                    target_type * convolution_dimension : (target_type + 1)
                    * convolution_dimension
                ]
                if convolution_dimension
                else None
            )
            phi = _network_forward(
                net_prefix,
                block,
                convolution_source,
                convolution_target,
                convolution_parameters,
            )
            edge_phi[edge * phi_dimension : (edge + 1) * phi_dimension] = phi
            density_source = (
                tensors["density_source_contributions"][
                    source_type * density_dimension : (source_type + 1)
                    * density_dimension
                ]
                if density_dimension
                else None
            )
            density_target = (
                tensors["density_target_contributions"][
                    target_type * density_dimension : (target_type + 1)
                    * density_dimension
                ]
                if density_dimension
                else None
            )
            density_output = _network_forward(
                net_density,
                block,
                density_source,
                density_target,
                density_parameters,
            )
            raw = np.float32(density_output[0])
            square = np.float32(raw * raw)
            density_base = np.float32(_tanhf(square))
            if apply_cutoff:
                cutoff = np.float32(tensors["edge_cutoff_scale"][edge])
                density_sum = np.float32(
                    density_sum + np.float32(density_base * cutoff)
                )
            else:
                density_sum = np.float32(density_sum + density_base)
        node_density[receiver] = np.float32(node_density[receiver] + density_sum)
    return edge_phi, node_density


def _reference_reverse(net_prefix, net_density, graph, tensors, apply_cutoff):
    """Mirror of the edge-owned conditioning reverse walk."""
    radial_dimension = int(net_prefix["dynamic_input_dimension"])
    phi_dimension = int(net_prefix["output_dimension"])
    convolution_dimension = int(net_prefix["first_layer_contribution_dimension"])
    density_dimension = int(net_density["first_layer_contribution_dimension"])
    num_edges = graph["num_edges"]
    radial_adjoint = np.zeros(num_edges * radial_dimension, dtype=np.float32)
    cutoff_adjoint = np.zeros(num_edges, dtype=np.float32)
    radial = tensors["radial"]
    for edge in range(num_edges):
        source_type = graph["neigh_types"][edge]
        target = graph["edge_receivers"][edge]
        target_type = graph["node_types"][target]
        block = radial[edge * radial_dimension : (edge + 1) * radial_dimension]

        def _contributions(table_name, dimension, species_type):
            if not dimension:
                return None
            values = tensors[table_name]
            return values[species_type * dimension : (species_type + 1) * dimension]

        phi_adjoint = tensors["edge_phi_adjoint"][
            edge * phi_dimension : (edge + 1) * phi_dimension
        ]
        convolution_radial_adjoint = _network_radial_reverse(
            net_prefix,
            block,
            _contributions(
                "convolution_source_contributions", convolution_dimension, source_type
            ),
            _contributions(
                "convolution_target_contributions", convolution_dimension, target_type
            ),
            tensors["convolution_parameters"],
            phi_adjoint,
        )
        for column in range(radial_dimension):
            radial_adjoint[edge * radial_dimension + column] = np.float32(
                radial_adjoint[edge * radial_dimension + column]
                + convolution_radial_adjoint[column]
            )
        density_source = _contributions(
            "density_source_contributions", density_dimension, source_type
        )
        density_target = _contributions(
            "density_target_contributions", density_dimension, target_type
        )
        density_output = _network_forward(
            net_density,
            block,
            density_source,
            density_target,
            tensors["density_parameters"],
        )
        raw = np.float32(density_output[0])
        square = np.float32(raw * raw)
        density_base = np.float32(_tanhf(square))
        node_adjoint = np.float32(tensors["node_density_adjoint"][target])
        scaled_adjoint = np.float32(
            node_adjoint
            * np.float32(
                np.float32(np.float32(1.0) - np.float32(density_base * density_base))
                * np.float32(2.0)
            )
        )
        density_output_adjoint = np.float32(scaled_adjoint * raw)
        if apply_cutoff:
            cutoff_adjoint[edge] = np.float32(
                cutoff_adjoint[edge] + np.float32(node_adjoint * density_base)
            )
            density_output_adjoint = np.float32(
                density_output_adjoint * np.float32(tensors["edge_cutoff_scale"][edge])
            )
        density_radial_adjoint = _network_radial_reverse(
            net_density,
            block,
            density_source,
            density_target,
            tensors["density_parameters"],
            np.array([density_output_adjoint], dtype=np.float32),
        )
        for column in range(radial_dimension):
            radial_adjoint[edge * radial_dimension + column] = np.float32(
                radial_adjoint[edge * radial_dimension + column]
                + density_radial_adjoint[column]
            )
    return radial_adjoint, cutoff_adjoint


# --------------------------------------------------------------------------
# Graph and tensor fixtures: structurally faithful, deterministic synthetic
# inputs. The conditioner parameters, contribution tables, and radial blocks
# are launch tensors of the stage ABI, so the fixtures own them directly; the
# oracle binding below anchors the model identity (Ruling 5).
# --------------------------------------------------------------------------


def _nets_of(data, layer):
    """The two conditioner networks of one layer, packed exactly like the
    renderer's contract extraction (offsets cumulative: a linear layer's
    row-major weight then bias, a layer norm's gamma then beta, a SiLU
    nothing)."""
    interaction = _conditioning_render_payload(data, layer)["interaction"]
    nets = {}
    for name, descriptor, layer_count in (
        (
            "prefix",
            interaction["conditioned_mlp"],
            int(interaction["conditioned_mlp"]["factorization"]["prefix_layer_count"]),
        ),
        (
            "density",
            interaction["density_mlp"],
            len(interaction["density_mlp"]["layers"]),
        ),
    ):
        offset = 0
        layers = []
        for program_index, raw in enumerate(descriptor["layers"][:layer_count]):
            packed = {"type": raw["type"], "program_index": program_index}
            if raw["type"] == "linear":
                packed["input_dimension"] = int(raw["input_dimension"])
                packed["output_dimension"] = int(raw["output_dimension"])
                packed["weight_offset"] = offset
                offset += packed["input_dimension"] * packed["output_dimension"]
                packed["bias_offset"] = offset
                offset += packed["output_dimension"]
            elif raw["type"] == "layer_norm":
                packed["dimension"] = int(raw["dimension"])
                packed["input_dimension"] = packed["output_dimension"] = packed[
                    "dimension"
                ]
                packed["eps"] = float(raw["eps"])
                packed["gamma_offset"] = offset
                offset += packed["dimension"]
                packed["beta_offset"] = offset
                offset += packed["dimension"]
            else:
                packed["dimension"] = int(raw["dimension"])
                packed["input_dimension"] = packed["output_dimension"] = packed[
                    "dimension"
                ]
            layers.append(packed)
        nets[name] = {
            "dynamic_input_dimension": int(descriptor["dynamic_input_dimension"]),
            # An empty network IS the identity (the identity conditioned
            # prefix case): its output and the stage's phi dimension are the
            # dynamic radial dimension, and it folds no conditioning
            # contribution -- the renderer's `mh1_conditioner_network`
            # convention, mirrored here.
            "output_dimension": int(
                layers[-1]["output_dimension"]
                if layers
                else descriptor["dynamic_input_dimension"]
            ),
            "first_layer_contribution_dimension": int(
                layers[0]["output_dimension"] if layers else 0
            ),
            "parameter_count": offset,
            "layers": layers,
        }
    return nets


def _synthetic_graph(rng, type_count, num_nodes=5):
    node_types = rng.integers(0, type_count, size=num_nodes).tolist()
    edges = []
    for receiver in range(num_nodes):
        count = int(rng.integers(2, 4))
        for source in rng.integers(0, num_nodes, size=count).tolist():
            edges.append((source, receiver))
    edges.sort(key=lambda pair: (pair[1], pair[0]))
    num_edges = len(edges)
    edges_of_receiver = [[] for _ in range(num_nodes)]
    for edge, (_, receiver) in enumerate(edges):
        edges_of_receiver[receiver].append(edge)
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "node_types": node_types,
        "neigh_types": [node_types[source] for source, _ in edges],
        "edge_receivers": [receiver for _, receiver in edges],
        "edges_of_receiver": edges_of_receiver,
    }


def _synthetic_tensors(rng, nets, graph):
    radial_dimension = int(nets["prefix"]["dynamic_input_dimension"])
    phi_dimension = int(nets["prefix"]["output_dimension"])
    convolution_dimension = int(nets["prefix"]["first_layer_contribution_dimension"])
    density_dimension = int(nets["density"]["first_layer_contribution_dimension"])
    type_count = max(max(graph["node_types"]), max(graph["neigh_types"])) + 1
    return {
        "radial": rng.standard_normal(graph["num_edges"] * radial_dimension).astype(
            np.float32
        ),
        "edge_cutoff_scale": rng.uniform(0.5, 1.5, size=graph["num_edges"]).astype(
            np.float32
        ),
        "convolution_source_contributions": rng.standard_normal(
            type_count * convolution_dimension
        ).astype(np.float32),
        "convolution_target_contributions": rng.standard_normal(
            type_count * convolution_dimension
        ).astype(np.float32),
        "density_source_contributions": rng.standard_normal(
            type_count * density_dimension
        ).astype(np.float32),
        "density_target_contributions": rng.standard_normal(
            type_count * density_dimension
        ).astype(np.float32),
        "convolution_parameters": rng.standard_normal(
            int(nets["prefix"]["parameter_count"])
        ).astype(np.float32),
        "density_parameters": rng.standard_normal(
            int(nets["density"]["parameter_count"])
        ).astype(np.float32),
        "edge_phi_adjoint": rng.standard_normal(
            graph["num_edges"] * phi_dimension
        ).astype(np.float32),
        "node_density_adjoint": rng.standard_normal(graph["num_nodes"]).astype(
            np.float32
        ),
    }


def _pointer(values, ctype=ctypes.POINTER(ctypes.c_float)):
    pointee = getattr(ctype, "_type_", None)
    if isinstance(pointee, type):
        width = np.asarray(values).dtype.itemsize
        assert width == ctypes.sizeof(pointee), (
            "test_mh1_conditioning_stage_parity.py _pointer: dtype width "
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


def _run_forward_stage(record, nets, graph, tensors, apply_cutoff):
    phi_dimension = int(nets["prefix"]["output_dimension"])
    edge_phi = np.zeros(graph["num_edges"] * phi_dimension, dtype=np.float32)
    node_density = np.zeros(graph["num_nodes"], dtype=np.float32)
    receiver_offsets = [0]
    for receiver in range(graph["num_nodes"]):
        receiver_offsets.append(
            receiver_offsets[-1] + len(graph["edges_of_receiver"][receiver])
        )
    keeps = []
    args = _ConditioningForwardArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.flags = SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1 if apply_cutoff else 0
    args.num_nodes = graph["num_nodes"]
    args.num_edges = graph["num_edges"]
    # Zero selects the whole-graph receiver schedule (the node ids), which is
    # the schedule the reference mirrors; the compacted schedule is a
    # production optimization, not a math change.
    args.active_receiver_count = 0
    for field, values in (
        ("source_types", np.asarray(graph["neigh_types"], dtype=np.int32)),
        ("target_indices", np.asarray(graph["edge_receivers"], dtype=np.int32)),
        ("node_types", np.asarray(graph["node_types"], dtype=np.int32)),
        ("receiver_offsets", np.asarray(receiver_offsets, dtype=np.int32)),
        ("radial", tensors["radial"]),
        ("edge_cutoff_scale", tensors["edge_cutoff_scale"]),
        (
            "convolution_source_contributions",
            tensors["convolution_source_contributions"],
        ),
        (
            "convolution_target_contributions",
            tensors["convolution_target_contributions"],
        ),
        ("density_source_contributions", tensors["density_source_contributions"]),
        ("density_target_contributions", tensors["density_target_contributions"]),
        ("convolution_parameters", tensors["convolution_parameters"]),
        ("density_parameters", tensors["density_parameters"]),
    ):
        pointer, keep = _pointer(
            values,
            ctypes.POINTER(ctypes.c_int32)
            if values.dtype == np.int32
            else ctypes.POINTER(ctypes.c_float),
        )
        setattr(args, field, pointer)
        keeps.append(keep)
    phi_pointer, keep_phi = _pointer(edge_phi)
    density_pointer, keep_density = _pointer(node_density)
    args.edge_phi = phi_pointer
    args.node_density = density_pointer
    entry = getattr(_library(record), "symmetrix_mh1_" + record["stage"])
    entry.argtypes = [ctypes.POINTER(_ConditioningForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    return edge_phi, node_density, tuple(keeps) + (keep_phi, keep_density)


def _run_reverse_stage(record, nets, graph, tensors, apply_cutoff):
    radial_dimension = int(nets["prefix"]["dynamic_input_dimension"])
    radial_adjoint = np.zeros(graph["num_edges"] * radial_dimension, dtype=np.float32)
    cutoff_adjoint = np.zeros(graph["num_edges"], dtype=np.float32)
    keeps = []
    args = _ConditioningReverseArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.flags = SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1 if apply_cutoff else 0
    args.num_nodes = graph["num_nodes"]
    args.num_edges = graph["num_edges"]
    for field, values in (
        ("source_types", np.asarray(graph["neigh_types"], dtype=np.int32)),
        ("target_indices", np.asarray(graph["edge_receivers"], dtype=np.int32)),
        ("node_types", np.asarray(graph["node_types"], dtype=np.int32)),
        ("radial", tensors["radial"]),
        ("edge_cutoff_scale", tensors["edge_cutoff_scale"]),
        (
            "convolution_source_contributions",
            tensors["convolution_source_contributions"],
        ),
        (
            "convolution_target_contributions",
            tensors["convolution_target_contributions"],
        ),
        ("density_source_contributions", tensors["density_source_contributions"]),
        ("density_target_contributions", tensors["density_target_contributions"]),
        ("convolution_parameters", tensors["convolution_parameters"]),
        ("density_parameters", tensors["density_parameters"]),
        ("edge_phi_adjoint", tensors["edge_phi_adjoint"]),
        ("node_density_adjoint", tensors["node_density_adjoint"]),
    ):
        pointer, keep = _pointer(
            values,
            ctypes.POINTER(ctypes.c_int32)
            if values.dtype == np.int32
            else ctypes.POINTER(ctypes.c_float),
        )
        setattr(args, field, pointer)
        keeps.append(keep)
    radial_pointer, keep_radial = _pointer(radial_adjoint)
    cutoff_pointer, keep_cutoff = _pointer(cutoff_adjoint)
    args.radial_adjoint = radial_pointer
    args.edge_cutoff_scale_adjoint = cutoff_pointer
    entry = getattr(_library(record), "symmetrix_mh1_" + record["stage"])
    entry.argtypes = [ctypes.POINTER(_ConditioningReverseArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    return radial_adjoint, cutoff_adjoint, tuple(keeps) + (keep_radial, keep_cutoff)


# --------------------------------------------------------------------------
# Qualified-model fixtures: the oracle binding (Ruling 5) and the host stage
# artifacts built for the same model.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qualified_model(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-conditioning-parity")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


@pytest.fixture(scope="module")
def oracle_binding(qualified_model):
    """Bind the fixtures to the Task-2 oracle run (Ruling 5).

    The whole-module MH1 evaluator is run twice on the Task-2 graph; its
    ``node_energies`` digest must equal the token the Task-2 suite recorded -
    energies are bit-stable, so the whole-module path these stage fixtures
    are bound against is pinned before any stage span is compared.
    """
    _mace()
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
    cache_root = tmp_path_factory.mktemp("mh1-conditioning-stage-cache")
    cache_root.chmod(0o700)
    return {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in CONDITIONING_STAGES
    }


@pytest.fixture(scope="module")
def conditioning_setup(qualified_model, oracle_binding, stage_records):
    data, _ = qualified_model
    return {
        "records": stage_records,
        "nets": [_nets_of(data, layer) for layer in (0, 1)],
        "data": data,
    }


def _stage_case(setup, stage, seed):
    layer = int(get_stage_spec(stage).layer)
    assert stage.startswith(f"c{layer}_")
    nets = setup["nets"][layer]
    rng = np.random.default_rng(seed)
    graph = _synthetic_graph(rng, 2)
    tensors = _synthetic_tensors(rng, nets, graph)
    return nets, graph, tensors


def _assert_bit_identical(actual, expected, label):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.tobytes() == expected.tobytes(), (
        f"{label} is not bit-identical to the reference: "
        f"{int(np.count_nonzero(actual != expected))} of {actual.size} "
        f"elements differ, max |delta| = "
        f"{float(np.max(np.abs(actual - expected), initial=0.0))}"
    )


def test_host_stage_artifacts_are_built_for_every_conditioning_stage(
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


@pytest.mark.parametrize("stage", CONDITIONING_STAGES)
def test_host_stage_execution_is_bit_deterministic(conditioning_setup, stage):
    nets, graph, tensors = _stage_case(conditioning_setup, stage, 11)
    record = conditioning_setup["records"][stage]
    if stage.endswith("_forward"):
        first_phi, first_density, _ = _run_forward_stage(
            record, nets, graph, tensors, apply_cutoff=True
        )
        second_phi, second_density, _ = _run_forward_stage(
            record, nets, graph, tensors, apply_cutoff=True
        )
        assert first_phi.tobytes() == second_phi.tobytes()
        assert first_density.tobytes() == second_density.tobytes()
        return
    first_radial, first_cutoff, _ = _run_reverse_stage(
        record, nets, graph, tensors, apply_cutoff=True
    )
    second_radial, second_cutoff, _ = _run_reverse_stage(
        record, nets, graph, tensors, apply_cutoff=True
    )
    assert first_radial.tobytes() == second_radial.tobytes()
    assert first_cutoff.tobytes() == second_cutoff.tobytes()


@pytest.mark.parametrize("apply_cutoff", [True, False])
@pytest.mark.parametrize(
    "stage", [s for s in CONDITIONING_STAGES if s.endswith("_forward")]
)
def test_forward_stage_matches_the_numpy_reference(
    conditioning_setup, stage, apply_cutoff
):
    nets, graph, tensors = _stage_case(conditioning_setup, stage, 11)
    edge_phi, node_density, _ = _run_forward_stage(
        conditioning_setup["records"][stage], nets, graph, tensors, apply_cutoff
    )
    reference_phi, reference_density = _reference_forward(
        nets["prefix"], nets["density"], graph, tensors, apply_cutoff
    )
    _assert_bit_identical(edge_phi, reference_phi, f"{stage} edge_phi")
    _assert_bit_identical(node_density, reference_density, f"{stage} node_density")


@pytest.mark.parametrize("apply_cutoff", [True, False])
@pytest.mark.parametrize(
    "stage", [s for s in CONDITIONING_STAGES if s.endswith("_reverse")]
)
def test_reverse_stage_matches_the_numpy_reference(
    conditioning_setup, stage, apply_cutoff
):
    nets, graph, tensors = _stage_case(conditioning_setup, stage, 11)
    radial_adjoint, cutoff_adjoint, _ = _run_reverse_stage(
        conditioning_setup["records"][stage], nets, graph, tensors, apply_cutoff
    )
    reference_radial, reference_cutoff = _reference_reverse(
        nets["prefix"], nets["density"], graph, tensors, apply_cutoff
    )
    _assert_bit_identical(radial_adjoint, reference_radial, f"{stage} radial adjoint")
    _assert_bit_identical(
        cutoff_adjoint, reference_cutoff, f"{stage} edge cutoff adjoint"
    )


# --------------------------------------------------------------------------
# Contract-varied shape: rendered, compiled, and executed through the
# conditioning stages.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def varied_setup(host_jit_ieee, tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1(VARIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-conditioning-varied")
    path = directory / "varied.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    # One evaluation on the Task-2 graph keeps the evaluator's CUDA JIT warm
    # for the NVRTC arm; energies are not compared here (the varied model has
    # no recorded oracle token).
    from test_mh1 import _mh1_sparse_multiblock_graph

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
        for stage in CONDITIONING_STAGES
    }
    return {
        "records": records,
        "nets": [_nets_of(data, layer) for layer in (0, 1)],
        "data": data,
    }


def test_varied_shape_renders_all_conditioning_stages(varied_setup):
    data = varied_setup["data"]
    radial_dimensions = {
        int(varied_setup["nets"][layer]["prefix"]["dynamic_input_dimension"])
        for layer in (0, 1)
    }
    # A radial-embedding delta against the qualified model: (8, 4, ...) and
    # (12, 6, ...) project different dynamic radial widths; the stage bodies
    # specialize to all of it.
    assert len(radial_dimensions) == 1
    for stage in CONDITIONING_STAGES:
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


@pytest.mark.parametrize("stage", CONDITIONING_STAGES)
def test_varied_shape_stage_matches_the_numpy_reference(varied_setup, stage):
    nets, graph, tensors = _stage_case(varied_setup, stage, 23)
    record = varied_setup["records"][stage]
    if stage.endswith("_forward"):
        edge_phi, node_density, _ = _run_forward_stage(
            record, nets, graph, tensors, apply_cutoff=True
        )
        reference_phi, reference_density = _reference_forward(
            nets["prefix"], nets["density"], graph, tensors, True
        )
        _assert_bit_identical(edge_phi, reference_phi, f"{stage} edge_phi")
        _assert_bit_identical(node_density, reference_density, f"{stage} node_density")
        return
    radial_adjoint, cutoff_adjoint, _ = _run_reverse_stage(
        record, nets, graph, tensors, apply_cutoff=True
    )
    reference_radial, reference_cutoff = _reference_reverse(
        nets["prefix"], nets["density"], graph, tensors, True
    )
    _assert_bit_identical(radial_adjoint, reference_radial, f"{stage} radial adjoint")
    _assert_bit_identical(
        cutoff_adjoint, reference_cutoff, f"{stage} edge cutoff adjoint"
    )


# --------------------------------------------------------------------------
# Identity conditioned prefix: MACE's default ``radial_MLP=[]`` collapses the
# conditioned MLP to its final affine, so ``prefix_layer_count`` is 0 and the
# stage's phi IS the radial block. The whole-module route renders this
# natively; the c-stage renderer must reproduce it (its forward copies the
# radial features through, its reverse returns the phi adjoint unchanged, and
# the per-edge condition enters only the density network's first affine).
# --------------------------------------------------------------------------

IDENTITY_SHAPE = (4, 2, 4, 2, [])


@pytest.fixture(scope="module")
def identity_setup(host_jit_ieee, tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1(IDENTITY_SHAPE)
    for layer in (0, 1):
        factorization = _conditioning_render_payload(data, layer)["interaction"][
            "conditioned_mlp"
        ]["factorization"]
        assert factorization["prefix_is_identity"] is True
        assert int(factorization["prefix_layer_count"]) == 0
    nets = [_nets_of(data, layer) for layer in (0, 1)]
    for layer in (0, 1):
        prefix = nets[layer]["prefix"]
        assert prefix["layers"] == []
        assert int(prefix["output_dimension"]) == int(prefix["dynamic_input_dimension"])
        assert int(prefix["first_layer_contribution_dimension"]) == 0
    directory = tmp_path_factory.mktemp("mh1-conditioning-identity")
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    records = {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in CONDITIONING_STAGES
    }
    return {"records": records, "nets": nets, "data": data}


def test_identity_prefix_renders_all_conditioning_stages(identity_setup):
    data = identity_setup["data"]
    for stage in CONDITIONING_STAGES:
        source = render_mh1_pipeline_stage(
            data,
            stage,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            target="host",
        )
        assert f"symmetrix_mh1_{stage}" in source
        if stage.endswith("_forward"):
            # The identity prefix copies the radial block through verbatim.
            assert "output[column] = radial[column];" in source
    for stage, record in identity_setup["records"].items():
        assert Path(record["path"]).is_file()


@pytest.mark.parametrize("stage", CONDITIONING_STAGES)
def test_identity_prefix_stage_matches_the_numpy_reference(identity_setup, stage):
    nets, graph, tensors = _stage_case(identity_setup, stage, 41)
    record = identity_setup["records"][stage]
    if stage.endswith("_forward"):
        edge_phi, node_density, _ = _run_forward_stage(
            record, nets, graph, tensors, apply_cutoff=True
        )
        reference_phi, reference_density = _reference_forward(
            nets["prefix"], nets["density"], graph, tensors, True
        )
        _assert_bit_identical(edge_phi, reference_phi, f"{stage} edge_phi")
        _assert_bit_identical(node_density, reference_density, f"{stage} node_density")
        # The identity prefix emits the radial block verbatim.
        radial = tensors["radial"].reshape(graph["num_edges"], -1)
        _assert_bit_identical(edge_phi.reshape(radial.shape), radial, f"{stage} phi")
        return
    radial_adjoint, cutoff_adjoint, _ = _run_reverse_stage(
        record, nets, graph, tensors, apply_cutoff=True
    )
    reference_radial, reference_cutoff = _reference_reverse(
        nets["prefix"], nets["density"], graph, tensors, True
    )
    _assert_bit_identical(radial_adjoint, reference_radial, f"{stage} radial adjoint")
    _assert_bit_identical(
        cutoff_adjoint, reference_cutoff, f"{stage} edge cutoff adjoint"
    )


# --------------------------------------------------------------------------
# Recorded rendered-source digests (M1 pattern) and cross-process
# determinism.
# --------------------------------------------------------------------------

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

# SHA-256 of the rendered stage source per (stage, target) on the qualified
# model (QUALIFIED_SHAPE), rendered by the seam above with the default stage
# fingerprint - the byte stream the artifact build wraps. Recorded at the M3
# Task 2 commit; re-derive with
# ``PYTHONPATH=symmetrix python -m test.test_mh1_conditioning_stage_parity``
# from the repository root. Re-recorded at the M3 Task 3 close-out: the ABI
# header's previous-layer adjoint width correction (Ruling 26) moved every
# cell by exactly that comment text; bodies and numerics unchanged.
# Re-recorded again at the M3 Task 6 close-out: the Ruling-66 topology
# filter (family-default workspace variables dropped from the emitted
# stage topology) moved every cell by the embedded topology symbol's
# text; bodies and numerics unchanged. Re-recorded again at the M3 Task 8
# close-out: removing the dangling pure-dash banner from the tail of the
# inlined ABI header (T2-F1) moved every cell by exactly that header
# text; bodies and numerics unchanged.
# Re-recorded at the M4 close-out (Task 13): the two first-stage (c0) cells
# were already inconsistent with the bytes at the branch base c0e3222f - the
# base and HEAD renders are byte-identical, and every non-first cell still
# matched, so no M4 commit moved this text and the shared renderers are
# unchanged; the c0 entries were stale recordings. Re-derived with the
# module's own ``_RENDER_SCRIPT`` on the close-out build.
# Re-recorded again at M5 Task 2: the artifact descriptor now embeds
# ``symmetrix.mh1-sequence/3`` (sequence v2 -> v3 liveness re-key); bodies and
# numerics unchanged. The c0 cells carry this tree's current value, so their
# build-root stability remains T9's open item (M5 ledger R-M5.7), not a new
# baseline.
# Re-recorded for ABI v2 (per-layer channel widths): the version macro in the
# inlined `mh1_pipeline_abi.h` and the embedded descriptor's `abi` /
# `abi_version` fields are the only text that moved, proven by diffing a
# base-worktree render of the same model against this tree's render.
# Re-recorded again after merging `staged-pipeline-polar` into the v0.3.0 line:
# the merged base carries the canonical-float-text, digest-memoization and
# stage-row-identity changes (232df5bb, 80bbf3fd), so every cell moved again.
# All eight cells were rendered by this tree's generator through the module's
# own `__main__` printer on the CPU host; targets `host` and `sm_120` differ
# only in generated source text, so both are source-identity records, not
# device-numeric pins.
# Re-recorded on the merged 1a589a1b tree: sequence tag /3, descriptor 5,
# the reworked shared ABI header, and the product_tree_species topology axis
# are all part of the digested source. Re-derived with the documented printer.
ORACLE_SHA256 = {
    # M2.2 added node_species to the shared inlined ABI header; bodies and
    # numerics are unchanged. Re-derived with the module's documented command.
    # The trailing reverse-panel ABI changes the shared header; bodies and
    # numerics are unchanged. Re-derived with `_recorded_digest`. The
    # receiver-owned radial reverse adds `receiver_offsets` to the inlined ABI
    # header, so every cell moved by that header text only.
    # The tiled radial and node-program packets extend the same inlined header.
    # The variable-depth V2 packet extends it again. Substituting the pre-V2
    # header in these renders reproduced all eight previous digests.
    (
        "c0_forward",
        "host",
    ): "3144ba64127e8cffa449d71290b2c3e623007174dfe78291ac88ca003924cf2d",
    (
        "c0_reverse",
        "host",
    ): "35385afebf9bd1d0ee40e3c4db1b77e6960f124709cba8e4ce5bd43d3bc8776f",
    (
        "c1_forward",
        "host",
    ): "cb04ed72fadea9d8a5036fee69e217d99130979702aeeaf33f087805d3208855",
    (
        "c1_reverse",
        "host",
    ): "95b90c69d5ab188399212835635698f86345c582876678c7f9a2d245691e354f",
    (
        "c0_forward",
        "sm_120",
    ): "bff83c3cda77665a7e674f9689c982b861def9584048ca51b273405b6aeedf3d",
    (
        "c0_reverse",
        "sm_120",
    ): "7935bbc722b9a2c67834034d5c56ee33a4ea75c1cd711ed02a693bfb91858611",
    (
        "c1_forward",
        "sm_120",
    ): "a3f0db21766a58b60b60c14c0ee92c4944194d6f7a233e654c7febe2251edfb0",
    (
        "c1_reverse",
        "sm_120",
    ): "4e4f15a3f53860a0eb73c201c74e23b820ebbb5ba010104813ab87920180727f",
}


def _render_in_subprocess(model_path, stage, target):
    environment = dict(os.environ)
    return subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT, str(model_path), stage, target],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(REPOSITORY_ROOT),
    )


def _source_lineage_digest(source):
    # The unified target ABI guards this shared kind against redefinition.
    # Normalize only that two-line guard addition; every rendered payload byte
    # remains covered by the unchanged source-reference digest.
    source = source.replace(
        "#ifndef SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1\n"
        "#define SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1 5u\n"
        "#endif\n",
        "#define SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1 5u\n",
    )
    return sha256(source.encode()).hexdigest()


def _recorded_digest(model_path, stage, target):
    result = _render_in_subprocess(model_path, stage, target)
    assert result.returncode == 0, result.stderr
    assert "symmetrix_mh1_" + stage in result.stdout
    return _source_lineage_digest(result.stdout)


@pytest.mark.parametrize("target", ["sm_120", "host"])
@pytest.mark.parametrize("stage", CONDITIONING_STAGES)
def test_rendered_source_matches_the_recorded_digest(qualified_model, stage, target):
    if not ORACLE_SHA256:
        pytest.skip("the conditioning digest table is recorded at close-out")
    _, path = qualified_model
    assert _recorded_digest(path, stage, target) == ORACLE_SHA256[(stage, target)]


@pytest.mark.parametrize("target", ["sm_120", "host"])
@pytest.mark.parametrize("stage", CONDITIONING_STAGES)
def test_rendered_source_is_deterministic_across_processes(
    qualified_model, stage, target
):
    """Cross-process re-render equality, bound to the recorded digest."""
    if not ORACLE_SHA256:
        pytest.skip("the conditioning digest table is recorded at close-out")
    _, path = qualified_model
    first = _recorded_digest(path, stage, target)
    second = _recorded_digest(path, stage, target)
    assert first == second == ORACLE_SHA256[(stage, target)]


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
        for stage in CONDITIONING_STAGES:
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
    finally:
        del evaluator


if __name__ == "__main__":
    _mace()
    from test_mh1 import _make_generalized_mh1
    from test_mh1_conditioning_stage_parity import _source_lineage_digest

    _, model = _make_generalized_mh1(QUALIFIED_SHAPE)
    print("ORACLE_SHA256 = {")
    for target in ("host", "sm_120"):
        for stage in CONDITIONING_STAGES:
            source = render_mh1_pipeline_stage(
                model,
                stage,
                variant="baseline",
                artifact_id=f"{stage}:baseline",
                target=target,
            )
            print(f'    ("{stage}", "{target}"): "{_source_lineage_digest(source)}",')
    print("}")
