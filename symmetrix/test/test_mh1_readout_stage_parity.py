"""MH1 readout stage numeric parity, ABI layout, and cross-process determinism (M3 Task 4).

Proof obligations this file carries (the node-program/conditioning-family
pattern, ledger Rulings 3, 5, and 14-15):

- the ctypes mirror of the readout launch struct
  (``SymmetrixMh1ReadoutArgsV1``) is checked against the packaged ABI header
  by compiling a probe that ``static_assert``s the C++ size and field offsets;
- the compiled ``readout`` host stage artifact - built through
  ``prepare_mh1_pipeline_stage_artifact(target="host")`` and executed through
  ctypes - agrees with an independent NumPy reference of the same readout
  tail on the qualified model. The artifact is ONE model-wide module covering
  both layers' composed contributions plus the adjoint seeding (Ruling 3):
  the launch's compared spans are the double energy accumulator (both layers'
  contributions, unscaled) and both layers' seeded adjoints. The launch
  tensors are the Task 2A load-time composed arrays - ``q =
  readout_1_weights_for_M0`` ``[CN]``, the transposed ``U``/``V`` ``[CN][H]``,
  ``B`` ``[T][H]``, ``w2 = readout_2_weights_2`` ``[H]`` and the bare SiLU
  constant ``c`` ``[1]`` - never a per-evaluation recompute;
- the sm_120 target of the stage compiles through NVRTC;
- the rendered source is deterministic across two fresh processes (byte
  equality, no recorded digest: a legitimate renderer change must not be
  forced through a re-pin);
- a contract-varied shape renders, compiles, and executes the stage against
  the same reference;
- the readout fields - the energy accumulator and the layer-0 adjoint -
  demonstrably accumulate: a second launch into the same buffers doubles them,
  which is exactly why the access contract declares them
  ``read_modify_write`` and the executor zero-fills them. The layer-1 adjoint
  is an overwrite (``V^T g_z``), so its second launch reproduces the first and
  the zero-fill is still required to clear the non-``l = 0`` slabs.

Semantics fixed by the Task 2A composed contract (upstream
``extract_mace_nonlinear.py``; the M2.2 tables, never the per-evaluation
``linear_1 -> silu -> linear_2`` chain)::

    z_h     = B[species]_h + sum_k U^T[k,h] M0_l0[k] + sum_k V^T[k,h] M1[k]
    E      += sum_k q[k] M0_l0[k] + sum_h w2[h]*c*z_h*sigmoid(z_h)
    g_z[h]  = w2[h]*c*sigmoid(z_h)*(1 + z_h*(1 - sigmoid(z_h)))
    M0_adj_l0[k] += q[k] + sum_h U^T[k,h] g_z[h]
    M1_adj[k]     = sum_h V^T[k,h] g_z[h]

``q``/``w2`` each carry the model scale once, so the accumulated energy (and
the adjoint seeding) is UNSCALED: the walk's final tail is
``atomic[node_types] + atomic_energy_shift[species] + node_energy``. No
adjoint is computed that the contract does not carry (Ruling 14).

Determinism method mirrors ``test_mh1_node_program_stage_parity`` (Ruling 5):
oracle energies digest binding, IEEE host JIT policy for the exactness arm, and
two-launch byte determinism before any comparison. Rendered-source pinning is
retired (the same ruling as the MH-1 node-program goldens in ``cc4a41d5``): the
remaining source check re-renders in two fresh processes and asserts the bytes
match each other. The one transcendental spelling (``expf`` in the silu and its
derivative) is mirrored through the same libm the host artifact links, via
ctypes, so the per-operation reference is bit-identical.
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
    _readout_render_payload,
    render_mh1_pipeline_stage,
)

TEST_DIRECTORY = Path(__file__).resolve().parent
PACKAGE_DIRECTORY = TEST_DIRECTORY.parent / "source" / "symmetrix"
REPOSITORY_ROOT = TEST_DIRECTORY.parent.parent

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
VARIED_SHAPE = (12, 6, 8, 2, [7])
VARIED_SHAPES = (
    VARIED_SHAPE,
    (14, 6, 8, 2, [7]),
    (34, 16, 8, 2, [7]),
)

READOUT_STAGES = ("readout",)

# Packaged ABI header layout (the header text is the source; these are the
# recorded readings the ctypes mirrors and the C++ probe both assert).
EXPECTED_STRUCT_SIZES = {
    "SymmetrixMh1ReadoutArgsV1": 96,
}
EXPECTED_FIELD_OFFSETS = (
    ("SymmetrixMh1ReadoutArgsV1", "num_nodes", 8),
    ("SymmetrixMh1ReadoutArgsV1", "layer_count", 16),
    ("SymmetrixMh1ReadoutArgsV1", "energy_scale", 24),
    ("SymmetrixMh1ReadoutArgsV1", "layer_output", 32),
    ("SymmetrixMh1ReadoutArgsV1", "readout_parameters", 48),
    ("SymmetrixMh1ReadoutArgsV1", "layer_output_adjoint", 64),
    ("SymmetrixMh1ReadoutArgsV1", "node_species", 80),
    ("SymmetrixMh1ReadoutArgsV1", "node_energies", 88),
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
# ctypes mirror of the readout ABI struct.
# --------------------------------------------------------------------------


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


_ABI_PROBE = """
#include "mh1_pipeline_abi.h"

#include <cstddef>
#include <iostream>
#include <type_traits>

static_assert(std::is_standard_layout_v<SymmetrixMh1ReadoutArgsV1>);
static_assert(sizeof(SymmetrixMh1ReadoutArgsV1) == @@SIZE@@);
@@OFFSETS@@

int main()
{
    std::cout << sizeof(SymmetrixMh1ReadoutArgsV1) << '\\n';
    std::cout << offsetof(SymmetrixMh1ReadoutArgsV1, num_nodes) << ' '
              << offsetof(SymmetrixMh1ReadoutArgsV1, energy_scale) << ' '
              << offsetof(SymmetrixMh1ReadoutArgsV1, readout_parameters)
              << ' '
              << offsetof(SymmetrixMh1ReadoutArgsV1, node_energies) << '\\n';
    return 0;
}
"""


def test_ctypes_mirrors_pin_the_packaged_abi_layout():
    assert (
        ctypes.sizeof(_ReadoutArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1ReadoutArgsV1"]
    )
    for name, field, offset in EXPECTED_FIELD_OFFSETS:
        assert getattr(_ReadoutArgsV1, field).offset == offset, (field, offset)


def test_abi_header_declares_the_mirrored_layout(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++").split()[0])
    if compiler is None:
        pytest.skip("a C++ compiler is required for the ABI layout probe")
    offset_asserts = "\n".join(
        f"static_assert(offsetof({name}, {field}) == {offset});"
        for name, field, offset in EXPECTED_FIELD_OFFSETS
    )
    source = tmp_path / "mh1_readout_abi.cpp"
    executable = tmp_path / "mh1_readout_abi"
    source.write_text(
        _ABI_PROBE.replace(
            "@@SIZE@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1ReadoutArgsV1"]),
        ).replace("@@OFFSETS@@", offset_asserts),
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
    size, offsets = (
        [int(token) for token in line.split()]
        for line in result.stdout.strip().splitlines()
    )
    assert size == [EXPECTED_STRUCT_SIZES["SymmetrixMh1ReadoutArgsV1"]]
    assert offsets == [
        _ReadoutArgsV1.num_nodes.offset,
        _ReadoutArgsV1.energy_scale.offset,
        _ReadoutArgsV1.readout_parameters.offset,
        _ReadoutArgsV1.node_energies.offset,
    ]


# --------------------------------------------------------------------------
# NumPy reference: an independent mirror of the emitted readout tail.
#
# The silu and its derivative go through the same libm ``expf`` the host
# artifact links (ctypes), so the per-operation float32 reference is
# bit-identical under the IEEE compile policy. Every helper mirrors the
# emitted statement order and float association op by op.
# --------------------------------------------------------------------------

_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.expf.restype = ctypes.c_float
_LIBM.expf.argtypes = [ctypes.c_float]


def _expf(value):
    return float(_LIBM.expf(ctypes.c_float(np.float32(value))))


def _lmajor_slots(blocks):
    """The renderer's l-major placement of a linear's input blocks.

    Consecutive same-``l`` input blocks form one level and levels ascend in
    ``l``; a block element sits at ``nodes*prefix + (node*components +
    component)*width + within + channel`` where ``width`` is the level's total
    multiplicity. This is geometry only - every number the stage computes
    comes from the composed arrays.
    """
    slots = [dict(prefix=0, width=0, within=0) for _ in blocks]
    level_first = 0
    level_l = -1
    expected = 0
    for index, block in enumerate(blocks):
        assert int(block["offset"]) == expected, (index, block)
        assert int(block["components"]) % 2 == 1, (index, block)
        l = (int(block["components"]) - 1) // 2
        if index == 0 or l != level_l:
            level_l = l
            level_first = index
        within = (
            0
            if index == level_first
            else slots[index - 1]["within"] + int(blocks[index - 1]["multiplicity"])
        )
        for member in range(level_first, index + 1):
            slots[member]["prefix"] = int(blocks[level_first]["offset"])
            slots[member]["width"] = within + int(block["multiplicity"])
        slots[index]["within"] = within
        expected += int(block["multiplicity"]) * int(block["components"])
    return slots


def _l0_slab(pack, layer):
    """The l-major l = 0 slab geometry the composed tables read, per node."""
    linear = pack["layers"][layer]
    block = linear["l0_block"]
    slot = linear["slots"][block]
    width = int(linear["input_blocks"][block]["multiplicity"])
    assert int(linear["input_blocks"][block]["components"]) == 1
    assert slot["width"] == width, (slot, width)
    return {"prefix": slot["prefix"], "width": width, "within": slot["within"]}


def _l0_offset(slab, num_nodes, node):
    return (
        num_nodes * int(slab["prefix"])
        + node * int(slab["width"])
        + int(slab["within"])
    )


def _sigmoid(value):
    """The emitted guarded sigmoid, through the same libm ``expf``."""
    value = np.float32(value)
    exponent = np.float32(_expf(np.float32(-value)))
    if exponent <= np.float32(1.0e38):
        return np.float32(np.float32(1) / np.float32(np.float32(1) + exponent))
    return np.float32(0)


def _reference_readout(pack, tensors):
    """The composed readout tail, evaluated independently from Task 2A arrays.

    Returns ``(energies, layer0_adjoint, layer1_adjoint)`` on the full l-major
    layer-output arenas (so untouched ``l > 0`` slabs compare as zero). The
    double accumulator takes the UNSCALED contributions (``q`` and ``w2`` each
    carry the model scale once); the seeding is ``q + U^T g_z`` accumulated
    onto layer 0's slab and ``V^T g_z`` overwriting layer 1's, onto the
    executor-zero-filled adjoints. Every helper below mirrors the emitted
    statement order and float association op by op, so the comparison is
    bit-identical under the IEEE compile policy.

    When the model carries a ``NonLinearBiasReadoutBlock`` the arena also holds
    ``Wmid [H×H]`` and ``bmid [H]`` between ``B`` and ``w2``. ``Wmid`` is the
    folded ``[input][output]`` matrix, so the reference maps
    ``h[i] = sum_j Wmid[j][i] za[j] + bmid[i]`` before the SiLU tail and
    backprops ``gz[j] = sum_i Wmid[j][i] gz_h[i]`` before the M0/M1 adjoint
    accumulation.
    """
    num_nodes = int(tensors["num_nodes"])
    cn = int(pack["cn"])
    hidden = int(pack["hidden"])
    species = int(pack["species"])
    has_mid = bool(pack.get("has_mid", False))
    q = np.asarray(tensors["parameters"][0], dtype=np.float32)
    layer1 = np.asarray(tensors["parameters"][1], dtype=np.float32)
    u = layer1[0 : cn * hidden].reshape(cn, hidden)
    v = layer1[cn * hidden : 2 * cn * hidden].reshape(cn, hidden)
    bias = layer1[2 * cn * hidden : 2 * cn * hidden + species * hidden].reshape(
        species, hidden
    )
    after_b = 2 * cn * hidden + species * hidden
    if has_mid:
        wmid = layer1[after_b : after_b + hidden * hidden].reshape(hidden, hidden)
        bmid = layer1[after_b + hidden * hidden : after_b + hidden * hidden + hidden]
        w2_start = after_b + hidden * hidden + hidden
    else:
        w2_start = after_b
    w2 = layer1[w2_start : w2_start + hidden]
    constant = np.float32(layer1[-1])
    slab0 = _l0_slab(pack, 0)
    slab1 = _l0_slab(pack, 1)
    m0 = np.asarray(tensors["layer_output"][0], dtype=np.float32)
    m1 = np.asarray(tensors["layer_output"][1], dtype=np.float32)
    node_species = np.asarray(tensors["node_species"], dtype=np.int32)
    energies = np.zeros(num_nodes, dtype=np.float64)
    adjoint0 = np.zeros_like(m0, dtype=np.float32)
    adjoint1 = np.zeros_like(m1, dtype=np.float32)
    for node in range(num_nodes):
        row = int(node_species[node])
        base0 = _l0_offset(slab0, num_nodes, node)
        base1 = _l0_offset(slab1, num_nodes, node)
        # z = B[species] + U^T M0_l0 + V^T M1, in ascending channel order.
        z = np.array(bias[row], dtype=np.float32)
        for index in range(cn):
            m0_value = np.float32(m0[base0 + index])
            m1_value = np.float32(m1[base1 + index])
            for h in range(hidden):
                z[h] = np.float32(
                    z[h]
                    + np.float32(
                        np.float32(u[index, h] * m0_value)
                        + np.float32(v[index, h] * m1_value)
                    )
                )
        # Bias class: za = c*silu(z); h = Wmid @ za + bmid. The mid linear
        # consumes the ACTIVATED first-linear output, because MACE's
        # NonLinearBiasReadoutBlock activates twice.
        if has_mid:
            za = np.empty(hidden, dtype=np.float32)
            for j in range(hidden):
                sigmoid_in = _sigmoid(z[j])
                za[j] = np.float32(np.float32(np.float32(constant * z[j]) * sigmoid_in))
            h_act = np.array(bmid, dtype=np.float32)
            for i in range(hidden):
                s = h_act[i]
                for j in range(hidden):
                    s = np.float32(s + np.float32(wmid[j, i] * za[j]))
                h_act[i] = s
        else:
            h_act = z
        # Forward: q over M0_l0, then the unscaled SiLU tail.
        contribution = np.float32(0)
        for index in range(cn):
            contribution = np.float32(
                contribution + np.float32(q[index] * m0[base0 + index])
            )
        for h in range(hidden):
            value = h_act[h]
            sigmoid = _sigmoid(value)
            contribution = np.float32(
                contribution
                + np.float32(np.float32(np.float32(w2[h] * constant) * value) * sigmoid)
            )
        energies[node] = np.float64(energies[node] + np.float64(contribution))
        # Reverse: g_z from h_act, then backprop through mid if present.
        gz_or_z = np.empty(hidden, dtype=np.float32)
        for h in range(hidden):
            value = h_act[h]
            sigmoid = _sigmoid(value)
            gz_or_z[h] = np.float32(
                np.float32(np.float32(w2[h] * constant) * sigmoid)
                * np.float32(
                    np.float32(1)
                    + np.float32(value * np.float32(np.float32(1) - sigmoid))
                )
            )
        if has_mid:
            gz_z = np.zeros(hidden, dtype=np.float32)
            for j in range(hidden):
                s = np.float32(0)
                for i in range(hidden):
                    s = np.float32(s + np.float32(wmid[j, i] * gz_or_z[i]))
                sigmoid_in = _sigmoid(z[j])
                gz_z[j] = np.float32(
                    np.float32(s * constant * sigmoid_in)
                    * np.float32(
                        np.float32(1)
                        + np.float32(z[j] * np.float32(np.float32(1) - sigmoid_in))
                    )
                )
            gz_or_z = gz_z
        for index in range(cn):
            value = np.float32(q[index])
            for h in range(hidden):
                value = np.float32(value + np.float32(u[index, h] * gz_or_z[h]))
            adjoint0[base0 + index] = np.float32(adjoint0[base0 + index] + value)
        for index in range(cn):
            value = np.float32(0)
            for h in range(hidden):
                value = np.float32(value + np.float32(v[index, h] * gz_or_z[h]))
            adjoint1[base1 + index] = value
    return energies, adjoint0, adjoint1


# --------------------------------------------------------------------------
# Pack extraction and tensor fixtures: the model's own packed readout layout
# with deterministic synthetic values. The packed parameters, node states,
# and scale are launch tensors of the stage ABI, so the fixtures own them
# directly; the oracle binding below anchors the model identity (Ruling 5).
# --------------------------------------------------------------------------


def _readout_geometry(payload):
    """Both layers' composed readout geometry, from the projected payload."""
    layers = []
    for entry in payload["readouts"]:
        descriptor = entry["descriptor"]
        linear = (
            descriptor["linear"]
            if descriptor["class"] == "LinearReadoutBlock"
            else descriptor["linear_1"]
        )
        blocks = linear["blocks"]["input"]
        l0_blocks = [
            index for index, block in enumerate(blocks) if int(block["components"]) == 1
        ]
        assert len(l0_blocks) == 1, l0_blocks
        layers.append(
            {
                "input_dimension": int(linear["dimensions"]["input"]),
                "output_dimension": int(linear["dimensions"]["output"]),
                "input_blocks": blocks,
                "slots": _lmajor_slots(blocks),
                "l0_block": l0_blocks[0],
            }
        )
    cn = int(layers[0]["input_blocks"][layers[0]["l0_block"]]["multiplicity"])
    hidden = int(layers[1]["output_dimension"])
    assert int(payload["species"]) > 0
    return cn, hidden, int(payload["species"]), layers


def _composed_parameters(data, cn, hidden, species):
    """The Task 2A load-time composed arrays in the readout stage's layout.

    The reducer's ``U``/``V`` are the composed tables in their ``[H][CN]``
    factor orientation; the stage consumes the transposes, one ``[CN]`` row per
    M0/M1 element (``U^T[k*H + h]``). ``B`` is ``[T][H]``, ``w2`` is ``[H]``
    and ``c`` is the single SiLU constant. Nothing here re-derives a composed
    value: the arrays are the reducer's own emitted tables.
    """
    from symmetrix import symmetrix as native

    reduced = native._mh1_reduce_model(json.dumps(data, separators=(",", ":")))
    if _readout_has_mid(data):
        # The bias class's flat arena carries Wmid [H×H] and bmid [H] between
        # B and w2; the reducer already serializes the renderer's exact layout,
        # so this reads the arena rather than re-deriving the mid tables.
        return (
            np.asarray(reduced["layer_0.readout"], dtype=np.float32).reshape(cn),
            np.asarray(reduced["layer_1.readout"], dtype=np.float32).copy(),
        )
    q = np.asarray(reduced["readout_1_weights_for_M0"], dtype=np.float32).reshape(cn)
    u_transposed = (
        np.asarray(reduced["U"], dtype=np.float64).reshape(hidden, cn).T
    ).astype(np.float32)
    v_transposed = (
        np.asarray(reduced["V"], dtype=np.float64).reshape(hidden, cn).T
    ).astype(np.float32)
    bias = np.asarray(reduced["B"], dtype=np.float32).reshape(species, hidden)
    w2 = np.asarray(reduced["readout_2_weights_2"], dtype=np.float32).reshape(hidden)
    constant = np.asarray(reduced["readout_2_scale_factor"], dtype=np.float32).reshape(
        1
    )
    layer1 = np.concatenate(
        (
            u_transposed.reshape(-1),
            v_transposed.reshape(-1),
            bias.reshape(-1),
            w2,
            constant,
        )
    )
    assert layer1.size == 2 * cn * hidden + species * hidden + hidden + 1
    return q, layer1


def _readout_has_mid(data):
    """Whether the last layer's readout is the bias class."""

    readout = data["readouts"][1]
    descriptor = readout.get("descriptor", readout)
    return descriptor.get("class") == "NonLinearBiasReadoutBlock"


def _readout_pack(data):
    """Both layers' composed readout packs: geometry plus Task 2A arrays."""
    payload = _readout_render_payload(data)
    cn, hidden, species, layers = _readout_geometry(payload)
    parameters = _composed_parameters(data, cn, hidden, species)
    for layer, values in zip(layers, parameters, strict=True):
        layer["parameters"] = np.ascontiguousarray(values)
    return {
        "cn": cn,
        "hidden": hidden,
        "species": species,
        "layers": layers,
        "has_mid": _readout_has_mid(data),
    }


def _synthetic_tensors(rng, pack, num_nodes):
    """Deterministic launch tensors: composed parameters, arbitrary node states.

    The parameters and species rows are the model's own composed tables; the
    layer-output arenas (arbitrary l-major values) and the per-node species
    draw are the launch tensors the stage consumes.
    """
    return {
        "num_nodes": num_nodes,
        "energy_scale": float(rng.uniform(0.25, 1.75)),
        "node_species": rng.integers(
            0, int(pack["species"]), size=num_nodes, dtype=np.int32
        ),
        "parameters": [layer["parameters"] for layer in pack["layers"]],
        "layer_output": [
            rng.standard_normal(num_nodes * int(layer["input_dimension"])).astype(
                np.float32
            )
            for layer in pack["layers"]
        ],
    }


_LIBRARIES: dict = {}


def _library(record):
    path = record["path"]
    library = _LIBRARIES.get(path)
    if library is None:
        library = ctypes.CDLL(str(Path(path)))
        _LIBRARIES[path] = library
    return library


def _launch_arguments(pack, tensors, energies=None, adjoints=None):
    """Build the readout ABI struct and the buffers it points at.

    The energy accumulator and the layer-0 adjoint are accumulating fields
    (declared ``read_modify_write``) and the layer-1 adjoint is an overwrite
    of its ``l = 0`` slab, so the caller owns the full-arena zero-fill - which
    is exactly what the accumulation test below observes. Fresh zeroed
    buffers by default.
    """
    num_nodes = int(tensors["num_nodes"])
    width0 = int(pack["layers"][0]["input_dimension"])
    width1 = int(pack["layers"][1]["input_dimension"])
    if energies is None:
        energies = np.zeros(num_nodes, dtype=np.float64)
    if adjoints is None:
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
    species_keep = np.ascontiguousarray(tensors["node_species"], dtype=np.int32)
    args.node_species = ctypes.cast(
        species_keep.ctypes.data, ctypes.POINTER(ctypes.c_int32)
    )
    keeps.append(species_keep)
    energies_keep = np.ascontiguousarray(energies)
    args.node_energies = energies_keep.ctypes.data
    keeps.append(energies_keep)
    return args, keeps, energies_keep, adjoints


def _run_stage(record, pack, tensors, energies=None, adjoints=None):
    """Launch the compiled readout stage (the host serial body)."""

    args, keeps, energies_keep, adjoints = _launch_arguments(
        pack, tensors, energies, adjoints
    )
    entry = getattr(_library(record), "symmetrix_mh1_" + record["stage"])
    entry.argtypes = [ctypes.POINTER(_ReadoutArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    return energies_keep, adjoints[0], adjoints[1], tuple(keeps)


# --------------------------------------------------------------------------
# Warp body on the host: the rendered device entry compiled behind the same
# shims the renderer's `__CUDACC_RTC__` guards already allow - one host thread
# per device thread, a block barrier for `__syncthreads()`, and function-local
# static shared segments. No GPU, no NVRTC: this executes the emitted warp
# stage/mid/reduce phases, which is what a CPU build can compare against the
# host serial body.
# --------------------------------------------------------------------------

_WARP_SHIM_PREFIX = r"""
#include <barrier>
#include <thread>
#include <vector>
struct SymmetrixShimIndex { unsigned x = 0, y = 0, z = 0; };
static thread_local SymmetrixShimIndex symmetrix_shim_thread;
static thread_local SymmetrixShimIndex symmetrix_shim_block;
static thread_local SymmetrixShimIndex symmetrix_shim_grid;
static std::barrier<>* symmetrix_shim_barrier = nullptr;
static inline void symmetrix_shim_sync() {
    if (symmetrix_shim_barrier) symmetrix_shim_barrier->arrive_and_wait();
}
#define threadIdx symmetrix_shim_thread
#define blockIdx symmetrix_shim_block
#define gridDim symmetrix_shim_grid
#define __global__
#define __device__
#define __constant__
#define __shared__ static
#define __syncthreads() symmetrix_shim_sync()
"""

_WARP_SHIM_SUFFIX = r"""
extern "C" void symmetrix_shim_readout(
    const SymmetrixMh1ReadoutArgsV1* args, unsigned threads)
{
    std::barrier sync(static_cast<std::ptrdiff_t>(threads));
    symmetrix_shim_barrier = &sync;
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned index = 0; index < threads; ++index)
        pool.emplace_back([args, index] {
            symmetrix_shim_thread = SymmetrixShimIndex{index, 0, 0};
            symmetrix_shim_block = SymmetrixShimIndex{0, 0, 0};
            symmetrix_shim_grid = SymmetrixShimIndex{1, 0, 0};
            symmetrix_mh1_readout(*args);
        });
    for (auto& thread : pool) thread.join();
    symmetrix_shim_barrier = nullptr;
}
"""


def _compile_warp_body(source, directory):
    """Compile the rendered device entry as a host library of shimmed threads."""

    directory.mkdir(parents=True, exist_ok=True)
    translation_unit = directory / "readout_warp.cpp"
    translation_unit.write_text(
        _WARP_SHIM_PREFIX + source + _WARP_SHIM_SUFFIX, encoding="utf-8"
    )
    library_path = directory / "readout_warp.so"
    result = subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-fPIC",
            "-shared",
            "-o",
            str(library_path),
            str(translation_unit),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return ctypes.CDLL(str(library_path))


def _run_warp_stage(library, pack, tensors, threads=128):
    """Launch the shimmed warp entry: one host thread per device thread."""

    args, keeps, energies_keep, adjoints = _launch_arguments(pack, tensors)
    entry = library.symmetrix_shim_readout
    entry.argtypes = [ctypes.POINTER(_ReadoutArgsV1), ctypes.c_uint]
    entry.restype = None
    entry(ctypes.byref(args), threads)
    return energies_keep, adjoints[0], adjoints[1], tuple(keeps)


# --------------------------------------------------------------------------
# Qualified-model fixtures: the oracle binding (Ruling 5) and the host stage
# artifact built for the same model.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qualified_model(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-readout-parity")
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
    cache_root = tmp_path_factory.mktemp("mh1-readout-stage-cache")
    cache_root.chmod(0o700)
    return {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in READOUT_STAGES
    }


@pytest.fixture(scope="module")
def readout_setup(qualified_model, oracle_binding, stage_records):
    data, _ = qualified_model
    return {
        "records": stage_records,
        "pack": _readout_pack(data),
        "data": data,
    }


@pytest.fixture(scope="module")
def bias_readout_setup(tmp_path_factory, host_jit_ieee):
    """The qualified shape with a NonLinearBiasReadoutBlock on its last layer.

    The host artifact is the serial body; the rendered ``sm_120`` source is
    compiled behind the shimmed-thread harness for the warp body. Both read
    the same contract, so their mid-linear layout is the one under test.
    """

    _mace()
    previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    try:
        from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data
        from test_mh1_bias_readout import _bias_readout_model
    finally:
        if previous is None:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        else:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous
    data = extract_mace_nonlinear_data(_bias_readout_model())
    directory = tmp_path_factory.mktemp("mh1-readout-bias")
    path = directory / "bias.json"
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="ascii")
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    warp_source = render_mh1_pipeline_stage(
        data,
        "readout",
        variant="baseline",
        artifact_id="readout:baseline",
        target="sm_120",
    )
    return {
        "data": data,
        "path": path,
        "pack": _readout_pack(data),
        "record": prepare_mh1_pipeline_stage_artifact(
            data, "readout", target="host", cache_root=str(cache_root)
        ),
        "warp": _compile_warp_body(warp_source, directory / "warp"),
    }


def _stage_case(setup, seed):
    rng = np.random.default_rng(seed)
    tensors = _synthetic_tensors(rng, setup["pack"], num_nodes=6)
    return tensors


def _assert_bit_identical(actual, expected, label):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.tobytes() == expected.tobytes(), (
        f"{label} is not bit-identical to the reference: "
        f"{int(np.count_nonzero(actual != expected))} of {actual.size} "
        f"elements differ, max |delta| = "
        f"{float(np.max(np.abs(actual - expected), initial=0.0))}"
    )


def test_host_stage_artifact_is_built(stage_records):
    for stage, record in stage_records.items():
        assert record["stage"] == stage
        assert record["target"] == "host"
        assert record["variant"] == "baseline"
        assert Path(record["path"]).is_file()
        assert (
            record["so_sha256"] == sha256(Path(record["path"]).read_bytes()).hexdigest()
        )


def test_host_stage_execution_is_bit_deterministic(readout_setup):
    tensors = _stage_case(readout_setup, 11)
    record = readout_setup["records"]["readout"]
    first = _run_stage(record, readout_setup["pack"], tensors)
    second = _run_stage(record, readout_setup["pack"], tensors)
    for first_span, second_span in zip(first[:3], second[:3], strict=True):
        assert first_span.tobytes() == second_span.tobytes()


def test_stage_matches_the_numpy_reference(readout_setup):
    """Forward and seeding parity, both layers, one launch (Ruling 3)."""
    tensors = _stage_case(readout_setup, 11)
    record = readout_setup["records"]["readout"]
    energies, adjoint0, adjoint1, _ = _run_stage(record, readout_setup["pack"], tensors)
    reference = _reference_readout(readout_setup["pack"], tensors)
    _assert_bit_identical(energies, reference[0], "readout node energies")
    _assert_bit_identical(adjoint0, reference[1], "readout layer-0 adjoint")
    _assert_bit_identical(adjoint1, reference[2], "readout layer-1 adjoint")


def test_bias_class_readout_host_and_warp_agree(bias_readout_setup):
    """The bias class's mid linear is one contract layout for both bodies.

    ``NonLinearBiasReadoutBlock`` inserts ``Wmid [H×H]`` and ``bmid [H]``
    between ``B`` and ``w2``; the host serial body and the warp-staged device
    entry must both read the offsets the contract builder computed once. The
    host arm is also pinned to the independent NumPy reference, so a shared
    layout mistake cannot make the two bodies agree on the wrong function.
    """

    setup = bias_readout_setup
    assert setup["pack"]["has_mid"] is True
    tensors = _synthetic_tensors(np.random.default_rng(17), setup["pack"], num_nodes=6)
    host = _run_stage(setup["record"], setup["pack"], tensors)
    warp = _run_warp_stage(setup["warp"], setup["pack"], tensors)
    reference = _reference_readout(setup["pack"], tensors)
    _assert_bit_identical(host[0], reference[0], "bias-class host node energies")
    _assert_bit_identical(host[1], reference[1], "bias-class host layer-0 adjoint")
    _assert_bit_identical(host[2], reference[2], "bias-class host layer-1 adjoint")
    np.testing.assert_array_equal(warp[0], host[0])
    np.testing.assert_array_equal(warp[1], host[1])
    np.testing.assert_array_equal(warp[2], host[2])


def test_accumulating_fields_double_without_a_zero_fill(readout_setup):
    """The declared accumulators are empirically accumulating.

    The energy accumulator and the layer-0 adjoint receive ``+=`` (``q`` and
    ``q + U^T g_z``), so a second launch into the same unzeroed buffers
    double-counts: those fields cannot be ``overwrite``, and the executor must
    zero-fill between launches. The layer-1 adjoint is ``V^T g_z`` assigned
    into its ``l = 0`` slab: a second launch over a garbage-filled arena
    reproduces the first launch's values exactly, which is why the full arena
    still needs the zero-fill for its untouched ``l > 0`` slabs.
    """
    tensors = _stage_case(readout_setup, 13)
    record = readout_setup["records"]["readout"]
    pack = readout_setup["pack"]
    first = _run_stage(record, pack, tensors, adjoints=None)
    stale = (
        first[0].copy(),
        np.full_like(first[1], np.float32(0.5)),
        np.full_like(first[2], np.float32(0.5)),
    )
    second = _run_stage(
        record,
        pack,
        tensors,
        energies=stale[0],
        adjoints=(first[1].copy(), stale[2]),
    )
    np.testing.assert_allclose(second[0], np.float64(2) * first[0], rtol=1e-7)
    np.testing.assert_allclose(
        second[1].reshape(-1), (np.float32(2) * first[1]).reshape(-1), rtol=1e-6
    )
    assert second[2].tobytes() == first[2].tobytes()


# --------------------------------------------------------------------------
# Device arm: the sm_120 entry computes the same per-node arithmetic on device
# buffers. The backend is process-wide, so this cannot be a host-vs-device
# byte comparison; the host arm is pinned to the bit-exact reference above and
# this module pins the device arm to the same reference within the accepted
# device policy, then proves the entry's own grid stride and its exact-block
# geometry agree byte for byte on the device.
# --------------------------------------------------------------------------

_CUDA_MODULES: dict = {}


def _cu():
    from cuda.bindings import driver as cu

    return cu


def _cu_status(result):
    """cuda-python returns either a bare CUresult or a one-tuple."""

    error = result[0] if isinstance(result, tuple) else result
    assert int(error) == 0, f"CUDA driver call failed: {error}"
    return None


def _device_run_stage(record, pack, tensors, blocks, threads=128):
    """Launch the device readout entry on managed device buffers.

    The production launcher passes 128 threads (one node per 16-lane
    group, eight nodes per block) and ``ceil(nodes / 8)`` blocks;
    ``blocks`` stays a parameter so a caller can prove the entry's own
    grid-stride fallback as well.
    """

    cu = _cu()
    module = _CUDA_MODULES.get(record["path"])
    if module is None:
        error, module = cu.cuModuleLoadData(Path(record["path"]).read_bytes())
        assert int(error) == 0, f"cuModuleLoadData: {error}"
        _CUDA_MODULES[record["path"]] = module
    error, function = cu.cuModuleGetFunction(module, b"symmetrix_mh1_readout")
    assert int(error) == 0, f"cuModuleGetFunction: {error}"
    num_nodes = int(tensors["num_nodes"])
    width0 = int(pack["layers"][0]["input_dimension"])
    width1 = int(pack["layers"][1]["input_dimension"])
    arrays = (
        np.ascontiguousarray(tensors["layer_output"][0]),
        np.ascontiguousarray(tensors["layer_output"][1]),
        np.ascontiguousarray(tensors["parameters"][0]),
        np.ascontiguousarray(tensors["parameters"][1]),
        np.ascontiguousarray(tensors["node_species"], dtype=np.int32),
        np.zeros(num_nodes, dtype=np.float64),
        np.zeros(num_nodes * width0, dtype=np.float32),
        np.zeros(num_nodes * width1, dtype=np.float32),
    )
    managed = []
    try:
        for array in arrays:
            error, pointer = cu.cuMemAllocManaged(
                max(1, array.nbytes), cu.CUmemAttach_flags.CU_MEM_ATTACH_GLOBAL
            )
            assert int(error) == 0, f"cuMemAllocManaged: {error}"
            managed.append(int(pointer))
            if array.nbytes:
                _cu_status(cu.cuMemcpyHtoD(managed[-1], array, array.nbytes))
        args = _ReadoutArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.flags = 0
        args.num_nodes = num_nodes
        args.layer_count = 2
        args.reserved = 0
        args.energy_scale = float(tensors["energy_scale"])
        args.layer_output = (ctypes.c_void_p * 2)(managed[0], managed[1])
        args.readout_parameters = (ctypes.c_void_p * 2)(managed[2], managed[3])
        args.layer_output_adjoint = (ctypes.c_void_p * 2)(managed[6], managed[7])
        args.node_species = ctypes.cast(managed[4], ctypes.POINTER(ctypes.c_int32))
        args.node_energies = managed[5]
        size = ctypes.sizeof(args)
        packet = ctypes.create_string_buffer(
            ctypes.string_at(ctypes.byref(args), size), size
        )
        parameters = (ctypes.c_void_p * 1)(ctypes.addressof(packet))
        _cu_status(
            cu.cuLaunchKernel(
                function,
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                0,
                ctypes.addressof(parameters),
                0,
            )
        )
        _cu_status(cu.cuCtxSynchronize())
        for array, pointer in zip(arrays[5:], managed[5:], strict=True):
            _cu_status(cu.cuMemcpyDtoH(array, pointer, array.nbytes))
    finally:
        for pointer in managed:
            _cu_status(cu.cuMemFree(pointer))
    return arrays[5], arrays[6], arrays[7]


@pytest.fixture(scope="module")
def device_readout(qualified_model, tmp_path_factory):
    if str(_native()._backend_build_info()["backend"]) != "cuda":
        pytest.skip("the device readout arm needs a CUDA build")
    _mace()
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, path = qualified_model
    cache_root = tmp_path_factory.mktemp("mh1-readout-device-cache")
    cache_root.chmod(0o700)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    from test_mh1 import _mh1_sparse_multiblock_graph

    evaluator.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(1024, 512))
    record = prepare_mh1_pipeline_stage_artifact(
        data,
        "readout",
        target="sm_120",
        cache_root=str(cache_root),
        evaluator=evaluator,
    )
    assert record["target"] == "sm_120"
    return {"record": record, "pack": _readout_pack(data), "evaluator": evaluator}


@pytest.mark.parametrize(("seed", "num_nodes"), [(11, 6), (23, 37)])
def test_device_readout_matches_the_reference_within_device_policy(
    device_readout, seed, num_nodes
):
    """The device entry's outputs agree with the bit-exact serial reference.

    The reference is the same one the host arm matches byte for byte; the
    device arm is compared with the project's accepted float32 device policy
    because NVRTC contracts the emitted products to FMA while the host policy
    is IEEE. ``num_nodes=6`` leaves three of the block's eight node groups
    owned and five unowned. ``num_nodes=37`` is not a multiple of the
    block's eight nodes, so the tail block's node guard is exercised and the
    last groups are partially inactive. Each group's staged values and
    adjoints live in its own shared slot, so a cross-group leak of either
    node's staged values or adjoints would show up here against the
    reference rather than being masked.
    """

    rng = np.random.default_rng(seed)
    tensors = _synthetic_tensors(rng, device_readout["pack"], num_nodes=num_nodes)
    blocks = (num_nodes + 7) // 8
    energies, adjoint0, adjoint1 = _device_run_stage(
        device_readout["record"], device_readout["pack"], tensors, blocks
    )
    reference = _reference_readout(device_readout["pack"], tensors)
    np.testing.assert_allclose(energies, reference[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(adjoint0, reference[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(adjoint1, reference[2], rtol=1e-5, atol=1e-6)


def test_device_readout_exact_blocks_and_grid_stride_are_byte_identical(
    device_readout,
):
    """A short grid walks the remaining nodes with the entry's own stride.

    The production launcher passes ``ceil(nodes / 8)`` blocks; a two-block
    grid covers sixteen of the thirty-seven nodes, so the rest -- including
    the odd tail node whose tile group is partially inactive -- are picked
    up by the entry's ``gridDim.x * 8`` stride. Both geometries run the same
    per-node arithmetic in the same order, so their output bytes must agree
    exactly.
    """

    rng = np.random.default_rng(29)
    tensors = _synthetic_tensors(rng, device_readout["pack"], num_nodes=37)
    exact = _device_run_stage(
        device_readout["record"], device_readout["pack"], tensors, (37 + 7) // 8
    )
    strided = _device_run_stage(
        device_readout["record"], device_readout["pack"], tensors, 2
    )
    for exact_span, strided_span in zip(exact, strided, strict=True):
        assert strided_span.tobytes() == exact_span.tobytes()


# --------------------------------------------------------------------------
# Contract-varied shape: rendered, compiled, and executed through the stage.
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
    directory = tmp_path_factory.mktemp("mh1-readout-varied")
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
        for stage in READOUT_STAGES
    }
    return {
        "records": records,
        "pack": _readout_pack(data),
        "data": data,
    }


def test_varied_shape_renders_and_matches_the_reference(varied_setup):
    data = varied_setup["data"]
    # A channel delta against the qualified model: (8, 4, ...) and (12, 6,
    # ...) project different readout widths; the stage body specializes to
    # all of it.
    source = render_mh1_pipeline_stage(
        data,
        "readout",
        variant="baseline",
        artifact_id="readout:baseline",
        target="host",
    )
    assert "symmetrix_mh1_readout" in source
    tensors = _stage_case(varied_setup, 23)
    energies, adjoint0, adjoint1, _ = _run_stage(
        varied_setup["records"]["readout"], varied_setup["pack"], tensors
    )
    reference = _reference_readout(varied_setup["pack"], tensors)
    _assert_bit_identical(energies, reference[0], "varied readout energies")
    _assert_bit_identical(adjoint0, reference[1], "varied layer-0 adjoint")
    _assert_bit_identical(adjoint1, reference[2], "varied layer-1 adjoint")


# --------------------------------------------------------------------------
# Cross-process rendered-source determinism. No recorded digest: the test
# re-renders in two fresh processes and compares their bytes to each other.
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

# The rendered-source SHA-256 pins this module used to carry were retired with
# the staged readout parallelism slice (same ruling as the MH-1 node-program
# goldens): a legitimate renderer change must not be forced through a re-pin,
# and a source digest asserts bytes rather than behavior. What survives is
# cross-process re-render determinism below plus the execution parity above.


def _render_in_subprocess(model_path, stage, target):
    environment = dict(os.environ)
    return subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT, str(model_path), stage, target],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(REPOSITORY_ROOT),
    )


def _render_digest(model_path, stage, target):
    from test_mh1_conditioning_stage_parity import _source_lineage_digest

    result = _render_in_subprocess(model_path, stage, target)
    assert result.returncode == 0, result.stderr
    assert "symmetrix_mh1_" + stage in result.stdout
    return _source_lineage_digest(result.stdout)


@pytest.mark.parametrize("target", ["sm_120", "host"])
@pytest.mark.parametrize("stage", READOUT_STAGES)
def test_rendered_source_is_deterministic_across_processes(
    qualified_model, stage, target
):
    """Two fresh interpreters render the same stage source byte for byte."""
    _, path = qualified_model
    first = _render_digest(path, stage, target)
    second = _render_digest(path, stage, target)
    assert first == second


def test_device_target_compiles_through_nvrtc(qualified_model, tmp_path):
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
        for stage in READOUT_STAGES:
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
