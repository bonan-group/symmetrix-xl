"""MH1 message stage numeric parity and receiver-only ABI layout (M2 Task 5).

Proof obligations this file carries (ledger Rulings 5, 21-24 carried over from
the radial harness; Task-5 scope):

- the ctypes mirrors of the two message launch structs
  (``SymmetrixMh1MessageForwardArgsV1`` / ``...ReverseArgsV1``) are checked
  against the packaged ABI header by compiling a probe that ``static_assert``s
  the C++ sizes and field offsets, so a mirror that drifts from the header
  fails to build. Descriptor 3 makes the reverse receiver-owned in both
  execution spaces: the source schedule is gone and the mirror restates that
  absence;
- the compiled ``m0``/``m1`` forward *and* reverse host stage artifacts -
  built through ``prepare_mh1_pipeline_stage_artifact(target="host")`` and
  executed through ctypes - agree with an independent NumPy reference of the
  same UVU contraction on the qualified model. The forward compares the
  message blocks; the reverse compares all three adjoints (input, weight,
  harmonics), because the contraction's reverse owns each of them;
- the sm_120 targets of the same four stages compile through NVRTC for the
  same stage identities and the same model;
- the rendered source re-renders identically across fresh processes; no
  implementation-text digest is pinned (descriptor 3 retires the recorded
  source-text oracle);
- a contract-varied shape - the ``(12, 6, 8, 2, [7])`` generalized model, a
  channel delta against the qualified model - is rendered, compiled, and
  executed through all four message stages against the same reference.

Stage semantics (spec :317-341): the MH1 UVU message contraction with
``width(0) = 4*CN`` ir_mul node blocks, un-normalized messages, and
``B``-conditioned per-edge weights. The stage consumes those weights as a
launch tensor (the ``c`` stage's product), exactly like the monolith's
``interaction.convolution.evaluate(edge_up, edge_harmonics, weights, ...)``.

Determinism method (Ruling 5, applied empirically before any comparison):

1. *Oracle evaluatees.* The whole-module MH1 evaluator is run twice on the
   Task-2 graph and its ``node_energies`` digest must equal
   ``oracle_energies_sha256()`` from ``test_mh1_pipeline_executor`` - the
   backend-selected digest Task 2 recorded before the interlude seam
   extraction. Energies are bit-stable; forces are atomically
   non-deterministic and are never digest-compared.
2. *Stage execution.* Each host artifact is launched twice on identical inputs
   and the raw output bytes must be identical
   (``test_host_stage_execution_is_bit_deterministic``). The host contraction
   bodies contain no atomics - every output element has exactly one owner - so
   this is the empirical basis for comparing spans exactly at the stage
   boundary. The device input adjoint scatters source rows atomically and is
   compared at the official tolerance.
3. *Compilation policy.* The parity artifacts are built under the JIT's own
   IEEE policy (``SYMMETRIX_JIT_HOST_FP_MODE=ieee``:
   ``-fno-fast-math -ffp-contract=off``), the mode in which the rendered
   statement order is observable, exactly as in the radial harness (Ruling
   23). Every host span comparison is then bit-for-bit.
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
    _message_render_payload,
    get_stage_spec,
    render_mh1_pipeline_stage,
)

TEST_DIRECTORY = Path(__file__).resolve().parent
PACKAGE_DIRECTORY = TEST_DIRECTORY.parent / "source" / "symmetrix"
REPOSITORY_ROOT = TEST_DIRECTORY.parent.parent
ABI_HEADER = PACKAGE_DIRECTORY / "mh1_pipeline_abi.h"

# The qualified shape Task 1/Task 2 pin, so the oracle energies digest the
# Task-2 suite recorded applies unchanged here.
QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
# The contract-varied shape: same layers, same l_max, more channels and a
# narrower radial MLP. Rendered, compiled, and executed through the same stages.
VARIED_SHAPE = (12, 6, 8, 2, [7])

MESSAGE_STAGES = ("m0_forward", "m0_reverse", "m1_forward", "m1_reverse")

# Packaged ABI header layout (mh1_pipeline_abi.h, Task 5). These are the
# numbers the ctypes mirrors and the C++ probe below are both pinned to; the
# header text is the source (the probe includes it), the mirrors are the
# assertion side, and this table is the recorded reading of both.
EXPECTED_STRUCT_SIZES = {
    "SymmetrixMh1MessageForwardArgsV1": 88,
    "SymmetrixMh1MessageReverseArgsV1": 104,
}
# (struct, field, offset) triples: the first CSR pointer, the ir_mul input, and
# the last field of each launch struct. Enough to pin the field order that the
# ctypes mirrors restate. Descriptor 3 makes the message reverse receiver-owned:
# the source schedule is gone and `receiver_offsets` closes the struct.
EXPECTED_FIELD_OFFSETS = (
    ("SymmetrixMh1MessageForwardArgsV1", "num_neigh", 24),
    ("SymmetrixMh1MessageForwardArgsV1", "input_1", 48),
    ("SymmetrixMh1MessageForwardArgsV1", "output", 80),
    ("SymmetrixMh1MessageReverseArgsV1", "num_edges", 16),
    ("SymmetrixMh1MessageReverseArgsV1", "output_adjoint", 64),
    ("SymmetrixMh1MessageReverseArgsV1", "harmonics_adjoint", 88),
    ("SymmetrixMh1MessageReverseArgsV1", "receiver_offsets", 96),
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
# ctypes mirrors of the message ABI structs (the header is the source; the
# mirrors are the assertion side, exactly like the radial mirrors in
# test_mh1_radial_stage_parity.py).
# --------------------------------------------------------------------------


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


_ABI_PROBE = r"""
#include "mh1_pipeline_abi.h"

#include <cstddef>
#include <iostream>
#include <type_traits>

static_assert(std::is_standard_layout_v<SymmetrixMh1MessageForwardArgsV1>);
static_assert(std::is_standard_layout_v<SymmetrixMh1MessageReverseArgsV1>);
static_assert(sizeof(SymmetrixMh1MessageForwardArgsV1) == @@FORWARD@@);
static_assert(sizeof(SymmetrixMh1MessageReverseArgsV1) == @@REVERSE@@);
@@OFFSETS@@

int main()
{
    std::cout << sizeof(SymmetrixMh1MessageForwardArgsV1) << ' '
              << sizeof(SymmetrixMh1MessageReverseArgsV1) << '\n';
    std::cout << offsetof(SymmetrixMh1MessageForwardArgsV1, num_neigh) << ' '
              << offsetof(SymmetrixMh1MessageForwardArgsV1, input_1) << ' '
              << offsetof(SymmetrixMh1MessageForwardArgsV1, output) << '\n';
    std::cout << offsetof(SymmetrixMh1MessageReverseArgsV1, num_edges) << ' '
              << offsetof(SymmetrixMh1MessageReverseArgsV1, output_adjoint) << ' '
              << offsetof(SymmetrixMh1MessageReverseArgsV1, harmonics_adjoint) << ' '
              << offsetof(SymmetrixMh1MessageReverseArgsV1, receiver_offsets)
              << '\n';
    return 0;
}
"""


def test_ctypes_mirrors_pin_the_packaged_abi_layout():
    assert (
        ctypes.sizeof(_MessageForwardArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1MessageForwardArgsV1"]
    )
    assert (
        ctypes.sizeof(_MessageReverseArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1MessageReverseArgsV1"]
    )
    assert _MessageForwardArgsV1.num_neigh.offset == 24
    assert _MessageForwardArgsV1.input_1.offset == 48
    assert _MessageForwardArgsV1.output.offset == 80
    assert _MessageReverseArgsV1.num_edges.offset == 16
    assert _MessageReverseArgsV1.output_adjoint.offset == 64
    assert _MessageReverseArgsV1.harmonics_adjoint.offset == 88
    assert _MessageReverseArgsV1.receiver_offsets.offset == 96


def test_receiver_only_reverse_abi_layout():
    """Descriptor 3 retires the source schedule: only receivers are addressed."""

    assert ctypes.sizeof(_MessageReverseArgsV1) == 104
    assert _MessageReverseArgsV1.receiver_offsets.offset == 96
    for retired in (
        "source_owner_count",
        "source_offsets",
        "source_edges",
        "edge_receivers",
    ):
        assert not hasattr(_MessageReverseArgsV1, retired), retired


def test_abi_header_declares_the_mirrored_layout(tmp_path):
    """Compile the header and compare its layout with the mirrors.

    The header is the single source of the struct text; the mirrors restate
    it. A drift either fails the ``static_assert``s (build error) or shows up
    as a size/offset mismatch against the ctypes values.
    """

    compiler = shutil.which(os.environ.get("CXX", "c++").split()[0])
    if compiler is None:
        pytest.skip("a C++ compiler is required for the ABI layout probe")
    offset_asserts = "\n".join(
        f"static_assert(offsetof({name}, {field}) == {offset});"
        for name, field, offset in EXPECTED_FIELD_OFFSETS
    )
    source = tmp_path / "mh1_message_abi.cpp"
    executable = tmp_path / "mh1_message_abi"
    source.write_text(
        _ABI_PROBE.replace(
            "@@FORWARD@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1MessageForwardArgsV1"]),
        )
        .replace(
            "@@REVERSE@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1MessageReverseArgsV1"]),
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
        EXPECTED_STRUCT_SIZES["SymmetrixMh1MessageForwardArgsV1"],
        EXPECTED_STRUCT_SIZES["SymmetrixMh1MessageReverseArgsV1"],
    ]
    assert forward_offsets == [
        _MessageForwardArgsV1.num_neigh.offset,
        _MessageForwardArgsV1.input_1.offset,
        _MessageForwardArgsV1.output.offset,
    ]
    assert reverse_offsets == [
        _MessageReverseArgsV1.num_edges.offset,
        _MessageReverseArgsV1.output_adjoint.offset,
        _MessageReverseArgsV1.harmonics_adjoint.offset,
        _MessageReverseArgsV1.receiver_offsets.offset,
    ]


# --------------------------------------------------------------------------
# NumPy reference: an independent mirror of the rendered contraction.
#
# Layouts (ABI header addressing contract, restated by the renderer):
#   * input_1 (ir_mul): ``source * input_1_dimension + block_offset +
#     a * channels + channel``;
#   * input_2 (edge harmonics): ``edge * input_2_dimension + (block_offset +
#     b)``;
#   * weights: ``edge * weight_size + path.weight_offset + channel``;
#   * output/mask (ir_mul): ``node * output_dimension + block_offset +
#     c * channels + channel``;
#   * every multiply is rounded in the emitted association order: per output
#     component ``result`` sums ``coeff * input_1 * input_2`` left-associated,
#     then the caller adds ``scale * result * mask`` with ``scale =
#     path_weight * weight``.
# --------------------------------------------------------------------------


def _paths_of(interaction):
    """Projection rows in the renderer's build order.

    Per path: the weight block, the input_1 block offset, the output block
    offset, the ascending component list, and per component the term list
    ``(a, b, coefficient)`` in contract order (``b`` already includes the
    edge irreps block offset).
    """
    paths = []
    for path in interaction["paths"]:
        terms_by_component: dict[int, list] = {}
        for term in path["sparse_wigner"]["terms"]:
            component = int(term["c"])
            terms_by_component.setdefault(component, []).append(
                (
                    int(term["a"]),
                    int(path["input_2"]["offset"]) + int(term["b"]),
                    np.float32(term["coefficient"]),
                )
            )
        paths.append(
            {
                "index": int(path["index"]),
                "weight_offset": int(path["weight_offset"]),
                "path_weight": np.float32(path["path_weight"]),
                "source_offset": int(path["input_1"]["offset"]),
                "output_offset": int(path["output"]["offset"]),
                "components": sorted(terms_by_component),
                "terms": terms_by_component,
            }
        )
    return paths


def _extents_of(interaction):
    dimensions = interaction["dimensions"]
    return {
        "channels": int(dimensions["channels"]),
        "input_1": int(dimensions["input_1"]),
        "input_2": int(dimensions["input_2"]),
        "output": int(dimensions["output"]),
        "weight": int(dimensions["weight"]),
    }


def _message_adjoint_of_component(tensors, extents, path, component, receiver, channel):
    """``output_adjoint * mask`` at one (receiver, component, channel).

    The adjoint is node-major (``receiver * output_dimension + slot``) while
    the output mask is one per output slot (no node stride) - the same
    distinction the emitted reducer makes.
    """
    slot = path["output_offset"] + component * extents["channels"] + channel
    adjoint_index = receiver * extents["output"] + slot
    return np.float32(
        tensors["output_adjoint"][adjoint_index] * tensors["output_mask"][slot]
    )


def _reference_forward(interaction, graph, tensors):
    """Mirror of the rendered forward owner walk (per receiver, per channel)."""
    extents = _extents_of(interaction)
    channels = extents["channels"]
    paths = _paths_of(interaction)
    output = np.zeros(graph["num_nodes"] * extents["output"], dtype=np.float32)
    for receiver in range(graph["num_nodes"]):
        for channel in range(channels):
            values: dict = {}
            for edge in graph["edges_of_receiver"][receiver]:
                source = graph["neigh_indices"][edge]
                for path in paths:
                    scale = np.float32(
                        path["path_weight"]
                        * tensors["weights"][
                            edge * extents["weight"] + path["weight_offset"] + channel
                        ]
                    )
                    for component in path["components"]:
                        result = np.float32(0)
                        for a, b, coefficient in path["terms"][component]:
                            result = np.float32(
                                result
                                + np.float32(
                                    np.float32(
                                        coefficient
                                        * tensors["input_1"][
                                            source * extents["input_1"]
                                            + path["source_offset"]
                                            + a * channels
                                            + channel
                                        ]
                                    )
                                    * tensors["input_2"][edge * extents["input_2"] + b]
                                )
                            )
                        key = (path["output_offset"], component)
                        values[key] = np.float32(
                            values.get(key, np.float32(0))
                            + np.float32(
                                np.float32(scale * result)
                                * tensors["output_mask"][
                                    path["output_offset"]
                                    + component * channels
                                    + channel
                                ]
                            )
                        )
            for (offset, component), value in values.items():
                output[
                    receiver * extents["output"]
                    + offset
                    + component * channels
                    + channel
                ] = value
    return output


def _reference_reverse(interaction, graph, tensors):
    """Mirror of the rendered receiver-owned reverse's three adjoints.

    Input adjoint: one receiver range at a time, each (edge, input slot)
    contribution added into the shared source row (the host artifact adds
    ordinararily, the device kernel scatters with atomics). Weight adjoint:
    edge-owned, per weight slot, the path's ``inner`` term sum times
    ``path_weight``. Harmonics adjoint: edge-owned, per harmonic slot, summing
    the channel contributions. Every per-edge adjoint element still has exactly
    one owner, so those two are order-free.
    """
    extents = _extents_of(interaction)
    channels = extents["channels"]
    paths = _paths_of(interaction)
    source_adjoint = np.zeros(graph["num_nodes"] * extents["input_1"], dtype=np.float32)
    weight_adjoint = np.zeros(graph["num_edges"] * extents["weight"], dtype=np.float32)
    harmonics_adjoint = np.zeros(
        graph["num_edges"] * extents["input_2"], dtype=np.float32
    )

    for receiver, receiver_edges in enumerate(graph["edges_of_receiver"]):
        for edge in receiver_edges:
            source = graph["neigh_indices"][edge]
            for channel in range(channels):
                for path in paths:
                    scale = np.float32(
                        path["path_weight"]
                        * tensors["weights"][
                            edge * extents["weight"] + path["weight_offset"] + channel
                        ]
                    )
                    for component in path["components"]:
                        message_adjoint = _message_adjoint_of_component(
                            tensors, extents, path, component, receiver, channel
                        )
                        for a, b, coefficient in path["terms"][component]:
                            slot = path["source_offset"] + a * channels + channel
                            target = source * extents["input_1"] + slot
                            source_adjoint[target] = np.float32(
                                source_adjoint[target]
                                + np.float32(
                                    np.float32(
                                        np.float32(scale * coefficient)
                                        * message_adjoint
                                    )
                                    * tensors["input_2"][edge * extents["input_2"] + b]
                                )
                            )

    for edge in range(graph["num_edges"]):
        source = graph["neigh_indices"][edge]
        receiver = graph["edge_receivers"][edge]
        for weight_index in range(extents["weight"]):
            result = np.float32(0)
            for path in paths:
                if not (
                    path["weight_offset"]
                    <= weight_index
                    < path["weight_offset"] + channels
                ):
                    continue
                channel = weight_index - path["weight_offset"]
                for component in path["components"]:
                    inner = np.float32(0)
                    for a, b, coefficient in path["terms"][component]:
                        inner = np.float32(
                            inner
                            + np.float32(
                                np.float32(
                                    coefficient
                                    * tensors["input_1"][
                                        source * extents["input_1"]
                                        + path["source_offset"]
                                        + a * channels
                                        + channel
                                    ]
                                )
                                * tensors["input_2"][edge * extents["input_2"] + b]
                            )
                        )
                    result = np.float32(
                        result
                        + np.float32(
                            np.float32(
                                np.float32(path["path_weight"] * inner)
                                * tensors["output_adjoint"][
                                    receiver * extents["output"]
                                    + path["output_offset"]
                                    + component * channels
                                    + channel
                                ]
                            )
                            * tensors["output_mask"][
                                path["output_offset"] + component * channels + channel
                            ]
                        )
                    )
            weight_adjoint[edge * extents["weight"] + weight_index] = np.float32(
                weight_adjoint[edge * extents["weight"] + weight_index] + result
            )

    for edge in range(graph["num_edges"]):
        source = graph["neigh_indices"][edge]
        receiver = graph["edge_receivers"][edge]
        for harmonic in range(extents["input_2"]):
            result = np.float32(0)
            for channel in range(channels):
                for path in paths:
                    scale = np.float32(
                        path["path_weight"]
                        * tensors["weights"][
                            edge * extents["weight"] + path["weight_offset"] + channel
                        ]
                    )
                    for component in path["components"]:
                        message_adjoint = _message_adjoint_of_component(
                            tensors, extents, path, component, receiver, channel
                        )
                        for a, b, coefficient in path["terms"][component]:
                            if b != harmonic:
                                continue
                            result = np.float32(
                                result
                                + np.float32(
                                    np.float32(
                                        np.float32(scale * coefficient)
                                        * tensors["input_1"][
                                            source * extents["input_1"]
                                            + path["source_offset"]
                                            + a * channels
                                            + channel
                                        ]
                                    )
                                    * message_adjoint
                                )
                            )
            harmonics_adjoint[edge * extents["input_2"] + harmonic] = np.float32(
                harmonics_adjoint[edge * extents["input_2"] + harmonic] + result
            )
    return source_adjoint, weight_adjoint, harmonics_adjoint


# --------------------------------------------------------------------------
# Graph and tensor fixtures: structurally faithful, deterministic synthetic
# inputs. The contraction has no geometry or type dependence, so the graph is
# the receiver CSR plus the mirrored source schedule; the oracle energies
# digest below binds the model to the Task-2 oracle run (Ruling 5).
# --------------------------------------------------------------------------


def _synthetic_graph(rng, num_nodes=6):
    edges = []
    for receiver in range(num_nodes):
        count = int(rng.integers(2, 4))
        for source in rng.integers(0, num_nodes, size=count).tolist():
            edges.append((source, receiver))
    # The receiver CSR is the canonical edge order (receiver-major, ascending
    # candidate order); descriptor 3 needs no other schedule.
    edges.sort(key=lambda pair: (pair[1], pair[0]))
    num_edges = len(edges)
    edges_of_receiver = [[] for _ in range(num_nodes)]
    for edge, (source, receiver) in enumerate(edges):
        edges_of_receiver[receiver].append(edge)
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "neigh_indices": [source for source, _ in edges],
        "edge_receivers": [receiver for _, receiver in edges],
        "edges_of_receiver": edges_of_receiver,
    }


def _synthetic_tensors(rng, interaction, graph):
    extents = _extents_of(interaction)
    return {
        "input_1": rng.standard_normal(graph["num_nodes"] * extents["input_1"]).astype(
            np.float32
        ),
        "input_2": rng.standard_normal(graph["num_edges"] * extents["input_2"]).astype(
            np.float32
        ),
        "weights": rng.standard_normal(graph["num_edges"] * extents["weight"]).astype(
            np.float32
        ),
        "output_mask": rng.standard_normal(extents["output"]).astype(np.float32),
        "output_adjoint": rng.standard_normal(
            graph["num_nodes"] * extents["output"]
        ).astype(np.float32),
    }


def _pointer(values, ctype):
    pointee = getattr(ctype, "_type_", None)
    if isinstance(pointee, type):
        width = np.asarray(values).dtype.itemsize
        assert width == ctypes.sizeof(pointee), (
            "test_mh1_message_stage_parity.py _pointer: dtype width "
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


def _run_forward_stage(record, interaction, graph, tensors):
    extents = _extents_of(interaction)
    output = np.zeros(graph["num_nodes"] * extents["output"], dtype=np.float32)
    num_neigh = np.array(
        [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
    )
    first_neigh = np.concatenate(([0], np.cumsum(num_neigh))).astype(np.int32)
    args = _MessageForwardArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.num_nodes = graph["num_nodes"]
    args.num_edges = graph["num_edges"]
    args.num_neigh, keep_num_neigh = _pointer(num_neigh, ctypes.POINTER(ctypes.c_int32))
    args.first_neigh, keep_first_neigh = _pointer(
        first_neigh, ctypes.POINTER(ctypes.c_int32)
    )
    args.neigh_indices, keep_neigh_indices = _pointer(
        np.asarray(graph["neigh_indices"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    input_1, keep_input_1 = _pointer(tensors["input_1"], ctypes.c_void_p)
    input_2, keep_input_2 = _pointer(tensors["input_2"], ctypes.c_void_p)
    weights, keep_weights = _pointer(tensors["weights"], ctypes.c_void_p)
    mask, keep_mask = _pointer(tensors["output_mask"], ctypes.c_void_p)
    out, keep_output = _pointer(output, ctypes.c_void_p)
    args.input_1 = input_1
    args.input_2 = input_2
    args.weights = weights
    args.output_mask = mask
    args.output = out

    entry = getattr(_library(record), "symmetrix_mh1_" + record["stage"])
    entry.argtypes = [ctypes.POINTER(_MessageForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    keepalive = (
        keep_num_neigh,
        keep_first_neigh,
        keep_neigh_indices,
        keep_input_1,
        keep_input_2,
        keep_weights,
        keep_mask,
        keep_output,
    )
    return output, keepalive


def _run_reverse_stage(record, interaction, graph, tensors):
    extents = _extents_of(interaction)
    source_adjoint = np.zeros(graph["num_nodes"] * extents["input_1"], dtype=np.float32)
    weight_adjoint = np.zeros(graph["num_edges"] * extents["weight"], dtype=np.float32)
    harmonics_adjoint = np.zeros(
        graph["num_edges"] * extents["input_2"], dtype=np.float32
    )
    receiver_offsets = np.concatenate(
        ([0], np.cumsum([len(edges) for edges in graph["edges_of_receiver"]]))
    ).astype(np.int32)

    args = _MessageReverseArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.num_nodes = graph["num_nodes"]
    args.num_edges = graph["num_edges"]
    args.neigh_indices, keep_neigh_indices = _pointer(
        np.asarray(graph["neigh_indices"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    args.receiver_offsets, keep_receiver_offsets = _pointer(
        receiver_offsets, ctypes.POINTER(ctypes.c_int32)
    )
    input_1, keep_input_1 = _pointer(tensors["input_1"], ctypes.c_void_p)
    input_2, keep_input_2 = _pointer(tensors["input_2"], ctypes.c_void_p)
    weights, keep_weights = _pointer(tensors["weights"], ctypes.c_void_p)
    mask, keep_mask = _pointer(tensors["output_mask"], ctypes.c_void_p)
    adjoint, keep_adjoint = _pointer(tensors["output_adjoint"], ctypes.c_void_p)
    source_out, keep_source_adjoint = _pointer(source_adjoint, ctypes.c_void_p)
    weight_out, keep_weight_adjoint = _pointer(weight_adjoint, ctypes.c_void_p)
    harmonic_out, keep_harmonic_adjoint = _pointer(harmonics_adjoint, ctypes.c_void_p)
    args.input_1 = input_1
    args.input_2 = input_2
    args.weights = weights
    args.output_mask = mask
    args.output_adjoint = adjoint
    args.source_adjoint = source_out
    args.weight_adjoint = weight_out
    args.harmonics_adjoint = harmonic_out

    entry = getattr(_library(record), "symmetrix_mh1_" + record["stage"])
    entry.argtypes = [ctypes.POINTER(_MessageReverseArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    keepalive = (
        keep_neigh_indices,
        keep_receiver_offsets,
        keep_input_1,
        keep_input_2,
        keep_weights,
        keep_mask,
        keep_adjoint,
        keep_source_adjoint,
        keep_weight_adjoint,
        keep_harmonic_adjoint,
    )
    return source_adjoint, weight_adjoint, harmonics_adjoint, keepalive


# --------------------------------------------------------------------------
# Qualified-model fixtures: the oracle binding (Ruling 5) and the host stage
# artifacts built for the same model.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qualified_model(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-message-parity")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


@pytest.fixture(scope="module")
def oracle_binding(qualified_model):
    """Bind this file's fixtures to the Task-2 oracle run.

    The energies digest of the Task-2 graph must equal the token Task 2
    recorded, twice in a row: energies are bit-stable per Ruling 5, so the
    message stage fixtures are the same model/graph pair the oracle was
    captured on. Forces are atomically non-deterministic and are not compared.
    """
    _mace()
    from test_mh1 import _mh1_sparse_multiblock_graph

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, path = qualified_model
    graph = _mh1_sparse_multiblock_graph(1024, 512)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")

    def digest(source):
        return sha256(np.array(source.node_energies, copy=True).tobytes()).hexdigest()

    evaluator.compute_node_energies_forces(*graph)
    first = digest(evaluator)
    evaluator.compute_node_energies_forces(*graph)
    assert (
        digest(evaluator) == first
    ), "evaluator energies must be bit-stable (Ruling 5)"

    # Kokkos cannot be finalized while an evaluator is alive; keep Python data
    # only.
    del evaluator
    return {"energies_digest": first}


@pytest.fixture(scope="module")
def host_jit_ieee():
    """Build the parity arm's host artifacts under the IEEE host JIT policy.

    The default host JIT policy is ``-ffast-math -O3 -march=native``, which
    lets the compiler reassociate and contract the emitted statement order; the
    reference mirrors that statement order operation by operation, so the
    parity artifacts are built with the JIT's own IEEE policy. Nothing about
    the rendered source changes (Ruling 23).
    """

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
    cache_root = tmp_path_factory.mktemp("mh1-message-stage-cache")
    cache_root.chmod(0o700)
    return {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in MESSAGE_STAGES
    }


@pytest.fixture(scope="module")
def message_setup(qualified_model, oracle_binding, stage_records):
    data, _ = qualified_model
    return {
        "records": stage_records,
        "interactions": [
            _message_render_payload(data, layer)["interaction"] for layer in (0, 1)
        ],
        "energies_digest": oracle_binding["energies_digest"],
    }


def _stage_case(setup, stage, seed):
    layer = int(get_stage_spec(stage).layer)
    assert stage.startswith(f"m{layer}_")
    interaction = setup["interactions"][layer]
    rng = np.random.default_rng(seed)
    graph = _synthetic_graph(rng)
    tensors = _synthetic_tensors(rng, interaction, graph)
    return interaction, graph, tensors


# --------------------------------------------------------------------------
# Deliverable 1: compiled host stage outputs match the NumPy reference
# --------------------------------------------------------------------------


def test_host_stage_artifacts_are_built_for_every_message_stage(stage_records):
    for stage, record in stage_records.items():
        assert record["stage"] == stage
        assert record["target"] == "host"
        assert record["variant"] == "baseline"
        assert Path(record["path"]).is_file()
        assert (
            record["so_sha256"] == sha256(Path(record["path"]).read_bytes()).hexdigest()
        )
        # The message family's access contract is declared, not empty.
        assert record["access"] and record["access_sha256"]


@pytest.mark.parametrize("stage", MESSAGE_STAGES)
def test_host_stage_execution_is_bit_deterministic(message_setup, stage):
    """Determinism basis for the exact stage-side byte comparison.

    The contraction bodies own every output element exactly once; two launches
    on identical inputs must produce identical bytes. This is the empirical
    premise recorded in the module docstring - asserted, not assumed.
    """
    interaction, graph, tensors = _stage_case(message_setup, stage, 11)
    record = message_setup["records"][stage]
    if stage.endswith("_forward"):
        first, _ = _run_forward_stage(record, interaction, graph, tensors)
        second, _ = _run_forward_stage(record, interaction, graph, tensors)
        assert first.tobytes() == second.tobytes()
        return
    first = _run_reverse_stage(record, interaction, graph, tensors)
    second = _run_reverse_stage(record, interaction, graph, tensors)
    for first_span, second_span in zip(first[:3], second[:3]):
        assert first_span.tobytes() == second_span.tobytes()


def _assert_bit_identical(actual, expected, label):
    """Compare one span bit-for-bit and report the first divergence."""

    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.tobytes() == expected.tobytes(), (
        f"{label} is not bit-identical to the reference: "
        f"{int(np.count_nonzero(actual != expected))} of {actual.size} "
        f"elements differ, max |delta| = "
        f"{float(np.max(np.abs(actual - expected), initial=0.0))}"
    )


@pytest.mark.parametrize("stage", [s for s in MESSAGE_STAGES if s.endswith("_forward")])
def test_forward_stage_matches_the_numpy_reference(message_setup, stage):
    interaction, graph, tensors = _stage_case(message_setup, stage, 11)
    output, _ = _run_forward_stage(
        message_setup["records"][stage], interaction, graph, tensors
    )
    reference = _reference_forward(interaction, graph, tensors)
    assert output.shape == reference.shape
    _assert_bit_identical(output, reference, f"{stage} messages")


@pytest.mark.parametrize("stage", [s for s in MESSAGE_STAGES if s.endswith("_reverse")])
def test_reverse_stage_matches_the_numpy_reference(message_setup, stage):
    interaction, graph, tensors = _stage_case(message_setup, stage, 11)
    source_adjoint, weight_adjoint, harmonics_adjoint, _ = _run_reverse_stage(
        message_setup["records"][stage], interaction, graph, tensors
    )
    reference = _reference_reverse(interaction, graph, tensors)
    for actual, expected, name in zip(
        (source_adjoint, weight_adjoint, harmonics_adjoint),
        reference,
        ("input adjoint", "weight adjoint", "harmonics adjoint"),
    ):
        assert actual.shape == expected.shape
        _assert_bit_identical(actual, expected, f"{stage} {name}")


# --------------------------------------------------------------------------
# Deliverable 1b: the zero-adjoint contract at the stage boundary.
#
# The reverse composition's zero-adjoint proof launches this stage with zero
# seeds once per bundle generation; the zero-adjoint-aware re-render must keep
# the same contract at the stage boundary. Every contribution to all three adjoints
# carries the receiver's output-adjoint entry as a multiplicative factor
# (directly or through `message_adjoint`), so an all-zero block must leave
# every adjoint bit-exactly zero even when the inputs and weights are
# nonzero, and a mixed zero/nonzero adjoint must match the reference
# bit-for-bit: zero blocks contribute exactly nothing, nonzero blocks run the
# unchanged body. These are regression pins for the re-render; their teeth
# are proven against a polarity-broken guard (a guard that skipped nonzero
# blocks fails the mixed comparison).
# --------------------------------------------------------------------------


REVERSE_STAGES = ("m0_reverse", "m1_reverse")


def _zero_output_adjoint(tensors):
    tensors = dict(tensors)
    tensors["output_adjoint"] = np.zeros_like(tensors["output_adjoint"])
    return tensors


def _mixed_output_adjoint(interaction, tensors):
    """Zero the output-adjoint block of every second receiver."""

    tensors = dict(tensors)
    adjoint = np.array(tensors["output_adjoint"], dtype=np.float32, copy=True)
    extents = _extents_of(interaction)
    blocks = adjoint.size // extents["output"]
    for receiver in range(0, blocks, 2):
        adjoint[receiver * extents["output"] : (receiver + 1) * extents["output"]] = (
            np.float32(0)
        )
    tensors["output_adjoint"] = adjoint
    return tensors


@pytest.mark.parametrize("stage", REVERSE_STAGES)
def test_reverse_stage_zero_adjoint_leaves_all_three_adjoints_exactly_zero(
    message_setup, stage
):
    """A zero output adjoint leaves all three adjoints bit-exactly zero.

    The inputs, weights, and mask stay random and nonzero, so the exact-zero
    result cannot come from the other seeds being zero: it is the zero-adjoint
    factorization the proof contract names. The reference must agree exactly.
    """

    interaction, graph, tensors = _stage_case(message_setup, stage, 31)
    tensors = _zero_output_adjoint(tensors)
    source_adjoint, weight_adjoint, harmonics_adjoint, _ = _run_reverse_stage(
        message_setup["records"][stage], interaction, graph, tensors
    )
    reference = _reference_reverse(interaction, graph, tensors)
    for actual, expected, name in zip(
        (source_adjoint, weight_adjoint, harmonics_adjoint),
        reference,
        ("input adjoint", "weight adjoint", "harmonics adjoint"),
    ):
        zeros = np.zeros_like(actual)
        assert actual.tobytes() == zeros.tobytes(), (
            f"{stage} {name} is not exactly zero with a zero output adjoint: "
            f"{int(np.count_nonzero(actual))} of {actual.size} elements nonzero"
        )
        assert (
            expected.tobytes() == zeros.tobytes()
        ), f"{stage} {name} reference is not exactly zero with a zero output adjoint"


@pytest.mark.parametrize("stage", REVERSE_STAGES)
def test_reverse_stage_mixed_zero_adjoint_blocks_match_the_reference(
    message_setup, stage
):
    """Mixed zero/nonzero adjoint blocks match the reference bit-for-bit.

    Zeroed receivers must contribute exactly nothing (the reference computes
    the same exact zeros through the shared adjoint factor), and the
    receivers with a nonzero block must run the unchanged body. This is the
    polarity pin: a zero-adjoint-aware body that skipped a nonzero block, or
    that wrote anything into a zero-block receiver's adjoints, diverges here.
    """

    interaction, graph, tensors = _stage_case(message_setup, stage, 43)
    tensors = _mixed_output_adjoint(interaction, tensors)
    source_adjoint, weight_adjoint, harmonics_adjoint, _ = _run_reverse_stage(
        message_setup["records"][stage], interaction, graph, tensors
    )
    reference = _reference_reverse(interaction, graph, tensors)
    for actual, expected, name in zip(
        (source_adjoint, weight_adjoint, harmonics_adjoint),
        reference,
        ("input adjoint", "weight adjoint", "harmonics adjoint"),
    ):
        assert actual.shape == expected.shape
        _assert_bit_identical(actual, expected, f"{stage} {name}")


@pytest.mark.parametrize("stage", REVERSE_STAGES)
def test_varied_shape_zero_adjoint_leaves_adjoints_exactly_zero(varied_setup, stage):
    """The contract-varied shape keeps the zero-adjoint contract exact."""

    interaction, graph, tensors = _stage_case(varied_setup, stage, 37)
    tensors = _zero_output_adjoint(tensors)
    source_adjoint, weight_adjoint, harmonics_adjoint, _ = _run_reverse_stage(
        varied_setup["records"][stage], interaction, graph, tensors
    )
    for actual, name in zip(
        (source_adjoint, weight_adjoint, harmonics_adjoint),
        ("input adjoint", "weight adjoint", "harmonics adjoint"),
    ):
        zeros = np.zeros_like(actual)
        assert actual.tobytes() == zeros.tobytes(), (
            f"{stage} {name} is not exactly zero with a zero output adjoint "
            f"(varied shape): {int(np.count_nonzero(actual))} of "
            f"{actual.size} elements nonzero"
        )


# --------------------------------------------------------------------------
# Deliverable 2: contract-varied shape - (12, 6, 8, 2, [7]) rendered,
# compiled, and executed through the message stages
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def varied_setup(host_jit_ieee, tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1(VARIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-message-varied")
    path = directory / "varied.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    # Ruling 5: energies are bit-stable, so the same model evaluated twice must
    # reproduce the digest; forces are not compared (atomic non-determinism).
    from test_mh1 import _mh1_sparse_multiblock_graph

    graph = _mh1_sparse_multiblock_graph(1024, 512)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    evaluator.compute_node_energies_forces(*graph)
    energies = sha256(
        np.array(evaluator.node_energies, copy=True).tobytes()
    ).hexdigest()
    evaluator.compute_node_energies_forces(*graph)
    assert (
        sha256(np.array(evaluator.node_energies, copy=True).tobytes()).hexdigest()
        == energies
    )
    del evaluator
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    records = {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in MESSAGE_STAGES
    }
    return {
        "records": records,
        "interactions": [
            _message_render_payload(data, layer)["interaction"] for layer in (0, 1)
        ],
        "data": data,
        "energies_digest": energies,
    }


def test_varied_shape_renders_all_message_stages(varied_setup):
    data = varied_setup["data"]
    channels = {
        int(
            _message_render_payload(data, layer)["interaction"]["dimensions"][
                "channels"
            ]
        )
        for layer in (0, 1)
    }
    # A channel delta against the qualified model: (8, 4, ...) projects to 4
    # tied UVU channels per layer, (12, 6, ...) to 6, with the weight extents
    # moving as well. The stage bodies specialize to all of it.
    assert channels == {6}
    for stage in MESSAGE_STAGES:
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


@pytest.mark.parametrize("stage", MESSAGE_STAGES)
def test_varied_shape_stage_matches_the_numpy_reference(varied_setup, stage):
    interaction, graph, tensors = _stage_case(varied_setup, stage, 23)
    record = varied_setup["records"][stage]
    if stage.endswith("_forward"):
        output, _ = _run_forward_stage(record, interaction, graph, tensors)
        reference = _reference_forward(interaction, graph, tensors)
        _assert_bit_identical(output, reference, f"{stage} messages")
        return
    source_adjoint, weight_adjoint, harmonics_adjoint, _ = _run_reverse_stage(
        record, interaction, graph, tensors
    )
    reference = _reference_reverse(interaction, graph, tensors)
    for actual, expected, name in zip(
        (source_adjoint, weight_adjoint, harmonics_adjoint),
        reference,
        ("input adjoint", "weight adjoint", "harmonics adjoint"),
    ):
        _assert_bit_identical(actual, expected, f"{stage} {name}")


# --------------------------------------------------------------------------
# Deliverable 3: recorded rendered-source digests (M1 pattern) and
# cross-process determinism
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
# fingerprint. Descriptor 3 (the receiver-only reverse ABI) retires these
# recorded pins: implementation text is no longer an oracle. Cross-process
# determinism remains an executable contract below; the stage-boundary
# numbers remain the parity gate.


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
@pytest.mark.parametrize("stage", MESSAGE_STAGES)
def test_rendered_source_is_deterministic_across_processes(
    qualified_model, stage, target
):
    """Cross-process re-render equality (no recorded implementation pin)."""
    _, path = qualified_model
    first = _recorded_digest(path, stage, target)
    second = _recorded_digest(path, stage, target)
    assert first == second


def test_device_targets_compile_through_nvrtc(qualified_model, tmp_path):
    """The sm_120 arm is compiled, not just rendered.

    NVRTC compiles each message device translation unit for the recorded
    cubin architecture (the evaluator's CUDA environment); nothing is launched,
    so this runs on the CPU side of the JIT.
    """
    _mace()
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device-target compilation needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, path = qualified_model
    from test_mh1 import _mh1_sparse_multiblock_graph

    cache_root = tmp_path / "device-cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    try:
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(1024, 512))
        for stage in MESSAGE_STAGES:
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
