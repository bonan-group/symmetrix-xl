"""MH1 radial stage numeric parity and receiver-only ABI layout (M2 Task 4).

Proof obligations this file carries (Task-4 handoff; ledger Rulings 5, 16-20):

- the ctypes mirrors of the four radial launch structs
  (``SymmetrixMh1RadialSplineV1`` / ``...ForwardArgsV1`` /
  ``...SourceArgsV1`` / ``...EdgeArgsV1``) are checked against the packaged ABI
  header by compiling a probe that ``static_assert``s the C++ sizes and field
  offsets, so a mirror that drifts from the header fails to build. Descriptor 3
  makes the reverse receiver-owned in both execution spaces: the source
  schedule is gone and the mirror restates that absence;
- the compiled ``r0``/``r1`` forward *and* reverse host stage artifacts - built
  through ``prepare_mh1_pipeline_stage_artifact(target="host")`` and executed
  through ctypes - agree with an independent NumPy reference of the same band
  math on the qualified model;
- the sm_120 targets of the same four stages compile through NVRTC for the
  same stage identities and the same model;
- the rendered source re-renders identically across fresh processes; no
  implementation-text digest is pinned (descriptor 3 retires the recorded
  source-text oracle);
- a contract-varied shape - the ``(12, 6, 8, 2, [7])`` generalized model, a
  channel delta against the qualified model - is rendered, compiled, and
  executed through all four radial stages against the same reference;
- a channel-block shape - the ``(12, 20, 8, 2, [7])`` generalized model, whose
  tied UVU channels are the model's 20 edge channels, i.e. one full 16-lane
  Host block plus a 4-lane tail - is rendered, compiled, and executed through
  all four radial stages against the same reference, with masked lanes and a
  repeat-run determinism check;
- the Host channel-block schedule is instrumented (the
  ``-DSYMMETRIX_MH1_RADIAL_CHANNEL_COUNTER`` build) to prove the
  channel-invariant per-edge state is set up once per edge and channel block
  (forward) or once per edge (reverse), while every edge channel is still
  evaluated exactly once.

Determinism method (Ruling 5, applied empirically before any comparison):

1. *Oracle evaluatees.* The whole-module MH1 evaluator is run twice on the
   Task-2 graph and its ``node_energies`` digest must equal
   ``oracle_energies_sha256()`` from ``test_mh1_pipeline_executor`` - the
   backend-selected digest Task 2 recorded before the interlude seam
   extraction. Energies are bit-stable; forces are atomically
   non-deterministic and are never digest-compared here.
2. *Fitted span tensors.* ``mh1_pair_spline_fixture_tables()`` (Ruling 20)
   returns the exact per-layer spline coefficients the monolith evaluates. It
   is read twice on one evaluator instance and once on a second instance built
   from the same model and graph, and the three reads must be equal - so the
   spans the reference consumes are a function of (model, graph species), not
   of evaluator state or call order.
3. *Stage execution.* Each host artifact is launched twice on identical inputs
   and the raw output bytes must be identical
   (``test_host_stage_execution_is_bit_deterministic``). That is the empirical
   basis for comparing spans exactly at the *stage* boundary.
4. *Compilation policy.* The default host JIT policy is
   ``-ffast-math -O3 -march=native``, which lets the compiler reassociate and
   contract (FMA) the emitted statement order; no per-operation float32
   reference can match that by construction. The parity artifacts are
   therefore built under the JIT's own IEEE policy
   (``SYMMETRIX_JIT_HOST_FP_MODE=ieee``:
   ``-fno-fast-math -ffp-contract=off``) - the mode in which the rendered
   statement order is observable - and every span comparison is then
   *bit-for-bit* (``_assert_bit_identical``). The rendered source bytes are
   policy-independent; their cross-process determinism is asserted, and no
   implementation-text digest is pinned (descriptor 3 retires the recorded
   pins: source text is not an oracle, the stage-boundary numbers are).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from symmetrix.mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact
from symmetrix.mh1_pipeline_projection import lmajor_index
from symmetrix.mh1_pipeline_stages import (
    _radial_render_payload,
    get_stage_spec,
    render_mh1_pipeline_stage,
)
from symmetrix.mh1_pipeline_walk import (
    _RadialEdgeArgsV1,
    _RadialForwardArgsV1,
    _RadialSourceArgsV1,
    _RadialSplineV1,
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
# The channel-block shape: the projected tied UVU channels are the model's
# edge channels, so 20 of them cross one full 16-lane Host block plus a 4-lane
# tail: the block loop, the tail lane count, the channel-0 density owner and
# the per-lane force fold are all non-vacuous.
WIDE_CHANNEL_SHAPE = (12, 20, 8, 2, [7])
WIDE_CHANNEL_LANES = 16

RADIAL_STAGES = ("r0_forward", "r0_reverse", "r1_forward", "r1_reverse")

# Packaged ABI header layout (mh1_pipeline_abi.h, Ruling 19). These are the
# numbers the ctypes mirrors and the C++ probe below are both pinned to; the
# header text is the source (the probe includes it), the mirrors are the
# assertion side, and this table is the recorded reading of both.
EXPECTED_STRUCT_SIZES = {
    "SymmetrixMh1RadialSplineV1": 40,
    "SymmetrixMh1RadialForwardArgsV1": 184,
    "SymmetrixMh1RadialSourceArgsV1": 192,
    "SymmetrixMh1RadialEdgeArgsV1": 128,
}
# (struct, field, offset) triples: the spline header, the first pointer, and
# the last field of each launch struct. Enough to pin the field order that the
# ctypes mirrors restate. Descriptor 3 makes the radial reverse receiver-owned
# in both execution spaces: the source schedule is gone and `receiver_offsets`
# closes the struct.
EXPECTED_FIELD_OFFSETS = (
    ("SymmetrixMh1RadialForwardArgsV1", "radial", 32),
    ("SymmetrixMh1RadialForwardArgsV1", "node_types", 72),
    ("SymmetrixMh1RadialForwardArgsV1", "output", 152),
    ("SymmetrixMh1RadialForwardArgsV1", "type_offsets", 160),
    ("SymmetrixMh1RadialForwardArgsV1", "type_counts", 168),
    ("SymmetrixMh1RadialForwardArgsV1", "type_edges", 176),
    ("SymmetrixMh1RadialSourceArgsV1", "radial", 32),
    ("SymmetrixMh1RadialSourceArgsV1", "node_types", 72),
    ("SymmetrixMh1RadialSourceArgsV1", "source_adjoint", 128),
    ("SymmetrixMh1RadialSourceArgsV1", "receiver_offsets", 136),
    ("SymmetrixMh1RadialSourceArgsV1", "type_offsets", 144),
    ("SymmetrixMh1RadialSourceArgsV1", "type_counts", 152),
    ("SymmetrixMh1RadialSourceArgsV1", "type_edges", 160),
    ("SymmetrixMh1RadialSourceArgsV1", "tile_first", 168),
    ("SymmetrixMh1RadialSourceArgsV1", "tile_node_stride", 176),
    ("SymmetrixMh1RadialEdgeArgsV1", "radial", 48),
    ("SymmetrixMh1RadialEdgeArgsV1", "harmonics_values", 88),
    ("SymmetrixMh1RadialEdgeArgsV1", "directed_forces", 120),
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
# The radial ABI mirrors are the production Python walk's own ctypes classes
# (imported above), not a private duplicate: the walk is one of the two launch
# paths that marshal these structs, so its classes are the assertion side here.
# --------------------------------------------------------------------------


_ABI_PROBE = r"""
#include "mh1_pipeline_abi.h"

#include <cstddef>
#include <iostream>
#include <type_traits>

static_assert(std::is_standard_layout_v<SymmetrixMh1RadialSplineV1>);
static_assert(std::is_standard_layout_v<SymmetrixMh1RadialForwardArgsV1>);
static_assert(std::is_standard_layout_v<SymmetrixMh1RadialSourceArgsV1>);
static_assert(std::is_standard_layout_v<SymmetrixMh1RadialEdgeArgsV1>);
static_assert(sizeof(SymmetrixMh1RadialSplineV1) == @@SPLINE@@);
static_assert(sizeof(SymmetrixMh1RadialForwardArgsV1) == @@FORWARD@@);
static_assert(sizeof(SymmetrixMh1RadialSourceArgsV1) == @@SOURCE@@);
static_assert(sizeof(SymmetrixMh1RadialEdgeArgsV1) == @@EDGE@@);
@@OFFSETS@@

int main()
{
    std::cout << sizeof(SymmetrixMh1RadialSplineV1) << ' '
              << sizeof(SymmetrixMh1RadialForwardArgsV1) << ' '
              << sizeof(SymmetrixMh1RadialSourceArgsV1) << ' '
              << sizeof(SymmetrixMh1RadialEdgeArgsV1) << '\n';
    std::cout << offsetof(SymmetrixMh1RadialForwardArgsV1, radial) << ' '
              << offsetof(SymmetrixMh1RadialForwardArgsV1, node_types) << ' '
              << offsetof(SymmetrixMh1RadialForwardArgsV1, output) << '\n';
    std::cout << offsetof(SymmetrixMh1RadialSourceArgsV1, radial) << ' '
              << offsetof(SymmetrixMh1RadialSourceArgsV1, node_types) << ' '
              << offsetof(SymmetrixMh1RadialSourceArgsV1, receiver_offsets) << '\n';
    std::cout << offsetof(SymmetrixMh1RadialForwardArgsV1, type_offsets) << ' '
              << offsetof(SymmetrixMh1RadialForwardArgsV1, type_edges) << '\n';
    std::cout << offsetof(SymmetrixMh1RadialSourceArgsV1, type_offsets) << ' '
              << offsetof(SymmetrixMh1RadialSourceArgsV1, type_edges) << '\n';
    std::cout << offsetof(SymmetrixMh1RadialEdgeArgsV1, radial) << ' '
              << offsetof(SymmetrixMh1RadialEdgeArgsV1, harmonics_values) << ' '
              << offsetof(SymmetrixMh1RadialEdgeArgsV1, directed_forces) << '\n';
    return 0;
}
"""


def test_ctypes_mirrors_pin_the_packaged_abi_layout():
    assert (
        ctypes.sizeof(_RadialSplineV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialSplineV1"]
    )
    assert (
        ctypes.sizeof(_RadialForwardArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialForwardArgsV1"]
    )
    assert (
        ctypes.sizeof(_RadialSourceArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialSourceArgsV1"]
    )
    assert (
        ctypes.sizeof(_RadialEdgeArgsV1)
        == EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialEdgeArgsV1"]
    )
    # Field offsets the header declares, restated by the mirrors.
    assert _RadialForwardArgsV1.radial.offset == 32
    assert _RadialForwardArgsV1.node_types.offset == 72
    assert _RadialForwardArgsV1.output.offset == 152
    assert _RadialForwardArgsV1.type_offsets.offset == 160
    assert _RadialForwardArgsV1.type_counts.offset == 168
    assert _RadialForwardArgsV1.type_edges.offset == 176
    assert _RadialSourceArgsV1.radial.offset == 32
    assert _RadialSourceArgsV1.node_types.offset == 72
    assert _RadialSourceArgsV1.source_adjoint.offset == 128
    assert _RadialSourceArgsV1.receiver_offsets.offset == 136
    assert _RadialSourceArgsV1.type_offsets.offset == 144
    assert _RadialSourceArgsV1.type_counts.offset == 152
    assert _RadialSourceArgsV1.type_edges.offset == 160
    assert _RadialSourceArgsV1.tile_first.offset == 168
    assert _RadialSourceArgsV1.tile_node_stride.offset == 176
    assert _RadialEdgeArgsV1.radial.offset == 48
    assert _RadialEdgeArgsV1.harmonics_values.offset == 88
    assert _RadialEdgeArgsV1.directed_forces.offset == 120


def test_receiver_only_reverse_abi_layout():
    """Descriptor 3 retires the source schedule: only receivers are addressed.

    The reverse launch struct must name the receiver CSR and nothing that
    describes a source-owned traversal; an old artifact built against the
    source schedule cannot be admitted beside this mirror.
    """

    assert ctypes.sizeof(_RadialSourceArgsV1) == 192
    assert _RadialSourceArgsV1.receiver_offsets.offset == 136
    for retired in (
        "source_owner_count",
        "source_offsets",
        "source_edges",
        "edge_receivers",
    ):
        assert not hasattr(_RadialSourceArgsV1, retired), retired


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
    source = tmp_path / "mh1_radial_abi.cpp"
    executable = tmp_path / "mh1_radial_abi"
    source.write_text(
        _ABI_PROBE.replace(
            "@@SPLINE@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialSplineV1"]),
        )
        .replace(
            "@@FORWARD@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialForwardArgsV1"]),
        )
        .replace(
            "@@SOURCE@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialSourceArgsV1"]),
        )
        .replace(
            "@@EDGE@@",
            str(EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialEdgeArgsV1"]),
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
    (
        sizes,
        forward_offsets,
        source_offsets,
        forward_type_offsets,
        source_type_offsets,
        edge_offsets,
    ) = (
        [int(token) for token in line.split()]
        for line in result.stdout.strip().splitlines()
    )
    assert sizes == [
        EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialSplineV1"],
        EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialForwardArgsV1"],
        EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialSourceArgsV1"],
        EXPECTED_STRUCT_SIZES["SymmetrixMh1RadialEdgeArgsV1"],
    ]
    assert forward_offsets == [
        _RadialForwardArgsV1.radial.offset,
        _RadialForwardArgsV1.node_types.offset,
        _RadialForwardArgsV1.output.offset,
    ]
    assert source_offsets == [
        _RadialSourceArgsV1.radial.offset,
        _RadialSourceArgsV1.node_types.offset,
        _RadialSourceArgsV1.receiver_offsets.offset,
    ]
    assert forward_type_offsets == [
        _RadialForwardArgsV1.type_offsets.offset,
        _RadialForwardArgsV1.type_edges.offset,
    ]
    assert source_type_offsets == [
        _RadialSourceArgsV1.type_offsets.offset,
        _RadialSourceArgsV1.type_edges.offset,
    ]
    assert edge_offsets == [
        _RadialEdgeArgsV1.radial.offset,
        _RadialEdgeArgsV1.harmonics_values.offset,
        _RadialEdgeArgsV1.directed_forces.offset,
    ]


# --------------------------------------------------------------------------
# NumPy reference: an independent mirror of the rendered band math.
#
# Layouts (ABI header addressing contract, restated by the renderer):
#   * spline coefficients: ``(((pair * intervals + interval) * 4 + coefficient)
#     * functions) + function`` - the coefficient stride is ``functions``, not
#     one;
#   * edge harmonics: ``edge * edge_harmonics + lm``;
#   * node features (ir_mul): ``(node * source_harmonics + lm) * channels +
#     channel``;
#   * messages: ``(node * output_components + lme) * channels + channel``;
#   * the reverse harmonic-gradient order is the emitter's ``(gy, gz, gx)``
#     block order, and the reverse directed forces accumulate with ``-=``.
# --------------------------------------------------------------------------


def _spline_point(tables, radius):
    """EvaluationPoint: double interval/x/xx/xxx, exactly the emitter's text."""
    h = float(tables["h"])
    x0 = float(tables["x0"])
    intervals = int(tables["intervals"])
    interval = int(np.floor((float(radius) - x0) / h))
    x = float(radius) - x0 - h * interval
    if interval < 0:
        interval, x = 0, 0.0
    elif interval >= intervals:
        interval, x = intervals - 1, h
    return interval, x, x * x, x * x * x


def _spline_coefficients(tables, edge_type, interval, function):
    functions = int(tables["functions"])
    coefficients = tables["_coefficients"]
    base = ((int(edge_type) * int(tables["intervals"]) + interval) * 4) * functions
    offset = base + function
    return (
        coefficients[offset],
        coefficients[offset + functions],
        coefficients[offset + 2 * functions],
        coefficients[offset + 3 * functions],
    )


def _spline_value(tables, edge_type, radius, function):
    """Scalar mirror of ``evaluate_radial`` (value only)."""
    interval, x, xx, xxx = _spline_point(tables, radius)
    c0, c1, c2, c3 = _spline_coefficients(tables, edge_type, interval, function)
    return tables["_coefficients"].dtype.type(c0 + c1 * x + c2 * xx + c3 * xxx)


def _spline_value_derivative(tables, edge_type, radius, function):
    """float32 mirror of the two-output ``evaluate_radial``.

    The emitted derivative is ``c1 + c2 * Scalar(2.0 * x) + c3 *
    Scalar(3.0 * xx)``: the ``2.0 * x`` / ``3.0 * xx`` products are formed in
    double and rounded to ``Scalar`` *before* the coefficient multiply, and
    the additions associate left. The reference rounds in that same order -
    the value-only path is insensitive to it (validated by the forward arm),
    the derivative is not.
    """
    interval, x, xx, xxx = _spline_point(tables, radius)
    c0, c1, c2, c3 = _spline_coefficients(tables, edge_type, interval, function)
    value = np.float32(c0 + c1 * x + c2 * xx + c3 * xxx)
    quadratic = np.float32(c2 * np.float32(2.0 * x))
    cubic = np.float32(c3 * np.float32(3.0 * xx))
    derivative = np.float32(np.float32(c1 + quadratic) + cubic)
    return value, derivative


def _harmonic_gradients(unit, radius, edge_harmonics):
    """float32 mirror of ``direct_harmonic_gradients``.

    Same constant table, same ``(ux, uy, uz) -> (x, y, z) = (uz, ux, uy)``
    axis assignment, same ``(gy, gz, gx)`` output order, same
    ``3.5449077018110318`` scale.
    """
    ux, uy, uz = (
        np.float32(unit[0]),
        np.float32(unit[1]),
        np.float32(unit[2]),
    )
    # The emitter calls unqualified ``sqrt(squared)``; in this TU only the
    # double overload is visible, so the float argument is promoted, the root
    # is taken in double, and ``Scalar(1) / double`` is evaluated in double
    # before the float32 store. Mirroring that (rather than a float32
    # ``sqrtf``) is what makes the gradients bit-identical.
    squared = np.float32(ux * ux + uy * uy + uz * uz)
    inverse_norm = np.float32(1.0 / math.sqrt(float(squared)))
    x = np.float32(uz * inverse_norm)
    y = np.float32(ux * inverse_norm)
    z = np.float32(uy * inverse_norm)
    x2, y2, z2 = np.float32(x * x), np.float32(y * y), np.float32(z * z)
    sph = np.zeros(16, dtype=np.float32)
    dx = np.zeros(16, dtype=np.float32)
    dy = np.zeros(16, dtype=np.float32)
    dz = np.zeros(16, dtype=np.float32)
    c1 = np.float32(0.48860251190292)
    c2 = np.float32(2.23606797749979)
    sph[0] = np.float32(0.282094791773878)
    sph[1] = np.float32(c1 * y)
    sph[2] = np.float32(c1 * z)
    sph[3] = np.float32(c1 * x)
    l2_tmp = np.float32(c2 * x)
    sph[4] = np.float32(l2_tmp * sph[1])
    sph[7] = np.float32(l2_tmp * sph[2])
    sph[5] = np.float32(c2 * z * sph[1])
    sph[6] = np.float32(-np.float32(0.315391565252520) * (x2 + y2 - np.float32(2) * z2))
    sph[8] = np.float32(np.float32(0.54627421529604) * (x2 - y2))
    sph[9] = np.float32(-np.float32(0.59004358992664) * y * (y2 - np.float32(3) * x2))
    sph[10] = np.float32(np.float32(2.64575131106459) * z * sph[4])
    l3_tmp = np.float32(-np.float32(0.457045799464466) * (x2 + y2 - np.float32(4) * z2))
    sph[11] = np.float32(y * l3_tmp)
    sph[13] = np.float32(x * l3_tmp)
    sph[12] = np.float32(
        -np.float32(1.49270533036046) * z * (z2 - np.float32(2.37799637856361) * sph[6])
    )
    sph[14] = np.float32(np.float32(1.44530572132028) * z * (x2 - y2))
    sph[15] = np.float32(np.float32(0.59004358992664) * x * (x2 - np.float32(3) * y2))
    dx[3] = c1
    dy[1] = c1
    dz[2] = c1
    dx[4] = np.float32(c2 * sph[1])
    dx[6] = np.float32(-np.float32(1.29099444873581) * sph[3])
    dx[7] = np.float32(c2 * sph[2])
    dx[8] = np.float32(c2 * sph[3])
    dy[4] = np.float32(-np.float32(1.73205080756888) * dx[6])
    dy[5] = dx[7]
    dy[6] = np.float32(-np.float32(0.577350269189626) * dx[4])
    dy[8] = -dx[4]
    dz[5] = dx[4]
    dz[6] = np.float32(np.float32(1.15470053837925) * dx[7])
    dz[7] = dy[4]
    dx[9] = np.float32(np.float32(3.24037034920393) * sph[4])
    dx[10] = np.float32(np.float32(2.64575131106459) * sph[5])
    dx[11] = np.float32(-np.float32(0.83666002653408) * sph[4])
    dx[12] = np.float32(-np.float32(2.04939015319192) * sph[7])
    dx[13] = np.float32(
        np.float32(0.91409159892893) * (y2 - z2 + np.float32(4.75599275712721) * sph[6])
    )
    dx[14] = np.float32(np.float32(2.64575131106459) * sph[7])
    dx[15] = np.float32(np.float32(3.24037034920393) * sph[8])
    dy[9] = dx[15]
    dy[10] = dx[14]
    dy[11] = np.float32(
        -np.float32(0.91409159892893)
        * (y2 - z2 - np.float32(1.58533091904240) * sph[6])
    )
    dy[12] = np.float32(-np.float32(2.04939015319192) * sph[5])
    dy[13] = np.float32(-np.float32(0.83666002653408) * sph[4])
    dy[14] = -dx[10]
    dy[15] = -dx[9]
    dz[10] = np.float32(np.float32(2.64575131106459) * sph[4])
    dz[11] = np.float32(np.float32(3.34664010613630) * sph[5])
    dz[12] = np.float32(np.float32(3.54964786985977) * sph[6])
    dz[13] = np.float32(np.float32(3.34664010613630) * sph[7])
    dz[14] = np.float32(np.float32(2.64575131106459) * sph[8])
    scale = np.float32(
        np.float32(3.5449077018110318) * inverse_norm / np.float32(radius)
    )
    gradients = np.zeros(3 * edge_harmonics, dtype=np.float32)
    for lm in range(edge_harmonics):
        radial = np.float32(dx[lm] * x + dy[lm] * y + dz[lm] * z)
        gx = np.float32((dx[lm] - x * radial) * scale)
        gy = np.float32((dy[lm] - y * radial) * scale)
        gz = np.float32((dz[lm] - z * radial) * scale)
        gradients[lm] = gy
        gradients[edge_harmonics + lm] = gz
        gradients[2 * edge_harmonics + lm] = gx
    return gradients


def _paths_of(interaction, dtype=np.float32):
    """Projection rows in the renderer's build order.

    Per path, rows are keyed by ``(b, a)`` in first-appearance order of the
    sparse-Wigner terms; a row is ``(lm1 = edge_offset + b,
    lm2 = source_offset // channels + a)`` and its terms are
    ``(lme = output_offset // channels + c, path_weight * coefficient)``.
    """
    channels = int(interaction["dimensions"]["channels"])
    paths = []
    for path in interaction["paths"]:
        rows = []
        seen = {}
        terms = []
        for term in path["sparse_wigner"]["terms"]:
            b, a, c = int(term["b"]), int(term["a"]), int(term["c"])
            coefficient = np.dtype(dtype).type(
                float(path["path_weight"]) * float(term["coefficient"])
            )
            key = (b, a)
            if key not in seen:
                seen[key] = len(rows)
                rows.append(
                    (
                        int(path["input_2"]["offset"]) + b,
                        int(path["input_1"]["offset"]) // channels + a,
                    )
                )
            terms.append(
                (
                    seen[key],
                    int(path["output"]["offset"]) // channels + c,
                    coefficient,
                )
            )
        paths.append(
            {
                "weight_offset": int(path["weight_offset"]),
                "rows": rows,
                "terms": terms,
            }
        )
    return paths


def _extents_of(interaction):
    dimensions = interaction["dimensions"]
    channels = int(dimensions["channels"])
    return {
        "channels": channels,
        "edge_harmonics": int(dimensions["input_2"]),
        "source_harmonics": int(dimensions["input_1"]) // channels,
        "output_components": int(dimensions["output"]) // channels,
        "density_function": int(dimensions["weight"]),
    }


def _lmajor_positions(interaction, role, num_nodes):
    """``(num_nodes, dimension)`` l-major positions of a node tensor.

    ``role`` is ``input_1`` (the source features/adjoint) or ``output`` (the
    messages/adjoint). Column ``lm * channels + channel`` of node ``n`` (the
    node-major ir_mul element the references enumerate) lives at
    ``positions[n, lm * channels + channel]`` of the staged l-major tensor.
    """
    blocks = {}
    for path in interaction["paths"]:
        block = path[role]
        blocks[int(block["offset"])] = {
            "offset": int(block["offset"]),
            "multiplicity": int(block["multiplicity"]),
            "components": int(block["components"]),
        }
    return lmajor_index([blocks[offset] for offset in sorted(blocks)], num_nodes)


def _reference_forward(interaction, tables, graph, tensors, block_size=0):
    """Mirror the forward owner's ordered receiver/channel/block walk."""
    extents = _extents_of(interaction)
    channels = extents["channels"]
    edge_harmonics = extents["edge_harmonics"]
    output_components = extents["output_components"]
    dtype = tensors["neighbor_features"].dtype
    paths = _paths_of(interaction, dtype)

    output = np.zeros(graph["num_nodes"] * output_components * channels, dtype=dtype)
    node_density = np.zeros(graph["num_nodes"], dtype=dtype)
    features = tensors["neighbor_features"]
    source_at = _lmajor_positions(interaction, "input_1", graph["num_nodes"])
    output_at = _lmajor_positions(interaction, "output", graph["num_nodes"])
    harmonics = tensors["harmonics_values"]
    mask = tensors["output_mask"]
    for receiver in range(graph["num_nodes"]):
        receiver_type = graph["node_types"][receiver]
        edges = graph["edges_of_receiver"][receiver]
        e0 = edges[0] if edges else 0
        e1 = edges[-1] + 1 if edges else 0
        block_width = block_size if block_size else graph["num_edges"]
        density_total = dtype.type(0)
        for channel in range(channels):
            totals = np.zeros(output_components, dtype=dtype)
            if e1 > e0 and block_width > 0:
                for block in range(e0 // block_width, (e1 - 1) // block_width + 1):
                    values = np.zeros(output_components, dtype=dtype)
                    density = dtype.type(0)
                    for edge in range(
                        max(e0, block * block_width),
                        min(e1, (block + 1) * block_width),
                    ):
                        source = graph["neigh_indices"][edge]
                        edge_type = (
                            graph["neigh_types"][edge] * graph["active_type_count"]
                            + receiver_type
                        )
                        radius = graph["radius"][edge]
                        if channel == 0:
                            density = dtype.type(
                                density
                                + _spline_value(
                                    tables,
                                    edge_type,
                                    radius,
                                    extents["density_function"],
                                )
                            )
                        edge_offset = edge * edge_harmonics
                        for path in paths:
                            radial = _spline_value(
                                tables,
                                edge_type,
                                radius,
                                path["weight_offset"] + channel,
                            )
                            for row_index, (lm1, lm2) in enumerate(path["rows"]):
                                product = dtype.type(
                                    radial
                                    * harmonics[edge_offset + lm1]
                                    * features[
                                        source_at[source, lm2 * channels + channel]
                                    ]
                                )
                                for term_row, lme, coefficient in path["terms"]:
                                    if term_row == row_index:
                                        values[lme] = dtype.type(
                                            values[lme]
                                            + coefficient
                                            * product
                                            * mask[lme * channels + channel]
                                        )
                    for lme in range(output_components):
                        totals[lme] = (
                            values[lme]
                            if block == 0
                            else dtype.type(totals[lme] + values[lme])
                        )
                    if channel == 0:
                        density_total = (
                            density
                            if block == 0
                            else dtype.type(density_total + density)
                        )
            for lme in range(output_components):
                output[output_at[receiver, lme * channels + channel]] = totals[lme]
        node_density[receiver] = dtype.type(node_density[receiver] + density_total)
    return output, node_density


def _bands(paths):
    """Mirror of ``mh1_reverse_bands``: paths grouped by their first-appearance
    ``lm1`` signature, in first-path-appearance band order."""
    bands: list = []
    for path in paths:
        lm1s = []
        for lm1, _ in path["rows"]:
            if lm1 not in lm1s:
                lm1s.append(lm1)
        slot = None
        for index, band in enumerate(bands):
            if band["lm1s"] == lm1s:
                slot = index
                break
        if slot is None:
            slot = len(bands)
            bands.append({"lm1s": lm1s, "paths": []})
        bands[slot]["paths"].append(path)
    return bands


def _reference_reverse(interaction, tables, graph, tensors):
    """Mirror of the rendered receiver-owned reverse walk.

    Receiver ranges in ascending edge order, per-edge band contraction, the
    density-adjoint force, the ``(gy, gz, gx)`` gradient order, additive
    source-row accumulation into the zero-filled adjoint, and ``-=``
    directed-force accumulation into a zero-filled float64 buffer. No source
    schedule exists anywhere in the reference (descriptor 3).
    """
    extents = _extents_of(interaction)
    channels = extents["channels"]
    edge_harmonics = extents["edge_harmonics"]
    source_harmonics = extents["source_harmonics"]
    paths = _paths_of(interaction)
    bands = _bands(paths)

    source_adjoint = np.zeros(
        graph["num_nodes"] * source_harmonics * channels, dtype=np.float32
    )
    directed_forces = np.zeros(3 * graph["num_edges"], dtype=np.float64)
    features = tensors["neighbor_features"]
    harmonics = tensors["harmonics_values"]
    mask = tensors["output_mask"]
    output_adjoint = tensors["output_adjoint"]
    density_adjoint = tensors["node_density_adjoint"]
    source_at = _lmajor_positions(interaction, "input_1", graph["num_nodes"])
    output_at = _lmajor_positions(interaction, "output", graph["num_nodes"])

    for receiver in range(graph["num_nodes"]):
        for edge in graph["edges_of_receiver"][receiver]:
            source = graph["neigh_indices"][edge]
            receiver_type = graph["node_types"][receiver]
            edge_type = (
                graph["neigh_types"][edge] * graph["active_type_count"] + receiver_type
            )
            radius = graph["radius"][edge]
            coordinate_offset = 3 * edge
            unit = tensors["xyz"][coordinate_offset : coordinate_offset + 3]
            edge_offset = edge * edge_harmonics
            gradients = _harmonic_gradients(unit, radius, edge_harmonics)
            x_over_r = np.float32(unit[0])
            y_over_r = np.float32(unit[1])
            z_over_r = np.float32(unit[2])
            local_force_x = np.float32(0)
            local_force_y = np.float32(0)
            local_force_z = np.float32(0)
            for channel in range(channels):
                for band in bands:
                    output_adjoints = {}
                    for lme in sorted(
                        {term[1] for path in band["paths"] for term in path["terms"]}
                    ):
                        output_adjoints[lme] = np.float32(
                            output_adjoint[
                                output_at[receiver, lme * channels + channel]
                            ]
                            * mask[lme * channels + channel]
                        )
                    radial_force = np.float32(0)
                    angular_forces = {lm1: np.float32(0) for lm1 in band["lm1s"]}
                    for path in band["paths"]:
                        radial_value, radial_derivative = _spline_value_derivative(
                            tables,
                            edge_type,
                            radius,
                            path["weight_offset"] + channel,
                        )
                        for lm1 in band["lm1s"]:
                            harmonic_value = harmonics[edge_offset + lm1]
                            weighted = np.float32(0)
                            for row_index, (row_lm1, lm2) in enumerate(path["rows"]):
                                if row_lm1 != lm1:
                                    continue
                                row_adjoint = np.float32(0)
                                for term_row, lme, coefficient in path["terms"]:
                                    if term_row == row_index:
                                        row_adjoint = np.float32(
                                            row_adjoint
                                            + coefficient * output_adjoints[lme]
                                        )
                                target = source_at[source, lm2 * channels + channel]
                                source_adjoint[target] = np.float32(
                                    source_adjoint[target]
                                    + radial_value * harmonic_value * row_adjoint
                                )
                                weighted = np.float32(
                                    weighted
                                    + features[
                                        source_at[source, lm2 * channels + channel]
                                    ]
                                    * row_adjoint
                                )
                            radial_force = np.float32(
                                radial_force
                                + radial_derivative * weighted * harmonic_value
                            )
                            angular_forces[lm1] = np.float32(
                                angular_forces[lm1] + radial_value * weighted
                            )
                    local_force_x = np.float32(local_force_x + radial_force * x_over_r)
                    local_force_y = np.float32(local_force_y + radial_force * y_over_r)
                    local_force_z = np.float32(local_force_z + radial_force * z_over_r)
                    for lm1 in band["lm1s"]:
                        local_force_x = np.float32(
                            local_force_x + angular_forces[lm1] * gradients[lm1]
                        )
                        local_force_y = np.float32(
                            local_force_y
                            + angular_forces[lm1] * gradients[edge_harmonics + lm1]
                        )
                        local_force_z = np.float32(
                            local_force_z
                            + angular_forces[lm1] * gradients[2 * edge_harmonics + lm1]
                        )
            _, density_derivative = _spline_value_derivative(
                tables, edge_type, radius, extents["density_function"]
            )
            density_force = np.float32(density_derivative * density_adjoint[receiver])
            local_force_x = np.float32(local_force_x + density_force * x_over_r)
            local_force_y = np.float32(local_force_y + density_force * y_over_r)
            local_force_z = np.float32(local_force_z + density_force * z_over_r)
            directed_forces[coordinate_offset] -= float(local_force_x)
            directed_forces[coordinate_offset + 1] -= float(local_force_y)
            directed_forces[coordinate_offset + 2] -= float(local_force_z)
    return source_adjoint, directed_forces


# --------------------------------------------------------------------------
# Graph and tensor fixtures: structurally faithful, deterministic synthetic
# inputs. The spline tables are the evaluator's fitted pair-spline tables (the
# oracle's exact evaluatees, Ruling 20); the oracle energies digest below binds
# them to the Task-2 oracle run (Ruling 5).
# --------------------------------------------------------------------------


def _synthetic_graph(rng, active_type_count, tables, num_nodes=6):
    h = float(tables["h"])
    x0 = float(tables["x0"])
    intervals = int(tables["intervals"])
    low, high = x0 + 0.05 * h, x0 + (intervals - 0.05) * h
    node_types = rng.integers(0, active_type_count, size=num_nodes).tolist()
    edges = []
    for receiver in range(num_nodes):
        count = int(rng.integers(2, 4))
        for source in rng.integers(0, num_nodes, size=count).tolist():
            edges.append((source, receiver))
    # The receiver CSR is the canonical edge order (receiver-major, ascending
    # candidate order); descriptor 3 needs no other schedule.
    edges.sort(key=lambda pair: (pair[1], pair[0]))
    num_edges = len(edges)
    radius = rng.uniform(low, high, size=num_edges)
    directions = rng.normal(size=(num_edges, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    edges_of_receiver = [[] for _ in range(num_nodes)]
    for edge, (source, receiver) in enumerate(edges):
        edges_of_receiver[receiver].append(edge)
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "active_type_count": active_type_count,
        "node_types": node_types,
        "neigh_indices": [source for source, _ in edges],
        "neigh_types": [node_types[source] for source, _ in edges],
        "edge_receivers": [receiver for _, receiver in edges],
        "radius": radius,
        "xyz": directions.astype(np.float32).reshape(-1),
        "edges_of_receiver": edges_of_receiver,
    }


def _synthetic_tensors(rng, interaction, graph):
    extents = _extents_of(interaction)
    channels = extents["channels"]
    return {
        "xyz": np.asarray(graph["xyz"], dtype=np.float32),
        "harmonics_values": rng.standard_normal(
            graph["num_edges"] * extents["edge_harmonics"]
        ).astype(np.float32),
        "neighbor_features": rng.standard_normal(
            graph["num_nodes"] * extents["source_harmonics"] * channels
        ).astype(np.float32),
        # The stage contract's `output_mask` is the projected all-ones
        # `output_mask_ir_mul`: coverage is complete, so the rendered body
        # omits the factor exactly as the whole-module spline path does.
        "output_mask": np.ones(
            extents["output_components"] * channels, dtype=np.float32
        ),
        "output_adjoint": rng.standard_normal(
            graph["num_nodes"] * extents["output_components"] * channels
        ).astype(np.float32),
        "node_density_adjoint": rng.standard_normal(graph["num_nodes"]).astype(
            np.float32
        ),
    }


def _pointer(values, ctype):
    pointee = getattr(ctype, "_type_", None)
    if isinstance(pointee, type):
        width = np.asarray(values).dtype.itemsize
        assert width == ctypes.sizeof(pointee), (
            "test_mh1_radial_stage_parity.py _pointer: dtype width "
            f"{width} != ctypes width {ctypes.sizeof(pointee)}"
        )
    array = np.ascontiguousarray(values)
    return array.ctypes.data_as(ctype), array


def _spline_struct(tables):
    coefficients = np.ascontiguousarray(tables["_coefficients"])
    spline = _RadialSplineV1()
    spline.struct_size = ctypes.sizeof(spline)
    spline.edge_types = int(tables["edge_types"])
    spline.intervals = int(tables["intervals"])
    spline.functions = int(tables["functions"])
    spline.h = float(tables["h"])
    spline.x0 = float(tables["x0"])
    spline.coefficients = coefficients.ctypes.data_as(ctypes.c_void_p)
    return spline, coefficients


_LIBRARIES: dict = {}


def _library(record):
    path = record["path"]
    library = _LIBRARIES.get(path)
    if library is None:
        library = ctypes.CDLL(str(Path(path)))
        _LIBRARIES[path] = library
    return library


def _run_forward_stage(record, tables, graph, tensors, block_size=0, fill=None):
    spline, keep_coefficients = _spline_struct(tables)
    extents = {
        "output": tensors["output_mask"].size,
    }
    dtype = tensors["neighbor_features"].dtype
    output = np.zeros(graph["num_nodes"] * extents["output"], dtype=dtype)
    if fill is not None:
        # A non-finite sentinel proves which output cells the stage wrote.
        output.fill(fill)
    node_density = np.zeros(graph["num_nodes"], dtype=dtype)
    num_neigh = np.array(
        [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
    )
    first_neigh = np.concatenate(([0], np.cumsum(num_neigh))).astype(np.int32)
    args = _RadialForwardArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.num_nodes = graph["num_nodes"]
    args.num_edges = graph["num_edges"]
    args.active_type_count = graph["active_type_count"]
    args.edge_block_size = block_size
    args.radial = spline
    args.node_types, keep_node_types = _pointer(
        np.asarray(graph["node_types"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    args.num_neigh, keep_num_neigh = _pointer(num_neigh, ctypes.POINTER(ctypes.c_int32))
    args.first_neigh, keep_first_neigh = _pointer(
        first_neigh, ctypes.POINTER(ctypes.c_int32)
    )
    args.neigh_indices, keep_neigh_indices = _pointer(
        np.asarray(graph["neigh_indices"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    args.neigh_types, keep_neigh_types = _pointer(
        np.asarray(graph["neigh_types"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    args.radius, keep_radius = _pointer(
        graph["radius"], ctypes.POINTER(ctypes.c_double)
    )
    harmonics, keep_harmonics = _pointer(tensors["harmonics_values"], ctypes.c_void_p)
    features, keep_features = _pointer(tensors["neighbor_features"], ctypes.c_void_p)
    mask, keep_mask = _pointer(tensors["output_mask"], ctypes.c_void_p)
    density, keep_density = _pointer(node_density, ctypes.c_void_p)
    out, keep_output = _pointer(output, ctypes.c_void_p)
    args.harmonics_values = harmonics
    args.neighbor_features = features
    args.output_mask = mask
    args.node_density = density
    args.output = out

    entry_stage = (
        "r0_forward_unfactored" if record["stage"] == "r0_forward" else record["stage"]
    )
    entry = getattr(_library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [ctypes.POINTER(_RadialForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    keepalive = (
        keep_coefficients,
        keep_node_types,
        keep_num_neigh,
        keep_first_neigh,
        keep_neigh_indices,
        keep_neigh_types,
        keep_radius,
        keep_harmonics,
        keep_features,
        keep_mask,
        keep_density,
        keep_output,
    )
    return output, node_density, keepalive


def _run_reverse_stage(record, tables, graph, tensors, interaction):
    extents = _extents_of(interaction)
    spline, keep_coefficients = _spline_struct(tables)
    source_width = extents["source_harmonics"] * extents["channels"]
    source_adjoint = np.zeros(graph["num_nodes"] * source_width, dtype=np.float32)
    directed_forces = np.zeros(3 * graph["num_edges"], dtype=np.float64)

    source_args = _RadialSourceArgsV1()
    source_args.struct_size = ctypes.sizeof(source_args)
    source_args.num_nodes = graph["num_nodes"]
    source_args.num_edges = graph["num_edges"]
    source_args.active_type_count = graph["active_type_count"]
    source_args.radial = spline
    source_args.node_types, keep_node_types = _pointer(
        np.asarray(graph["node_types"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    source_args.neigh_indices, keep_neigh_indices = _pointer(
        np.asarray(graph["neigh_indices"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    source_args.neigh_types, keep_neigh_types = _pointer(
        np.asarray(graph["neigh_types"], dtype=np.int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    source_args.radius, keep_radius = _pointer(
        graph["radius"], ctypes.POINTER(ctypes.c_double)
    )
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
    receiver_offsets = np.concatenate(
        ([0], np.cumsum([len(edges) for edges in graph["edges_of_receiver"]]))
    ).astype(np.int32)
    source_args.receiver_offsets, keep_receiver_offsets = _pointer(
        receiver_offsets, ctypes.POINTER(ctypes.c_int32)
    )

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
    edge_args.radius = source_args.radius
    edge_args.radial = spline
    harmonics, keep_harmonics = _pointer(tensors["harmonics_values"], ctypes.c_void_p)
    features, keep_features = _pointer(tensors["neighbor_features"], ctypes.c_void_p)
    edge_args.harmonics_values = harmonics
    # nullptr selects the direct harmonic-gradient path, which is the path the
    # reference mirrors (the emitter computes gradients on the fly).
    edge_args.harmonics_gradients = None
    edge_args.neighbor_features = features
    edge_args.output_adjoint = adjoint
    forces, keep_forces = _pointer(directed_forces, ctypes.POINTER(ctypes.c_double))
    edge_args.directed_forces = forces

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
    keepalive = (
        keep_coefficients,
        keep_node_types,
        keep_neigh_indices,
        keep_neigh_types,
        keep_radius,
        keep_adjoint,
        keep_mask,
        keep_density_adjoint,
        keep_source_adjoint,
        keep_xyz,
        keep_harmonics,
        keep_features,
        keep_forces,
        keep_receiver_offsets,
    )
    return source_adjoint, directed_forces, keepalive


# --------------------------------------------------------------------------
# Qualified-model fixtures: the oracle binding (Ruling 5 + Ruling 20) and the
# host stage artifacts built for the same model.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qualified_model(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-radial-parity")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


def _two_species_graph():
    """A two-species graph so the fixture tables cover both compacted types.

    The parity graph then exercises the pair-type formula
    ``neigh_type * active_type_count + receiver_type`` on four pairs rather
    than the single pair an all-one-type graph would produce.
    """
    from test_mh1 import _mh1_sparse_multiblock_graph

    num_nodes, _node_types, num_neigh, source_indices, _neigh_types, xyz, radius = (
        _mh1_sparse_multiblock_graph(1024, 512)
    )
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[source_indices]
    return (
        num_nodes,
        node_types,
        num_neigh,
        source_indices,
        neigh_types,
        xyz,
        radius,
    )


def _assert_table_bits_identical(first, second):
    if isinstance(first, dict):
        assert isinstance(second, dict) and first.keys() == second.keys()
        for key in first:
            _assert_table_bits_identical(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert isinstance(second, type(first)) and len(first) == len(second)
        for left, right in zip(first, second):
            _assert_table_bits_identical(left, right)
    elif isinstance(first, float):
        assert np.array_equal(
            np.asarray(first, dtype=np.float64).view(np.uint64),
            np.asarray(second, dtype=np.float64).view(np.uint64),
        )
    else:
        assert first == second


@pytest.fixture(scope="module")
def oracle_binding(qualified_model):
    """Bind the fixture tables to the Task-2 oracle run.

    Method (documented above): (1) the energies digest of the Task-2 graph
    must equal the token Task 2 recorded - energies are bit-stable per
    Ruling 5; (2) the fitted tables must read identically twice on one
    evaluator and once on a second evaluator instance - the spans are a
    function of (model, graph species), not of evaluator state.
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

    # Prepare the spans for a two-species graph, then read them three times:
    # twice on this instance, once on a fresh instance on the same graph.
    graph = _two_species_graph()
    evaluate(evaluator, graph)
    tables = evaluator.mh1_pair_spline_fixture_tables()
    _assert_table_bits_identical(tables, evaluator.mh1_pair_spline_fixture_tables())
    other = symmetrix.MACENonlinearKokkosFloat(str(path))
    other.set_streamed_edges("direct")
    evaluate(other, graph)
    _assert_table_bits_identical(tables, other.mh1_pair_spline_fixture_tables())

    type_count = len(tables["global_types"])
    assert type_count >= 1
    for layer in (0, 1):
        tables["layers"][layer]["_coefficients"] = np.asarray(
            tables["layers"][layer]["coefficients"], dtype=np.float32
        )
        assert tables["layers"][layer]["ready"]
        assert tables["layers"][layer]["functions"] == (
            tables["layers"][layer]["weight_count"] + 1
        )
        assert tables["layers"][layer]["edge_types"] == type_count * type_count
    # Kokkos cannot be finalized while an evaluator is alive; this fixture
    # keeps only plain Python data so session teardown can finalize.
    del other
    del evaluator
    return {
        "energies_digest": first,
        "tables": tables,
        "type_count": type_count,
    }


@pytest.fixture(scope="module")
def host_jit_ieee():
    """Build the parity arm's host artifacts under the IEEE host JIT policy.

    The default host JIT policy is ``-ffast-math -O3 -march=native``: it lets
    the compiler reassociate and contract (FMA) the emitted statement order,
    so a per-operation float32 reference cannot match it exactly. The rendered
    statement order *is* what the reference mirrors, so the numeric arm builds
    the same stage identities under the JIT's own IEEE policy
    (``-fno-fast-math -ffp-contract=off``), where that order is observable.
    Nothing about the rendered source changes - only the compiler policy that
    evaluates it - and the recorded rendered-source digests are unaffected.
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
    cache_root = tmp_path_factory.mktemp("mh1-radial-stage-cache")
    cache_root.chmod(0o700)
    return {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in RADIAL_STAGES
    }


@pytest.fixture(scope="module")
def radial_setup(qualified_model, oracle_binding, stage_records):
    data, _ = qualified_model
    return {
        "records": stage_records,
        "interactions": [
            _radial_render_payload(data, layer)["interaction"] for layer in (0, 1)
        ],
        "tables": oracle_binding["tables"],
        "type_count": oracle_binding["type_count"],
    }


def _stage_case(setup, stage, seed):
    layer = int(get_stage_spec(stage).layer)
    assert stage.startswith(f"r{layer}_")
    interaction = setup["interactions"][layer]
    tables = setup["tables"]["layers"][layer]
    extents = _extents_of(interaction)
    # The renderer evaluates the density spline at the contract's weight
    # extent; it must be the trailing function of the fitted span, otherwise
    # the emitted index would run past the coefficient block.
    assert extents["density_function"] == int(tables["weight_count"])
    rng = np.random.default_rng(seed)
    graph = _synthetic_graph(rng, setup["type_count"], tables)
    tensors = _synthetic_tensors(rng, interaction, graph)
    return interaction, tables, graph, tensors


# --------------------------------------------------------------------------
# Deliverable 1: compiled host stage outputs match the NumPy reference
# --------------------------------------------------------------------------


def test_host_stage_artifacts_are_built_for_every_radial_stage(stage_records):
    for stage, record in stage_records.items():
        assert record["stage"] == stage
        assert record["target"] == "host"
        assert record["variant"] == "baseline"
        assert Path(record["path"]).is_file()
        assert (
            record["so_sha256"] == sha256(Path(record["path"]).read_bytes()).hexdigest()
        )


def test_r0_forward_artifact_exports_factored_and_legacy_entries(stage_records):
    """Removing either entry, or replacing the legacy symbol, must fail here."""

    library = _library(stage_records["r0_forward"])
    assert getattr(library, "symmetrix_mh1_r0_forward") is not None
    assert getattr(library, "symmetrix_mh1_r0_forward_unfactored") is not None
    descriptor_address = ctypes.addressof(
        ctypes.c_char.in_dll(library, "symmetrix_mh1_stage_descriptor_v1")
    )
    descriptor = json.loads(ctypes.string_at(descriptor_address))
    assert descriptor["stage"] == "r0_forward"
    assert descriptor["entry_points"] == ["symmetrix_mh1_r0_forward_unfactored"]


def test_r0_reverse_artifact_exports_factored_and_legacy_entries(stage_records):
    """The descriptor stays legacy while both explicit reverse entries exist."""

    library = _library(stage_records["r0_reverse"])
    assert getattr(library, "symmetrix_mh1_r0_reverse") is not None
    assert getattr(library, "symmetrix_mh1_r0_reverse_unfactored") is not None
    descriptor_address = ctypes.addressof(
        ctypes.c_char.in_dll(library, "symmetrix_mh1_stage_descriptor_v1")
    )
    descriptor = json.loads(ctypes.string_at(descriptor_address))
    assert descriptor["entry_points"] == ["symmetrix_mh1_r0_reverse_unfactored"]


def _factored_case(data, active_indices, precision="float32"):
    from symmetrix.mh1_pipeline_walk import prepare_l0_radial_forward

    count = len(active_indices)
    radial = data["radial_embedding"]
    intervals = int(radial.get("num_spline_points", 256)) - 1
    x0 = 1.0e-12
    table_grid = {
        "h": (float(radial["cutoff"]["r_max"]) - x0) / intervals,
        "x0": x0,
        "intervals": intervals,
    }
    rng = np.random.default_rng(700 + count)
    graph = _synthetic_graph(rng, count, table_grid)
    # Include an isolated receiver: every Phi0 row and its density still have
    # to be overwritten with zero rather than left at a sentinel.
    isolated = graph["num_nodes"] - 1
    kept_edges = [
        edge
        for receiver, edges in enumerate(graph["edges_of_receiver"])
        if receiver != isolated
        for edge in edges
    ]
    edges = [
        (graph["neigh_indices"][edge], graph["edge_receivers"][edge])
        for edge in kept_edges
    ]
    graph["num_edges"] = len(edges)
    graph["neigh_indices"] = [source for source, _ in edges]
    graph["neigh_types"] = [graph["node_types"][source] for source, _ in edges]
    graph["edge_receivers"] = [receiver for _, receiver in edges]
    graph["radius"] = graph["radius"][kept_edges]
    graph["xyz"] = graph["xyz"].reshape(-1, 3)[kept_edges].reshape(-1)
    graph["edges_of_receiver"] = [[] for _ in range(graph["num_nodes"])]
    for edge, (_source, receiver) in enumerate(edges):
        graph["edges_of_receiver"][receiver].append(edge)
    interaction = _radial_render_payload(data, 0)["interaction"]
    tensors = _synthetic_tensors(rng, interaction, graph)
    prepared = prepare_l0_radial_forward(
        data, graph, active_indices, precision=precision
    )
    assert prepared["available"], prepared["unavailable_reason"]
    harmonics = np.ascontiguousarray(
        tensors["harmonics_values"],
        dtype=np.float64 if precision == "float64" else np.float32,
    )
    return prepared, graph, harmonics


def _reference_factored(prepared, graph, harmonics, dtype):
    """Independent edge-major Phi0_l and density evaluation from the basis."""

    dtype = np.dtype(dtype)
    scalar = dtype.type
    table = prepared["table"]
    basis = np.asarray(table["_coefficients"], dtype=dtype).reshape(-1)
    intervals = int(table["intervals"])
    functions = int(table["functions"])
    basis_width = functions - 1
    k0 = int(prepared["K0"])
    phi0 = np.zeros_like(prepared["phi0"])
    density = np.zeros(graph["num_nodes"], dtype=dtype)
    edge_harmonics = 9
    for receiver, edges in enumerate(graph["edges_of_receiver"]):
        receiver_type = int(graph["node_types"][receiver])
        for edge in edges:
            source_type = int(graph["neigh_types"][edge])
            edge_type = source_type * int(graph["active_type_count"]) + receiver_type
            interval, x, xx, xxx = _spline_point(table, graph["radius"][edge])
            values = np.empty(functions, dtype=dtype)
            for function in range(functions):
                base = ((edge_type * intervals + interval) * 4) * functions + function
                c0, c1, c2, c3 = (
                    basis[base + coefficient * functions] for coefficient in range(4)
                )
                values[function] = (
                    c0 + c1 * scalar(x) + c2 * scalar(xx) + c3 * scalar(xxx)
                )
            density[receiver] += values[-1]
            for level, rows in enumerate((1, 3, 5)):
                offset = int(prepared["level_offsets"][level])
                for m in range(rows):
                    harmonic = scalar(
                        harmonics[edge * edge_harmonics + level * level + m]
                    )
                    for column in range(basis_width):
                        output = (
                            offset
                            + (receiver * rows + m) * k0
                            + source_type * basis_width
                            + column
                        )
                        phi0[output] += harmonic * values[column]
    return phi0, density


@pytest.mark.parametrize(
    "active_indices",
    [[0], [1], [0, 1], [1, 0]],
    ids=["T1-model0", "T1-model1-compact0", "T2", "T2-reversed"],
)
def test_factored_r0_forward_matches_basis_reference(
    qualified_model, radial_setup, active_indices
):
    """Wrong pair indexing, level layout, padding, or density must fail here."""

    from symmetrix.mh1_pipeline_walk import launch_l0_radial_forward

    data, _ = qualified_model
    prepared, graph, harmonics = _factored_case(data, active_indices)
    mapping = prepared["model_index_to_compact"]
    for compact, model_index in enumerate(active_indices):
        assert mapping[model_index] == compact
    if active_indices == [1]:
        # Compact species 0 now means model species 1 (Si), not model species
        # 0 (H): both direct launches and the reference must honor this remap.
        assert mapping.tolist() == [-1, 0]
    elif active_indices == [1, 0]:
        # Reversing compact pair order must reverse both model-species slots;
        # the independent reference consumes this same compact graph below.
        assert mapping.tolist() == [1, 0]
    prepared["phi0"].fill(np.float32(12345))
    prepared["density"].fill(np.float32(0))
    actual_phi, actual_density = launch_l0_radial_forward(
        radial_setup["records"]["r0_forward"], graph, harmonics, prepared
    )
    expected_phi, expected_density = _reference_factored(
        prepared, graph, harmonics, np.float32
    )
    _assert_bit_identical(actual_phi, expected_phi, "factored Phi0")
    _assert_bit_identical(actual_density, expected_density, "factored density")
    padding = np.arange(prepared["K0"]) % prepared["NB"] > prepared["H"]
    for level, rows in enumerate((1, 3, 5)):
        begin, end = prepared["level_offsets"][level : level + 2]
        level_phi = actual_phi[begin:end].reshape(graph["num_nodes"] * rows, -1)
        assert np.count_nonzero(level_phi[:, padding]) == 0
    if active_indices == [0, 1]:
        legacy_tensors = _synthetic_tensors(
            np.random.default_rng(99), radial_setup["interactions"][0], graph
        )
        legacy_tensors["harmonics_values"] = harmonics
        _legacy_output, legacy_density, _keep = _run_forward_stage(
            radial_setup["records"]["r0_forward"],
            radial_setup["tables"]["layers"][0],
            graph,
            legacy_tensors,
        )
        np.testing.assert_allclose(actual_density, legacy_density, rtol=2e-5, atol=2e-6)


def test_factored_r0_forward_float64_matches_basis_reference(qualified_model, tmp_path):
    from symmetrix.mh1_pipeline_walk import launch_l0_radial_forward

    data, _ = qualified_model
    record = prepare_mh1_pipeline_stage_artifact(
        data,
        "r0_forward",
        target="host",
        cache_root=str(tmp_path),
        precision="float64",
    )
    prepared, graph, harmonics = _factored_case(data, [0, 1], precision="float64")
    actual_phi, actual_density = launch_l0_radial_forward(
        record, graph, harmonics, prepared
    )
    expected_phi, expected_density = _reference_factored(
        prepared, graph, harmonics, np.float64
    )
    _assert_bit_identical(actual_phi, expected_phi, "factored FP64 Phi0")
    _assert_bit_identical(actual_density, expected_density, "factored FP64 density")


def test_factored_host_second_launch_restarts_density(qualified_model, stage_records):
    from symmetrix.mh1_pipeline_walk import launch_l0_radial_forward

    data, _ = qualified_model
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    record = stage_records["r0_forward"]
    launch_l0_radial_forward(record, graph, harmonics, prepared)
    second_phi, second_density = launch_l0_radial_forward(
        record, graph, harmonics, prepared
    )
    expected_phi, expected_density = _reference_factored(
        prepared, graph, harmonics, np.float32
    )
    _assert_bit_identical(second_phi, expected_phi, "second-launch Phi0")
    _assert_bit_identical(second_density, expected_density, "second-launch density")


def test_factored_host_repeated_launches_allocate_no_numpy_workspace(
    qualified_model, stage_records, monkeypatch
):
    import symmetrix.mh1_pipeline_walk as walk

    data, _ = qualified_model
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    expected_phi, expected_density = _reference_factored(
        prepared, graph, harmonics, np.float32
    )

    def forbidden_allocation(*args, **kwargs):
        raise AssertionError("factored launch allocated or converted NumPy workspace")

    monkeypatch.setattr(walk, "_pointer", forbidden_allocation)
    monkeypatch.setattr(walk.np, "asarray", forbidden_allocation)
    monkeypatch.setattr(walk.np, "ascontiguousarray", forbidden_allocation)
    monkeypatch.setattr(walk.np, "concatenate", forbidden_allocation)
    record = stage_records["r0_forward"]
    walk.launch_l0_radial_forward(record, graph, harmonics, prepared)
    first_phi = prepared["phi0"].copy()
    first_density = prepared["density"].copy()
    walk.launch_l0_radial_forward(record, graph, harmonics, prepared)
    monkeypatch.undo()
    _assert_bit_identical(first_phi, prepared["phi0"], "reused Phi0 workspace")
    _assert_bit_identical(
        first_density, prepared["density"], "reused density workspace"
    )
    _assert_bit_identical(prepared["phi0"], expected_phi, "allocation-free Phi0")
    _assert_bit_identical(
        prepared["density"], expected_density, "allocation-free density"
    )


def test_factored_host_launch_records_carry_the_type_split(qualified_model):
    """The factored host route fills the descriptor-4 split in both records."""

    data, _ = qualified_model
    prepared, _graph, _harmonics = _factored_case(data, [0, 1])
    assert prepared["available"]
    forward = prepared["_args"]
    source, _edge = prepared["_reverse_args"]
    for field in ("type_offsets", "type_counts", "type_edges"):
        assert ctypes.cast(getattr(forward, field), ctypes.c_void_p).value
        assert ctypes.cast(getattr(source, field), ctypes.c_void_p).value


@pytest.mark.parametrize("stage", RADIAL_STAGES)
def test_host_stage_execution_is_bit_deterministic(radial_setup, stage):
    """Determinism basis for the exact stage-side byte comparison.

    The host artifact walks one sequential lane over the same schedule; two
    launches on identical inputs must produce identical bytes. This is the
    empirical premise recorded in the module docstring - it is asserted, not
    assumed.
    """
    interaction, tables, graph, tensors = _stage_case(radial_setup, stage, 11)
    record = radial_setup["records"][stage]
    if stage.endswith("_forward"):
        first, first_density, _ = _run_forward_stage(record, tables, graph, tensors)
        second, second_density, _ = _run_forward_stage(record, tables, graph, tensors)
        assert first.tobytes() == second.tobytes()
        assert first_density.tobytes() == second_density.tobytes()
        return
    first_adjoint, first_forces, _ = _run_reverse_stage(
        record, tables, graph, tensors, interaction
    )
    second_adjoint, second_forces, _ = _run_reverse_stage(
        record, tables, graph, tensors, interaction
    )
    assert first_adjoint.tobytes() == second_adjoint.tobytes()
    assert first_forces.tobytes() == second_forces.tobytes()


def _assert_bit_identical(actual, expected, label):
    """Compare one span bit-for-bit and report the first divergence.

    The NumPy reference reproduces the emitted statement order operation by
    operation (including the ``sqrt`` overload resolution inside the harmonic
    gradients), and the host artifact is built under the IEEE policy, so the
    comparison is exact. A nonzero difference means the emitter's arithmetic
    changed - the same review trigger as a rendered-source digest change.
    """
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.tobytes() == expected.tobytes(), (
        f"{label} is not bit-identical to the reference: "
        f"{int(np.count_nonzero(actual != expected))} of {actual.size} "
        f"elements differ, max |delta| = "
        f"{float(np.max(np.abs(actual - expected), initial=0.0))}"
    )


@pytest.mark.parametrize("stage", [s for s in RADIAL_STAGES if s.endswith("_forward")])
def test_forward_stage_matches_the_numpy_reference(radial_setup, stage):
    interaction, tables, graph, tensors = _stage_case(radial_setup, stage, 11)
    output, node_density, _ = _run_forward_stage(
        radial_setup["records"][stage], tables, graph, tensors
    )
    reference_output, reference_density = _reference_forward(
        interaction, tables, graph, tensors
    )
    assert output.shape == reference_output.shape
    _assert_bit_identical(output, reference_output, f"{stage} output")
    _assert_bit_identical(node_density, reference_density, f"{stage} density")


def _block_range_case(setup, degrees, seed=47):
    interaction = setup["interactions"][1]
    tables = setup["tables"]["layers"][1]
    rng = np.random.default_rng(seed)
    num_nodes = len(degrees)
    edges = [
        (edge % num_nodes, receiver)
        for receiver, degree in enumerate(degrees)
        for edge in range(degree)
    ]
    num_edges = len(edges)
    low = float(tables["x0"]) + 0.05 * float(tables["h"])
    high = float(tables["x0"]) + (int(tables["intervals"]) - 0.05) * float(tables["h"])
    node_types = [index % setup["type_count"] for index in range(num_nodes)]
    graph = {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "active_type_count": setup["type_count"],
        "node_types": node_types,
        "neigh_indices": [source for source, _ in edges],
        "neigh_types": [node_types[source] for source, _ in edges],
        "edge_receivers": [receiver for _, receiver in edges],
        "radius": rng.uniform(low, high, size=num_edges),
        "xyz": np.zeros(3 * num_edges, dtype=np.float32),
        "edges_of_receiver": [
            list(range(sum(degrees[:receiver]), sum(degrees[: receiver + 1])))
            for receiver in range(num_nodes)
        ],
    }
    tensors = _synthetic_tensors(rng, interaction, graph)
    return interaction, tables, graph, tensors


@pytest.mark.parametrize("block_size", [0, 1024])
@pytest.mark.parametrize(
    "degrees",
    [
        [0, 0],
        [0, 1, 64, 65, 1024, 1025, 64, 1],
        [1024, 1],
    ],
)
def test_forward_global_block_ranges_match_the_numpy_reference(
    wide_setup, degrees, block_size
):
    interaction, tables, graph, tensors = _block_range_case(wide_setup, degrees)
    output, density, _ = _run_forward_stage(
        wide_setup["records"]["r1_forward"],
        tables,
        graph,
        tensors,
        block_size=block_size,
    )
    reference_output, reference_density = _reference_forward(
        interaction, tables, graph, tensors, block_size=block_size
    )
    _assert_bit_identical(output, reference_output, "block-range output")
    _assert_bit_identical(density, reference_density, "block-range density")


def test_forward_one_block_matches_1024_blocks_on_a_straddling_receiver(wide_setup):
    """The layer-1 one-block schedule matches the 1024-edge association.

    Receiver 1 owns 150 edges starting at edge 1000, so the 1024-edge stream
    splits them across blocks 0 and 1 while the production one-block launch
    (``edge_block_size=0`` resolves to ``num_edges``) accumulates them in one
    run. The per-edge order is unchanged, so the two associations agree at
    the messages/densities band and write exactly the same output cells. The
    1024 result is the reference.
    """

    interaction, tables, graph, tensors = _block_range_case(
        wide_setup, [1000, 150], seed=59
    )
    record = wide_setup["records"]["r1_forward"]
    paged_output, paged_density, _ = _run_forward_stage(
        record, tables, graph, tensors, block_size=1024, fill=np.nan
    )
    one_output, one_density, _ = _run_forward_stage(
        record, tables, graph, tensors, block_size=0, fill=np.nan
    )
    assert np.isfinite(paged_output).all()
    assert np.isfinite(one_output).all()
    # Reassociation at a cancellation cannot hold an elementwise 1e-6
    # relative band in float32 (the reference element may be near zero), so
    # the band is relative to the array's largest magnitude, the same
    # scale-relative form the device walk uses for reassociated forces.
    for actual, reference, label in (
        (one_output, paged_output, "messages"),
        (one_density, paged_density, "density"),
    ):
        scale = float(np.max(np.abs(reference), initial=0.0))
        np.testing.assert_allclose(
            actual,
            reference,
            rtol=0.0,
            atol=1e-6 * scale,
            err_msg=f"{label} outside the 1e-6 relative band",
        )


def test_host_forward_float64_matches_the_numpy_reference(wide_setup, tmp_path):
    record = prepare_mh1_pipeline_stage_artifact(
        wide_setup["data"],
        "r1_forward",
        target="host",
        cache_root=str(tmp_path),
        precision="float64",
    )
    interaction, tables, graph, tensors = _stage_case(wide_setup, "r1_forward", 53)
    tables = dict(tables)
    tables["_coefficients"] = tables["_coefficients"].astype(np.float64)
    for key in ("harmonics_values", "neighbor_features", "output_mask"):
        tensors[key] = tensors[key].astype(np.float64)
    output, density, _ = _run_forward_stage(
        record, tables, graph, tensors, block_size=1024
    )
    reference_output, reference_density = _reference_forward(
        interaction, tables, graph, tensors, block_size=1024
    )
    _assert_bit_identical(output, reference_output, "float64 output")
    _assert_bit_identical(density, reference_density, "float64 density")


@pytest.mark.parametrize("stage", [s for s in RADIAL_STAGES if s.endswith("_reverse")])
def test_reverse_stage_matches_the_numpy_reference(radial_setup, stage):
    interaction, tables, graph, tensors = _stage_case(radial_setup, stage, 11)
    source_adjoint, directed_forces, _ = _run_reverse_stage(
        radial_setup["records"][stage], tables, graph, tensors, interaction
    )
    reference_adjoint, reference_forces = _reference_reverse(
        interaction, tables, graph, tensors
    )
    assert source_adjoint.shape == reference_adjoint.shape
    _assert_bit_identical(source_adjoint, reference_adjoint, f"{stage} source adjoint")
    _assert_bit_identical(directed_forces, reference_forces, f"{stage} directed forces")


def _reference_factored_reverse(prepared, graph, harmonics, dphi0, density_adjoint):
    """Independent reverse of Phi0 = harmonic * basis, including density."""

    dtype = prepared["phi0"].dtype
    scalar = dtype.type
    directed = np.zeros(3 * graph["num_edges"], dtype=np.float64)
    table = dict(prepared["table"])
    table["_coefficients"] = np.asarray(table["_coefficients"], dtype=dtype).reshape(-1)
    nb = int(prepared["NB"])
    k0 = int(prepared["K0"])
    for receiver, edges in enumerate(graph["edges_of_receiver"]):
        receiver_type = int(graph["node_types"][receiver])
        for edge in edges:
            source_type = int(graph["neigh_types"][edge])
            edge_type = source_type * int(graph["active_type_count"]) + receiver_type
            unit = np.asarray(graph["xyz"], dtype=np.float32).reshape(-1, 3)[edge]
            gradients = _harmonic_gradients(unit, graph["radius"][edge], 9)
            radial_force = scalar(0)
            angular = np.zeros(9, dtype=dtype)
            for level, rows in enumerate((1, 3, 5)):
                for m in range(rows):
                    lm = level * level + m
                    harmonic = scalar(harmonics[edge * 9 + lm])
                    row = (
                        int(prepared["level_offsets"][level])
                        + (receiver * rows + m) * k0
                        + source_type * nb
                    )
                    for column in range(nb):
                        value, derivative = _spline_value_derivative(
                            table, edge_type, graph["radius"][edge], column
                        )
                        adjoint = scalar(dphi0[row + column])
                        radial_force = scalar(
                            radial_force + scalar(adjoint * harmonic) * derivative
                        )
                        angular[lm] = scalar(angular[lm] + scalar(adjoint * value))
            _value, density_derivative = _spline_value_derivative(
                table, edge_type, graph["radius"][edge], nb
            )
            radial_force = scalar(
                radial_force + scalar(density_adjoint[receiver]) * density_derivative
            )
            for axis in range(3):
                force = scalar(radial_force * scalar(unit[axis]))
                for lm in range(9):
                    force = scalar(force + angular[lm] * gradients[axis * 9 + lm])
                directed[3 * edge + axis] -= float(force)
    return directed


def _m43_reverse_case(qualified_model, stage_records):
    from symmetrix.mh1_pipeline_walk import launch_l0_radial_forward

    data, _ = qualified_model
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    launch_l0_radial_forward(stage_records["r0_forward"], graph, harmonics, prepared)
    rng = np.random.default_rng(4310)
    dphi0 = np.ascontiguousarray(
        rng.standard_normal(prepared["phi0"].size), dtype=np.float32
    )
    density_adjoint = np.ascontiguousarray(
        rng.standard_normal(graph["num_nodes"]), dtype=np.float32
    )
    return data, prepared, graph, harmonics, dphi0, density_adjoint


def test_m43_factored_r0_reverse_matches_basis_and_emits_no_source_adjoint(
    qualified_model, stage_records
):
    """Wrong basis columns, pair types, density forces, or source writes fail."""

    from symmetrix.mh1_pipeline_walk import launch_l0_radial_reverse

    _data, prepared, graph, harmonics, dphi0, density_adjoint = _m43_reverse_case(
        qualified_model, stage_records
    )
    prepared["dphi0"][:] = dphi0
    source_adjoint, actual = launch_l0_radial_reverse(
        stage_records["r0_reverse"], graph, harmonics, prepared, density_adjoint
    )
    assert source_adjoint is None
    expected = _reference_factored_reverse(
        prepared, graph, harmonics, dphi0, density_adjoint
    )
    np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=4e-6)


@pytest.mark.parametrize(
    ("precision", "direction_dtype"),
    [("float32", np.float64), ("float64", np.float32)],
    ids=["fp32-artifact-fp64-directions", "fp64-artifact-fp32-directions"],
)
def test_factored_r0_reverse_accepts_mixed_unit_direction_precision(
    qualified_model, stage_records, tmp_path, precision, direction_dtype
):
    """Unit directions use their declared width, not the artifact Scalar width."""

    from symmetrix.mh1_pipeline_walk import launch_l0_radial_reverse

    data, _ = qualified_model
    if precision == "float64":
        record = prepare_mh1_pipeline_stage_artifact(
            data,
            "r0_reverse",
            target="host",
            cache_root=str(tmp_path),
            precision="float64",
        )
    else:
        record = stage_records["r0_reverse"]
    prepared, graph, harmonics = _factored_case(data, [0, 1], precision=precision)
    dtype = prepared["phi0"].dtype
    rng = np.random.default_rng(4314 if precision == "float32" else 4315)
    dphi0 = np.ascontiguousarray(
        rng.standard_normal(prepared["phi0"].size), dtype=dtype
    )
    density_adjoint = np.ascontiguousarray(
        rng.standard_normal(graph["num_nodes"]), dtype=dtype
    )
    prepared["dphi0"][:] = dphi0

    unit_xyz = np.ascontiguousarray(graph["xyz"], dtype=direction_dtype)
    _source_args, edge_args = prepared["_reverse_args"]
    edge_args.coordinate_scalar_size = unit_xyz.dtype.itemsize
    edge_args.coordinates_are_unit = 1
    edge_args.xyz = unit_xyz.ctypes.data_as(ctypes.c_void_p)
    source_adjoint, actual = launch_l0_radial_reverse(
        record, graph, harmonics, prepared, density_adjoint
    )
    assert source_adjoint is None
    expected = _reference_factored_reverse(
        prepared, graph, harmonics, dphi0, density_adjoint
    )
    np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=4e-6)


def test_m43_factored_r0_density_forces_match_legacy_reverse(
    qualified_model, radial_setup, stage_records
):
    """With dPhi0 zero, the only force is the legacy density derivative."""

    from symmetrix.mh1_pipeline_walk import launch_l0_radial_reverse

    data, _ = qualified_model
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    prepared["dphi0"].fill(0)
    rng = np.random.default_rng(4312)
    density_adjoint = np.ascontiguousarray(
        rng.standard_normal(graph["num_nodes"]), dtype=np.float32
    )
    interaction = radial_setup["interactions"][0]
    tensors = _synthetic_tensors(rng, interaction, graph)
    tensors["harmonics_values"] = harmonics
    tensors["output_adjoint"].fill(0)
    tensors["node_density_adjoint"] = density_adjoint
    legacy_source, legacy_forces, _keep = _run_reverse_stage(
        stage_records["r0_reverse"],
        radial_setup["tables"]["layers"][0],
        graph,
        tensors,
        interaction,
    )
    factored_source, actual = launch_l0_radial_reverse(
        stage_records["r0_reverse"], graph, harmonics, prepared, density_adjoint
    )
    assert factored_source is None
    assert np.count_nonzero(legacy_source) == 0
    np.testing.assert_allclose(actual, legacy_forces, rtol=3e-5, atol=3e-6)


def _m43_harmonics(unit):
    """Independent real spherical harmonics through l=2, scaled by sqrt(4pi)."""

    x, y, z = (float(unit[2]), float(unit[0]), float(unit[1]))
    values = np.zeros(9, dtype=np.float64)
    values[0] = 0.282094791773878
    values[1] = 0.48860251190292 * y
    values[2] = 0.48860251190292 * z
    values[3] = 0.48860251190292 * x
    values[4] = 2.23606797749979 * x * values[1]
    values[7] = 2.23606797749979 * x * values[2]
    values[5] = 2.23606797749979 * z * values[1]
    values[6] = -0.315391565252520 * (x * x + y * y - 2 * z * z)
    values[8] = 0.54627421529604 * (x * x - y * y)
    return np.ascontiguousarray(values * 3.5449077018110318, dtype=np.float32)


def _m43_loss(record, graph, prepared, dphi0, density_adjoint, harmonics):
    from symmetrix.mh1_pipeline_walk import launch_l0_radial_forward

    phi0, density = launch_l0_radial_forward(record, graph, harmonics, prepared)
    return float(
        np.dot(np.asarray(phi0, dtype=np.float64), dphi0)
        + np.dot(np.asarray(density, dtype=np.float64), density_adjoint)
    )


@pytest.mark.parametrize("coordinate", [False, True], ids=["radial", "coordinate"])
def test_m43_factored_r0_reverse_matches_central_differences(
    qualified_model, stage_records, coordinate
):
    """Radial FD freezes harmonics; coordinate FD also differentiates them."""

    from symmetrix.mh1_pipeline_walk import launch_l0_radial_reverse

    _data, prepared, graph, harmonics, dphi0, density_adjoint = _m43_reverse_case(
        qualified_model, stage_records
    )
    edge = 0
    unit = np.asarray(graph["xyz"], dtype=np.float32).reshape(-1, 3)[edge].copy()
    harmonics = harmonics.copy()
    harmonics[edge * 9 : (edge + 1) * 9] = _m43_harmonics(unit)
    prepared["dphi0"][:] = dphi0
    _source, actual = launch_l0_radial_reverse(
        stage_records["r0_reverse"], graph, harmonics, prepared, density_adjoint
    )
    step = 2.0e-3
    energies = []
    if coordinate:
        raw = unit.astype(np.float64) * float(graph["radius"][edge])
        original_radius = float(graph["radius"][edge])
        for axis in range(3):
            for sign in (-1.0, 1.0):
                displaced = raw.copy()
                displaced[axis] += sign * step
                radius = float(np.linalg.norm(displaced))
                graph["radius"][edge] = radius
                graph["xyz"].reshape(-1, 3)[edge] = displaced / radius
                harmonics[edge * 9 : (edge + 1) * 9] = _m43_harmonics(
                    displaced / radius
                )
                energies.append(
                    _m43_loss(
                        stage_records["r0_forward"],
                        graph,
                        prepared,
                        dphi0,
                        density_adjoint,
                        harmonics,
                    )
                )
        graph["radius"][edge] = original_radius
        graph["xyz"].reshape(-1, 3)[edge] = raw / np.linalg.norm(raw)
        harmonics[edge * 9 : (edge + 1) * 9] = _m43_harmonics(unit)
    else:
        original = float(graph["radius"][edge])
        for sign in (-1.0, 1.0):
            graph["radius"][edge] = original + sign * step
            energies.append(
                _m43_loss(
                    stage_records["r0_forward"],
                    graph,
                    prepared,
                    dphi0,
                    density_adjoint,
                    harmonics,
                )
            )
        graph["radius"][edge] = original
    if coordinate:
        expected = np.asarray(
            [
                -(energies[2 * axis + 1] - energies[2 * axis]) / (2 * step)
                for axis in range(3)
            ]
        )
    else:
        expected = -(energies[1] - energies[0]) / (2 * step)
        # Angular forces are tangent to the fixed unit direction, so this dot
        # isolates the radial derivative without discarding angular work.
        unit = np.asarray(graph["xyz"], dtype=np.float32).reshape(-1, 3)[edge]
        np.testing.assert_allclose(
            np.dot(actual[3 * edge : 3 * edge + 3], unit),
            expected,
            rtol=4e-3,
            atol=4e-4,
        )
        return
    np.testing.assert_allclose(
        actual[3 * edge : 3 * edge + 3], expected, rtol=4e-3, atol=4e-4
    )


# --------------------------------------------------------------------------
# Device reverse (M3): receiver-owned blocks. Each receiver's edges are staged
# in chunks, so the graph crosses the chunk size on one receiver, leaves one
# receiver without edges, and funnels many receivers' edges into one source
# row (the atomic scatter). FP32 sums reorder across blocks, so the source
# adjoint is compared at a tolerance; FP64 runs the same body in double.
# --------------------------------------------------------------------------


def _fan_in_graph(rng, active_type_count, tables):
    h = float(tables["h"])
    x0 = float(tables["x0"])
    intervals = int(tables["intervals"])
    low, high = x0 + 0.05 * h, x0 + (intervals - 0.05) * h
    num_nodes = 9
    node_types = (np.arange(num_nodes) % active_type_count).tolist()
    counts = [150, 0, 70, 1, 3, 2, 65, 0, 4]
    edges = []
    for receiver, count in enumerate(counts):
        # Two thirds of every receiver's edges come from source 3.
        sources = rng.integers(0, num_nodes, size=count)
        sources[: (2 * count) // 3] = 3
        edges.extend((int(source), receiver) for source in sources)
    # Canonical receiver-CSR order, as in ``_synthetic_graph``.
    edges.sort(key=lambda pair: (pair[1], pair[0]))
    num_edges = len(edges)
    radius = rng.uniform(low, high, size=num_edges)
    directions = rng.normal(size=(num_edges, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    edges_of_receiver = [[] for _ in range(num_nodes)]
    for edge, (source, receiver) in enumerate(edges):
        edges_of_receiver[receiver].append(edge)
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "active_type_count": active_type_count,
        "node_types": node_types,
        "neigh_indices": [source for source, _ in edges],
        "neigh_types": [node_types[source] for source, _ in edges],
        "edge_receivers": [receiver for _, receiver in edges],
        "radius": radius,
        "xyz": directions.astype(np.float32).reshape(-1),
        "edges_of_receiver": edges_of_receiver,
    }


@pytest.fixture(scope="module", params=[20, 128])
def device_reverse_setup(request, tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("device radial reverse execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    channels = request.param
    _, data = _make_generalized_mh1((12, channels, 8, 2, [7]))
    directory = tmp_path_factory.mktemp(f"mh1-radial-device-c{channels}")
    path = directory / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    try:
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_two_species_graph())
        tables = evaluator.mh1_pair_spline_fixture_tables()
        records = {
            (stage, precision): prepare_mh1_pipeline_stage_artifact(
                data,
                stage,
                target="sm_120",
                cache_root=str(cache_root),
                evaluator=evaluator,
                precision=precision,
            )
            for stage in ("r0_reverse", "r1_reverse")
            for precision in ("float32", "float64")
        }
    finally:
        del evaluator
    return {
        "records": records,
        "interactions": [
            _radial_render_payload(data, layer)["interaction"] for layer in (0, 1)
        ],
        "tables": tables,
        "type_count": len(tables["global_types"]),
        "channels": channels,
    }


def _run_device_reverse_stage(record, table, graph, tensors, interaction, precision):
    device = _module_device()
    walk_module = _module_walk()
    dtype = np.dtype(precision)
    extents = _extents_of(interaction)
    source_width = extents["source_harmonics"] * extents["channels"]
    receiver_offsets = np.concatenate(
        ([0], np.cumsum([len(edges) for edges in graph["edges_of_receiver"]]))
    ).astype(np.int32)
    walker = device.Mh1DeviceWalk({record["stage"]: record}, precision=precision)
    try:

        def ints(values):
            return device._int32_pointer(
                walker._alloc(np.asarray(values, dtype=np.int32))
            )

        def scalars(values):
            return ctypes.c_void_p(walker._alloc(np.asarray(values, dtype=dtype)))

        radius_ptr = walker._alloc(np.asarray(graph["radius"], dtype=np.float64))
        # The FP32-rounded table both arms read, so FP64 differs only in
        # arithmetic, not in its spline values.
        coefficients_ptr = walker._alloc(
            np.asarray(table["_coefficients"], dtype=dtype)
        )
        source_adjoint_ptr = walker._empty(dtype, graph["num_nodes"] * source_width)
        forces_ptr = walker._empty(np.float64, 3 * graph["num_edges"])
        output_adjoint = scalars(tensors["output_adjoint"])
        source_args = walk_module._RadialSourceArgsV1()
        source_args.num_nodes = graph["num_nodes"]
        source_args.num_edges = graph["num_edges"]
        source_args.active_type_count = graph["active_type_count"]
        source_args.node_types = ints(graph["node_types"])
        source_args.neigh_indices = ints(graph["neigh_indices"])
        source_args.neigh_types = ints(graph["neigh_types"])
        source_args.receiver_offsets = ints(receiver_offsets)
        source_args.radius = device._double_pointer(radius_ptr)
        source_args.output_adjoint = output_adjoint
        source_args.output_mask = scalars(tensors["output_mask"])
        source_args.node_density_adjoint = scalars(tensors["node_density_adjoint"])
        source_args.source_adjoint = ctypes.c_void_p(source_adjoint_ptr)
        edge_args = walk_module._RadialEdgeArgsV1()
        edge_args.num_nodes = graph["num_nodes"]
        edge_args.num_edges = graph["num_edges"]
        edge_args.xyz = scalars(graph["xyz"])
        edge_args.radius = device._double_pointer(radius_ptr)
        edge_args.harmonics_values = scalars(tensors["harmonics_values"])
        edge_args.harmonics_gradients = None
        edge_args.neighbor_features = scalars(tensors["neighbor_features"])
        edge_args.output_adjoint = output_adjoint
        edge_args.directed_forces = ctypes.cast(
            ctypes.c_void_p(forces_ptr), ctypes.POINTER(ctypes.c_double)
        )
        walker._radial_reverse(record, table, coefficients_ptr, source_args, edge_args)
        walker._sync()
        source_adjoint = walker._copy_out(
            source_adjoint_ptr,
            np.empty(graph["num_nodes"] * source_width, dtype=dtype),
        )
        forces = walker._copy_out(
            forces_ptr, np.empty(3 * graph["num_edges"], dtype=np.float64)
        )
    finally:
        walker.close()
    return source_adjoint, forces


def _module_device():
    import symmetrix.mh1_pipeline_device as device

    return device


def _module_walk():
    import symmetrix.mh1_pipeline_walk as walk

    return walk


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("stage", ["r0_reverse", "r1_reverse"])
def test_device_reverse_matches_the_reference_on_fan_in_graphs(
    device_reverse_setup, stage, precision
):
    setup = device_reverse_setup
    layer = int(get_stage_spec(stage).layer)
    interaction = setup["interactions"][layer]
    table = setup["tables"]["layers"][layer]
    rng = np.random.default_rng(97)
    graph = _fan_in_graph(rng, setup["type_count"], table)
    tensors = _synthetic_tensors(rng, interaction, graph)
    table = dict(table)
    table["_coefficients"] = np.asarray(table["coefficients"], dtype=np.float32)
    reference_adjoint, reference_forces = _reference_reverse(
        interaction, table, graph, tensors
    )
    record = setup["records"][(stage, precision)]
    first = _run_device_reverse_stage(
        record, table, graph, tensors, interaction, precision
    )
    second = _run_device_reverse_stage(
        record, table, graph, tensors, interaction, precision
    )
    for adjoint, forces in (first, second):
        assert np.all(np.isfinite(adjoint)) and np.all(np.isfinite(forces))
        np.testing.assert_allclose(
            adjoint,
            reference_adjoint,
            rtol=2e-5,
            atol=2e-5 * float(np.max(np.abs(reference_adjoint))),
        )
        np.testing.assert_allclose(
            forces,
            reference_forces,
            rtol=2e-5,
            atol=2e-5 * float(np.max(np.abs(reference_forces))),
        )
    # Every edge's directed force is owned by exactly one receiver block, so
    # the forces repeat bit for bit; only the source scatter reorders.
    assert np.array_equal(first[1], second[1])
    # Every edge, including the 150-edge receiver's tail past one staging
    # chunk, gets its force written; edge-free receivers 1 and 7 launch idle.
    assert np.count_nonzero(first[1]) == 3 * graph["num_edges"]


# --------------------------------------------------------------------------
# Deliverable 2: contract-varied shape - (12, 6, 8, 2, [7]) rendered,
# compiled, and executed through the radial stages
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def varied_setup(host_jit_ieee, tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1(VARIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-radial-varied")
    path = directory / "varied.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    # One evaluation prepares the fitted spans for the same two-species graph
    # shape the qualified arm uses.
    graph = _two_species_graph()
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    evaluator.compute_node_energies_forces(*graph)
    energies = sha256(
        np.array(evaluator.node_energies, copy=True).tobytes()
    ).hexdigest()
    # Ruling 5: energies are bit-stable, so a repeat call must reproduce the
    # digest; forces are not compared (atomic non-determinism).
    evaluator.compute_node_energies_forces(*graph)
    assert (
        sha256(np.array(evaluator.node_energies, copy=True).tobytes()).hexdigest()
        == energies
    )
    tables = evaluator.mh1_pair_spline_fixture_tables()
    for layer in (0, 1):
        tables["layers"][layer]["_coefficients"] = np.asarray(
            tables["layers"][layer]["coefficients"], dtype=np.float32
        )
    # Same rule as ``oracle_binding``: no evaluator outlives the fixture.
    del evaluator
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    records = {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in RADIAL_STAGES
    }
    return {
        "records": records,
        "interactions": [
            _radial_render_payload(data, layer)["interaction"] for layer in (0, 1)
        ],
        "tables": tables,
        "type_count": len(tables["global_types"]),
        "data": data,
    }


def test_varied_shape_renders_all_radial_stages(varied_setup):
    data = varied_setup["data"]
    channels = {
        int(
            _radial_render_payload(data, layer)["interaction"]["dimensions"]["channels"]
        )
        for layer in (0, 1)
    }
    # A channel delta against the qualified model: (8, 4, ...) projects to 4
    # tied UVU channels per layer, (12, 6, ...) to 6, with the weight extents
    # moving 12/28 -> 18/42. The stage bodies specialize to all of it.
    assert channels == {6}
    for stage in RADIAL_STAGES:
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


@pytest.mark.parametrize("stage", RADIAL_STAGES)
def test_varied_shape_stage_matches_the_numpy_reference(varied_setup, stage):
    interaction, tables, graph, tensors = _stage_case(varied_setup, stage, 23)
    record = varied_setup["records"][stage]
    if stage.endswith("_forward"):
        output, node_density, _ = _run_forward_stage(record, tables, graph, tensors)
        reference_output, reference_density = _reference_forward(
            interaction, tables, graph, tensors
        )
        _assert_bit_identical(output, reference_output, f"{stage} output")
        _assert_bit_identical(node_density, reference_density, f"{stage} density")
        return
    source_adjoint, directed_forces, _ = _run_reverse_stage(
        record, tables, graph, tensors, interaction
    )
    reference_adjoint, reference_forces = _reference_reverse(
        interaction, tables, graph, tensors
    )
    _assert_bit_identical(source_adjoint, reference_adjoint, f"{stage} source adjoint")
    _assert_bit_identical(directed_forces, reference_forces, f"{stage} directed forces")


# --------------------------------------------------------------------------
# Deliverable 2b: channel-block shape - (12, 20, 8, 2, [7]) projects to 20 tied
# UVU channels, one full 16-lane Host block plus a 4-lane tail. Rendered,
# compiled, and executed through the same radial stages, and instrumented to
# prove the per-edge state is hoisted out of the channel lanes.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wide_setup(host_jit_ieee, tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1(WIDE_CHANNEL_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-radial-wide")
    path = directory / "wide.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    graph = _two_species_graph()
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
    tables = evaluator.mh1_pair_spline_fixture_tables()
    for layer in (0, 1):
        tables["layers"][layer]["_coefficients"] = np.asarray(
            tables["layers"][layer]["coefficients"], dtype=np.float32
        )
    del evaluator
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    records = {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in RADIAL_STAGES
    }
    return {
        "records": records,
        "interactions": [
            _radial_render_payload(data, layer)["interaction"] for layer in (0, 1)
        ],
        "tables": tables,
        "type_count": len(tables["global_types"]),
        "data": data,
        "directory": directory,
    }


@pytest.fixture(scope="module", params=[33, 96, 128])
def padded_channel_setup(request, host_jit_ieee, tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    channels = request.param
    _, data = _make_generalized_mh1((12, channels, 8, 2, [7]))
    directory = tmp_path_factory.mktemp(f"mh1-radial-c{channels}")
    path = directory / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    evaluator.compute_node_energies_forces(*_two_species_graph())
    tables = evaluator.mh1_pair_spline_fixture_tables()
    del evaluator
    for layer in (0, 1):
        tables["layers"][layer]["_coefficients"] = np.asarray(
            tables["layers"][layer]["coefficients"], dtype=np.float32
        )
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    records = {
        stage: prepare_mh1_pipeline_stage_artifact(
            data, stage, target="host", cache_root=str(cache_root)
        )
        for stage in ("r0_forward", "r1_forward")
    }
    return {
        "records": records,
        "interactions": [
            _radial_render_payload(data, layer)["interaction"] for layer in (0, 1)
        ],
        "tables": tables,
        "type_count": len(tables["global_types"]),
        "channels": channels,
    }


@pytest.mark.parametrize("stage", ["r0_forward", "r1_forward"])
def test_padded_channel_stage_matches_the_numpy_reference(padded_channel_setup, stage):
    setup = padded_channel_setup
    interaction, tables, graph, tensors = _stage_case(setup, stage, 59)
    output, density, _ = _run_forward_stage(
        setup["records"][stage], tables, graph, tensors, block_size=1024
    )
    reference_output, reference_density = _reference_forward(
        interaction, tables, graph, tensors, block_size=1024
    )
    assert _extents_of(interaction)["channels"] == setup["channels"]
    _assert_bit_identical(output, reference_output, f"C{setup['channels']} output")
    _assert_bit_identical(density, reference_density, f"C{setup['channels']} density")


def test_wide_channel_shape_renders_the_block_and_tail(wide_setup):
    data = wide_setup["data"]
    channels = {
        int(
            _radial_render_payload(data, layer)["interaction"]["dimensions"]["channels"]
        )
        for layer in (0, 1)
    }
    # 20 channels is one full 16-lane block plus a 4-lane tail.
    assert channels == {20}
    for stage, record in wide_setup["records"].items():
        assert Path(record["path"]).is_file()


def _wide_case(setup, stage, seed):
    interaction, tables, graph, tensors = _stage_case(setup, stage, seed)
    return interaction, tables, graph, tensors


@pytest.mark.parametrize("stage", RADIAL_STAGES)
def test_wide_channel_stage_matches_the_numpy_reference(wide_setup, stage):
    interaction, tables, graph, tensors = _wide_case(wide_setup, stage, 31)
    record = wide_setup["records"][stage]
    if stage.endswith("_forward"):
        first, first_density, _ = _run_forward_stage(record, tables, graph, tensors)
        output, density, _ = _run_forward_stage(record, tables, graph, tensors)
        assert output.tobytes() == first.tobytes()
        assert density.tobytes() == first_density.tobytes()
        reference_output, reference_density = _reference_forward(
            interaction, tables, graph, tensors
        )
        _assert_bit_identical(output, reference_output, f"{stage} output")
        _assert_bit_identical(density, reference_density, f"{stage} density")
        return
    first_adjoint, first_forces, _ = _run_reverse_stage(
        record, tables, graph, tensors, interaction
    )
    source_adjoint, directed_forces, _ = _run_reverse_stage(
        record, tables, graph, tensors, interaction
    )
    assert source_adjoint.tobytes() == first_adjoint.tobytes()
    assert directed_forces.tobytes() == first_forces.tobytes()
    reference_adjoint, reference_forces = _reference_reverse(
        interaction, tables, graph, tensors
    )
    _assert_bit_identical(source_adjoint, reference_adjoint, f"{stage} source adjoint")
    _assert_bit_identical(directed_forces, reference_forces, f"{stage} directed forces")


def _instrumented_radial_artifact(model, stage, cache_root):
    """Render and compile one Host radial stage with the channel counters."""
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
        abi={"tag": "mh1-radial-channel-counter", "abi_version": 1},
        build={"schema": "symmetrix.mh1.radial-channel-counter-test", "version": 1},
        cache_root=cache_root,
        cxx_flags=(
            *policy.flags,
            "-DSYMMETRIX_MH1_RADIAL_CHANNEL_COUNTER",
        ),
        artifact_name=f"mh1_radial_channel_counter_{stage}",
    )
    assert result.available, result.diagnostics
    return {"stage": stage, "path": str(result.artifact_path)}


def _channel_counters(record):
    library = _library(record)
    return {
        name: ctypes.c_ulonglong.in_dll(library, name)
        for name in (
            "symmetrix_mh1_radial_edge_setups",
            "symmetrix_mh1_radial_lane_blocks",
            "symmetrix_mh1_radial_channel_lanes",
        )
    }


def test_host_forward_hoists_the_edge_state_out_of_the_channel_lanes(wide_setup):
    """The forward owner evaluates the per-edge state once per channel block.

    The counter arm builds the emitted source with
    `-DSYMMETRIX_MH1_RADIAL_CHANNEL_COUNTER`: the edge-setup hook increments
    once per (receiver edge, channel block) and the lane hook once per
    (edge, channel). A per-channel owner increments the edge-setup hook once
    per (edge, channel) - 20 channels here - while the blocked owner needs
    only ceil(20 / 16) = 2 setups per edge, with the same 20 lane
    evaluations.
    """
    data = wide_setup["data"]
    record = _instrumented_radial_artifact(
        data, "r1_forward", wide_setup["directory"] / "counter-forward"
    )
    counters = _channel_counters(record)
    edge_setups = counters["symmetrix_mh1_radial_edge_setups"]
    lanes = counters["symmetrix_mh1_radial_channel_lanes"]
    _, tables, graph, tensors = _wide_case(wide_setup, "r1_forward", 37)
    edge_setups.value = 0
    lanes.value = 0
    _run_forward_stage(record, tables, graph, tensors)
    channels = 20
    blocks = -(-channels // WIDE_CHANNEL_LANES)
    expected_lanes = graph["num_edges"] * channels
    expected_setups = graph["num_edges"] * blocks
    assert lanes.value == expected_lanes, (
        f"the blocked owner evaluated {lanes.value} channel lanes for "
        f"{graph['num_edges']} edges; every channel must be evaluated once "
        f"({expected_lanes})"
    )
    assert edge_setups.value == expected_setups, (
        f"the blocked owner set up the edge state {edge_setups.value} times "
        f"for {graph['num_edges']} edges; {blocks} channel blocks need "
        f"{expected_setups} setups, a per-channel owner would need "
        f"{graph['num_edges'] * channels}"
    )


def test_host_forward_visits_only_intersecting_global_blocks(wide_setup):
    data = wide_setup["data"]
    record = _instrumented_radial_artifact(
        data, "r1_forward", wide_setup["directory"] / "counter-block-ranges"
    )
    library = _library(record)
    assert hasattr(library, "symmetrix_mh1_radial_block_visits")
    visits = ctypes.c_ulonglong.in_dll(library, "symmetrix_mh1_radial_block_visits")
    degrees = [0, 1, 64, 65, 1024, 1025, 64, 1]
    _, tables, graph, tensors = _block_range_case(wide_setup, degrees)
    visits.value = 0
    _run_forward_stage(record, tables, graph, tensors, block_size=1024)
    expected_receiver_blocks = 0
    for edges in graph["edges_of_receiver"]:
        if edges:
            expected_receiver_blocks += (edges[-1] // 1024) - (edges[0] // 1024) + 1
    channel_blocks = -(-20 // WIDE_CHANNEL_LANES)
    assert visits.value == expected_receiver_blocks * channel_blocks


def test_host_reverse_hoists_the_edge_state_and_blocks_the_channel_lanes(
    wide_setup,
):
    """The reverse hoofs the edge state once and runs the bands in lane blocks.

    Per edge the reverse emits the device-independent edge setup (spline
    point, unit geometry, harmonic values, harmonic gradients) once, then
    ceil(20 / 16) = 2 channel lane blocks, each evaluating its own channels
    and folding into the scalar directed force in ascending channel order. A
    per-channel band loop would have one lane block per channel and re-load
    the edge harmonics per channel.
    """
    data = wide_setup["data"]
    record = _instrumented_radial_artifact(
        data, "r1_reverse", wide_setup["directory"] / "counter-reverse"
    )
    counters = _channel_counters(record)
    edge_setups = counters["symmetrix_mh1_radial_edge_setups"]
    lane_blocks = counters["symmetrix_mh1_radial_lane_blocks"]
    lanes = counters["symmetrix_mh1_radial_channel_lanes"]
    interaction, tables, graph, tensors = _wide_case(wide_setup, "r1_reverse", 41)
    for counter in counters.values():
        counter.value = 0
    _run_reverse_stage(record, tables, graph, tensors, interaction)
    channels = 20
    blocks = -(-channels // WIDE_CHANNEL_LANES)
    assert edge_setups.value == graph["num_edges"], (
        f"the blocked reverse set up the edge state {edge_setups.value} "
        f"times for {graph['num_edges']} edges; the channel blocks must share "
        f"one setup per edge"
    )
    assert lane_blocks.value == graph["num_edges"] * blocks, (
        f"the blocked reverse ran {lane_blocks.value} lane blocks for "
        f"{graph['num_edges']} edges; {blocks} blocks per edge need "
        f"{graph['num_edges'] * blocks}"
    )
    assert lanes.value == graph["num_edges"] * channels, (
        f"the blocked reverse evaluated {lanes.value} channel lanes; every "
        f"edge channel must be evaluated once "
        f"({graph['num_edges'] * channels})"
    )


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
# fingerprint - the byte stream the artifact build wraps before it prepends
# nothing else. Descriptor 3 (the receiver-only reverse ABI) retires these
# recorded pins: implementation text is no longer an oracle. Cross-process
# determinism remains an executable contract below; numerical parity remains
# the stage-boundary gate.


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
@pytest.mark.parametrize("stage", RADIAL_STAGES)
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

    NVRTC compiles each radial device translation unit for the recorded
    cubin architecture (the evaluator's CUDA environment); nothing is
    launched, so this runs on the CPU side of the JIT.
    """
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
        evaluator.compute_node_energies_forces(*_two_species_graph())
        for stage in RADIAL_STAGES:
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


@pytest.fixture(scope="module")
def device_factored_setup(qualified_model, tmp_path_factory):
    _mace()
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("factored device execution needs a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data, path = qualified_model
    directory = tmp_path_factory.mktemp("mh1-r0-factored-device")
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    try:
        evaluator.set_streamed_edges("direct")
        evaluator.compute_node_energies_forces(*_two_species_graph())
        records = {
            stage: prepare_mh1_pipeline_stage_artifact(
                data,
                stage,
                target="sm_120",
                cache_root=str(cache_root),
                evaluator=evaluator,
            )
            for stage in ("r0_forward", "r0_reverse")
        }
    finally:
        del evaluator
    return data, records


def test_device_r0_artifact_exports_factored_and_legacy_entries(
    device_factored_setup,
):
    """The SM120 module itself must export both entries; a skip is not RED."""

    device = _module_device()
    _data, records = device_factored_setup
    record = records["r0_forward"]
    walker = device.Mh1DeviceWalk({"r0_forward": record})
    try:
        for suffix in ("r0_forward", "r0_forward_unfactored"):
            walker._function(record, f"symmetrix_mh1_{suffix}".encode())
    finally:
        walker.close()


def _type_split_pointers(walker, graph, num_neigh):
    """The descriptor-4 split the warp-per-node factored forward reads."""

    from symmetrix.mh1_pipeline_projection import type_segmentation

    offsets, counts, edges = type_segmentation(
        np.asarray(num_neigh, dtype=np.int64),
        np.asarray(graph["neigh_types"], dtype=np.int64),
        int(graph["active_type_count"]),
    )
    return {
        "type_offsets_ptr": walker._alloc(offsets),
        "type_counts_ptr": walker._alloc(counts),
        "type_edges_ptr": walker._alloc(edges),
    }


@pytest.mark.parametrize(
    "active_indices",
    [[0, 1], [1], [1, 0]],
    ids=["T2", "T1-model1-compact0", "T2-reversed"],
)
def test_device_factored_r0_launch_matches_reference_without_fallback(
    device_factored_setup, active_indices
):
    device = _module_device()
    data, records = device_factored_setup
    record = records["r0_forward"]
    prepared, graph, harmonics = _factored_case(data, active_indices)
    mapping = prepared["model_index_to_compact"]
    for compact, model_index in enumerate(active_indices):
        assert mapping[model_index] == compact
    if active_indices == [1, 0]:
        assert mapping.tolist() == [1, 0]
    expected_phi, expected_density = _reference_factored(
        prepared, graph, harmonics, np.float32
    )
    walker = device.Mh1DeviceWalk({"r0_forward": record})
    try:
        num_neigh = np.asarray(
            [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
        )
        first_neigh = np.concatenate(
            ([0], np.cumsum(num_neigh, dtype=np.int64))
        ).astype(np.int32)

        def ints(values):
            return walker._alloc(np.asarray(values, dtype=np.int32))

        block_graph = {
            "num_nodes": graph["num_nodes"],
            "num_edges": graph["num_edges"],
            "active_type_count": graph["active_type_count"],
            "node_types_ptr": ints(graph["node_types"]),
            "num_neigh_ptr": ints(num_neigh),
            "first_neigh_ptr": ints(first_neigh),
            "neigh_types_ptr": ints(graph["neigh_types"]),
            "radius_ptr": walker._alloc(np.asarray(graph["radius"], dtype=np.float64)),
            **_type_split_pointers(walker, graph, num_neigh),
        }
        harmonics_ptr = walker._alloc(np.asarray(harmonics, dtype=np.float32))
        device_prepared = walker.prepare_l0_radial_forward(prepared)
        actual_phi, actual_density = walker.launch_l0_radial_forward(
            record, block_graph, harmonics_ptr, device_prepared
        )
        first_phi = actual_phi.copy()
        first_density = actual_density.copy()
        actual_phi, actual_density = walker.launch_l0_radial_forward(
            record, block_graph, harmonics_ptr, device_prepared
        )
        assert walker.factored_r0_forward_launch_count == 2
        assert (record["stage"], b"symmetrix_mh1_r0_forward") in walker._functions
        assert (
            record["stage"],
            b"symmetrix_mh1_r0_forward_unfactored",
        ) not in walker._functions
    finally:
        walker.close()
    np.testing.assert_array_equal(actual_phi, first_phi)
    np.testing.assert_array_equal(actual_density, first_density)
    np.testing.assert_allclose(actual_phi, expected_phi, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(actual_density, expected_density, rtol=3e-5, atol=3e-6)
    isolated = graph["num_nodes"] - 1
    for level, rows in enumerate((1, 3, 5)):
        begin = int(prepared["level_offsets"][level])
        view = actual_phi[begin : begin + graph["num_nodes"] * rows * prepared["K0"]]
        assert (
            np.count_nonzero(
                view.reshape(graph["num_nodes"], rows, prepared["K0"])[isolated]
            )
            == 0
        )
    assert actual_density[isolated] == 0


def test_m43_device_factored_r0_reverse_matches_reference_without_source_adjoint(
    device_factored_setup,
):
    """SM120 consumes dPhi0 and density adjoints; no legacy/source arm runs."""

    device = _module_device()
    data, records = device_factored_setup
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    rng = np.random.default_rng(4311)
    dphi0 = np.ascontiguousarray(
        rng.standard_normal(prepared["phi0"].size), dtype=np.float32
    )
    density_adjoint = np.ascontiguousarray(
        rng.standard_normal(graph["num_nodes"]), dtype=np.float32
    )
    expected = _reference_factored_reverse(
        prepared, graph, harmonics, dphi0, density_adjoint
    )
    walker = device.Mh1DeviceWalk(records)
    try:
        num_neigh = np.asarray(
            [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
        )
        first_neigh = np.concatenate(
            ([0], np.cumsum(num_neigh, dtype=np.int64))
        ).astype(np.int32)

        def ints(values):
            return walker._alloc(np.asarray(values, dtype=np.int32))

        block_graph = {
            "num_nodes": graph["num_nodes"],
            "num_edges": graph["num_edges"],
            "active_type_count": graph["active_type_count"],
            "node_types_ptr": ints(graph["node_types"]),
            "num_neigh_ptr": ints(num_neigh),
            "first_neigh_ptr": ints(first_neigh),
            "neigh_indices_ptr": ints(graph["neigh_indices"]),
            "neigh_types_ptr": ints(graph["neigh_types"]),
            "radius_ptr": walker._alloc(np.asarray(graph["radius"], dtype=np.float64)),
            "xyz_ptr": walker._alloc(np.asarray(graph["xyz"], dtype=np.float32)),
            **_type_split_pointers(walker, graph, num_neigh),
        }
        harmonics_ptr = walker._alloc(harmonics)
        device_prepared = walker.prepare_l0_radial_forward(prepared)
        walker._check(
            walker._cu.cuMemcpyHtoD(device_prepared["dphi0_ptr"], dphi0, dphi0.nbytes),
            "cuMemcpyHtoD(dPhi0)",
        )
        density_ptr = walker._alloc(density_adjoint)
        source_adjoint, actual = walker.launch_l0_radial_reverse(
            records["r0_reverse"],
            block_graph,
            harmonics_ptr,
            device_prepared,
            density_ptr,
        )
        assert source_adjoint is None
        assert walker.factored_r0_reverse_launch_count == 1
        assert (
            "r0_reverse",
            b"symmetrix_mh1_r0_reverse_unfactored",
        ) not in walker._functions
    finally:
        walker.close()
    np.testing.assert_allclose(actual, expected, rtol=6e-5, atol=6e-6)


@pytest.mark.parametrize("coordinate", [False, True], ids=["radial", "coordinate"])
def test_m43_device_factored_r0_reverse_matches_central_differences(
    device_factored_setup, coordinate
):
    """Real SM120 forces differentiate the factored loss, without fallback."""

    device = _module_device()
    data, records = device_factored_setup
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    rng = np.random.default_rng(4313)
    dphi0 = np.ascontiguousarray(
        rng.standard_normal(prepared["phi0"].size), dtype=np.float32
    )
    density_adjoint = np.ascontiguousarray(
        rng.standard_normal(graph["num_nodes"]), dtype=np.float32
    )
    edge = 0
    unit = np.asarray(graph["xyz"], dtype=np.float32).reshape(-1, 3)[edge].copy()
    harmonics = harmonics.copy()
    harmonics[edge * 9 : (edge + 1) * 9] = _m43_harmonics(unit)
    walker = device.Mh1DeviceWalk(records)
    try:
        num_neigh = np.asarray(
            [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
        )
        first_neigh = np.concatenate(
            ([0], np.cumsum(num_neigh, dtype=np.int64))
        ).astype(np.int32)

        def ints(values):
            return walker._alloc(np.asarray(values, dtype=np.int32))

        block_graph = {
            "num_nodes": graph["num_nodes"],
            "num_edges": graph["num_edges"],
            "active_type_count": graph["active_type_count"],
            "node_types_ptr": ints(graph["node_types"]),
            "num_neigh_ptr": ints(num_neigh),
            "first_neigh_ptr": ints(first_neigh),
            "neigh_indices_ptr": ints(graph["neigh_indices"]),
            "neigh_types_ptr": ints(graph["neigh_types"]),
            "radius_ptr": walker._alloc(np.asarray(graph["radius"], dtype=np.float64)),
            "xyz_ptr": walker._alloc(np.asarray(graph["xyz"], dtype=np.float32)),
            **_type_split_pointers(walker, graph, num_neigh),
        }
        harmonics_ptr = walker._alloc(harmonics)
        device_prepared = walker.prepare_l0_radial_forward(prepared)
        walker._check(
            walker._cu.cuMemcpyHtoD(device_prepared["dphi0_ptr"], dphi0, dphi0.nbytes),
            "cuMemcpyHtoD(dPhi0)",
        )
        density_ptr = walker._alloc(density_adjoint)

        def loss():
            phi0, density = walker.launch_l0_radial_forward(
                records["r0_forward"], block_graph, harmonics_ptr, device_prepared
            )
            return float(
                np.dot(np.asarray(phi0, dtype=np.float64), dphi0)
                + np.dot(np.asarray(density, dtype=np.float64), density_adjoint)
            )

        def upload(pointer, values):
            values = np.ascontiguousarray(values)
            walker._check(
                walker._cu.cuMemcpyHtoD(pointer, values, values.nbytes),
                "cuMemcpyHtoD(FD state)",
            )

        loss()
        source_adjoint, actual = walker.launch_l0_radial_reverse(
            records["r0_reverse"],
            block_graph,
            harmonics_ptr,
            device_prepared,
            density_ptr,
        )
        assert source_adjoint is None
        step = 2.0e-3
        energies = []
        if coordinate:
            raw = unit.astype(np.float64) * float(graph["radius"][edge])
            for axis in range(3):
                for sign in (-1.0, 1.0):
                    displaced = raw.copy()
                    displaced[axis] += sign * step
                    radius = float(np.linalg.norm(displaced))
                    graph["radius"][edge] = radius
                    direction = displaced / radius
                    graph["xyz"].reshape(-1, 3)[edge] = direction
                    harmonics[edge * 9 : (edge + 1) * 9] = _m43_harmonics(direction)
                    upload(block_graph["radius_ptr"], graph["radius"])
                    upload(block_graph["xyz_ptr"], graph["xyz"])
                    upload(harmonics_ptr, harmonics)
                    energies.append(loss())
            expected = np.asarray(
                [
                    -(energies[2 * axis + 1] - energies[2 * axis]) / (2 * step)
                    for axis in range(3)
                ]
            )
            actual = actual[3 * edge : 3 * edge + 3]
        else:
            original = float(graph["radius"][edge])
            for sign in (-1.0, 1.0):
                graph["radius"][edge] = original + sign * step
                upload(block_graph["radius_ptr"], graph["radius"])
                energies.append(loss())
            expected = -(energies[1] - energies[0]) / (2 * step)
            actual = np.dot(actual[3 * edge : 3 * edge + 3], unit)
        assert walker.factored_r0_reverse_launch_count == 1
        assert walker.factored_r0_forward_launch_count == 1 + len(energies)
        for stage, suffix in (
            ("r0_forward", b"symmetrix_mh1_r0_forward_unfactored"),
            ("r0_reverse", b"symmetrix_mh1_r0_reverse_unfactored"),
        ):
            assert (stage, suffix) not in walker._functions
    finally:
        walker.close()
    np.testing.assert_allclose(actual, expected, rtol=6e-3, atol=6e-4)
