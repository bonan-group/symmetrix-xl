"""The MH0 stage renderers' scalar seam: FP32 pinned, FP64 spelled.

The MH0 stage bodies are emitted in one FP32 spelling today. The scalar seam
(D2) keeps that spelling byte-identical for the float32 packet and spells the
same statements in the wider scalar for a float64 packet, exactly as the MH1
renderer seam does. This module pins the FP32 emission for every default
profile stage, variant and width point before the seam lands, and checks that
every FP64 rendering is free of the FP32 vocabulary.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import symmetrix
from foundation_stage_test_utils import _pipeline_capture_model
from symmetrix.foundation_pipeline_stages import (
    HOST_STAGE_LAUNCH_ENTRY,
    HOST_STAGE_VARIANTS,
    STAGE_ORDER,
    _stage_symbols,
    effective_launch_topology,
    foundation_stage_abi_header,
    get_stage_spec,
)

ROOT = Path(__file__).resolve().parents[2]

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "source" / "symmetrix"
ABI_HEADER = SOURCE_ROOT / "foundation_pipeline_abi.h"

DEFAULT_MODEL = _pipeline_capture_model()

# SHA-256 of every MH0 stage body the default profile renders, before the
# scalar seam: all nine stages at every variant admitted on the host and on
# the sm_120 device target, plus every R0 basis and readout hidden width the
# width-matrix file names. ``None`` is the default shape (R0 basis 64,
# readout hidden 16); the other width points are keyed by the model field
# they move. A digest that moves after the seam is a finding.
# The digests moved once more when the version-7 tile window bounded every
# stage body (seat T3b, Task 2): the row/receiver loop and guard bounds
# became packet.row_begin/row_count expressions.
# The r0_forward and r0_reverse baseline cells moved again with L2's
# tile-local edge indexing (the tiled ladder's stream seat, 41bc4241);
# re-recorded on the merged tree (seat FM2), audited by reversal (20 of 20
# reversed renders reproduce the recorded values).
# The rows moved once more with the ABI 8 slab origin (seat R1): every
# phi-offset/addressing/readout row term localizes by
# packet.slab_row_begin and strides by packet.slab_rows, so all 57 moved
# rows below were re-recorded against the base 00ab59e4 renderer, each
# audited by reversal (reverting exactly those expressions on the new
# render restores each previous value, 161/161 cells — the audit also
# covers the r0/m/r1/width tables — and the base renderer's own green run,
# $TWOL/logs/r1-old-attest.log, 272 passed, reproduces every previous pin).
# The rows moved once more by the commit-2 slab-edge origin (seat R1b): the
# r0/r1 rows localize the per-edge stream by packet.slab_edge_begin, so the
# 27 r0 rows and 13 r1 rows moved; the m and readout rows carry no edge
# localization and stand verbatim (audited by reversal —
# $TWOL/scratch/r1/audit.py — with the old side green on the pre-edit
# install, $TWOL/logs/r1b-old-attest.log; the first audit run caught an
# indent defect in the atomic reverse's second loop, fixed before the
# re-record).
# The rows moved once more by the deterministic CSR's slab origin (seat
# R1d): the host r1_reverse deterministic row indexes source_rows from
# packet.slab_edge_begin instead of the window's edge_begin, so that one
# row moves and the rest stand.
# Moved once more by Lever 1 (two-body AllGroups + 64-edge 16 KiB deferred
# reverse stage tile): the 7 non-deterministic sm_120 r1_forward/r1_reverse
# rows move; every host, r0, m, readout, and deterministic row stands verbatim.
FP32_SOURCE_DIGESTS = {
    (
        "m0_forward",
        "baseline",
        "host",
        None,
    ): "67ff8a88f601ff06ca5fff68dc3714cc99ad94e3f39408c9a18f96477702e72e",
    (
        "m0_forward",
        "baseline",
        "sm_120",
        None,
    ): "03fde2f1dd6f4fbc7536d48c4ae988003a8924afe8f334a78c98900898fc1231",
    (
        "m0_reverse",
        "baseline",
        "host",
        None,
    ): "f09fcd819d420f6ff3b3879df4400daba9a8cb420ff9c908368724ff5c5a6a93",
    (
        "m0_reverse",
        "baseline",
        "sm_120",
        None,
    ): "a46d64567fafc6bb4bdc7a0d19b485f5354c54178009b525a91a5a95a42e7f60",
    (
        "m0_reverse",
        "fp32_accum",
        "sm_120",
        None,
    ): "1c12b2d32aaff664c1b0f4cde66d47382bbec0c40a6ac9278a26754222ef4a69",
    (
        "m0_reverse",
        "warp_reduce",
        "sm_120",
        None,
    ): "2280f7e0f25484e6d3a2be69b671f00a137cd5930ce114ad8b6ce62a1ac315a2",
    (
        "m0_reverse",
        "warp_reduce_fp32",
        "sm_120",
        None,
    ): "d67c28ed732262ee94a27d2b1bb90474cd696c811e3f77c609be81c5fbaa6178",
    (
        "m1_forward",
        "baseline",
        "host",
        None,
    ): "4f94500f910770ee89b2346d930b8ed9303fa07cc4ccfd3c67bb35ee35da63b5",
    (
        "m1_forward",
        "baseline",
        "sm_120",
        None,
    ): "be85749aaa0c4210721e7cfe704859f39cd8493dc66d916f476faaded0fa900a",
    (
        "m1_reverse",
        "baseline",
        "host",
        None,
    ): "717bd6889661b15dd9270c0ce80885f6443d5a652abb6be39c0071facd9672bf",
    (
        "m1_reverse",
        "baseline",
        "sm_120",
        None,
    ): "2c30e00d2b0c4ab3db1429277ce221249106e882587c2a770ed1b9636e2743a5",
    (
        "m1_reverse",
        "fp32_accum",
        "sm_120",
        None,
    ): "b1d03fcfd661d0fe3453803031e68c46572ddf64716286069f5bb318ee6fa006",
    (
        "m1_reverse",
        "warp_reduce",
        "sm_120",
        None,
    ): "ace4198f96706eec1ab3b5bf41d39522aefd223811ccebd78ccf270c5e29764b",
    (
        "m1_reverse",
        "warp_reduce_fp32",
        "sm_120",
        None,
    ): "89ca0cb2710ddc7c008d7e09d95a86b450462428866d4b1794cc221d7fa0a216",
    (
        "r0_forward",
        "baseline",
        "host",
        ("r0_hidden", 128),
    ): "bbdbf3ddd4581a2703ebb9d5eb84ba6c5b1f5d465797ba374e09e6970344756e",
    (
        "r0_forward",
        "baseline",
        "host",
        ("r0_hidden", 256),
    ): "f4b12f867c6bb68c4381d515b78804609c97610ee2b5ccbf891c6aef79f24496",
    (
        "r0_forward",
        "baseline",
        "host",
        ("r0_hidden", 32),
    ): "7381721a332ba0d2c2d87126a0ea39811e39ef64b9526d24ff9165be907cfb56",
    (
        "r0_forward",
        "baseline",
        "host",
        ("r0_hidden", 48),
    ): "45846f328917bf8c86e14c7c1d7aca19f1b25c9729775b9635e99840f70ab363",
    (
        "r0_forward",
        "baseline",
        "host",
        None,
    ): "6dfe8c0e71b7d5478482a72bc2565528098a3a7e87fd6328e3b2c58da6a17eff",
    (
        "r0_forward",
        "baseline",
        "sm_120",
        ("r0_hidden", 128),
    ): "801bf98597a38d7255a453d6f7b8013117f5db41433655b4f39465d5b7c6fe7e",
    (
        "r0_forward",
        "baseline",
        "sm_120",
        ("r0_hidden", 256),
    ): "187d79fe8f46adb09a060e58bf48e822d64bdeff3a2e8752bfabb3703f679bfe",
    (
        "r0_forward",
        "baseline",
        "sm_120",
        ("r0_hidden", 32),
    ): "83edee31ec7ae3e2b05a22894c51cf34ae2178d5b354f6472b368fcbbf1d326b",
    (
        "r0_forward",
        "baseline",
        "sm_120",
        ("r0_hidden", 48),
    ): "34caa33eb69a844ea167c1b22886e97d3e553dc28c3bdafd272ffc690c40279b",
    (
        "r0_forward",
        "baseline",
        "sm_120",
        None,
    ): "30bf0a4ba4f9b0414febd8ae7289c889d53df58d1d26a7fd99e72076897cead6",
    (
        "r0_reverse",
        "baseline",
        "host",
        ("r0_hidden", 128),
    ): "e6b418b6db375a81511c24ff990cf8962d18562bbaa09720b0ddebac6eaae8e9",
    (
        "r0_reverse",
        "baseline",
        "host",
        ("r0_hidden", 256),
    ): "a902dca08bfac1cf37c293d512af2f6948d09b9e1990653e30fd0ac3fa2fdb77",
    (
        "r0_reverse",
        "baseline",
        "host",
        ("r0_hidden", 32),
    ): "33107f1ea4222b1be394a3f276ef9e429f3482fc3a716a896a2416f29a741411",
    (
        "r0_reverse",
        "baseline",
        "host",
        ("r0_hidden", 48),
    ): "3e77c054da4ebb1a4c920b0434deae7ab106f7d7e46bd875b0da806d20f32a55",
    (
        "r0_reverse",
        "baseline",
        "host",
        None,
    ): "916da8627f3213c6ae5fe0f287e39205f2b7b1bd54011500cc1f6646be1049ce",
    (
        "r0_reverse",
        "baseline",
        "sm_120",
        ("r0_hidden", 128),
    ): "4a23a55b9575c7edf36ed35c063a48021a61edad54d91bd8258d154edaec629b",
    (
        "r0_reverse",
        "baseline",
        "sm_120",
        ("r0_hidden", 256),
    ): "7058dfe21bb71c5e4251c8ae8e86f755eb4961c2c11637481913e2fc2eadf51d",
    (
        "r0_reverse",
        "baseline",
        "sm_120",
        ("r0_hidden", 32),
    ): "fc000d74531deb466faa9a446de0822240be85b38a4c27e0af978cdc322416c2",
    (
        "r0_reverse",
        "baseline",
        "sm_120",
        ("r0_hidden", 48),
    ): "52df30d34b9a9643e82b62c1f831d15e633c445012d19329fe150288fc1f1bad",
    (
        "r0_reverse",
        "baseline",
        "sm_120",
        None,
    ): "06d6b395310fe2c81431b424ebd86141554dddddfac0167cacf24b467be4a3dc",
    (
        "r1_forward",
        "baseline",
        "host",
        None,
    ): "b75844b5c35a23debfce7aa5c066cadfde4a889e639a2e9e51f2ad6a726e7693",
    (
        "r1_forward",
        "baseline",
        "sm_120",
        None,
    ): "686ba9cf333a64947d58b9b29621037d69de6bc58ef69a5171208811115715f5",
    (
        "r1_forward",
        "eb_tiled",
        "host",
        None,
    ): "f875a1c3b53dfa25cb7ded7dc6ffa8ad4a83a07e092f0c754f74863951511ecc",
    (
        "r1_forward",
        "packed_edge",
        "sm_120",
        None,
    ): "eaeb1e367398974759555b7039620659fb2f9b8e9c89b7bf0d54b40e005a6aac",
    (
        "r1_reverse",
        "baseline",
        "host",
        None,
    ): "22c6265f9b0aba70b8447fc10c529df7bf968f2efbfd7fc529364c70ebca09ee",
    (
        "r1_reverse",
        "baseline",
        "sm_120",
        None,
    ): "ab4c3997665ecbc9b7659782298dd5dc04ea8e0854694a00707e25c1877644f0",
    (
        "r1_reverse",
        "deterministic",
        "host",
        None,
    ): "85c9d81ae013992721a6b31e09953c853be0d94547e9c8b2f442b7a6b6f79de8",
    (
        "r1_reverse",
        "eb_tiled",
        "host",
        None,
    ): "c6a9a907b79e0c89fb05f8896fc1cf0a4a12cc610cfdb415a584a590ba543327",
    (
        "r1_reverse",
        "packed_edge",
        "sm_120",
        None,
    ): "45c90cbb52441dee2187831d9558f946efc35476438ad4ab287ebd5b11b3763b",
    (
        "r1_reverse",
        "sparse_hoist",
        "sm_120",
        None,
    ): "dbde998fe9c5c0f95b839390376b48a2568b8df07445ee3c7e15a033e33e4016",
    (
        "r1_reverse",
        "sparse_hoist_v4",
        "sm_120",
        None,
    ): "884fc10ee43175116aa5f2754b44f06ecff71eb6456c330d5f7b55ceb95f1e7c",
    (
        "r1_reverse",
        "upstream_full",
        "sm_120",
        None,
    ): "a79adc6afd3c050e7211f05c8e5d7982272b2eb3f4b95ef3ba8a34e500b57202",
    (
        "readout",
        "baseline",
        "host",
        ("readout_hidden", 128),
    ): "f0f7d7633a48672e88c297d997ab70003287af749ecfefb9986570d5f9becb72",
    (
        "readout",
        "baseline",
        "host",
        ("readout_hidden", 32),
    ): "a7465b96f65a8076dc532b3d735a5ea5a75df69257e353ba11c9b21240bfdcbb",
    (
        "readout",
        "baseline",
        "host",
        ("readout_hidden", 64),
    ): "794f7aa4ea76d308545dc86f1e19536fe85873e40436345fd42758b20baf6f5e",
    (
        "readout",
        "baseline",
        "host",
        ("readout_hidden", 8),
    ): "ccd6b93115be0be77f9e9e59e6230658cc93f68f40188060a96b99178e64cf52",
    (
        "readout",
        "baseline",
        "host",
        None,
    ): "05c9b41d189dee1de0741eebf112541d3a46afc73fdf52f5c76acd5342e985e2",
    (
        "readout",
        "baseline",
        "sm_120",
        ("readout_hidden", 128),
    ): "86aa4917fa9fa16e0489997666cd42c8333b4e733bdb47f5bd2d3e459da99f60",
    (
        "readout",
        "baseline",
        "sm_120",
        ("readout_hidden", 32),
    ): "f512fb98d2dbe6642b48dc6c129a5cfa3a3f49deaf9bd89182f1db7e6b53a4ea",
    (
        "readout",
        "baseline",
        "sm_120",
        ("readout_hidden", 64),
    ): "e22382d3e5756aabbe60af4daea3ee452388e5d5814cbdb4a217d56de4c77fa9",
    (
        "readout",
        "baseline",
        "sm_120",
        ("readout_hidden", 8),
    ): "6d912da93e55787a9fd4235dd33aaabdad47d724ddb7601d9e25e27af12243a3",
    (
        "readout",
        "baseline",
        "sm_120",
        None,
    ): "2119661e1c26b85354ef4c88fb5d37b477c2db1dc76c58591c6ded59e16ad267",
    (
        "readout",
        "warp_double",
        "sm_120",
        ("readout_hidden", 128),
    ): "279a571607eda46bb1854e476ace580a56c6f564f55738294fe7f0aba9ec6c8a",
    (
        "readout",
        "warp_double",
        "sm_120",
        ("readout_hidden", 32),
    ): "2196c3ca18908ac13fdd009763407328f626ccff402df40d93d5d4b8eb3316a4",
    (
        "readout",
        "warp_double",
        "sm_120",
        ("readout_hidden", 64),
    ): "6bac3f1419f22722da2f4688799925915cb0137e76aeb98788c0a1fcc31aab1e",
    (
        "readout",
        "warp_double",
        "sm_120",
        ("readout_hidden", 8),
    ): "d6c2f70a1a4055d7bc417cb8aab60e3e3bafd35f2b3a0f2ca09ae39fa8999c46",
    (
        "readout",
        "warp_double",
        "sm_120",
        None,
    ): "6594d6e7ca31222af502b91c7a6e495b9f46d16684c3ed473d0176686777205a",
    (
        "readout",
        "warp_float",
        "sm_120",
        ("readout_hidden", 128),
    ): "2aa5406b1b7c58ebc3043e0dd823975c597ca9bda05a415082d50deb92026c4f",
    (
        "readout",
        "warp_float",
        "sm_120",
        ("readout_hidden", 32),
    ): "e26e33ace87bf4c9eb0f981e803a54f919fdf97f85d31e7521db9e89fc64e94a",
    (
        "readout",
        "warp_float",
        "sm_120",
        ("readout_hidden", 64),
    ): "84e7d45e48c545a5083cb700ca898bae1535104bb9a3b45888c46f155ea904e5",
    (
        "readout",
        "warp_float",
        "sm_120",
        ("readout_hidden", 8),
    ): "783b9a98adc561784e1c07e04e8c47909f5aa9ae2a659a6b4453e1371564c11e",
    (
        "readout",
        "warp_float",
        "sm_120",
        None,
    ): "b94312292e5bae9782c9fb9b819ba0674f6c710ffb8ad95f8ca55a39c0d7015e",
}

ALL_CELLS = tuple(sorted(FP32_SOURCE_DIGESTS, key=repr))
ALL_MH0_STAGES = STAGE_ORDER

# The FP32 spellings the seam must rewrite: an `f`-suffixed floating literal,
# a `float`/`floatN` type, and the float math intrinsic vocabulary.
_FLOAT_LITERAL = re.compile(
    r"(?<![\w.])(?:[0-9][0-9_]*\.[0-9_]*|\.[0-9]+|)"
    r"[0-9][0-9_]*(?:[eE][+-]?[0-9]+)?[fF]\b"
)
_FLOAT_SPELLING = re.compile(
    r"\bfloat[0-9]?\b|\bmake_float[0-9]\b|\b(?:exp|sqrt|tanh|log|pow|fabs|cos|sin|erf)f\b"
)


def _model_for(width):
    if width is None:
        return DEFAULT_MODEL
    field, value = width
    return _pipeline_capture_model(**{field: value})


def render(stage, variant, topology, scalar=(1, 4), *, target="host", edge_tile=64):
    """Render one stage body with the scalar kind/size the packet declares."""

    arguments = [stage, variant, topology, target, edge_tile]
    if scalar != (1, 4):
        # The pre-seam binding takes five arguments; the extra scalar pair is
        # the seam's new interface, so this call is the RED step's TypeError.
        arguments += [scalar[0], scalar[1]]
    return symmetrix._render_stage_source(*arguments)


def _float_spellings(source):
    return sorted(
        set(_FLOAT_LITERAL.findall(source)) | set(_FLOAT_SPELLING.findall(source))
    )


def _cell_id(cell):
    stage, variant, target, width = cell
    parts = [stage, variant, "cpu" if target == "host" else target]
    if width is not None:
        parts.append(f"{width[0]}-{width[1]}")
    return "-".join(parts)


@pytest.mark.parametrize("cell", ALL_CELLS, ids=_cell_id)
def test_fp32_unchanged(cell):
    """Every FP32 stage body keeps the bytes it had before the scalar seam."""

    stage, variant, target, width = cell
    source = render(stage, variant, _model_for(width), target=target)
    assert hashlib.sha256(source.encode()).hexdigest() == FP32_SOURCE_DIGESTS[cell], (
        stage,
        variant,
        target,
        width,
    )


@pytest.mark.parametrize("cell", ALL_CELLS, ids=_cell_id)
def test_fp64_sources_render_and_carry_no_float_literal(cell):
    """Every stage and variant renders in FP64 with no FP32 spelling left.

    A literal or intrinsic left in its float spelling would compile into a
    float-rounded statement inside an otherwise double stage; the review focus
    names that as the failure mode, so the whole FP32 vocabulary is refused,
    not only the suffixed literal.
    """

    stage, variant, target, width = cell
    source = render(stage, variant, _model_for(width), scalar=(2, 8), target=target)
    assert source
    assert not _float_spellings(source), (
        stage,
        variant,
        target,
        width,
        _float_spellings(source),
    )


# ---------------------------------------------------------------------------
# Task 3: the FP64 host stage modules compile, load and run
# ---------------------------------------------------------------------------
#
# No existing harness launches a stage against a scalar-typed packet: the
# host-stage test drives readout with a hand-written float packet and the
# truncation and R1 suites compile one rendered body together with its
# driver into a single executable. This harness is the smallest one that
# does: the rendered module is compiled to a shared library exactly as the
# production host artifact is (ABI header, identity symbols, addressing for
# the M families, the rendered body), a stage-independent driver dlopens it
# and launches the uniform entry on a packet whose scalar arenas are the
# module's scalar width, and the mutated arenas are compared between the two
# precisions on identical inputs. Production code is not edited for it.

# The R1 phi layout is receiver-major over (2l+1) harmonics and the model's
# ten product paths. The packet's phi_offsets/phi_paths tables below give each
# l a disjoint region of nodes*(2l+1)*16 slots per channel, so no two
# receivers -- hence no two OpenMP workers -- can alias one phi element.
_PHI_PATHS = 16
_COMPONENT_CAPACITY = _PHI_PATHS * (3**2) + 7 * _PHI_PATHS
_R1_PATH_CAPACITY = 16
_NODES = 4
_EDGES = 4

_OUTPUT_ARENAS = {
    "r0_forward": ("phi0",),
    "m0_forward": ("m0",),
    "r1_forward": ("h1", "phi1"),
    "m1_forward": ("m1",),
    "readout": ("node_energies", "h1_adj", "m0_scalar_adj"),
    "m1_reverse": ("a1_adj", "density_dot1"),
    "r1_reverse": ("h1_adj", "directed_forces"),
    "m0_reverse": ("a0_adj", "density_dot0"),
    "r0_reverse": ("phi0_adj", "directed_forces"),
}

_DTYPE = {"i": np.int32, "d": np.float64}


def _dimensions(model):
    stages = model["foundation_pipeline"]["stages"]
    return SimpleNamespace(
        nodes=_NODES,
        edges=_EDGES,
        types=len(model["atomic_numbers"]),
        active=len(model["atomic_numbers"]),
        channels=int(model["num_channels"]),
        hidden=int(model["readout_2_hidden_size"]),
        basis=int(model["compact_radial"]["networks"]["R0"]["shape"][1]),
        intervals=int(model["compact_radial"]["num_spline_points"]) - 1,
        weight_basis=max(len(stages["M0"]["basis"]), len(stages["M1"]["basis"])),
    )


def _arena_manifest(dim):
    component = dim.nodes * _COMPONENT_CAPACITY * dim.channels
    return [
        ("row_to_node", dim.nodes, "i"),
        ("node_to_row", dim.nodes, "i"),
        ("node_types", dim.nodes, "i"),
        ("type_to_active", dim.types, "i"),
        ("receiver_offsets", dim.nodes + 1, "i"),
        ("neighbor_offsets", dim.nodes * (dim.types + 1), "i"),
        ("source_rows", dim.edges, "i"),
        ("neigh_indices", dim.edges, "i"),
        ("pair_types", dim.edges, "i"),
        ("original_edges", dim.edges, "i"),
        ("r0_spline_intervals", dim.edges, "i"),
        ("r1_spline_intervals", dim.edges, "i"),
        ("phi_offsets", 4, "i"),
        ("phi_paths", 4, "i"),
        ("readout_bias", dim.hidden, "d"),
        ("readout_last", dim.hidden, "d"),
        ("atomic_energies", dim.types, "d"),
        ("node_energies", dim.nodes, "d"),
        ("geometry", dim.edges * 4, "s"),
        ("r0_spline_coordinates", dim.edges, "s"),
        ("r1_spline_coordinates", dim.edges, "s"),
        ("r0_basis_coefficients", dim.intervals * 4 * dim.basis, "s"),
        (
            "r1_coefficients",
            dim.intervals * 4 * _R1_PATH_CAPACITY * dim.channels,
            "s",
        ),
        ("inverse_density0", dim.nodes, "s"),
        ("inverse_density1", dim.nodes, "s"),
        ("m0_weights", dim.types * dim.weight_basis * dim.channels, "s"),
        ("m1_weights", dim.types * dim.weight_basis * dim.channels, "s"),
        ("readout_m0", dim.types * dim.channels, "s"),
        ("readout_m1", dim.hidden * dim.channels, "s"),
        ("readout_hidden_m0", dim.types * dim.hidden * dim.channels, "s"),
        ("a0", component, "s"),
        ("m0", component, "s"),
        ("a1", component, "s"),
        ("m1", component, "s"),
        ("h1", component, "s"),
        ("phi0", component, "s"),
        ("phi1", component, "s"),
        ("phi0_adj", component, "s"),
        ("a0_adj", component, "s"),
        ("m0_adj", component, "s"),
        ("h1_adj", component, "s"),
        ("phi1_adj", component, "s"),
        ("a1_adj", component, "s"),
        ("m1_adj", component, "s"),
        ("m0_scalar_adj", component, "s"),
        ("density_dot0", dim.nodes, "s"),
        ("density_dot1", dim.nodes, "s"),
        ("directed_forces", dim.edges * 3, "s"),
    ]


def _arena_values(name, count, kind, dim):
    index = np.arange(count, dtype=np.float64)
    if kind == "i":
        if name in {
            "row_to_node",
            "node_to_row",
            "type_to_active",
            "receiver_offsets",
            "source_rows",
            "neigh_indices",
            "original_edges",
        }:
            return index.astype(np.int64)
        if name == "node_types":
            return (index.astype(np.int64)) % dim.types
        if name == "neighbor_offsets":
            values = np.empty(count, dtype=np.int64)
            for row in range(dim.nodes):
                base = row * (dim.types + 1)
                values[base] = row
                values[base + 1] = row + 1
                values[base + 2] = row + 1
            return values
        if name == "phi_offsets":
            # offsets[l] = sum over l' < l of (2*l'+1)*phi_paths[l'].
            return np.asarray(
                [0, _PHI_PATHS, _PHI_PATHS * 4, _PHI_PATHS * 9][:count],
                dtype=np.int64,
            )
        if name == "phi_paths":
            return np.full(count, _PHI_PATHS, dtype=np.int64)
        if name.endswith("_spline_intervals"):
            return index.astype(np.int64) % max(dim.intervals, 1)
        if name == "pair_types":
            return np.zeros(count, dtype=np.int64)
        raise AssertionError(f"unmapped integer arena {name}")
    # The 1e-9 perturbation is below float32 resolution: the FP32 stage
    # cannot see it while the FP64 stage must, which is what proves the
    # module reads the packet in its declared scalar width.
    wave = 0.2 * np.sin((index + 1.0) * 0.7) * np.cos(index * 0.31 + 0.4)
    if name in {"inverse_density0", "inverse_density1"}:
        return 0.6 + wave
    if name in {"node_energies", "density_dot0", "density_dot1"}:
        return np.zeros(count)
    if name == "geometry":
        values = np.empty(count)
        for edge in range(dim.edges):
            direction = np.asarray(
                [0.3 + 0.11 * edge, -0.4 + 0.07 * edge, 0.5 - 0.05 * edge]
            )
            radius = 0.6 + 0.2 * edge
            values[edge * 4 : edge * 4 + 3] = direction / np.linalg.norm(direction)
            values[edge * 4 + 3] = radius
        return values
    if name in {"r0_spline_coordinates", "r1_spline_coordinates"}:
        return 0.15 + 0.2 * ((index % 3) / 3.0)
    return wave + 2e-9 * np.cos(index * 1.3)


def _write_arrays(path, manifest, dim, scalar_size):
    scalar_dtype = np.float32 if scalar_size == 4 else np.float64
    with path.open("wb") as handle:
        for name, count, kind in manifest:
            values = np.asarray(_arena_values(name, count, kind, dim))
            dtype = scalar_dtype if kind == "s" else _DTYPE[kind]
            handle.write(np.ascontiguousarray(values.astype(dtype)).tobytes())


def _read_arrays(path, manifest, scalar_size):
    scalar_dtype = np.float32 if scalar_size == 4 else np.float64
    data = path.read_bytes()
    offset = 0
    arrays = {}
    for name, count, kind in manifest:
        dtype = scalar_dtype if kind == "s" else _DTYPE[kind]
        width = int(np.dtype(dtype).itemsize) * count
        arrays[name] = np.frombuffer(data[offset : offset + width], dtype=dtype).astype(
            np.float64
        )
        offset += width
    assert offset == len(data)
    return arrays


_DRIVER_TEMPLATE = r"""
#include "foundation_pipeline_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

using scalar = @@SCALAR@@;

namespace {

template <typename T>
void read_array(std::FILE* input, std::vector<T>& values)
{
    if (std::fread(values.data(), sizeof(T), values.size(), input)
        != values.size())
        std::exit(11);
}

template <typename T>
void write_array(std::FILE* output, const std::vector<T>& values)
{
    if (std::fwrite(values.data(), sizeof(T), values.size(), output)
        != values.size())
        std::exit(12);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 4) return 2;
    std::FILE* input = std::fopen(argv[2], "rb");
    if (!input) return 3;
@@DECLARATIONS@@
    std::fclose(input);

    SymmetrixFoundationPipelineArgsV1 packet{};
    packet.struct_size = sizeof(packet);
    packet.abi_version = SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1;
    packet.scalar_size = sizeof(scalar);
    packet.nodes = @@NODES@@;
    packet.edges = @@EDGES@@;
    packet.types = @@TYPES@@;
    packet.active_types = @@TYPES@@;
    packet.basis_width = @@BASIS@@;
    packet.r0_intervals = @@INTERVALS@@;
    packet.r1_intervals = @@INTERVALS@@;
    packet.r0_h = 1.0;
    packet.r0_min = 0.0;
    packet.r1_h = 1.0;
    packet.r1_min = 0.0;
    packet.cutoff = 10.0;
    packet.readout_scale = 0.7;
    // Tile window (the version-7 fields): this driver launches one
    // whole-graph stage run, so the packet carries the full window every
    // stage body derives its bounds from and the whole-graph slab origin.
    packet.row_begin = 0;
    packet.row_count = @@NODES@@;
    packet.edge_begin = 0;
    packet.edge_count = @@EDGES@@;
    packet.slab_row_begin = 0;
    packet.slab_rows = @@NODES@@;
    packet.slab_edge_begin = 0;
@@ASSIGNMENTS@@

    void* handle = dlopen(argv[1], RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 13;
    }
    using Launch = void (*)(const SymmetrixFoundationPipelineArgsV1*);
    auto launch = reinterpret_cast<Launch>(
        dlsym(handle, "symmetrix_foundation_stage_launch_v1"));
    if (!launch) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 14;
    }
    launch(&packet);

    std::FILE* output = std::fopen(argv[3], "wb");
    if (!output) return 4;
@@WRITES@@
    std::fclose(output);
    return 0;
}
"""


def _driver_source(dim, manifest, scalar_size):
    ctype = {"i": "std::int32_t", "d": "double", "s": "scalar"}
    declarations = []
    assignments = []
    writes = []
    for name, count, kind in manifest:
        declarations.append(
            f"    std::vector<{ctype[kind]}> {name}({count});\n"
            f"    read_array(input, {name});"
        )
        assignments.append(f"    packet.{name} = {name}.data();")
        writes.append(f"    write_array(output, {name});")
    text = _DRIVER_TEMPLATE
    text = text.replace("@@SCALAR@@", "float" if scalar_size == 4 else "double")
    text = text.replace("\n".join(["@@DECLARATIONS@@"]), "\n".join(declarations))
    text = text.replace("\n".join(["@@ASSIGNMENTS@@"]), "\n".join(assignments))
    text = text.replace("\n".join(["@@WRITES@@"]), "\n".join(writes))
    for name, value in (
        ("NODES", dim.nodes),
        ("EDGES", dim.edges),
        ("TYPES", dim.types),
        ("BASIS", dim.basis),
        ("INTERVALS", dim.intervals),
    ):
        text = text.replace(f"@@{name}@@", str(value))
    assert "@@" not in text, "unreplaced driver placeholder"
    return text


def _compiler():
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a host C++ compiler is required")
    return compiler


def _build_driver(compiler, directory, dim, manifest, scalar_size):
    driver = directory / f"driver-{scalar_size}.cpp"
    driver.write_text(_driver_source(dim, manifest, scalar_size), encoding="utf-8")
    executable = directory / f"driver-{scalar_size}"
    if not executable.exists():
        subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O2",
                "-fopenmp",
                str(driver),
                "-I",
                str(SOURCE_ROOT),
                "-ldl",
                "-o",
                str(executable),
            ],
            check=True,
            capture_output=True,
        )
    return executable


def _module_source(model, stage, variant, precision, scalar):
    parts = [
        foundation_stage_abi_header(ABI_HEADER.read_text(encoding="utf-8"), precision),
        _stage_symbols(
            get_stage_spec(stage, model),
            variant=variant,
            artifact_id=f"{stage}:host-scalar-render",
            stage_fingerprint="scalar-render",
            edge_tile=64,
            model_data=model,
            target="host",
            precision=precision,
        ),
    ]
    if stage.startswith("m") or (
        stage == "readout" and model.get("num_interactions") == 1
    ):
        parts.append(
            symmetrix._render_pipeline_addressing("host", int(model["num_channels"]))
        )
    parts.append(
        symmetrix._render_stage_source(
            stage, variant, model, "host", 64, scalar[0], scalar[1]
        )
    )
    return "\n".join(parts)


@pytest.mark.parametrize("stage", STAGE_ORDER)
def test_fp64_host_stage_builds_and_matches_the_fp32_stage(stage, tmp_path):
    """Each FP64 host module compiles, loads and tracks its FP32 peer.

    The inputs carry a 1e-9 perturbation that float32 rounds away, so a
    module that read the packet through the FP32 spelling would neither see
    it nor agree with the FP32 stage on the same buffers.
    """

    compiler = _compiler()
    model = DEFAULT_MODEL
    dim = _dimensions(model)
    manifest = _arena_manifest(dim)
    variant = HOST_STAGE_VARIANTS[stage]
    results = {}
    for precision, scalar in (("float32", (1, 4)), ("float64", (2, 8))):
        module = tmp_path / f"{stage}-{precision}.cpp"
        module.write_text(
            _module_source(model, stage, variant, precision, scalar),
            encoding="utf-8",
        )
        library = tmp_path / f"{stage}-{precision}.so"
        compiled = subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O2",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(module),
                "-I",
                str(SOURCE_ROOT),
                "-o",
                str(library),
            ],
            capture_output=True,
            text=True,
        )
        assert compiled.returncode == 0, (
            f"{stage}/{precision} host module failed to compile:\n"
            f"{compiled.stderr[-4000:]}"
        )
        arrays = tmp_path / f"{stage}-{precision}-in.bin"
        _write_arrays(arrays, manifest, dim, scalar[1])
        driver = _build_driver(compiler, tmp_path, dim, manifest, scalar[1])
        output = tmp_path / f"{stage}-{precision}-out.bin"
        launched = subprocess.run(
            [str(driver), str(library), str(arrays), str(output)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert launched.returncode == 0, (
            f"{stage}/{precision} host module failed to launch:\n"
            f"{launched.stderr[-4000:]}"
        )
        results[precision] = _read_arrays(output, manifest, scalar[1])

    for name in _OUTPUT_ARENAS[stage]:
        wide = results["float64"][name]
        narrow = results["float32"][name]
        assert np.all(np.isfinite(wide)), (stage, name)
        assert np.any(wide != 0.0), (stage, name)
        np.testing.assert_allclose(wide, narrow, rtol=5e-4, atol=1e-6)
        # The FP64 stage keeps the double-resolution difference the FP32
        # stage cannot see; equal outputs would mean it rounded the packet.
        assert np.any(wide != narrow), (stage, name)


# ---------------------------------------------------------------------------
# The native launcher pins: a rendered FP64 stage module is loaded through
# OperatorModule::load and launched through launch_foundation_stage, with the
# packet's slab placement and scalar-size word under the test's control. No
# Python binding reaches the loader, so this harness compiles the module
# exactly as the harness above and drives the installed native extension's
# exported launcher from a C++ driver that links it.
# ---------------------------------------------------------------------------

LIB_SOURCE_ROOT = ROOT / "libsymmetrix" / "source"


def _launcher_module_source(model, stage, variant, precision, scalar):
    """A module the native loader admits: production artifact identity."""

    parts = [
        foundation_stage_abi_header(ABI_HEADER.read_text(encoding="utf-8"), precision),
        _stage_symbols(
            get_stage_spec(stage, model),
            variant=variant,
            artifact_id=f"{stage}:{variant}",
            stage_fingerprint="launcher-pin",
            edge_tile=64,
            model_data=model,
            target="host",
            precision=precision,
        ),
    ]
    if stage.startswith("m"):
        parts.append(
            symmetrix._render_pipeline_addressing("host", int(model["num_channels"]))
        )
    parts.append(
        symmetrix._render_stage_source(
            stage, variant, model, "host", 64, scalar[0], scalar[1]
        )
    )
    return "\n".join(parts)


_LAUNCHER_DRIVER_TEMPLATE = r"""
#include "mace_jit_operator_module.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using scalar = @@SCALAR@@;

namespace {

template <typename T>
void read_array(std::FILE* input, std::vector<T>& values)
{
    if (std::fread(values.data(), sizeof(T), values.size(), input)
        != values.size())
        std::exit(11);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) return 2;
    std::FILE* input = std::fopen(argv[2], "rb");
    if (!input) return 3;
@@DECLARATIONS@@
    std::fclose(input);

    SymmetrixFoundationPipelineArgsV1 packet{};
    packet.struct_size = sizeof(packet);
    packet.abi_version = SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1;
    packet.scalar_size = @@PACKET_SCALAR_SIZE@@;
    packet.nodes = @@NODES@@;
    packet.edges = @@EDGES@@;
    packet.types = @@TYPES@@;
    packet.active_types = @@TYPES@@;
    packet.basis_width = @@BASIS@@;
    packet.r0_intervals = @@INTERVALS@@;
    packet.r1_intervals = @@INTERVALS@@;
    packet.r0_h = 1.0;
    packet.r0_min = 0.0;
    packet.r1_h = 1.0;
    packet.r1_min = 0.0;
    packet.cutoff = 10.0;
    packet.readout_scale = 0.7;
    // Version-7 tile window plus the slab origin: the launcher's
    // exact_or_disjoint span is the window's row count, so this
    // whole-graph stage run declares the full window and the whole-graph
    // slab (row_begin, edge_begin and every slab origin default to 0).
    packet.row_count = @@NODES@@;
    packet.edge_count = @@EDGES@@;
    packet.slab_rows = @@NODES@@;
@@ASSIGNMENTS@@

    // One allocation seats the M-reverse primal and its adjoint at the
    // element separation this pin names, so the packet's two slabs are the
    // only storage the launcher's alias guard can look at.
    const std::size_t separation = @@SEPARATION_ELEMENTS@@;
    std::vector<scalar> seated(separation+@@PRIMAL@@.size());
    std::copy(@@PRIMAL@@.begin(), @@PRIMAL@@.end(), seated.begin());
    std::copy(@@ADJOINT@@.begin(), @@ADJOINT@@.end(),
        seated.begin()+static_cast<std::ptrdiff_t>(separation));
    packet.@@PRIMAL@@ = seated.data();
    packet.@@ADJOINT@@ = seated.data()+static_cast<std::ptrdiff_t>(separation);

    symmetrix::execution::OperatorModuleExpectation expectation;
    expectation.kind = SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1;
    expectation.artifact_id = "@@ARTIFACT_ID@@";
    expectation.structure_fingerprint = "@@STRUCTURE_FINGERPRINT@@";
    expectation.target = "@@TARGET@@";
    expectation.scalar_kind = @@SCALAR_KIND@@;
    expectation.scalar_size = @@MODULE_SCALAR_SIZE@@;
    expectation.stage = "@@STAGE@@";
    expectation.expected_entry_point = "@@ENTRY_POINT@@";
    expectation.cache_key = "@@CACHE_KEY@@";
    expectation.cubin_sha256 = "@@CUBIN_SHA256@@";
    expectation.max_threads_per_block = @@MAX_THREADS@@;
    expectation.stage_index = @@STAGE_INDEX@@;
    expectation.expected_topology = @@TOPOLOGY_JSON@@;

    try {
        const auto module = symmetrix::execution::OperatorModule::load(
            std::string(argv[1]), expectation);
        module.launch_foundation_stage(packet, nullptr);
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "refused: %s\n", error.what());
        return 30;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 31;
    }
    return 0;
}
"""


def _native_extension_path():
    """The extension the launcher driver links: the host build's one.

    The launcher pins load host-target stage modules, and only a host build
    admits one: mace_jit_operator_module.cpp compiles the host-module loader
    (``SYMMETRIX_HOST_OPERATOR_MODULES``, the ``#elif`` arm of ``:19-29``)
    only when neither CUDA nor HIP is enabled, while the device arms read a
    cubin in a live context. The alias-span and packet-width guards these
    pins exercise are the source both builds compile, so the driver links the
    host build whatever backend pytest selected.
    """

    from importlib.util import find_spec

    specification = find_spec("symmetrix._native_cpu")
    if specification is not None and specification.origin:
        return Path(specification.origin)
    from symmetrix import symmetrix as native

    return Path(native.__file__)


def _libpython_link():
    """The interpreter's linkable libpython directory and -l name."""

    candidate = Path(sysconfig.get_config_var("LDLIBRARY") or "")
    if candidate.is_absolute():
        if not candidate.exists():
            pytest.skip("a linkable libpython is required by the driver")
        return candidate.parent, candidate.stem[3:]
    directory = Path(sysconfig.get_config_var("LIBDIR"))
    if not (directory / candidate).exists():
        pytest.skip("a linkable libpython is required by the driver")
    return directory, candidate.stem[3:]


def _launcher_driver_source(dim, manifest, replacements):
    ctype = {"i": "std::int32_t", "d": "double", "s": "scalar"}
    declarations = []
    assignments = []
    for name, count, kind in manifest:
        declarations.append(
            f"    std::vector<{ctype[kind]}> {name}({count});\n"
            f"    read_array(input, {name});"
        )
        assignments.append(f"    packet.{name} = {name}.data();")
    text = _LAUNCHER_DRIVER_TEMPLATE
    text = text.replace("\n".join(["@@DECLARATIONS@@"]), "\n".join(declarations))
    text = text.replace("\n".join(["@@ASSIGNMENTS@@"]), "\n".join(assignments))
    for name, value in (
        ("NODES", dim.nodes),
        ("EDGES", dim.edges),
        ("TYPES", dim.types),
        ("BASIS", dim.basis),
        ("INTERVALS", dim.intervals),
    ):
        text = text.replace(f"@@{name}@@", str(value))
    for name, value in replacements.items():
        text = text.replace(f"@@{name}@@", str(value))
    assert "@@" not in text, "unreplaced launcher driver placeholder"
    return text


def _build_launcher_driver(compiler, directory, source, tag):
    driver = directory / f"launcher-{tag}.cpp"
    driver.write_text(source, encoding="utf-8")
    executable = directory / f"launcher-{tag}"
    libpython_directory, libpython_name = _libpython_link()
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            str(driver),
            "-I",
            str(LIB_SOURCE_ROOT),
            "-I",
            str(SOURCE_ROOT),
            str(_native_extension_path()),
            "-L",
            str(libpython_directory),
            "-Wl,-rpath," + str(libpython_directory),
            f"-l{libpython_name}",
            "-ldl",
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
    )
    assert (
        compiled.returncode == 0
    ), f"launcher driver failed to compile:\n{compiled.stderr[-4000:]}"
    return executable


def _launcher_arena_manifest(dim):
    """The shared manifest plus the arenas only the launcher validates.

    The raw-entry harness above feeds the stage body, so it can omit the
    fixed R1-term and readout-linear tables; launch_foundation_stage's
    packet validation requires every slot non-null.
    """

    return [
        *(_arena_manifest(dim)),
        ("r1_term_offsets", 4, "i"),
        ("r1_term_lm1", 4, "i"),
        ("r1_term_lm2", 4, "i"),
        ("r1_term_path", 4, "i"),
        ("r1_term_coefficients", 4 * dim.channels, "s"),
        ("readout_linear", dim.hidden, "d"),
    ]


def _launcher_arena_values(name, count, kind, dim):
    if name in {"r1_term_offsets", "r1_term_lm1", "r1_term_lm2", "r1_term_path"}:
        return np.zeros(count, dtype=np.int64)
    if name == "readout_linear":
        return 0.1 + 0.01 * np.arange(count, dtype=np.float64)
    return _arena_values(name, count, kind, dim)


def _write_launcher_arrays(path, manifest, dim, scalar_size):
    scalar_dtype = np.float32 if scalar_size == 4 else np.float64
    with path.open("wb") as handle:
        for name, count, kind in manifest:
            values = np.asarray(_launcher_arena_values(name, count, kind, dim))
            dtype = scalar_dtype if kind == "s" else _DTYPE[kind]
            handle.write(np.ascontiguousarray(values.astype(dtype)).tobytes())


def _launch_rendered_module(
    tmp_path, stage, precision, scalar, *, primal, separation, packet_scalar_size
):
    """Render, compile, load and launch one stage through the native launcher."""
    compiler = _compiler()
    model = DEFAULT_MODEL
    dim = _dimensions(model)
    manifest = _launcher_arena_manifest(dim)
    variant = HOST_STAGE_VARIANTS[stage]
    module = tmp_path / f"{stage}-{primal}-launcher.cpp"
    module.write_text(
        _launcher_module_source(model, stage, variant, precision, scalar),
        encoding="utf-8",
    )
    library = tmp_path / f"{stage}-{primal}-launcher.so"
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-fopenmp",
            "-fPIC",
            "-shared",
            str(module),
            "-I",
            str(SOURCE_ROOT),
            "-o",
            str(library),
        ],
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, (
        f"{stage}/{precision} launcher module failed to compile:\n"
        f"{compiled.stderr[-4000:]}"
    )
    spec = get_stage_spec(stage, model)
    launch, topology, _extra = effective_launch_topology(
        spec,
        stage=stage,
        variant=variant,
        edge_tile=64,
        model_data=model,
    )
    cache_key = f"{stage}:launcher-pin"
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    # The two stage-cache validators read this record at different depths:
    # validate_foundation_stage_host_cache (mace_jit_operator_module.cpp:990)
    # takes ``key_inputs.build.request`` as the build request, while the
    # device validator validate_foundation_stage_cache (:804, reading
    # ``key_inputs.build.request.request``) wants the target publication's
    # record, whose ``variant`` proves the artifact id. Write the one record
    # at both levels so either validator admits the module.
    stage_request = {"variant": variant, "topology": topology}
    if "edge_tile" in topology:
        stage_request["launch"] = {"edge_tile": topology["edge_tile"]}
    request = {**stage_request, "request": stage_request}
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "cache_key": cache_key,
                "artifact": library.name,
                "artifact_sha256": digest,
                "key_inputs": {"build": {"request": request}},
            }
        )
    )
    arrays = tmp_path / f"{stage}-{primal}-launcher-in.bin"
    _write_launcher_arrays(arrays, manifest, dim, scalar[1])
    replacements = {
        "SCALAR": "float" if scalar[1] == 4 else "double",
        "PACKET_SCALAR_SIZE": int(packet_scalar_size),
        "MODULE_SCALAR_SIZE": scalar[1],
        "SCALAR_KIND": scalar[0],
        "SEPARATION_ELEMENTS": int(separation),
        "PRIMAL": primal,
        "ADJOINT": f"{primal}_adj",
        "ARTIFACT_ID": f"{stage}:{variant}",
        "STRUCTURE_FINGERPRINT": "launcher-pin",
        "TARGET": "host",
        "STAGE": stage,
        "ENTRY_POINT": HOST_STAGE_LAUNCH_ENTRY,
        "CACHE_KEY": cache_key,
        "CUBIN_SHA256": digest,
        "MAX_THREADS": launch["threads"],
        "STAGE_INDEX": spec.launch_id,
        "TOPOLOGY_JSON": json.dumps(json.dumps(topology, separators=(",", ":"))),
    }
    driver = _build_launcher_driver(
        compiler,
        tmp_path,
        _launcher_driver_source(dim, manifest, replacements),
        primal,
    )
    return subprocess.run(
        [str(driver), str(library), str(arrays)],
        capture_output=True,
        text=True,
        timeout=180,
    )


def _m_reverse_span_elements(stage):
    """The declared per-node slab the M-reverse guard must demand, in scalars."""

    _launch, topology, _extra = effective_launch_topology(
        get_stage_spec(stage, DEFAULT_MODEL),
        stage=stage,
        variant=HOST_STAGE_VARIANTS[stage],
        edge_tile=64,
        model_data=DEFAULT_MODEL,
    )
    assert topology["kind"] == "m_node_channel"
    return _NODES * topology["input_components"] * topology["channels"]


def test_fp64_m_reverse_launch_refuses_adjoint_slabs_at_three_quarters_of_the_span(
    tmp_path,
):
    """An FP64 module's alias guard must demand the full double span.

    The guard sizes the slab an M-reverse stage hands to its adjoint by the
    loaded module's scalar width. Under a float-sized span, two slabs
    separated by three quarters of the true double span pass validation and
    overlap; the launch must refuse them by name. Both M-reverse stages are
    covered, one per adjoint family (a0 and a1); the default profile keeps
    only the first parametrisation per function, so the pairs loop here as
    the width matrix does.
    """

    for stage, primal in (("m0_reverse", "a0"), ("m1_reverse", "a1")):
        span = _m_reverse_span_elements(stage)
        separation = 3 * span // 4
        assert span // 2 <= separation < span
        directory = tmp_path / stage
        directory.mkdir()
        launched = _launch_rendered_module(
            directory,
            stage,
            "float64",
            (2, 8),
            primal=primal,
            separation=separation,
            packet_scalar_size=8,
        )
        assert launched.returncode == 30, (
            f"{stage}: the FP64 launch accepted slabs separated by three "
            f"quarters of the true double span: rc={launched.returncode}, "
            f"stderr={launched.stderr[-2000:]}"
        )
        assert "disjoint or exactly aliased" in launched.stderr, stage


def test_launch_accepts_a_matching_packet_over_disjoint_seated_slabs(tmp_path):
    """The refusals are about the span and the width, not the launch path.

    The same launcher route with the module's own scalar width and an
    exactly-one-span separation must launch: this is the control that keeps
    the two refusal pins honest.
    """

    span = _m_reverse_span_elements("m1_reverse")
    launched = _launch_rendered_module(
        tmp_path,
        "m1_reverse",
        "float64",
        (2, 8),
        primal="a1",
        separation=span,
        packet_scalar_size=8,
    )
    assert launched.returncode == 0, launched.stderr[-2000:]


def test_launch_refuses_a_packet_declaring_the_other_scalar_width(tmp_path):
    """The launch packet's scalar-size word must match the module's.

    A module loaded as float64 must refuse a packet whose scalar_size word
    declares float32, naming both values, before any stage arithmetic reads
    the arenas through the wrong width.
    """

    span = _m_reverse_span_elements("m0_reverse")
    launched = _launch_rendered_module(
        tmp_path,
        "m0_reverse",
        "float64",
        (2, 8),
        primal="a0",
        separation=span,
        packet_scalar_size=4,
    )
    assert launched.returncode == 30, (
        "the launch accepted a packet declaring the other scalar width: "
        f"rc={launched.returncode}, stderr={launched.stderr[-2000:]}"
    )
    assert "scalar_size" in launched.stderr
    assert "4" in launched.stderr
    assert "8" in launched.stderr
