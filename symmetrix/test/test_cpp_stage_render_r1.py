"""Byte-parity and determinism tests for the C++ R1 stage renderers.

The R1 family covers the r1_forward / r1_reverse device kernels for every
registry variant, the baseline host bodies, and the host-only eb_tiled and
deterministic variants, routed through the ``_render_stage_source`` binding
the registry uses.  Since the M1 cutover the binding is the production
renderer; the Python R1 renderer was deleted with it.  The digests below
were recorded
at commit 7a4e9f64, where this suite compared the binding byte-for-byte
against the live Python renderer for every cell (Task 8 proof): identical
build request -> identical source bytes.  They now pin the C++ emission
against that recorded oracle.

Beyond the registry matrix, cells pin the routed Task-10 items: the
explicit edge-tile argument (the calculator exposes
direct_foundation_pipeline_edge_tile, so effective_launch_topology can
request the flat variants at 128 — the binding mirrors the Python entry
instead of baking a variant-derived tile) and the three payload-
conditional paths the qualified fixtures never exercise byte-for-byte
(Task 8 review): the interaction-1 spline-point override, the sparse
path resolution (explicit vs row-offset null form), and the ``cg``
coefficient-key fallback.  Payloads are derived from the qualified
models by mutation; digests came from the Python oracle at the same
commit.
"""

import copy
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import symmetrix

STAGES_TEST = Path(__file__).resolve().parent / "test_foundation_pipeline_stages.py"

_RENDER_SCRIPT = """
import json
import sys
import symmetrix
source = symmetrix._render_stage_source(
    sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4],
    int(sys.argv[5]) if len(sys.argv) > 5 else 64)
sys.stdout.write(source)
"""


def _cpp_render(kind, variant, model_path, target, edge_tile=None, extra_env=None):
    environment = dict(os.environ, SYMMETRIX_BACKEND="cpu")
    if extra_env:
        environment.update(extra_env)
    arguments = [
        sys.executable,
        "-c",
        _RENDER_SCRIPT,
        kind,
        variant,
        str(model_path),
        target,
    ]
    if edge_tile is not None:
        arguments.append(str(edge_tile))
    result = subprocess.run(arguments, capture_output=True, text=True, env=environment)
    return result


def _effective_tile(variant, target):
    """The registry's effective launch tile (effective_launch_topology)."""

    return 128 if (target == "sm_120" and variant == "packed_edge") else 64


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """The two qualified shapes as on-disk build-request JSON files."""

    directory = tmp_path_factory.mktemp("cpp-render-r1-models")
    if str(STAGES_TEST.parent) not in sys.path:
        sys.path.insert(0, str(STAGES_TEST.parent))
    from foundation_stage_test_utils import _pipeline_capture_model
    from test_foundation_pipeline_stages import _compact_model

    compact = directory / "compact-c128.json"
    compact.write_text(json.dumps(_compact_model()))
    second = directory / "second-c96.json"
    second.write_text(json.dumps(_pipeline_capture_model(channels=96)))
    return {"c128": compact, "c96": second}


@pytest.fixture(scope="module")
def qualified_models(models):
    return {shape: _load_model(models[shape]) for shape in ("c128", "c96")}


def _render(kind, variant, model, target="sm_120", edge_tile=64):
    return symmetrix._render_stage_source(kind, variant, model, target, edge_tile)


def _load_model(model_path):
    return json.loads(Path(model_path).read_text())


# stage x variant x target matrix mirroring the registry: every reachable
# device variant for both stages, the host baseline pair, the host-only
# eb_tiled pair, the host deterministic reverse, and the device
# deterministic reverse (the source-row walk over the evaluator's index).
CASES = [
    ("r1_forward", "baseline", "sm_120"),
    ("r1_forward", "packed_edge", "sm_120"),
    ("r1_forward", "upstream_v03", "sm_120"),
    ("r1_reverse", "baseline", "sm_120"),
    ("r1_reverse", "sparse_hoist", "sm_120"),
    ("r1_reverse", "sparse_hoist_v4", "sm_120"),
    ("r1_reverse", "upstream_full", "sm_120"),
    ("r1_reverse", "packed_edge", "sm_120"),
    ("r1_reverse", "upstream_v03", "sm_120"),
    ("r1_reverse", "deterministic", "sm_120"),
    ("r1_forward", "baseline", "host"),
    ("r1_reverse", "baseline", "host"),
    ("r1_forward", "eb_tiled", "host"),
    ("r1_reverse", "eb_tiled", "host"),
    ("r1_reverse", "deterministic", "host"),
]

# SHA-256 of the recorded Python-renderer oracle output per (kind, variant,
# target, shape), captured at commit 7a4e9f64 when the live-oracle cells of
# this suite were green (the binding rendered identical bytes for every
# cell).  Device packed_edge cells are recorded at the effective launch
# tile 128 (effective_launch_topology forces 128 for packed_edge).
# The deterministic host reverse cells have no Python oracle: they record the
# first emission of that opt-in variant, which is byte-identical to the
# source-row body of the host-r1-reverse-determinism branch (1973fd81).
#
# Re-derivation procedure: see the note in test_cpp_stage_render_m.py
# (scratch worktree at the recorded oracle commit; same payloads).
#
# staged/mh0-alchemical (merged at 95782325) moved these bodies once: the
# packet's nullable weight pointers (ABI 5, 369720c9) and the R1 weight
# insertions (ced678c1) changed every render. The values below are the
# merged-tree renders; removing exactly those insertions restores every
# 7a4e9f64 oracle digest (seat X1 audit, 63 cells).
# The version-7 tile window bounded every stage body once more (seat T3b,
# Task 2): the receiver loop and guard bounds became packet.row_begin/
# row_count expressions, and the deterministic host reverse's source-row
# CSR enumerates the window's edges, moving every render again.
# The two-layer plan's L4 (15f69fcc) made the second interaction index its
# row slabs by the tile-local row and every per-edge view by the tile edge:
# all 30 cells below, the four TILE128 cells and the seven payload cells
# moved, each audited by reversal (a harness built from 15f69fcc's renderer
# reproduces every old value; the tree's reproduces every new one).
# Moved once more by the ABI 8 slab origin (seat R1): every phi-offset row
# term localizes by packet.slab_row_begin and strides by packet.slab_rows,
# moving every cell except the four upstream_v03 oracle rows (their
# emission keeps the window-only spelling); audited by reversal (the
# reverted render reproduces each previous value, and the base 00ab59e4
# renderer's green run — $TWOL/logs/r1-old-attest.log — reproduces every
# previous pin).
# Moved once more by the commit-2 slab-edge origin (seat R1b): every
# per-edge localization became `edge - packet.slab_edge_begin`, so all 26
# oracle cells, the four TILE128 cells and the seven payload cells moved,
# including the upstream_v03 rows this time (their staged-records emission
# localizes the edge); the deterministic CSR's edge_first stays on the
# window fields. Audited by reversal ($TWOL/scratch/r1/audit.py, the
# reverted render reproduces each previous value; the old side green on the
# pre-edit install, $TWOL/logs/r1b-old-attest.log).
# Moved once more by the deterministic CSR's slab origin (seat R1d): the
# host OpenMP reverse indexes source_rows from packet.slab_edge_begin
# instead of the window's edge_begin, so the two deterministic host cells
# move and every other cell stands.
# Moved once more by Lever 1 (compact device r1_reverse + two-body AllGroups
# specialization + 64-edge 16 KiB deferred staging tile): non-deterministic
# device r1_forward/r1_reverse bodies emit `template<bool AllGroups>` (guard-
# free whole-graph fast path plus runtime split fallback), and deferred device
# r1_reverse caps its parallel staging tile to 64 (16 KiB) with unguarded
# coalesced atomics; every host cell and deterministic device cell stands.
# The width-specialized FP32 warp schedule applies to CUDA baseline forward
# at tile 64 and sm_120 packed reverse. In forward, squared coordinates
# round before summation to preserve exact agreement with block staging.
ORACLE_SHA256 = {
    (
        "r1_forward",
        "baseline",
        "host",
        "c128",
    ): "b75844b5c35a23debfce7aa5c066cadfde4a889e639a2e9e51f2ad6a726e7693",
    (
        "r1_forward",
        "baseline",
        "host",
        "c96",
    ): "2e265f670134481fc3be36e591c07ea4a4afcc40f5ca0c902229c9b86e498bcd",
    (
        "r1_forward",
        "baseline",
        "sm_120",
        "c128",
    ): "9c03944fe9da0d5b53bcea0630bd2c97a4e3dda2fa9161f09580c7d3e0c12f0f",
    (
        "r1_forward",
        "baseline",
        "sm_120",
        "c96",
    ): "7758621d98dc732fe61ea95e8ffc5525c84b329f4523eaeac785bdfb7103d635",
    (
        "r1_forward",
        "eb_tiled",
        "host",
        "c128",
    ): "f875a1c3b53dfa25cb7ded7dc6ffa8ad4a83a07e092f0c754f74863951511ecc",
    (
        "r1_forward",
        "eb_tiled",
        "host",
        "c96",
    ): "4066b827971aa468306c065ac9944b19ba19daf8dc38bf044619ce5477a3ee9e",
    (
        "r1_forward",
        "packed_edge",
        "sm_120",
        "c128",
    ): "966e82470ce723c71c41acca1b2b7cf6f7a250a5e11e72d0bf22258177413579",
    (
        "r1_forward",
        "packed_edge",
        "sm_120",
        "c96",
    ): "916e552750acd9fde3a120421ddc3973fab5e9bd08ba816a38e29c82efed881e",
    (
        "r1_forward",
        "upstream_v03",
        "sm_120",
        "c128",
    ): "4d2b3b022c503ac799e98f68f89978dd240057f3ce29751bf3fc9cf967cd1140",
    (
        "r1_forward",
        "upstream_v03",
        "sm_120",
        "c96",
    ): "c3cd9c69dacb86b39d100d76ca66c79d23af174a45defb70c9d73a72d7d8c4e6",
    (
        "r1_reverse",
        "baseline",
        "host",
        "c128",
    ): "22c6265f9b0aba70b8447fc10c529df7bf968f2efbfd7fc529364c70ebca09ee",
    (
        "r1_reverse",
        "baseline",
        "host",
        "c96",
    ): "4868501d53fe26b5a68d473559c49cd7f6274a1e231a1a351a1e448e42ecd2f9",
    (
        "r1_reverse",
        "baseline",
        "sm_120",
        "c128",
    ): "ab4c3997665ecbc9b7659782298dd5dc04ea8e0854694a00707e25c1877644f0",
    (
        "r1_reverse",
        "baseline",
        "sm_120",
        "c96",
    ): "87df867e89554a4e540aacdc2c563f8ddf5cb59b7333aac62fe25343900d85b0",
    (
        "r1_reverse",
        "deterministic",
        "host",
        "c128",
    ): "85c9d81ae013992721a6b31e09953c853be0d94547e9c8b2f442b7a6b6f79de8",
    (
        "r1_reverse",
        "deterministic",
        "host",
        "c96",
    ): "6f5253521ff5aaadfc1a729dfe34d1d00f892d0182cfbadd6ff345a67707af44",
    (
        "r1_reverse",
        "deterministic",
        "sm_120",
        "c128",
    ): "fcfba6f8c25ef154861d34d2162dfaf72e121873e81f8ebf9bc06ea65723cfc7",
    (
        "r1_reverse",
        "deterministic",
        "sm_120",
        "c96",
    ): "6e507606816e2fe4c3511f1355e1ecce17c3820d39724154f866acd11db487ff",
    # b039b526 moved reverse scratch to the worker and evaluates edge
    # harmonics once per receiver, before the channel loop.
    (
        "r1_reverse",
        "eb_tiled",
        "host",
        "c128",
    ): "c07476d7f1bd5a60c0f9b05c5412b48cde10664348785cc06bba11bf694d6d0d",
    (
        "r1_reverse",
        "eb_tiled",
        "host",
        "c96",
    ): "ac67c111fe1275160d9c6a9ce3a348d9689a4faee9839b4620c9d1a6824be57b",
    (
        "r1_reverse",
        "packed_edge",
        "sm_120",
        "c128",
    ): "a45e31d481c0d02e20316909410bf998df47a427220d2e674f18353b2972356e",
    (
        "r1_reverse",
        "packed_edge",
        "sm_120",
        "c96",
    ): "04a7c44f88e5137b6a87737f6e3e23e6c34a3eca94d2ad1b63366124b95b2d07",
    (
        "r1_reverse",
        "sparse_hoist",
        "sm_120",
        "c128",
    ): "dbde998fe9c5c0f95b839390376b48a2568b8df07445ee3c7e15a033e33e4016",
    (
        "r1_reverse",
        "sparse_hoist",
        "sm_120",
        "c96",
    ): "1491bddbae0ab1013e56b433ff6ba1173da13ee3a088433e426ed66774ad0e2d",
    (
        "r1_reverse",
        "sparse_hoist_v4",
        "sm_120",
        "c128",
    ): "884fc10ee43175116aa5f2754b44f06ecff71eb6456c330d5f7b55ceb95f1e7c",
    (
        "r1_reverse",
        "sparse_hoist_v4",
        "sm_120",
        "c96",
    ): "7a507a29be82a5e0888cc3a5b6f4ce5545a544ed51e22e6eaa62da8fd795cfc3",
    (
        "r1_reverse",
        "upstream_full",
        "sm_120",
        "c128",
    ): "a79adc6afd3c050e7211f05c8e5d7982272b2eb3f4b95ef3ba8a34e500b57202",
    (
        "r1_reverse",
        "upstream_full",
        "sm_120",
        "c96",
    ): "60bdf03d68d5cb1a0fbc8a47fa819b64e79c82c26d57923255b36d9e69f6f4c9",
    (
        "r1_reverse",
        "upstream_v03",
        "sm_120",
        "c128",
    ): "e804399479bd2192b696016000c765b1f7c5b5c3a668f1d57a9bfef71fa05d68",
    (
        "r1_reverse",
        "upstream_v03",
        "sm_120",
        "c96",
    ): "87cc3a8530316ff8137da1802e6bdfaa5e5c32b46826c90f392bea6da77de232",
}


@pytest.mark.parametrize("shape", ["c128", "c96"])
@pytest.mark.parametrize(("kind", "variant", "target"), CASES)
def test_cpp_render_matches_the_recorded_python_oracle(
    models, shape, kind, variant, target
):
    """The parity gate: the emission matches the recorded oracle bytes."""

    result = _cpp_render(
        kind, variant, models[shape], target, _effective_tile(variant, target)
    )
    assert result.returncode == 0, result.stderr
    digest = sha256(result.stdout.encode()).hexdigest()
    expected = ORACLE_SHA256[(kind, variant, target, shape)]
    assert digest == expected, f"{kind}/{variant}/{target}/{shape} render changed"


@pytest.mark.parametrize("shape", ["c128", "c96"])
@pytest.mark.parametrize(("kind", "variant", "target"), CASES)
def test_cpp_render_is_deterministic_across_processes(
    models, shape, kind, variant, target
):
    """Cross-process re-render equality on the C++ side."""
    tile = _effective_tile(variant, target)
    first = _cpp_render(kind, variant, models[shape], target, tile)
    second = _cpp_render(kind, variant, models[shape], target, tile)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout


# Explicit edge-tile argument (Task 10 routed item): baseline (and every
# flat variant) is requestable at 128 through the calculator's
# direct_foundation_pipeline_edge_tile; the recorded oracle rendered the
# same request through the Python entry with edge_tile=128.
TILE128_ORACLE_SHA256 = {
    (
        "r1_forward",
        "c128",
    ): "b82bfbfb3f7fa194c445f7ea51a132349303a0248765df049fff1c32a93350ec",
    (
        "r1_forward",
        "c96",
    ): "33ae5ea0bbacdba7a786a6f04dacbfb7741fd7c2187ea65930d8e94af7e07af5",
    (
        "r1_reverse",
        "c128",
    ): "234466212aca4b907cc653bfa8c0bb81af69f64d4e47bd6cbc2d80ad08d5a374",
    (
        "r1_reverse",
        "c96",
    ): "cb639cf6914fa72e3960d89a300f87010f555d2c70aa2da50b0d66cb70df1787",
}


@pytest.mark.parametrize("shape", ["c128", "c96"])
@pytest.mark.parametrize("kind", ["r1_forward", "r1_reverse"])
def test_cpp_render_baseline_honors_the_explicit_edge_tile(models, shape, kind):
    """Baseline at edge_tile=128 matches the recorded oracle and differs
    from the 64-tile emission for both stages and shapes."""
    model = _load_model(models[shape])
    rendered = _render(kind, "baseline", model, "sm_120", 128)
    digest = sha256(rendered.encode()).hexdigest()
    assert digest == TILE128_ORACLE_SHA256[(kind, shape)]
    assert "constexpr int pipeline_r1_edge_tile = 128;" in rendered
    assert rendered != _render(kind, "baseline", model, "sm_120", 64)


@pytest.mark.parametrize("kind", ["r1_forward", "r1_reverse"])
def test_cpp_render_rejects_unserviceable_edge_tiles(models, kind):
    """The Python 64-or-128 tile guard holds on the C++ side."""
    model = _load_model(models["c128"])
    with pytest.raises(ValueError, match="edge tile must be 64 or 128"):
        _render(kind, "baseline", model, "sm_120", 96)


# Defect regression: the baseline host templates bind their emitted
# constants, staging arrays, and fill-loop bounds to the declared harmonic
# counts (the EB host treatment), not the hardcoded 16/4 literals.  At the
# E=16/S=4 shapes the substituted bytes are unchanged, so every digest pin
# above stays verbatim.
@pytest.mark.parametrize("edge_l_max", (0, 1, 2))
@pytest.mark.parametrize("kind", ("r1_forward", "r1_reverse"))
def test_baseline_host_source_binds_the_declared_harmonics(kind, edge_l_max):
    from test_r1_eb_source_harmonics import _r1_program_model

    model = _r1_program_model(edge_l_max, 0)
    source = _render(kind, "baseline", model, target="host")
    edge_harmonics = (edge_l_max + 1) ** 2
    assert f"constexpr int pipeline_r1_edge_harmonics = {edge_harmonics};" in source
    assert "constexpr int pipeline_r1_edge_harmonics = 16;" not in source
    assert "constexpr int pipeline_r1_source_harmonics = 4;" not in source
    # Per-edge staging arrays and the normalization fill loop are bound by
    # the declared constant, so no shell above the declared l_max is read.
    assert "float s[pipeline_r1_edge_harmonics];" in source
    # The normalization fill loop and the per-edge staging declaration are
    # emitted against the declared bound; a restored 16-wide literal loop
    # passes every digest pin at the E=16/S=4 shapes, so pin the text.
    assert (
        "            for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)" in source
    )
    assert "        float edge_harmonics[pipeline_r1_edge_harmonics];" in source
    if kind == "r1_reverse":
        # The full 16-lane gradient table reads every s[16] lane: the fixed
        # staging zero-fills exactly when the declared count truncates it.
        assert "    float s[16] = {};" in source
        assert "    float s[16];" not in source
        # The reverse gradient staging is sized by the same declared count.
        assert "        float gradients[3 * pipeline_r1_edge_harmonics];" in source


@pytest.mark.parametrize("edge_l_max", (0, 1, 2))
@pytest.mark.parametrize("kind", ("r1_forward", "r1_reverse"))
def test_device_dense_stager_zero_fills_the_s_staging_below_16(kind, edge_l_max):
    """Sub-16 device dense stagers zero-fill the 16-lane s[] staging.

    The 35-term gradient table reads every s[mp] lane up to mp 15 while
    ``pipeline_r1_solid_harmonics`` writes only s[0..E-1], so the extra
    lanes are indeterminate unless the declaration zero-fills.  The host
    templates zero-fill below the bound since 95c40abd; the device head
    must match.  At E=16 the digest pins above keep today's bytes.
    """
    from test_r1_eb_source_harmonics import _r1_program_model

    model = _r1_program_model(edge_l_max, 0)
    source = _render(kind, "baseline", model, target="sm_120")
    edge_harmonics = (edge_l_max + 1) ** 2
    assert f"constexpr int pipeline_r1_edge_harmonics = {edge_harmonics};" in source
    assert "    float s[16] = {};" in source
    assert "    float s[16];" not in source


# Payload-conditional paths (Task 8 review; Task 10 routed item).  The
# qualified models carry terms WITHOUT an explicit "path" (the row-offset
# null resolution is the default) and WITH "coefficient" keys, so the
# uncovered directions are the explicit-path form, the interaction-1
# spline-point override, and the "cg" key fallback.  Recorded digests from
# the Python oracle at commit 7a4e9f64.
PAYLOAD_ORACLE_SHA256 = {
    "spline_override": "c8ac5ce396b29d3ef71e2d928a1855f926e8623bbc80997a7537c71979f7e716",
    "spline_override_c96": "f6484dfb2cdae1c21ba6cb4542feb4b3f6dc0633b7ba16f58da9f43c97dc35d3",
    "spline_override_equal_count": "a79adc6afd3c050e7211f05c8e5d7982272b2eb3f4b95ef3ba8a34e500b57202",
    "path_explicit_c128": "dbde998fe9c5c0f95b839390376b48a2568b8df07445ee3c7e15a033e33e4016",
    "path_explicit_c96": "1491bddbae0ab1013e56b433ff6ba1173da13ee3a088433e426ed66774ad0e2d",
    "cg_fallback": "ab4c3997665ecbc9b7659782298dd5dc04ea8e0854694a00707e25c1877644f0",
    "cg_fallback_c96": "87df867e89554a4e540aacdc2c563f8ddf5cb59b7333aac62fe25343900d85b0",
}


def _spline_override(model, points):
    mutated = copy.deepcopy(model)
    mutated["compact_radial"]["num_spline_points_by_interaction"] = {"1": points}
    return mutated


def _explicit_paths(model):
    from symmetrix.foundation_pipeline_shape import _static_program

    mutated = copy.deepcopy(model)
    program = _static_program(mutated)
    terms = mutated["execution_contracts"]["R1"]["sparse_coupling"]["terms"]
    assert all("path" not in term for term in terms)
    assert len(program["terms"]) == len(terms)
    for term, resolved in zip(terms, program["terms"]):
        term["path"] = resolved["path"]
    return mutated


def _cg_terms(model):
    mutated = copy.deepcopy(model)
    terms = mutated["execution_contracts"]["R1"]["sparse_coupling"]["terms"]
    for term in terms:
        assert "coefficient" in term
        term["cg"] = term.pop("coefficient")
    return mutated


def test_spline_override_changes_the_baked_interval_count(qualified_models):
    """The interaction-1 override re-bakes the deferred spline immediates."""

    model = _spline_override(qualified_models["c128"], 32)
    rendered = _render("r1_reverse", "upstream_full", model)
    digest = sha256(rendered.encode()).hexdigest()
    assert digest == PAYLOAD_ORACLE_SHA256["spline_override"]
    assert "constexpr int pipeline_r1_spline_intervals = 31;" in rendered
    # The default-path emission bakes the shared 16-point count.
    plain = _render("r1_reverse", "upstream_full", qualified_models["c128"])
    assert "constexpr int pipeline_r1_spline_intervals = 15;" in plain
    assert digest != sha256(plain.encode()).hexdigest()
    # An override equal to the shared count is the shared grid.
    equal = _spline_override(
        qualified_models["c128"],
        qualified_models["c128"]["compact_radial"]["num_spline_points"],
    )
    equal_render = _render("r1_reverse", "upstream_full", equal)
    assert (
        sha256(equal_render.encode()).hexdigest()
        == PAYLOAD_ORACLE_SHA256["spline_override_equal_count"]
    )
    assert equal_render == plain
    # The second shape qualifies too.
    c96 = _render(
        "r1_reverse", "upstream_full", _spline_override(qualified_models["c96"], 32)
    )
    assert (
        sha256(c96.encode()).hexdigest() == PAYLOAD_ORACLE_SHA256["spline_override_c96"]
    )


def test_sparse_path_resolution_agrees_for_both_forms(qualified_models):
    """Explicit per-term paths and the row-offset null resolution agree.

    The qualified fixtures ship terms without ``path`` (the null form), so
    the explicit form is the uncovered direction: stamping the resolved
    paths back onto the terms must leave the emission byte-identical.
    """

    for shape in ("c128", "c96"):
        explicit = _explicit_paths(qualified_models[shape])
        rendered = _render("r1_reverse", "sparse_hoist", explicit)
        assert (
            sha256(rendered.encode()).hexdigest()
            == PAYLOAD_ORACLE_SHA256[f"path_explicit_{shape}"]
        )
        null_form = _render("r1_reverse", "sparse_hoist", qualified_models[shape])
        assert rendered == null_form


def test_cg_key_fallback_matches_coefficient_form(qualified_models):
    """Terms keyed by ``cg`` resolve to the same coefficients."""

    for shape, key in (("c128", "cg_fallback"), ("c96", "cg_fallback_c96")):
        model = _cg_terms(qualified_models[shape])
        terms = model["execution_contracts"]["R1"]["sparse_coupling"]["terms"]
        assert all("coefficient" not in term for term in terms)
        rendered = _render("r1_reverse", "baseline", model)
        assert sha256(rendered.encode()).hexdigest() == PAYLOAD_ORACLE_SHA256[key]
        qualified = _render("r1_reverse", "baseline", qualified_models[shape])
        assert rendered == qualified


@pytest.mark.parametrize(
    ("stage", "variant", "tile", "slots", "cuda_reverse_digest"),
    [
        (
            "r1_forward",
            "baseline",
            64,
            4,
            None,
        ),
        (
            "r1_reverse",
            "packed_edge",
            128,
            3,
            "3ba0bff01bb984f33cd13684e8def17725af6be2963eb5c26ead91d159f6834c",
        ),
    ],
)
def test_r1_warp_rows_are_shape_precision_and_target_specific(
    qualified_models, stage, variant, tile, slots, cuda_reverse_digest
):
    from foundation_stage_test_utils import _pipeline_capture_model

    model = qualified_models["c128"]
    fallback = _render(stage, variant, model, "gfx1151", tile)
    assert "__syncwarp();" not in fallback
    source = _render(stage, variant, model, "sm_120", tile)
    assert f"pipeline_r1_warp_tile = {slots};" in source
    assert "storage[threadIdx.x / 32]" in source
    assert source.count("__syncwarp();") == 2
    assert "__syncthreads();" not in source
    other_cuda_targets = (
        "sm_50",
        "sm_52",
        "sm_53",
        "sm_60",
        "sm_61",
        "sm_70",
        "sm_72",
        "sm_75",
        "sm_80",
        "sm_86",
        "sm_87",
        "sm_89",
        "sm_90",
        "sm_100",
    )
    for target in other_cuda_targets:
        rendered = _render(stage, variant, model, target, tile)
        if stage == "r1_forward":
            assert rendered == source, target
        else:
            assert "__syncthreads();" in rendered
            assert "pipeline_r1_warp_tile" not in rendered
            assert sha256(rendered.encode()).hexdigest() == cuda_reverse_digest, target
    alternate_tile = _render(stage, variant, model, "sm_86", 128)
    assert "__syncthreads();" in alternate_tile
    double = symmetrix._render_stage_source(stage, variant, model, "sm_120", tile, 2, 8)
    # The model-width schedules own one warp per full channel slice.
    # PR84's wide model also follows this qualified default on sm120.
    for shaped_model in (
        qualified_models["c96"],
        _pipeline_capture_model(channels=256),
    ):
        wide = _render(stage, variant, shaped_model, "sm_120", tile)
        assert "pipeline_r1_warp_tile" in wide
        assert "__syncwarp();" in wide
        assert "__syncthreads();" not in wide
    for other in (alternate_tile, double):
        assert "__syncwarp();" not in other
        assert "__syncthreads();" in other


@pytest.mark.parametrize("channels", range(32, 257, 32))
def test_r1_row_schedule_uses_one_warp_per_channel_slice(channels):
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(channels=channels)
    warps = channels // 32
    for stage, default, tile in (
        ("r1_forward", "baseline", 64),
        ("r1_reverse", "packed_edge", 128),
    ):
        warp = _render(stage, "warp_rows", model)
        block = _render(stage, "block_rows", model)
        entry = f"symmetrix_foundation_{stage}"
        for variant, count in (("adaptive_rows", 2), ("autotune_rows", 7)):
            source = _render(stage, variant, model)
            assert block in source
            assert warp.replace(entry, f"{entry}_warp") in source
            assert source.count('extern "C" __global__') == count
            if variant == "autotune_rows":
                # Each entry follows its own device helpers. Match each
                # specialization only within the corresponding source slice.
                _, marker, remaining = source.partition(f"void {entry}_warp(")
                assert marker
                for symbol, specialization in (
                    ("r1_b16", "tile_begin += 16"),
                    ("r1_w2", "pipeline_r1_warp_tile = 2;"),
                    ("r1_w8", "pipeline_r1_warp_tile = 8;"),
                    ("r1_wu2", "#pragma unroll 2"),
                    ("r1_bu2", "#pragma unroll 2"),
                ):
                    helpers, marker, remaining = remaining.partition(f"void {symbol}(")
                    assert marker and specialization in helpers, symbol
                    if symbol.startswith("r1_w"):
                        assert "__syncwarp();" in helpers
                    else:
                        assert "__syncthreads();" in helpers
        assert _render(stage, default, model, "sm_120", tile) == warp
        assert _render(stage, default, model, "sm_80", tile) == (
            warp if stage == "r1_forward" else block
        )
        assert _render(stage, "warp_rows", model, "sm_80") == warp
        assert f"const long long warp = {warps}LL * blockIdx.x" in warp
        assert f"PipelineR1Stage storage[{warps}]" in warp
        if stage == "r1_forward":
            for axis in "xyz":
                square = f"__fmul_rn({axis}, {axis})"
                assert square in warp and square in block
        assert f"__launch_bounds__({channels}" in warp
        assert "__syncwarp();" in warp and "__syncthreads();" not in warp
        assert "__syncthreads();" in block and "__syncwarp();" not in block
        if channels == 32:
            assert "tile_begin += pipeline_r1_channels" in block


def test_r1_sparse_angular_program_uses_only_declared_components():
    from test_r1_eb_source_harmonics import _r1_program_model

    model = _r1_program_model(3, 0)
    for variant in ("warp_rows", "block_rows"):
        source = _render("r1_reverse", variant, model)
        assert " * angular_8;" in source
        assert " * angular_1;" not in source


@pytest.mark.parametrize(
    "variant", ["warp_rows", "block_rows", "adaptive_rows", "autotune_rows"]
)
def test_explicit_r1_row_schedules_require_cuda_fp32(qualified_models, variant):
    model = qualified_models["c96"]
    for stage in ("r1_forward", "r1_reverse"):
        with pytest.raises(ValueError, match="CUDA FP32"):
            _render(stage, variant, model, "gfx1151")
        with pytest.raises(ValueError, match="CUDA FP32"):
            symmetrix._render_stage_source(stage, variant, model, "sm_120", 64, 2, 8)


def test_cpp_render_topology_follows_the_build_request(models):
    """The 96-channel request carries through both targets."""
    device = _cpp_render("r1_forward", "baseline", models["c96"], "sm_120")
    host = _cpp_render("r1_reverse", "baseline", models["c96"], "host")
    assert device.returncode == 0, device.stderr
    assert host.returncode == 0, host.stderr
    assert "pipeline_r1_channels = 96" in device.stdout
    assert "pipeline_r1_channels = 96" in host.stdout


def test_cpp_render_rejects_device_eb_tiled_by_name(models):
    """The host-only variant carries the registry's named device reject."""
    result = _cpp_render("r1_forward", "eb_tiled", models["c128"], "sm_120")
    assert result.returncode != 0
    assert (
        "foundation stage r1_forward variant 'eb_tiled' is host-only; "
        "request it on the host target" in result.stderr
    )


# The deterministic device reverse body: the source-row walk over the
# evaluator's index.  The variant ports the host source-row CSR body to
# the device target with whole-module's ownership, so its kernel takes
# the two index pointers after the packet and no atomicAdd touches
# h1_adj — one block per source row accumulates its row and writes every
# element once — nor directed_forces: the per-edge force keeps the
# packed_edge terms, but each warp stages its three components into
# shared memory indexed by slot parity behind one barrier per edge slot,
# and one thread per component folds the warps in ascending warp order
# with a single plain read-add-write.  The packed_edge bytes are pinned
# by the oracle cells above; this test pins the ownership properties of
# the deterministic body.
def test_cpp_render_r1_reverse_deterministic_device_walks_source_rows(models):
    """The deterministic device body owns source rows and never atomics
    into h1_adj or directed_forces."""

    model = _load_model(models["c128"])
    source = _render("r1_reverse", "deterministic", model, "sm_120")
    assert (
        "void symmetrix_foundation_r1_reverse(\n"
        "    SymmetrixFoundationPipelineArgsV1 packet,\n"
        "    const int* source_row_offsets, const int* source_row_edges)" in source
    ), "the deterministic reverse kernel must take the index pointers"
    # No atomic add anywhere on the h1 adjoint or the directed forces:
    # the row's single writer accumulates in registers and stores once,
    # and the force tail's single fold is a plain read-add-write.
    for line in source.splitlines():
        if "atomicAdd" in line:
            assert "h1_adj" not in line, f"atomic on h1_adj: {line}"
            assert "directed_forces" not in line, f"atomic on directed_forces: {line}"
    # The row walk reads the evaluator's index, in its order, one block per
    # source row, and resolves each edge's receiver from the receiver CSR.
    assert "source_row_offsets[source_row]" in source
    assert "source_row_offsets[source_row + 1]" in source
    assert "staged_receiver[slot]" in source
    assert "packet.receiver_offsets[mid] <= edge" in source
    # The deterministic force tail: the warps stage their partials through
    # the butterfly into a shared buffer indexed by slot parity, one
    # barrier per edge slot orders every warp's staging write before the
    # fold reads it, and one thread per component sums the warps in
    # ascending order (the warp count derived from the channel count)
    # and adds once — the old tail's atomic helper call is gone.
    assert "pipeline_r1_warp_tile" not in source
    assert "pipeline_r1_warp_force_stage(" in source
    assert "force_partials[2][pipeline_r1_channels / 32][3]" in source
    assert "force_partials[slot & 1]" in source
    assert "for (int warp = 1; warp < pipeline_r1_channels / 32;" in source
    assert "pipeline_r1_warp_force(packet.directed_forces" not in source
    staging = source.index("force_partials[slot & 1]")
    barrier = source.index("__syncthreads();", staging)
    folded = source.index("packet.directed_forces[3 * edge + component] +=", barrier)
    assert staging < barrier < folded


def test_cpp_render_rejects_unsupported_host_variant(models):
    """Host requests keep the registry's supported-variants message."""
    result = _cpp_render("r1_reverse", "sparse_hoist", models["c128"], "host")
    assert result.returncode != 0
    assert "the host stage target currently supports only" in result.stderr
    assert "r1_reverse/baseline,eb_tiled,deterministic" in result.stderr


def test_cpp_render_rejects_unknown_stage(models):
    result = _cpp_render("r2_forward", "baseline", models["c128"], "sm_120")
    assert result.returncode != 0
    assert "unknown stage kind" in result.stderr


def _mutated_r1_model(models, tmp_path, name, **mutations):
    """A compact-model copy with contract harmonic fields overridden."""
    import copy

    from test_foundation_pipeline_stages import _compact_model

    model = copy.deepcopy(_compact_model())
    contract = model["execution_contracts"]["R1"]
    for key, value in mutations.items():
        contract[key]["l_max"] = value
    path = tmp_path / f"cpp-render-r1-{name}.json"
    path.write_text(json.dumps(model))
    return path


@pytest.mark.parametrize(
    ("mutations", "match"),
    (
        ({"edge_harmonics": 4}, "edge_harmonics.l_max at most 3"),
        ({"edge_harmonics": -1}, "edge l_max must be an integer >= 0"),
        ({"edge_harmonics": True}, "edge l_max must be an integer >= 0"),
        ({"source_harmonics": 3}, "source_harmonics.l_max at most 2"),
        ({"source_harmonics": -2}, "source l_max must be an integer >= 0"),
    ),
)
def test_cpp_render_r1_refuses_out_of_range_l_max_by_name(
    models, tmp_path, mutations, match
):
    name = "-".join(f"{k}{v}" for k, v in mutations.items())
    path = _mutated_r1_model(models, tmp_path, f"bad-{name}", **mutations)
    result = _cpp_render("r1_forward", "baseline", path, "host")
    assert result.returncode != 0
    assert match in result.stderr


def test_cpp_render_r1_admits_source_l2_with_derived_h1_static(models, tmp_path):
    """Source l_max=2 (9 harmonics) renders with the derived l=0..2 shell
    walk in the host EB h1 offset and the truncated source staging."""

    path = _mutated_r1_model(models, tmp_path, "source-l2", source_harmonics=2)
    for kind in ("r1_forward", "r1_reverse"):
        result = _cpp_render(kind, "eb_tiled", path, "host")
        assert result.returncode == 0, result.stderr
        source = result.stdout
        assert "while ((l + 1) * (l + 1) <= lm2) ++l;" in source
        assert "const int l = lm2 < 1 ? 0 : 1;" not in source

    baseline = _cpp_render("r1_forward", "eb_tiled", models["c128"], "host")
    assert baseline.returncode == 0
    assert "const int l = lm2 < 1 ? 0 : 1;" in baseline.stdout


# ---------------------------------------------------------------------------
# The second interaction's tile window
#
# Under a tile window the r1 bodies index their row slabs (phi1, phi1_adj and
# the a1 adjoint) by the tile-local row with the window's stride, read h1 and
# add into h1_adj at the global source row with the graph's stride, and index
# every per-edge view by the tile edge. The cases below compile the rendered
# host body and launch it twice: once over the full window and once over a
# partial window whose edges are the full run's edges of its rows. The full
# window is the untiled route, whose arithmetic the recorded digests above and
# the staged parity gates own, so it is the oracle for the windowed rows.
# ---------------------------------------------------------------------------

# The phi1 path table of the two-species capture model: paths per angular
# order and their cumulative component offsets (the packet's phi_paths and
# phi_offsets, A1_weights extents per l). The sum of (2l+1)*paths is the
# rendered output-component count, asserted where the shape is read.
_R1_WINDOW_PHI_PATHS = (2, 3, 3, 2)
_R1_WINDOW_PHI_OFFSETS = (0, 2, 11, 26)
# h1 keeps one path per angular order: its row slab is node-major.
_R1_WINDOW_H1_PATHS = (1, 1, 1, 1)
# The adjoint's untouched-row sentinel: h1_adj is accumulated into.
_R1_WINDOW_H1_SENTINEL = 0.5
_R1_WINDOW_INTERVALS = 2
_R1_WINDOW_TYPES = 2
_R1_WINDOW_NODES = 6
# One edge range per row of a six-row graph; the partial window rows [2, 5)
# own the compact edges [3, 8).
_R1_WINDOW_RECEIVERS = (0, 2, 3, 5, 8, 9, 12)
_R1_WINDOW_ROWS = (2, 3)

_ABI_HEADER = (
    Path(__file__).resolve().parents[1]
    / "source"
    / "symmetrix"
    / "foundation_pipeline_abi.h"
)

_R1_WINDOW_DRIVER = r"""
#include "foundation_pipeline_abi.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1* packet);

namespace {

template <typename T>
void read_block(std::FILE* input, std::vector<T>& values)
{
    if (std::fread(values.data(), sizeof(T), values.size(), input)
        != values.size())
        std::exit(11);
}

template <typename T>
void write_block(std::FILE* output, const std::vector<T>& values)
{
    if (std::fwrite(values.data(), sizeof(T), values.size(), output)
        != values.size())
        std::exit(12);
}

} // namespace

int main(int argc, char** argv)
{
    // argv: input arena, output arena, row_begin, row_count, edge_begin,
    // edge_count. The window is the only thing the two launches differ in.
    if (argc != 7)
        return 2;
    const long long row_begin = std::atoll(argv[3]);
    const long long row_count = std::atoll(argv[4]);
    const long long edge_begin = std::atoll(argv[5]);
    const long long edge_count = std::atoll(argv[6]);
    std::FILE* input = std::fopen(argv[1], "rb");
    if (!input)
        return 3;
    std::vector<std::int32_t> receiver_offsets(@@NODES@@ + 1);
    std::vector<std::int32_t> source_rows(@@EDGES@@);
    std::vector<std::int32_t> pair_types(@@EDGES@@);
    std::vector<std::int32_t> r1_spline_intervals(@@EDGES@@);
    std::vector<std::int32_t> phi_offsets(4);
    std::vector<std::int32_t> phi_paths(4);
    std::vector<float> geometry(4 * @@EDGES@@);
    std::vector<float> r1_spline_coordinates(@@EDGES@@);
    std::vector<float> r1_coefficients(@@COEFFICIENTS@@);
    std::vector<float> h1(@@H1@@);
    std::vector<float> phi1(@@SLAB@@);
    std::vector<float> phi1_adj(@@SLAB@@);
    std::vector<float> h1_adj(@@H1@@);
    std::vector<float> directed_forces(3 * @@EDGES@@);
    read_block(input, receiver_offsets);
    read_block(input, source_rows);
    read_block(input, pair_types);
    read_block(input, r1_spline_intervals);
    read_block(input, phi_offsets);
    read_block(input, phi_paths);
    read_block(input, geometry);
    read_block(input, r1_spline_coordinates);
    read_block(input, r1_coefficients);
    read_block(input, h1);
    read_block(input, phi1);
    read_block(input, phi1_adj);
    read_block(input, h1_adj);
    read_block(input, directed_forces);
    std::fclose(input);

    SymmetrixFoundationPipelineArgsV1 packet{};
    packet.struct_size = sizeof(packet);
    packet.abi_version = SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1;
    packet.scalar_size = 4;
    packet.nodes = @@NODES@@;
    packet.edges = @@EDGES@@;
    packet.types = @@TYPES@@;
    packet.active_types = @@TYPES@@;
    packet.basis_width = 8;
    packet.r0_intervals = @@INTERVALS@@;
    packet.r1_intervals = @@INTERVALS@@;
    packet.r0_h = 0.5;
    packet.r0_min = 0.0;
    packet.r1_h = 0.5;
    packet.r1_min = 0.0;
    packet.cutoff = 10.0;
    packet.row_begin = row_begin;
    packet.row_count = row_count;
    packet.edge_begin = edge_begin;
    packet.edge_count = edge_count;
    // Slab origin (ABI 8): this driver models one tiled-walk launch, so
    // the slab is the window itself.
    packet.slab_row_begin = row_begin;
    packet.slab_rows = row_count;
    packet.slab_edge_begin = edge_begin;
    packet.receiver_offsets = receiver_offsets.data();
    packet.source_rows = source_rows.data();
    packet.pair_types = pair_types.data();
    packet.r1_spline_intervals = r1_spline_intervals.data();
    packet.r1_spline_coordinates = r1_spline_coordinates.data();
    packet.geometry = geometry.data();
    packet.phi_offsets = phi_offsets.data();
    packet.phi_paths = phi_paths.data();
    packet.r1_coefficients = r1_coefficients.data();
    packet.h1 = h1.data();
    packet.phi1 = phi1.data();
    packet.phi1_adj = phi1_adj.data();
    packet.h1_adj = h1_adj.data();
    packet.directed_forces = directed_forces.data();
    symmetrix_foundation_stage_launch_v1(&packet);

    std::FILE* output = std::fopen(argv[2], "wb");
    if (!output)
        return 4;
    write_block(output, receiver_offsets);
    write_block(output, source_rows);
    write_block(output, pair_types);
    write_block(output, r1_spline_intervals);
    write_block(output, phi_offsets);
    write_block(output, phi_paths);
    write_block(output, geometry);
    write_block(output, r1_spline_coordinates);
    write_block(output, r1_coefficients);
    write_block(output, h1);
    write_block(output, phi1);
    write_block(output, phi1_adj);
    write_block(output, h1_adj);
    write_block(output, directed_forces);
    std::fclose(output);
    return 0;
}
"""


def _r1_window_model():
    """The two-layer, two-species capture model the windowed cases run."""

    from foundation_stage_test_utils import _pipeline_capture_model

    return _pipeline_capture_model(atomic_numbers=(1, 8), channels=128)


def _r1_window_shape(source):
    """The channels, components and path counts the rendered body bakes."""

    import re

    channels = int(
        re.search(r"constexpr int pipeline_r1_channels = (\d+);", source).group(1)
    )
    components = int(
        re.search(
            r"constexpr int pipeline_r1_output_components = (\d+);", source
        ).group(1)
    )
    path_count = int(
        re.search(r"constexpr int pipeline_r1_path_count = (\d+);", source).group(1)
    )
    assert (
        sum((2 * l + 1) * p for l, p in enumerate(_R1_WINDOW_PHI_PATHS)) == components
    )
    return channels, components, path_count


def _slab_blocks(slab, nodes, channels, paths):
    """Per-angular-order views of an l-major row slab, rows as blocks."""

    blocks = []
    start = 0
    for l, order_paths in enumerate(paths):
        width = (2 * l + 1) * order_paths * channels
        blocks.append(slab[start : start + nodes * width].reshape(nodes, width))
        start += nodes * width
    assert start == slab.size, "slab extent does not follow the path table"
    return blocks


def _r1_window_dataset(channels, components, path_count):
    """The full-window arena: a six-row graph with twelve compact edges."""

    rng = np.random.default_rng(20261210)
    nodes = _R1_WINDOW_NODES
    edges = _R1_WINDOW_RECEIVERS[-1]
    h1_components = sum(2 * l + 1 for l in range(4) if l * l < 16)
    slab = nodes * components * channels
    h1_extent = nodes * h1_components * channels
    ux = rng.uniform(-1.0, 1.0, edges).astype(np.float32)
    uy = rng.uniform(-1.0, 1.0, edges).astype(np.float32)
    uz = rng.uniform(-1.0, 1.0, edges).astype(np.float32)
    radius = rng.uniform(0.5, 2.0, edges).astype(np.float32)
    return {
        "receiver_offsets": np.array(_R1_WINDOW_RECEIVERS, dtype=np.int32),
        "source_rows": rng.integers(0, nodes, edges).astype(np.int32),
        "pair_types": rng.integers(
            0, _R1_WINDOW_TYPES * _R1_WINDOW_TYPES, edges
        ).astype(np.int32),
        "r1_spline_intervals": rng.integers(0, _R1_WINDOW_INTERVALS, edges).astype(
            np.int32
        ),
        "phi_offsets": np.array(_R1_WINDOW_PHI_OFFSETS, dtype=np.int32),
        "phi_paths": np.array(_R1_WINDOW_PHI_PATHS, dtype=np.int32),
        "geometry": np.stack((ux, uy, uz, radius), axis=1).reshape(-1),
        "r1_spline_coordinates": rng.uniform(-0.9, 0.9, edges).astype(np.float32),
        "r1_coefficients": rng.uniform(
            -0.5,
            0.5,
            4 * _R1_WINDOW_INTERVALS * 4 * path_count * channels,
        ).astype(np.float32),
        "h1": rng.uniform(-1.0, 1.0, h1_extent).astype(np.float32),
        "phi1": np.full(slab, np.nan, dtype=np.float32),
        "phi1_adj": np.full(slab, np.nan, dtype=np.float32),
        # h1_adj is accumulated into (reverse_begin zeroes it, then every
        # r1_reverse adds), so its untouched rows are pinned by a finite
        # sentinel: a NaN poison could not tell an addition from a skip.
        "h1_adj": np.full(h1_extent, _R1_WINDOW_H1_SENTINEL, dtype=np.float32),
        # directed_forces is accumulated into (the reverses add), so its
        # untouched slots are pinned by finite zeros: a NaN seat would keep
        # a foreign write invisible.
        "directed_forces": np.zeros(3 * edges, dtype=np.float32),
    }


def _best_effort_compiler():
    import shutil

    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a host C++ compiler is required")
    return compiler


_ARENA_ORDER = (
    ("receiver_offsets", np.int32, lambda shape: _R1_WINDOW_NODES + 1),
    ("source_rows", np.int32, lambda shape: shape["edges"]),
    ("pair_types", np.int32, lambda shape: shape["edges"]),
    ("r1_spline_intervals", np.int32, lambda shape: shape["edges"]),
    ("phi_offsets", np.int32, lambda shape: 4),
    ("phi_paths", np.int32, lambda shape: 4),
    ("geometry", np.float32, lambda shape: 4 * shape["edges"]),
    ("r1_spline_coordinates", np.float32, lambda shape: shape["edges"]),
    ("r1_coefficients", np.float32, lambda shape: shape["coefficients"]),
    ("h1", np.float32, lambda shape: shape["h1"]),
    ("phi1", np.float32, lambda shape: shape["slab"]),
    ("phi1_adj", np.float32, lambda shape: shape["slab"]),
    ("h1_adj", np.float32, lambda shape: shape["h1"]),
    ("directed_forces", np.float32, lambda shape: 3 * shape["edges"]),
)


def _window_module(kind, model, directory, shape):
    """Render, compile and link the host body and its arena driver."""

    from symmetrix.foundation_pipeline_stages import foundation_stage_abi_header

    tag = f"{kind}-{shape['edges']}-{shape['slab']}"
    executable = directory / f"{tag}-window"
    if executable.exists():
        return executable
    module = directory / f"{tag}-window-module.cpp"
    module.write_text(
        foundation_stage_abi_header(_ABI_HEADER.read_text(encoding="utf-8"), "float32")
        + "\n"
        + _render(kind, "baseline", model, target="host"),
        encoding="utf-8",
    )
    driver = directory / f"{kind}-window-driver.cpp"
    text = _R1_WINDOW_DRIVER
    for name, value in (
        ("NODES", _R1_WINDOW_NODES),
        ("EDGES", shape["edges"]),
        ("TYPES", _R1_WINDOW_TYPES),
        ("INTERVALS", _R1_WINDOW_INTERVALS),
        ("COEFFICIENTS", shape["coefficients"]),
        ("H1", shape["h1"]),
        ("SLAB", shape["slab"]),
    ):
        text = text.replace(f"@@{name}@@", str(value))
    assert "@@" not in text, "unreplaced window driver placeholder"
    driver.write_text(text, encoding="utf-8")
    compiled = subprocess.run(
        [
            _best_effort_compiler(),
            "-std=c++20",
            "-O2",
            "-fopenmp",
            str(module),
            str(driver),
            "-I",
            str(_ABI_HEADER.parent),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, (
        f"{kind} windowed host body failed to compile:\n" f"{compiled.stderr[-4000:]}"
    )
    return executable


def _write_arena(path, arrays, shape):
    with path.open("wb") as handle:
        for name, dtype, extent in _ARENA_ORDER:
            values = np.ascontiguousarray(arrays[name].astype(dtype))
            assert values.size == extent(shape), name
            values.tofile(handle)


def _read_arena(path, shape):
    arrays = {}
    with path.open("rb") as handle:
        for name, dtype, extent in _ARENA_ORDER:
            count = extent(shape)
            data = np.fromfile(handle, dtype=dtype, count=count)
            assert data.size == count, name
            arrays[name] = data
    return arrays


def _run_window(
    kind,
    model,
    directory,
    dataset,
    shape,
    window,
    tag,
    slabs=None,
    slab_rows=None,
):
    """Launch the rendered body over one window and return the arena.

    The per-edge views carry the window's own slice of the stream in their
    first ``edge_count`` entries — the layout the fill hands a tile — and
    the rest of the graph's edge extent stays poisoned, so an edge write
    outside the window is visible instead of corrupting the arena. The row
    slabs are whatever the caller seats for this run.
    """

    edge_begin, edge_count = window[2], window[3]
    rows = _R1_WINDOW_NODES if slab_rows is None else slab_rows
    run_shape = dict(shape)
    run_shape["slab"] = rows * shape["components"] * shape["channels"]
    arrays = {}
    for name in (
        "source_rows",
        "pair_types",
        "r1_spline_intervals",
        "r1_spline_coordinates",
    ):
        values = np.zeros(shape["edges"], dtype=dataset[name].dtype)
        values[:edge_count] = dataset[name][edge_begin : edge_begin + edge_count]
        arrays[name] = values
    geometry = np.zeros(4 * shape["edges"], dtype=np.float32)
    geometry[: 4 * edge_count] = dataset["geometry"][
        4 * edge_begin : 4 * (edge_begin + edge_count)
    ]
    arrays["geometry"] = geometry
    forces = np.zeros(3 * shape["edges"], dtype=np.float32)
    forces[: 3 * edge_count] = dataset["directed_forces"][
        3 * edge_begin : 3 * (edge_begin + edge_count)
    ]
    arrays["directed_forces"] = forces
    for name in (
        "receiver_offsets",
        "phi_offsets",
        "phi_paths",
        "r1_coefficients",
        "h1",
        "phi1",
        "phi1_adj",
        "h1_adj",
    ):
        arrays[name] = dataset[name]
    arrays.update(slabs or {})
    for name in ("phi1", "phi1_adj"):
        if arrays[name].size != run_shape["slab"]:
            # A slab this run does not write: seat its poison at the run's
            # own extent.
            arrays[name] = np.full(run_shape["slab"], np.nan, dtype=np.float32)
    executable = _window_module(kind, model, directory, run_shape)
    arena = directory / f"{kind}-{tag}-in.bin"
    result = directory / f"{kind}-{tag}-out.bin"
    _write_arena(arena, arrays, run_shape)
    launched = subprocess.run(
        [str(executable), str(arena), str(result)] + [str(value) for value in window],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert (
        launched.returncode == 0
    ), f"{kind} windowed launch failed:\n{launched.stderr[-4000:]}"
    return _read_arena(result, run_shape)


def _window_arena_shape(channels, components, path_count, edges):
    return {
        "edges": edges,
        "channels": channels,
        "components": components,
        "coefficients": 4 * _R1_WINDOW_INTERVALS * 4 * path_count * channels,
        "h1": _R1_WINDOW_NODES
        * sum(2 * l + 1 for l in range(4) if l * l < 16)
        * channels,
        "slab": _R1_WINDOW_NODES * components * channels,
    }


def _r1_window_setup():
    model = _r1_window_model()
    source = _render("r1_forward", "baseline", model, target="host")
    channels, components, path_count = _r1_window_shape(source)
    shape = _window_arena_shape(
        channels, components, path_count, _R1_WINDOW_RECEIVERS[-1]
    )
    return model, channels, components, path_count, shape


def test_r1_forward_under_a_window_writes_tile_local_rows(tmp_path):
    """The windowed forward writes phi1's tile-local rows from the global h1."""

    model, channels, _components, _paths, shape = _r1_window_setup()
    dataset = _r1_window_dataset(channels, _components, _paths)
    nodes = _R1_WINDOW_NODES
    full_window = (0, nodes, 0, shape["edges"])
    tile_window = (
        _R1_WINDOW_ROWS[0],
        _R1_WINDOW_ROWS[1],
        _R1_WINDOW_RECEIVERS[_R1_WINDOW_ROWS[0]],
        _R1_WINDOW_RECEIVERS[_R1_WINDOW_ROWS[0] + _R1_WINDOW_ROWS[1]]
        - _R1_WINDOW_RECEIVERS[_R1_WINDOW_ROWS[0]],
    )
    full = _run_window(
        "r1_forward", model, tmp_path, dataset, shape, full_window, "full"
    )

    # The window's row slab holds exactly the window's rows, poisoned:
    # every element the body leaves unwritten stays NaN, so a body that
    # addressed the global rows would either leave holes here or overflow.
    tile_slab = _R1_WINDOW_ROWS[1] * _components * channels
    windowed = _run_window(
        "r1_forward",
        model,
        tmp_path,
        dataset,
        shape,
        tile_window,
        "tile",
        slabs={"phi1": np.full(tile_slab, np.nan, dtype=np.float32)},
        slab_rows=_R1_WINDOW_ROWS[1],
    )

    rows = slice(_R1_WINDOW_ROWS[0], _R1_WINDOW_ROWS[0] + _R1_WINDOW_ROWS[1])
    expected_blocks = _slab_blocks(full["phi1"], nodes, channels, _R1_WINDOW_PHI_PATHS)
    actual_blocks = _slab_blocks(
        windowed["phi1"], _R1_WINDOW_ROWS[1], channels, _R1_WINDOW_PHI_PATHS
    )
    for block, expected in zip(actual_blocks, expected_blocks):
        assert np.isfinite(block).all(), "phi1 tile row left unwritten"
        np.testing.assert_array_equal(block, expected[rows], err_msg="phi1 tile rows")


def test_r1_reverse_under_a_window_adds_into_whole_graph_h1_adj(tmp_path):
    """The windowed reverse reads tile-local adjoints and writes global h1_adj."""

    model, channels, _components, _paths, shape = _r1_window_setup()
    dataset = _r1_window_dataset(channels, _components, _paths)
    nodes = _R1_WINDOW_NODES
    row_begin, row_count = _R1_WINDOW_ROWS
    rows = slice(row_begin, row_begin + row_count)
    edge_begin = _R1_WINDOW_RECEIVERS[row_begin]
    edge_count = _R1_WINDOW_RECEIVERS[row_begin + row_count] - edge_begin
    full_window = (0, nodes, 0, shape["edges"])
    tile_window = (row_begin, row_count, edge_begin, edge_count)

    rng = np.random.default_rng(7)
    # One adjoint plane for the tile's rows: the full run reads it at the
    # global rows, the windowed run at the tile-local rows. Every row outside
    # the window carries a finite zero so the full run's other edges add
    # nothing and both runs must agree elementwise.
    adjoint = np.zeros(shape["slab"], dtype=np.float32)
    blocks = _slab_blocks(adjoint, nodes, channels, _R1_WINDOW_PHI_PATHS)
    for block in blocks:
        block[rows] = rng.uniform(-0.25, 0.25, block[rows].shape).astype(np.float32)
    full_result = _run_window(
        "r1_reverse",
        model,
        tmp_path,
        dataset,
        shape,
        full_window,
        "full",
        slabs={"phi1_adj": adjoint.copy()},
    )

    local_adjoint = np.full(
        row_count * _components * channels, np.nan, dtype=np.float32
    )
    local_blocks = _slab_blocks(
        local_adjoint, row_count, channels, _R1_WINDOW_PHI_PATHS
    )
    for block, local in zip(blocks, local_blocks):
        local[:row_count] = block[rows]
    windowed = _run_window(
        "r1_reverse",
        model,
        tmp_path,
        dataset,
        shape,
        tile_window,
        "tile",
        slabs={"phi1_adj": local_adjoint},
        slab_rows=row_count,
    )
    touched = np.zeros(nodes, dtype=bool)
    touched[dataset["source_rows"][edge_begin : edge_begin + edge_count]] = True

    # h1_adj is whole-graph in both runs: the same source rows take the same
    # additions, and a source row the window's edges never name keeps its
    # poison.
    np.testing.assert_array_equal(
        windowed["h1_adj"], full_result["h1_adj"], err_msg="h1_adj"
    )
    window_h1 = _slab_blocks(windowed["h1_adj"], nodes, channels, _R1_WINDOW_H1_PATHS)
    # A source row accumulates only into the angular orders the model's
    # source terms use, so a row counts as accumulated when any of its
    # elements moved off the sentinel.
    accumulated = np.zeros(nodes, dtype=bool)
    for block in window_h1:
        np.testing.assert_array_equal(
            block[~touched],
            np.full_like(block[~touched], _R1_WINDOW_H1_SENTINEL),
            err_msg="a source row outside the window's edges changed",
        )
        accumulated |= (block != _R1_WINDOW_H1_SENTINEL).any(axis=1)
    assert accumulated[
        touched
    ].all(), "a source row of the window's edges was not accumulated"
    assert not accumulated[
        ~touched
    ].any(), "a source row outside the window's edges was accumulated"

    # The force slots are per compact edge: the window accumulates its own
    # edges onto the zero seat and leaves every other edge at zero.
    tile_forces = windowed["directed_forces"][: 3 * edge_count]
    np.testing.assert_array_equal(
        tile_forces,
        full_result["directed_forces"][3 * edge_begin : 3 * (edge_begin + edge_count)],
        err_msg="directed_forces tile edges",
    )
    assert np.any(tile_forces != 0.0), "the window's edges added no force"
    np.testing.assert_array_equal(
        windowed["directed_forces"][3 * edge_count :],
        np.zeros(3 * (shape["edges"] - edge_count), dtype=np.float32),
        err_msg="a force slot outside the window's edges was written",
    )


@pytest.mark.parametrize("shape", ["c128", "c96"])
@pytest.mark.parametrize(
    ("kind", "variant", "target"),
    [case for case in CASES if case[0] == "r1_reverse"],
)
def test_r1_reverse_stages_each_edge_exactly_once(models, shape, kind, variant, target):
    """The reverse hands the global compact edge to the stager.

    pipeline_r1_stage_common localizes the edge it is given, so the call
    from pipeline_r1_stage_reverse must pass the global edge: passing the
    already-localized value subtracts the window's first edge twice, which
    is negative for the window's first edges.
    """

    model = _load_model(models[shape])
    source = _render(kind, variant, model, target, _effective_tile(variant, target))
    assert (
        "pipeline_r1_stage_common(packet, local" not in source
    ), "the reverse passes the tile-local edge to a stager that localizes"
    # The no-H stager does not localize and the deterministic reverse's CSR
    # stages no edge at all, so only the localizing helper is asserted.


# The GEMM emitter runs inside the native evaluator, so its windowed case is
# executed in a child process: the rest of this module is pure source work and
# must not leave a Kokkos runtime behind for the files that follow it in one
# pytest worker. The child measures; the assertions below are the case.
_GEMM_WINDOW_SCRIPT = r"""
import gc
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])

import numpy as np
from foundation_stage_test_utils import (
    _calculator,
    _pipeline_capture_model,
    _wide_dimer_atoms,
)
from symmetrix import symmetrix as native
from test_foundation_pipeline_tile_window import _cursor, _prepare_graph, build_packet


def main():
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    directory = Path(tempfile.mkdtemp())
    model = directory / "compact.json"
    model.write_text(
        json.dumps(_pipeline_capture_model(), separators=(",", ":"))
    )
    calculator = _calculator(model)
    atoms = _wide_dimer_atoms()
    evaluator = calculator.evaluator
    _prepare_graph(evaluator, atoms)
    cursor = _cursor(evaluator, atoms)
    cursor.run_all()
    cursor.reduce_results(float(atoms.get_volume()))
    del cursor
    graph = SimpleNamespace(evaluator=evaluator)
    packet = build_packet(graph)
    nodes = int(packet.nodes)

    def advance(window, split):
        native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=None)
        cursor = _cursor(evaluator, atoms)
        cursor._poison_dynamic_outputs_for_testing()
        cursor.run_until(split)
        if window is not None:
            # The packet build publishes the graph's receiver-offset mirror,
            # which a declared window is validated against.
            build_packet(graph, window=window)
            native.foundation_pipeline_set_tile_window_for_testing(
                evaluator, window=window
            )
        try:
            cursor.run_until("gemm_a1_forward")
        finally:
            native.foundation_pipeline_set_tile_window_for_testing(
                evaluator, window=None
            )
        return cursor

    reference_cursor = advance(None, "gemm_h1_forward")
    reference = np.array(reference_cursor._state_field("a1"), copy=True)
    row_to_node = np.asarray(reference_cursor._state_field("row_to_node"))
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    row_types = np.array([species[int(z)] for z in atoms.numbers])[row_to_node]
    changes = np.nonzero(np.diff(row_types))[0]
    if not changes.size:
        raise SystemExit("the two-species dimer must carry two receiver groups")
    # The window is the last row of one receiver-type group and the first row
    # of the next: a block taken from the group rather than the tile writes a
    # row outside the window.
    boundary = int(changes[0]) + 1
    row_begin, row_count = boundary - 1, 2
    offsets = np.asarray(packet.receiver_offsets, dtype=np.int64)
    window = (
        row_begin,
        row_count,
        int(offsets[row_begin]),
        int(offsets[row_begin + row_count]) - int(offsets[row_begin]),
    )
    windowed = advance(window, "gemm_h1_forward")
    a1 = np.asarray(windowed._state_field("a1"))
    per_row = a1.size // nodes
    channels = per_row // 16

    def blocks(values, rows):
        order, start = [], 0
        for l in range(4):
            width = (2 * l + 1) * channels
            order.append(values[start : start + rows * width].reshape(rows, width))
            start += rows * width
        if values.size != start:
            raise SystemExit("the a1 slab does not follow the angular orders")
        return order

    match, delta = True, 0.0
    window_rows = slice(row_begin, row_begin + row_count)
    # ABI 8: a declared window indexes the whole-graph slabs, so the
    # windowed GEMM writes the window's rows at their global positions
    # (under the tiled walk the same emission is tile-local by the slab
    # origin the walk publishes).
    for block, reference_block in zip(blocks(a1, nodes), blocks(reference, nodes)):
        local = block[window_rows]
        expected = reference_block[window_rows]
        if not np.allclose(local, expected, rtol=1e-5, atol=1e-6):
            match = False
            delta = max(delta, float(np.max(np.abs(local - expected))))
    print(
        json.dumps(
            {
                "nodes": nodes,
                "row_begin": row_begin,
                "row_count": row_count,
                "per_row": per_row,
                "finite": int(np.count_nonzero(np.isfinite(a1))),
                "straddles": bool(row_types[row_begin] != row_types[row_begin + 1]),
                "match": match,
                "delta": delta,
            }
        )
    )
    # Release the native state before the interpreter exits.
    graph.evaluator = None
    del reference_cursor, windowed
    evaluator = None
    calculator.evaluator = None
    del calculator
    gc.collect()


main()
"""


def test_gemm_a1_under_a_window_emits_the_tile_group_intersection():
    """The second layer's GEMM emits the window's rows, not the whole group.

    Run in a child process: the measured case is the native evaluator's, and
    this module must not leave a Kokkos runtime behind for the files that
    follow it in one pytest worker.
    """

    environment = dict(
        os.environ,
        SYMMETRIX_BACKEND="cpu",
        OMP_NUM_THREADS="2",
        KOKKOS_NUM_THREADS="2",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _GEMM_WINDOW_SCRIPT,
            str(Path(__file__).resolve().parent),
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["straddles"], "the window must straddle a receiver-type group"
    assert (
        report["finite"] == report["row_count"] * report["per_row"]
    ), "the windowed GEMM wrote rows outside its window"
    assert report["match"], f"a1 tile rows differ (max delta {report['delta']})"


def test_cpp_render_host_eb_forward_is_value_only(models):
    """Forward emits only phi1; spline derivatives belong to reverse."""

    forward = _render("r1_forward", "eb_tiled", _load_model(models["c128"]), "host")
    reverse = _render("r1_reverse", "eb_tiled", _load_model(models["c128"]), "host")

    assert (
        "value[w] = cc[4*w] + x * (cc[4*w+1] + x * (cc[4*w+2] + x * cc[4*w+3]));"
        in forward
    )
    assert "deriv[w]" not in forward
    assert "r1_eb_rd" not in forward
    assert "deriv[w]" in reverse
    assert "r1_eb_rd" in reverse
