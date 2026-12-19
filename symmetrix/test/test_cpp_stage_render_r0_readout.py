"""Byte-parity and determinism tests for the C++ R0/readout stage renderers.

The C++ ``_render_stage_source`` binding is the production stage renderer
since the M1 cutover; the Python R0/readout renderers were deleted with
it.  The digests below were recorded at commit 7a4e9f64, where this suite
compared the binding byte-for-byte against the live Python renderer for
every cell of the matrix (Tasks 6-8 proof): identical build request ->
identical source bytes.  They now pin the C++ emission against that
recorded oracle.
"""

import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest


STAGES_TEST = Path(__file__).resolve().parent / "test_foundation_pipeline_stages.py"

_RENDER_SCRIPT = """
import json
import sys
import symmetrix
source = symmetrix._render_stage_source(
    sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4])
sys.stdout.write(source)
"""


def _cpp_render(kind, variant, model_path, target, extra_env=None):
    environment = dict(os.environ, SYMMETRIX_BACKEND="cpu")
    if extra_env:
        environment.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT, kind, variant, str(model_path), target],
        capture_output=True,
        text=True,
        env=environment,
    )
    return result


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """The two qualified shapes as on-disk build-request JSON files."""

    directory = tmp_path_factory.mktemp("cpp-render-models")
    if str(STAGES_TEST.parent) not in sys.path:
        sys.path.insert(0, str(STAGES_TEST.parent))
    from test_foundation_pipeline_stages import _compact_model
    from foundation_stage_test_utils import _pipeline_capture_model

    compact = directory / "compact-c128.json"
    compact.write_text(json.dumps(_compact_model()))
    second = directory / "second-c96.json"
    second.write_text(json.dumps(_pipeline_capture_model(channels=96)))
    return {"c128": compact, "c96": second}


# stage x variant x target matrix (r0 baseline + upstream_v03 + the opt-in
# deterministic reverse on both targets, readout baseline + warp_float +
# warp_double on device; host keeps the baseline reject behavior exactly
# like the registry).
CASES = [
    ("r0_forward", "baseline", "sm_120"),
    ("r0_forward", "baseline", "host"),
    ("r0_forward", "upstream_v03", "sm_120"),
    ("r0_reverse", "baseline", "sm_120"),
    ("r0_reverse", "baseline", "host"),
    ("r0_reverse", "upstream_v03", "sm_120"),
    ("r0_reverse", "deterministic", "sm_120"),
    ("r0_reverse", "deterministic", "host"),
    ("readout", "baseline", "sm_120"),
    ("readout", "warp_float", "sm_120"),
    ("readout", "warp_double", "sm_120"),
    ("readout", "baseline", "host"),
]

# SHA-256 of the recorded Python-renderer oracle output per (kind, variant,
# target, shape), captured at commit 7a4e9f64 when the live-oracle cells of
# this suite were green (the binding rendered identical bytes for every
# cell).
#
# Re-derivation procedure: see the note in test_cpp_stage_render_m.py
# (scratch worktree at the recorded oracle commit; same payloads).
#
# staged/mh0-alchemical (merged at 95782325) moved these bodies once: the
# packet's nullable weight pointers (ABI 5, 369720c9) and the stage-body
# weight insertions (ed3cb117, 7ddb50f3, 489387bd) changed every render. The
# values below are the merged-tree renders; removing exactly those insertions
# restores every 7a4e9f64 oracle digest (seat X1 audit, 63 cells).
# The version-7 tile window bounded every stage body once more (seat T3b,
# Task 2): the row loop and guard bounds became packet.row_begin/row_count
# expressions, moving every render again. The tiled ladder's stream seat
# (L2) made the r0 bodies index the per-edge stream by the tile-local edge
# (`edge - packet.edge_begin`), moving every r0 cell of this table.
# The four upstream_v03 sm_120 cells moved twice: the tile-local indexing
# and the v03 transform's pair-line removal, which had gone dead when L2
# renamed the source line to `[local]`. Seat L2c restored the removal
# (jit_stage_render_r0.cpp), so the deletion applies again and these four
# cells record the render without the inert pair line; reversing the
# tile-local insertion reproduces the pre-L2 digests (d17898fa /
# f61afb07) for all four cells.
# Moved once more by the commit-2 slab-edge origin (seat R1b): the r0
# bodies localize the per-edge stream by packet.slab_edge_begin, moving the
# sixteen r0 cells; the eight readout cells carry no edge localization and
# stand verbatim (audited by reversal — $TWOL/scratch/r1/audit.py — with
# the old side green on the pre-edit install, $TWOL/logs/r1b-old-attest.log).
ORACLE_SHA256 = {
    (
        "r0_forward",
        "baseline",
        "host",
        "c128",
    ): "6dfe8c0e71b7d5478482a72bc2565528098a3a7e87fd6328e3b2c58da6a17eff",
    (
        "r0_forward",
        "baseline",
        "host",
        "c96",
    ): "6dfe8c0e71b7d5478482a72bc2565528098a3a7e87fd6328e3b2c58da6a17eff",
    (
        "r0_forward",
        "baseline",
        "sm_120",
        "c128",
    ): "30bf0a4ba4f9b0414febd8ae7289c889d53df58d1d26a7fd99e72076897cead6",
    (
        "r0_forward",
        "baseline",
        "sm_120",
        "c96",
    ): "30bf0a4ba4f9b0414febd8ae7289c889d53df58d1d26a7fd99e72076897cead6",
    (
        "r0_reverse",
        "baseline",
        "host",
        "c128",
    ): "916da8627f3213c6ae5fe0f287e39205f2b7b1bd54011500cc1f6646be1049ce",
    (
        "r0_reverse",
        "baseline",
        "host",
        "c96",
    ): "916da8627f3213c6ae5fe0f287e39205f2b7b1bd54011500cc1f6646be1049ce",
    (
        "r0_reverse",
        "baseline",
        "sm_120",
        "c128",
    ): "06d6b395310fe2c81431b424ebd86141554dddddfac0167cacf24b467be4a3dc",
    (
        "r0_reverse",
        "baseline",
        "sm_120",
        "c96",
    ): "06d6b395310fe2c81431b424ebd86141554dddddfac0167cacf24b467be4a3dc",
    (
        "readout",
        "baseline",
        "host",
        "c128",
    ): "05c9b41d189dee1de0741eebf112541d3a46afc73fdf52f5c76acd5342e985e2",
    (
        "readout",
        "baseline",
        "host",
        "c96",
    ): "89687bc6f5e1ab4faa12e7a735f1b485fdf041816e45cd05fd6e70aec9fe9a42",
    (
        "readout",
        "baseline",
        "sm_120",
        "c128",
    ): "2119661e1c26b85354ef4c88fb5d37b477c2db1dc76c58591c6ded59e16ad267",
    (
        "readout",
        "baseline",
        "sm_120",
        "c96",
    ): "0d83d6256eae79f2f62d1573392b6e65372b76b5a485f34808ac6fef3d093b61",
    (
        "readout",
        "warp_double",
        "sm_120",
        "c128",
    ): "6594d6e7ca31222af502b91c7a6e495b9f46d16684c3ed473d0176686777205a",
    (
        "readout",
        "warp_double",
        "sm_120",
        "c96",
    ): "455db55d41bd37897177ce48f6705e5c17fad37bae496aec6fe4a4998e32840e",
    (
        "readout",
        "warp_float",
        "sm_120",
        "c128",
    ): "b94312292e5bae9782c9fb9b819ba0674f6c710ffb8ad95f8ca55a39c0d7015e",
    (
        "readout",
        "warp_float",
        "sm_120",
        "c96",
    ): "4d9d456dc068b4611612e051af136f2dbeb5470f8d92ca819d6d711d8465a525",
    (
        "r0_forward",
        "upstream_v03",
        "sm_120",
        "c128",
    ): "80a04cb0d0772ea10d92943df5a385eb32ffbb0abf158c9c9f78d2c650d4d5a3",
    (
        "r0_forward",
        "upstream_v03",
        "sm_120",
        "c96",
    ): "80a04cb0d0772ea10d92943df5a385eb32ffbb0abf158c9c9f78d2c650d4d5a3",
    (
        "r0_reverse",
        "upstream_v03",
        "sm_120",
        "c128",
    ): "a5edcc7edbe94fa11faa59a5e5fbb64143f9203a1713fe973168dc0c3a98299d",
    (
        "r0_reverse",
        "upstream_v03",
        "sm_120",
        "c96",
    ): "a5edcc7edbe94fa11faa59a5e5fbb64143f9203a1713fe973168dc0c3a98299d",
    # The deterministic r0_reverse cells have no Python oracle: the host
    # cells record the baseline body the variant keeps on host, and the
    # device cells (below) record the first emission of the fixed-order
    # tail.
    (
        "r0_reverse",
        "deterministic",
        "host",
        "c128",
    ): "916da8627f3213c6ae5fe0f287e39205f2b7b1bd54011500cc1f6646be1049ce",
    (
        "r0_reverse",
        "deterministic",
        "host",
        "c96",
    ): "916da8627f3213c6ae5fe0f287e39205f2b7b1bd54011500cc1f6646be1049ce",
    (
        "r0_reverse",
        "deterministic",
        "sm_120",
        "c128",
    ): "77539c97864c8430ab8e92b7168730527a82de2e2523599468e950300da5bc98",
    (
        "r0_reverse",
        "deterministic",
        "sm_120",
        "c96",
    ): "77539c97864c8430ab8e92b7168730527a82de2e2523599468e950300da5bc98",
}


def _load_model(model_path):
    return json.loads(Path(model_path).read_text())


@pytest.mark.parametrize("shape", ["c128", "c96"])
@pytest.mark.parametrize(("kind", "variant", "target"), CASES)
def test_cpp_render_matches_the_recorded_python_oracle(
    models, shape, kind, variant, target
):
    """The parity gate: the emission matches the recorded oracle bytes."""

    result = _cpp_render(kind, variant, models[shape], target)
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
    first = _cpp_render(kind, variant, models[shape], target)
    second = _cpp_render(kind, variant, models[shape], target)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout


def test_r0_forward_host_phi0_stores_use_hoisted_offsets(models):
    """The contiguous basis loop must not recompute the angular offset."""

    result = _cpp_render("r0_forward", "baseline", models["c128"], "host")
    assert result.returncode == 0, result.stderr
    stores = re.findall(r"packet\.phi0\[([^\]]+)\]\s*=", result.stdout)
    assert stores
    assert all("pipeline_r0_phi_offset" not in index for index in stores)
    assert "for (int basis = 0; basis < 32; ++basis)" in result.stdout


def test_cpp_render_topology_follows_the_build_request(models):
    """The 96-channel request renders the padded reduction lanes."""

    result = _cpp_render("readout", "warp_float", models["c96"], "sm_120")
    assert result.returncode == 0, result.stderr
    source = result.stdout
    # 96 channels: padded tree staging 128, tree width 64, three warps.
    assert "__shared__ float part[17][3];" in source
    assert "for (int q = 0; q < 3; ++q)" in source
    baseline = _cpp_render("readout", "baseline", models["c96"], "sm_120")
    assert "double values[128];" in baseline.stdout
    assert "for (int lane = 96; lane < 128; ++lane)" in baseline.stdout


def test_cpp_render_rejects_unserviceable_shapes(models, tmp_path):
    """The Python channel guards hold on the C++ side (ValueError parity)."""

    model = _load_model(models["c128"])
    wide = dict(model)
    payload = dict(model["foundation_pipeline"], channels=288)
    wide["foundation_pipeline"] = payload
    path = tmp_path / "cpp-render-wide.json"
    path.write_text(json.dumps(wide))
    result = _cpp_render("readout", "baseline", path, "sm_120")
    assert result.returncode != 0
    assert "exceeds the 256-thread stage launch bound" in result.stderr

    payload = dict(model["foundation_pipeline"], channels=100)
    wide["foundation_pipeline"] = payload
    path = tmp_path / "cpp-render-nonblock.json"
    path.write_text(json.dumps(wide))
    result = _cpp_render("readout", "warp_float", path, "sm_120")
    assert result.returncode != 0
    assert "must be a multiple of 32" in result.stderr


def test_cpp_render_rejects_unknown_kind_and_variant(models):
    result = _cpp_render("m2_forward", "baseline", models["c128"], "sm_120")
    assert result.returncode != 0
    assert "unknown stage kind" in result.stderr

    result = _cpp_render("r0_forward", "upstream_v04", models["c128"], "sm_120")
    assert result.returncode != 0
    assert "unknown R0 variant" in result.stderr

    result = _cpp_render("readout", "warp_float", models["c128"], "host")
    assert result.returncode != 0
    assert "host stage target currently supports only" in result.stderr


@pytest.mark.parametrize("channels", (32, 64, 96, 128))
@pytest.mark.parametrize("l_max", (0, 1, 2, 3))
def test_cpp_render_r0_accepts_the_declared_angular_matrix(
    models, tmp_path, channels, l_max
):
    """Every admitted (C, edge l_max) cell renders R0 on host and sm_120
    with the harmonics constant derived from the contract; cells below 16
    harmonics emit no degree-truncated solid-harmonic writes."""

    model = {
        "num_channels": channels,
        "execution_contracts": {
            "R0": {
                "edge_harmonics": {"l_max": l_max},
                "radial_embedding": 64,
            }
        },
    }
    path = tmp_path / f"cpp-render-r0-c{channels}-l{l_max}.json"
    path.write_text(json.dumps(model))
    for target in ("host", "sm_120"):
        for kind in ("r0_forward", "r0_reverse"):
            result = _cpp_render(kind, "baseline", path, target)
            assert result.returncode == 0, result.stderr
            source = result.stdout
            assert f"pipeline_r0_harmonics = {(l_max + 1) ** 2}" in source
            assert "pipeline_r0_basis_width = 64" in source
            if l_max < 3:
                assert "s[15]" not in source


@pytest.mark.parametrize("basis_width", (32, 64, 96, 128, 256))
def test_r0_autotune_keeps_baseline_and_emits_staging_candidates(tmp_path, basis_width):
    model = {
        "num_channels": 128,
        "execution_contracts": {
            "R0": {
                "edge_harmonics": {"l_max": 3},
                "radial_embedding": basis_width,
            }
        },
    }
    path = tmp_path / "r0-autotune.json"
    path.write_text(json.dumps(model))
    for direction in ("forward", "reverse"):
        stage = f"r0_{direction}"
        baseline = _cpp_render(stage, "baseline", path, "sm_120")
        tuned = _cpp_render(stage, "autotune", path, "sm_120")
        assert baseline.returncode == 0, baseline.stderr
        assert tuned.returncode == 0, tuned.stderr
        assert tuned.stdout.startswith(baseline.stdout)
        candidates = tuned.stdout[len(baseline.stdout) :]
        assert re.findall(r"void (r0_t\d+)\(", candidates) == [
            "r0_t16",
            "r0_t8",
            "r0_t64",
        ]
        for tile in (16, 8, 64):
            body = candidates.split(f"void r0_t{tile}(", 1)[1].split(
                'extern "C" __global__', 1
            )[0]
            assert f"tile += {tile})" in body
            if direction == "forward":
                assert f"staged[2][{tile}]" in body
                assert f"min({tile}, end - tile)" in body
                if tile == 64:
                    assert "for (int load = lane; load < count; load += 32)" in body
                    assert "staged[warp][load]" in body
            else:
                assert f"staged[{tile}]" in body
                assert f"threadIdx.x < {tile} &&" in body


@pytest.mark.parametrize(
    ("l_max", "match"),
    (
        (4, "at most 3"),
        (-1, "at least 0"),
        (True, "must be an integer"),
        (False, "must be an integer"),
    ),
)
def test_cpp_render_r0_refuses_out_of_range_l_max_by_name(
    models, tmp_path, l_max, match
):
    """Out-of-range or bool edge l_max rejects by name before compilation."""

    model = {
        "num_channels": 64,
        "execution_contracts": {
            "R0": {
                "edge_harmonics": {"l_max": l_max},
                "radial_embedding": 64,
            }
        },
    }
    path = tmp_path / f"cpp-render-r0-bad-lmax-{l_max}.json"
    path.write_text(json.dumps(model))
    result = _cpp_render("r0_forward", "baseline", path, "host")
    assert result.returncode != 0
    assert match in result.stderr


@pytest.mark.parametrize("shape", ["c128", "c96"])
def test_cpp_render_r0_reverse_deterministic_device_tail_stages_partials(models, shape):
    """The deterministic reverse body stages the warp partials in shared
    memory and adds them in a fixed warp order instead of the two
    warp-leader atomicAdds into ``packet.directed_forces``."""

    result = _cpp_render("r0_reverse", "deterministic", models[shape], "sm_120")
    assert result.returncode == 0, result.stderr
    source = result.stdout
    assert "atomicAdd(packet.directed_forces" not in source
    # The whole-module pattern: warp leaders write their half-basis partials
    # to shared memory, one lane adds them in a fixed warp order, and one
    # plain read-add-write lands per edge and component.
    assert "r0_force_partials" in source
    assert "packet.directed_forces[edge + axis] += total" in source


@pytest.mark.parametrize("shape", ["c128", "c96"])
def test_cpp_render_r0_reverse_deterministic_host_keeps_the_baseline_body(
    models, shape
):
    """On host the deterministic variant keeps the baseline body, so its
    executed ``directed_forces`` equal the baseline's bitwise (within one
    fp32 ULP per element by construction)."""

    result = _cpp_render("r0_reverse", "deterministic", models[shape], "host")
    assert result.returncode == 0, result.stderr
    baseline = _cpp_render("r0_reverse", "baseline", models[shape], "host")
    assert baseline.returncode == 0, baseline.stderr
    assert result.stdout == baseline.stdout
