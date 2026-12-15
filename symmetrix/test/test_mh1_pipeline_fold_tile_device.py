"""The staged fold's tiled route on the device (Task 6e).

The host module (`test_mh1_pipeline_reverse.py`) owns the reverse composition
tests and the single provisional band assignment lives in
`test_mh1_pipeline_forward.py`. This module runs the staged fold on the device
artifacts and asserts one thing: a tiled packet matches the untiled packet
within that band, under every node-state policy.

The fold shares the h1 reverse artifact. Its tiled route is the artifact's
reverse tile family's `linear_up` GEMM phases over the fold's resident source
adjoint and correction rows, then the artifact's own per-tile join kernel.
The untiled entry and every untiled phase kernel stay byte-identical, and the
fold is reached through the real cursor/loader path (`run_until("fold")`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent

# The forward suite's tiled fixture count: the 512-row grid splits it into two
# tiles (512 + 188), so both a full tile and a remainder tile are exercised.
TILED_FOLD_NODES = 700


def _module(name):
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    import importlib

    return importlib.import_module(name)


def _native():
    import symmetrix

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    return symmetrix


def _backend():
    return str(_native()._backend_build_info()["backend"])


def _require_device():
    if _backend() not in {"cuda", "hip"}:
        pytest.skip("the tiled staged fold's device arm requires CUDA or HIP")


@pytest.fixture(scope="module")
def device_fold_case(tmp_path_factory):
    """One qualified model, one prepared device bundle, one loaded evaluator."""

    _require_device()
    reverse = _module("test_mh1_pipeline_reverse")
    holder = reverse._device_reverse_case(
        tmp_path_factory,
        precision="float32",
        evaluator_class=_native().MACENonlinearKokkosFloat,
    )
    yield holder
    evaluator = holder["evaluator"]
    holder.clear()
    del evaluator


def _band():
    forward = _module("test_mh1_pipeline_forward")
    return forward.PROVISIONAL_BAND


POLICIES = (
    ("recompute-v1", (False, False)),
    ("retain-interaction-v1", (False, True)),
    ("full-retention-v1", (True, True)),
)


def _cursor_open(holder, *, tile_mode, node_state_policy=None):
    """One forward + reverse cursor over a fresh workspace, not yet advanced."""

    reverse = _module("test_mh1_pipeline_reverse")
    forward = _module("test_mh1_pipeline_forward")
    cursor_module = _module("test_mh1_pipeline_cursor")
    graph = reverse._graph("device-tiled-fold", 1024, TILED_FOLD_NODES)
    workspace = forward._make_workspace(holder, graph)
    workspace.tile_mode = tile_mode
    if node_state_policy is not None:
        workspace.node_state_policy = node_state_policy
    forward._ensure_workspace(workspace, holder, graph)
    cursor, workspace = cursor_module._make_cursor(
        holder,
        holder["evaluator"],
        graph,
        precision="float32",
        reverse=True,
        workspace=workspace,
    )
    if tile_mode == "tiled":
        workspace.begin_walk(graph["num_nodes"])
    return cursor, workspace


def _fold_checkpoint(holder, *, tile_mode, node_state_policy=None):
    """One forward + reverse cursor stopped after the fold."""

    cursor, workspace = _cursor_open(
        holder, tile_mode=tile_mode, node_state_policy=node_state_policy
    )
    cursor.run_until("fold")
    # The fold writes the layer-1 `linear_up` correction and the seed layer 0
    # consumes; both are resident full-N at this checkpoint.
    observed = {
        name: np.array(cursor._state_field(name), copy=True)
        for name in ("reverse.correction", "reverse.previous_seed")
    }
    return observed, workspace, cursor.reverse_report()


def test_device_tiled_fold_matches_untiled_within_band(device_fold_case):
    """Tiled vs untiled staged fold on the device, under every policy."""

    band = _band()
    untiled, untiled_workspace, untiled_report = _fold_checkpoint(
        device_fold_case, tile_mode="untiled"
    )
    assert untiled_workspace.tile_rows == 0
    # An untiled walk launches the fold once; the comparison below would not
    # exercise the tile addressing if either array were trivial.
    assert untiled_report["fold_launches"] == 1
    assert untiled_report["fold_transposes"] == 1
    for name, expected in untiled.items():
        assert np.any(expected != 0.0), name
    for policy, resident in POLICIES:
        tiled, workspace, report = _fold_checkpoint(
            device_fold_case,
            tile_mode="tiled",
            node_state_policy=policy,
        )
        assert (
            workspace.field_is_resident(1, "pre_gate"),
            workspace.field_is_resident(1, "interaction_output"),
        ) == resident, policy
        assert workspace.tile_rows == 512, policy
        assert workspace.tile_count == 2, policy
        for name, expected in untiled.items():
            np.testing.assert_allclose(
                tiled[name],
                expected,
                rtol=0,
                atol=band,
                err_msg=f"{policy} {name}",
            )
        # One artifact launch per tile of the frozen grid, and the single
        # transpose accounting the sequence check requires.
        assert report["fold_launches"] == workspace.tile_count, policy
        assert report["fold_transposes"] == 1, policy
        # The fold replays no seam: only the layer-1 h reverse precedes this
        # checkpoint, and it recomputes each clear seam bit per tile.
        per_tile = int(not resident[0]) + int(not resident[1])
        assert report["recompute_launches"] == per_tile * workspace.tile_count
        assert report["retained_pre_gate_launches"] == (
            int(resident[0]) * workspace.tile_count
        )


def test_device_tiled_fold_walk_advances_into_layer_zero(device_fold_case):
    """Task 6e opens the last device gap: the walk runs past the fold.

    Before this task a tiled device walk refused at the fold by name. It now
    runs the fold per tile and continues into layer 0's tiled h reverse and
    radial reverse, so both layer-0 surfaces are reachable through a real
    device walk for the first time.
    """

    cursor, workspace = _cursor_open(
        device_fold_case,
        tile_mode="tiled",
        node_state_policy="full-retention-v1",
    )
    cursor.run_until("r1_reverse")
    cursor.run_until("fold")
    assert cursor.reverse_report()["fold_launches"] == workspace.tile_count
    cursor.run_until("h0_reverse")
    cursor.run_until("r0_reverse")
    report = cursor.reverse_report()
    # Two h-reverse launches (one per layer) and two radial launches (one per
    # layer), each layer's radial reverse sliced per receiver tile.
    assert report["node_program_launches"] == 2
    assert report["radial_launches"] == 2
    assert report["radial_tile_launches"] == 2 * workspace.tile_count
    assert report["radial_neighbor_features_offset"] == 0


def _completed_walk(holder, *, tile_mode, node_state_policy=None):
    """One forward + reverse cursor run through the whole reverse."""

    cursor, workspace = _cursor_open(
        holder, tile_mode=tile_mode, node_state_policy=node_state_policy
    )
    cursor.run_until("directed_forces")
    observed = {
        name: np.array(cursor._state_field(name), copy=True)
        for name in ("node_forces", "stress", "directed_forces")
    }
    return observed, workspace, cursor.reverse_report()


def test_device_tiled_full_pipeline_matches_untiled_within_band(
    device_fold_case,
):
    """A whole tiled device walk against the untiled walk, under every policy.

    With the fold tiled, the tiled device walk runs every stage, so the
    composed outputs — per-node forces, stress and directed forces — are
    comparable end to end for the first time. The layer-0 h and radial
    reverses, reachable only through this walk, are part of the comparison.
    """

    band = _band()
    untiled, untiled_workspace, _ = _completed_walk(
        device_fold_case, tile_mode="untiled"
    )
    assert untiled_workspace.tile_rows == 0
    for name, expected in untiled.items():
        assert np.any(expected != 0.0), name
    for policy, resident in POLICIES:
        tiled, workspace, report = _completed_walk(
            device_fold_case,
            tile_mode="tiled",
            node_state_policy=policy,
        )
        assert workspace.tile_rows == 512, policy
        assert workspace.tile_count == 2, policy
        for name, expected in untiled.items():
            np.testing.assert_allclose(
                tiled[name],
                expected,
                rtol=0,
                atol=band,
                err_msg=f"{policy} {name}",
            )
        assert report["fold_transposes"] == 1, policy
        assert report["fold_launches"] == workspace.tile_count, policy
        assert report["node_program_launches"] == 2, policy
        assert report["radial_launches"] == 2, policy
        assert report["radial_tile_launches"] == 2 * workspace.tile_count, policy
        per_tile = int(not resident[0]) + int(not resident[1])
        # Both layers' h reverses replay their clear seam bits per tile.
        assert report["recompute_launches"] == 2 * per_tile * workspace.tile_count
