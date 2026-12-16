"""The staged h forward's tiled route on the device (Task 3d).

The host module (`test_mh1_pipeline_forward.py`) owns the forward composition
tests and the single provisional band assignment. This module runs the same
composition on the device artifacts and asserts one thing: a tiled launch of
the staged h forward matches the untiled launch within that band, under every
node-state policy (the three `tile_resident` masks the forward packet can
carry).

The tiled device route is a separate `_tile` entry family: the untiled entry
and every untiled phase kernel stay byte-identical, and a tiled packet is
dispatched to the artifact's tiled phases. Nothing else about the untiled
device route changes (R4/R15).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent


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
        pytest.skip("the tiled staged h forward's device arm requires CUDA or HIP")


@pytest.fixture(scope="module")
def device_walk_case(tmp_path_factory):
    """One qualified model, one prepared device bundle, one loaded evaluator.

    The shape mirrors the host module's `walk_case`, but the bundle is
    prepared for the active device target and the forward module is the
    rendered `sm_120`/gfx artifact family.
    """

    _require_device()
    forward = _module("test_mh1_pipeline_forward")
    device_walk = _module("test_mh1_pipeline_device_walk")
    from mh1_stage_set_utils import prepare_mh1_stage_set
    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation

    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(forward.QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-forward-tile-device")
    model_path = directory / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)

    native = _native()
    evaluator = native.MACENonlinearKokkosFloat(str(model_path))
    prepared = prepare_mh1_stage_set(
        data,
        target=device_walk._device_target(),
        cache_root=str(cache_root),
        evaluator=evaluator,
    )
    evaluator.set_mh1_pipeline_walk("native")
    assert evaluator.mh1_pipeline_bundle_ready
    holder = {
        "data": data,
        "model_path": model_path,
        "evaluator": evaluator,
        "preparation": Mh1WalkPreparation(data),
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
        "bundle": prepared["bundle"],
        "records": {
            stage: dict(record) for stage, record in prepared["stages"].items()
        },
    }
    yield holder
    holder.clear()
    del evaluator


def test_device_tiled_h_forward_matches_untiled_within_band(device_walk_case):
    """Tiled vs untiled staged h forward on the device, per node-state policy.

    `PROVISIONAL_BAND` is imported from the host module: it is the single
    assignment site Task 9 replaces with the device-measured band.
    """

    forward = _module("test_mh1_pipeline_forward")
    band = forward.PROVISIONAL_BAND
    untiled = forward._run_forward(device_walk_case, tile_mode="untiled")
    # The device grid is the whole-module 512-row default (no memory window
    # was handed to `select_tile_rows`), so the 700-node fixture is two tiles
    # and the resident full-N addressing is exercised, not a single full tile.
    assert untiled["tile_launches"] == 0
    for policy, resident in (
        ("recompute-v1", (False, False)),
        ("retain-interaction-v1", (False, True)),
        ("full-retention-v1", (True, True)),
    ):
        tiled = forward._run_forward(
            device_walk_case, tile_mode="tiled", node_state_policy=policy
        )
        assert tiled["resident_pre_gate"] is resident[0], policy
        assert tiled["resident_interaction"] is resident[1], policy
        assert tiled["tile_rows"] == 512, policy
        assert tiled["tile_count"] == 2, policy
        assert tiled["tile_launch_counts"] == [2, 2], policy
        assert tiled["tile_node_rows"] == [700, 700], policy
        np.testing.assert_allclose(
            tiled["energies"],
            untiled["energies"],
            rtol=0,
            atol=band,
            err_msg=policy,
        )
        for tiled_layer, untiled_layer in zip(
            tiled["node_program"], untiled["node_program"]
        ):
            np.testing.assert_allclose(
                tiled_layer,
                untiled_layer,
                rtol=0,
                atol=band,
                err_msg=policy,
            )
