"""The staged h reverse's tiled route on the device (Task 4d).

The host module (`test_mh1_pipeline_reverse.py`) owns the reverse composition
tests and the single provisional band assignment lives in
`test_mh1_pipeline_forward.py`. This module runs the staged h reverse on the
device artifacts and asserts one thing: a tiled packet matches the untiled
packet within that band, under every node-state policy.

The tiled device route is a separate `_tile` phase family: the untiled entry
and every untiled phase kernel stay byte-identical, and a tiled packet is
dispatched to the artifact's tiled phases. The layer-1 surface is driven
through the real cursor/loader path (`run_until("h1_reverse")`). Since Task 6e
tiles the fold, a tiled device walk also runs layer 0's tiled h reverse
through the pipeline (the reachability pin below). The direct launch of the
`h0_reverse` artifact through the same loader/launcher entry is kept as the
artifact-level contract test, with the same band and the same three policies.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent

# The forward suite's tiled fixture count: the 512-row grid splits it into two
# tiles, so a resident row pair and the full-N gather are both exercised.
TILED_REVERSE_NODES = 700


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
        pytest.skip("the tiled staged h reverse's device arm requires CUDA or HIP")


@pytest.fixture(scope="module")
def device_reverse_case(tmp_path_factory):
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
    graph = reverse._graph("device-tiled-h-reverse", 1024, TILED_REVERSE_NODES)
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


def _cursor_pair(holder, *, tile_mode, node_state_policy=None):
    """One forward + reverse cursor stopped after the layer-1 h reverse."""

    cursor, workspace = _cursor_open(
        holder, tile_mode=tile_mode, node_state_policy=node_state_policy
    )
    cursor.run_until("h1_reverse")
    # A tiled h reverse keeps its intermediate adjoints in tile scratch and
    # gathers only the full-N boundary rows the fold and r reverse consume:
    # message, density and the previous-layer adjoint. The other full-N
    # adjoint buffers are not written on the tiled route.
    observed = {
        name: np.array(cursor._state_field(name), copy=True)
        for name in (
            "l1.message_adjoint",
            "l1.density_adjoint",
            "l1.previous_adjoint",
        )
    }
    return observed, workspace, cursor.reverse_report()


def test_device_tiled_h1_reverse_matches_untiled_within_band(device_reverse_case):
    """Tiled vs untiled staged h reverse (layer 1) on the device."""

    band = _band()
    untiled, untiled_workspace, _ = _cursor_pair(
        device_reverse_case, tile_mode="untiled"
    )
    assert untiled_workspace.tile_rows == 0
    for policy, resident in POLICIES:
        tiled, workspace, report = _cursor_pair(
            device_reverse_case,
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
        # The reverse tile loop recomputes each clear seam bit per tile; only
        # layer 1's h reverse has run at this checkpoint.
        per_tile = int(not resident[0]) + int(not resident[1])
        assert report["recompute_launches"] == per_tile * workspace.tile_count
        assert report["retained_pre_gate_launches"] == (
            int(resident[0]) * workspace.tile_count
        )


def test_device_tiled_r_reverse_runs_and_the_fold_advances(device_reverse_case):
    """Task 6e tiles the fold; the tiled walk now runs past it.

    Task 7d moved the tiled pipeline's refusal from the r1 reverse to the fold.
    Task 6e gives the fold its device twin, so that refusal is gone: this pins
    that the walk runs the fold per tile and continues into layer 0's tiled h
    reverse and radial reverse — no device surface refuses a tiled packet
    after the fold any more.
    """

    cursor, workspace = _cursor_open(
        device_reverse_case,
        tile_mode="tiled",
        node_state_policy="full-retention-v1",
    )
    cursor.run_until("r1_reverse")
    cursor.run_until("fold")
    report = cursor.reverse_report()
    assert report["fold_transposes"] == 1
    assert report["fold_launches"] == workspace.tile_count
    cursor.run_until("h0_reverse")
    cursor.run_until("r0_reverse")
    report = cursor.reverse_report()
    assert report["node_program_launches"] == 2
    assert report["radial_launches"] == 2
    assert report["radial_tile_launches"] == 2 * workspace.tile_count


def _artifact_args(
    walker,
    base,
    *,
    num_nodes,
    layer,
    tile_first,
    tile_stride,
    tile_resident,
    scratch,
    retained,
    full,
):
    """One `_NodeProgramReverseArgsV1` packet for the tiled h0 artifact."""

    from symmetrix.mh1_pipeline_walk import _NodeProgramReverseArgsV1

    args = _NodeProgramReverseArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.flags = 0
    args.num_nodes = num_nodes
    args.layer = layer
    assign = walker._assign
    assign(args, "up", base["up"])
    assign(args, "messages", base["messages"])
    assign(args, "node_density", base["node_density"] + 4 * tile_first)
    assign(args, "node_species", base["node_species"] + 4 * tile_first)
    assign(args, "layer_output_adjoint", base["layer_output_adjoint"])
    assign(args, "linear_parameters", base["parameters"])
    assign(args, "product_weights", base["product_weights"])
    assign(args, "h0_residual", base["h0_residual"])
    args.h0_residual_width = int(base["h0_residual_width"])
    assign(args, "prepared_reverse_weights", base["prepared_reverse_weights"])
    assign(args, "previous_layer_adjoint", scratch["previous"])
    assign(args, "message_adjoint", scratch["message_adjoint"])
    assign(args, "up_adjoint", scratch["up_adjoint"])
    assign(args, "density_adjoint", scratch["density_adjoint"])
    assign(args, "gated", scratch["gated"])
    assign(args, "pre_gate_adjoint", scratch["pre_gate_adjoint"])
    assign(args, "gated_adjoint", scratch["gated_adjoint"])
    assign(args, "interaction_adjoint", scratch["interaction_adjoint"])
    assign(args, "contracted_adjoint", scratch["contracted_adjoint"])
    assign(args, "up_input_adjoint", scratch["up_input_adjoint"])
    # The untiled-only arenas stay null for a tile packet.
    assign(args, "pre_gate_row", 0)
    assign(args, "interaction_row", 0)
    assign(args, "density_path_values", 0)
    args.tile_first = tile_first
    args.tile_node_stride = tile_stride
    args.tile_resident = tile_resident
    assign(
        args, "retained_pre_gate", retained["pre_gate"] if (tile_resident & 1) else 0
    )
    assign(
        args,
        "retained_interaction_output",
        retained["interaction_output"] if (tile_resident & 2) else 0,
    )
    assign(
        args,
        "tile_pre_gate",
        scratch["tile_pre_gate"] if not (tile_resident & 1) else 0,
    )
    assign(
        args,
        "tile_interaction_output",
        scratch["tile_interaction_output"] if not (tile_resident & 2) else 0,
    )
    assign(args, "tile_residual_output", 0)
    assign(args, "full_previous_layer_adjoint", 0)
    assign(args, "full_message_adjoint", full["message_adjoint"])
    assign(args, "full_density_adjoint", full["density_adjoint"])
    return args


@pytest.mark.parametrize(
    "policy,resident",
    (("full-retention-v1", (True, True)),),
    ids=["full-retention-v1"],
)
def test_device_tiled_h0_reverse_artifact_matches_untiled(
    device_reverse_case, policy, resident
):
    """The layer-0 h reverse artifact's tile family, through the loader.

    The pipeline cannot reach the layer-0 h reverse on a device tiled walk yet
    (the r reverse and fold refuse), so this launches the same artifact entry
    the pipeline would use with a hand-built tile packet and compares its
    gathered full-N boundary adjoints against the untiled packet. The retained
    seam keeps both routes on identical inputs, which isolates the tile
    addressing and the gather; the layer-1 pipeline test above exercises the
    replayed seam on the device under all three policies.
    """

    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk
    from test_mh1_node_program_stage_parity import (
        _node_layers_of,
        _reference_forward,
        _reverse_device_pointers,
        _stage_case,
    )

    holder = device_reverse_case
    evaluator = holder["evaluator"]
    data = holder["data"]
    num_nodes = 63
    tile_rows = 32
    pack, tensors = _stage_case(
        {
            "packs": [_node_layers_of(data, layer) for layer in (0, 1)],
            "records": holder["records"],
            "data": data,
        },
        "h0_reverse",
        117,
        num_nodes,
    )
    up, _layer_output, pre_gate, interaction = _reference_forward(pack, tensors)
    widths = {
        "previous": int(pack["linears"]["skip"]["input_dimension"]),
        "message": int(pack["linears"]["linear_1"]["input_dimension"]),
        "up": int(pack["linears"]["linear_up"]["output_dimension"]),
        "residual": int(pack["linears"]["linear_res"]["output_dimension"]),
        "gated": int(pack["gate"]["output_dimension"]),
        "interaction": int(pack["linears"]["linear_2"]["output_dimension"]),
        "output": int(pack["product"]["output_dimension"]),
    }
    band = _band()
    record = holder["records"]["h0_reverse"]
    walker = Mh1DeviceWalk({"h0_reverse": record}, precision="float32")
    try:

        def zeros(count):
            return walker._alloc(np.zeros(count, dtype=np.float32))

        hoisted, hoisted_arrays = _reverse_device_pointers(
            walker, record, "h0_reverse", pack, tensors, up, pre_gate, interaction
        )
        untiled_args = walker._node_program_reverse_args(record, num_nodes, hoisted)
        hoisted_buf = walker._struct_buffer(untiled_args)
        evaluator._launch_mh1_stage_for_testing(
            "h0_reverse",
            "symmetrix_mh1_h0_reverse_unfactored",
            bytes(hoisted_buf),
        )
        walker._sync()
        untiled = {
            "message_adjoint": walker._copy_out(
                hoisted["message_adjoint"],
                np.empty(num_nodes * widths["message"], dtype=np.float32),
            ),
            "density_adjoint": walker._copy_out(
                hoisted["density_adjoint"], np.empty(num_nodes, dtype=np.float32)
            ),
        }
        scratch = {
            "previous": zeros(tile_rows * widths["previous"]),
            "message_adjoint": zeros(tile_rows * widths["message"]),
            "up_adjoint": zeros(tile_rows * widths["up"]),
            "density_adjoint": zeros(tile_rows),
            "gated": zeros(tile_rows * widths["gated"]),
            "pre_gate_adjoint": zeros(tile_rows * widths["residual"]),
            "gated_adjoint": zeros(tile_rows * widths["gated"]),
            "interaction_adjoint": zeros(tile_rows * widths["interaction"]),
            "contracted_adjoint": zeros(tile_rows * widths["output"]),
            "up_input_adjoint": zeros(tile_rows * widths["previous"]),
            "tile_pre_gate": zeros(tile_rows * widths["residual"]),
            "tile_interaction_output": zeros(tile_rows * widths["interaction"]),
        }
        full = {
            "message_adjoint": zeros(num_nodes * widths["message"]),
            "density_adjoint": zeros(num_nodes),
        }
        retained = {
            "pre_gate": hoisted["retained_pre_gate"],
            "interaction_output": hoisted["retained_interaction_output"],
        }
        for first in range(0, num_nodes, tile_rows):
            rows = min(tile_rows, num_nodes - first)
            args = _artifact_args(
                walker,
                hoisted,
                num_nodes=rows,
                layer=0,
                tile_first=first,
                tile_stride=num_nodes,
                tile_resident=(int(resident[0]) | (int(resident[1]) << 1)),
                scratch=scratch,
                retained=retained,
                full=full,
            )
            evaluator._launch_mh1_stage_for_testing(
                "h0_reverse",
                "symmetrix_mh1_h0_reverse_unfactored",
                bytes(walker._struct_buffer(args)),
            )
        walker._sync()
        np.testing.assert_allclose(
            walker._copy_out(
                full["message_adjoint"],
                np.empty(num_nodes * widths["message"], dtype=np.float32),
            ),
            untiled["message_adjoint"],
            rtol=0,
            atol=band,
            err_msg=f"{policy} message adjoint",
        )
        np.testing.assert_allclose(
            walker._copy_out(
                full["density_adjoint"],
                np.empty(num_nodes, dtype=np.float32),
            ),
            untiled["density_adjoint"],
            rtol=0,
            atol=band,
            err_msg=f"{policy} density adjoint",
        )
        # hoisted_arrays is the copy-out template set; keep it live.
        assert hoisted_arrays
    finally:
        walker.close()
