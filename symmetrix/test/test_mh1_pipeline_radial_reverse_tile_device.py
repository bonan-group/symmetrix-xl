"""The staged radial reverse's tiled route on the device (Task 7d).

The host module (`test_mh1_pipeline_reverse.py`) owns the reverse composition
tests and the single provisional band assignment lives in
`test_mh1_pipeline_forward.py`. This module runs the staged radial reverse on
the device artifacts and asserts one thing: a receiver-sliced packet matches
the untiled packet within that band, under every node-state policy.

The tiled device route is a separate `_tile` kernel: the untiled entry and
every untiled helper stay byte-identical, and a tiled packet is dispatched to
the artifact's receiver-sliced twin. The layer-1 surface is driven through the
real cursor/loader path (`run_until("r1_reverse")`). Since Task 6e tiles the
fold, a tiled device walk now also reaches layer 0's tiled radial reverse
through the pipeline (the reachability pin below); the direct `r0_reverse`
artifact launch is kept as the artifact-level contract test.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent

# The forward suite's tiled fixture count: the 512-row grid splits it into two
# tiles (512 + 188), so both a full tile and a remainder tile are exercised.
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
        pytest.skip("the tiled staged radial reverse requires CUDA or HIP")


@pytest.fixture(scope="module")
def device_radial_case(tmp_path_factory):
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
    graph = reverse._graph("device-tiled-radial-reverse", 1024, TILED_REVERSE_NODES)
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
    """One forward + reverse cursor stopped after the layer-1 radial reverse."""

    cursor, workspace = _cursor_open(
        holder, tile_mode=tile_mode, node_state_policy=node_state_policy
    )
    cursor.run_until("r1_reverse")
    # The radial reverse consumes the h reverse's gathered message and density
    # adjoints (full-N) and emits the full-N source adjoint. All three are
    # valid at this checkpoint.
    observed = {
        name: np.array(cursor._state_field(name), copy=True)
        for name in (
            "l1.message_adjoint",
            "l1.density_adjoint",
            "reverse.source_adjoint",
        )
    }
    return observed, workspace, cursor.reverse_report()


def test_device_tiled_r1_reverse_matches_untiled_within_band(device_radial_case):
    """Tiled vs untiled staged radial reverse (layer 1) on the device."""

    band = _band()
    untiled, untiled_workspace, _ = _cursor_pair(
        device_radial_case, tile_mode="untiled"
    )
    assert untiled_workspace.tile_rows == 0
    for policy, resident in POLICIES:
        tiled, workspace, report = _cursor_pair(
            device_radial_case,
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
            # The density adjoint is identically zero in this fixture; the
            # message and source adjoints must not be, or the comparison
            # would not exercise the tile addressing.
            if name != "l1.density_adjoint":
                assert np.any(expected != 0.0), name
            np.testing.assert_allclose(
                tiled[name],
                expected,
                rtol=0,
                atol=band,
                err_msg=f"{policy} {name}",
            )
        # R10: the up input stays a full-N, source-indexed base; only the
        # receiver-major inputs move to the tile's first receiver.
        assert report["radial_neighbor_features_offset"] == 0, policy
        # One receiver-sliced launch per tile for layer 1 only.
        assert report["radial_tile_launches"] == workspace.tile_count, policy
        # The reverse tile loop recomputes each clear seam bit per tile; only
        # layer 1's h reverse precedes this checkpoint.
        per_tile = int(not resident[0]) + int(not resident[1])
        assert report["recompute_launches"] == per_tile * workspace.tile_count
        assert report["retained_pre_gate_launches"] == (
            int(resident[0]) * workspace.tile_count
        )


def test_device_tiled_radial_reverse_advances_past_the_fold(device_radial_case):
    """The tiled walk now runs r1, the fold and layer 0.

    Before Task 7d the walk refused at r1_reverse; 7d moved the refusal to the
    fold, and Task 6e removed it by tiling the fold. This pins the new
    boundary: the fold runs per tile and the walk continues into layer 0.
    """

    cursor, workspace = _cursor_open(
        device_radial_case,
        tile_mode="tiled",
        node_state_policy="full-retention-v1",
    )
    cursor.run_until("r1_reverse")
    cursor.run_until("fold")
    assert cursor.reverse_report()["fold_launches"] == workspace.tile_count
    cursor.run_until("h0_reverse")
    cursor.run_until("r0_reverse")
    report = cursor.reverse_report()
    assert report["radial_launches"] == 2
    assert report["radial_tile_launches"] == 2 * workspace.tile_count


# --------------------------------------------------------------------------
# The layer-0 radial reverse artifact, through the loader/launcher.
# --------------------------------------------------------------------------


def _spline_struct(coefficients_ptr, functions):
    from symmetrix.mh1_pipeline_walk import _RadialSplineV1

    spline = _RadialSplineV1()
    spline.struct_size = ctypes.sizeof(spline)
    # One edge type, one interval, zero coefficients in a buffer large enough
    # for the emitted `weight_offset + channel` basis index.
    spline.edge_types = 1
    spline.intervals = 1
    spline.functions = int(functions)
    spline.h = 1.0
    spline.x0 = 0.0
    spline.coefficients = ctypes.c_void_p(coefficients_ptr)
    return spline


def _radial_packets(
    walker,
    *,
    num_nodes,
    num_edges,
    first,
    rows,
    tile_stride,
    node_types_ptr,
    receiver_offsets_ptr,
    neigh_indices_ptr,
    neigh_types_ptr,
    radius_ptr,
    xyz_ptr,
    harmonics_ptr,
    features_ptr,
    output_adjoint_ptr,
    output_mask_ptr,
    density_adjoint_ptr,
    source_adjoint_ptr,
    directed_forces_ptr,
    spline,
):
    """One radial reverse packet; `first/rows` slice the receiver-major inputs.

    `tile_stride` is zero for the untiled reference packet and the full node
    count for a receiver-sliced one (R11's prefix stride).
    """

    from symmetrix.mh1_pipeline_walk import _RadialEdgeArgsV1, _RadialSourceArgsV1

    source = _RadialSourceArgsV1()
    source.struct_size = ctypes.sizeof(source)
    source.num_nodes = rows
    source.num_edges = num_edges
    source.active_type_count = 1
    source.radial = spline
    walker._assign(source, "node_types", node_types_ptr + first * 4)
    walker._assign(source, "neigh_indices", neigh_indices_ptr)
    walker._assign(source, "neigh_types", neigh_types_ptr)
    walker._assign(source, "radius", radius_ptr)
    walker._assign(source, "output_adjoint", output_adjoint_ptr)
    walker._assign(source, "output_mask", output_mask_ptr)
    walker._assign(source, "node_density_adjoint", density_adjoint_ptr + first * 4)
    walker._assign(source, "source_adjoint", source_adjoint_ptr)
    walker._assign(source, "receiver_offsets", receiver_offsets_ptr + first * 4)
    source.tile_first = first
    source.tile_node_stride = tile_stride

    edge = _RadialEdgeArgsV1()
    edge.struct_size = ctypes.sizeof(edge)
    edge.coordinate_scalar_size = ctypes.sizeof(ctypes.c_float)
    edge.coordinates_are_unit = 1
    edge.num_nodes = rows
    edge.num_edges = num_edges
    edge.xyz = ctypes.c_void_p(xyz_ptr)
    walker._assign(edge, "radius", radius_ptr)
    edge.radial = spline
    edge.harmonics_values = ctypes.c_void_p(harmonics_ptr)
    edge.harmonics_gradients = None
    edge.neighbor_features = ctypes.c_void_p(features_ptr)
    edge.output_adjoint = ctypes.c_void_p(output_adjoint_ptr)
    edge.directed_forces = ctypes.cast(
        directed_forces_ptr, ctypes.POINTER(ctypes.c_double)
    )
    return source, edge


def test_device_tiled_r0_reverse_matches_untiled_within_band(device_radial_case):
    """Exercise both R0 entries through the production cursor on HIP and CUDA."""

    def run(mode, policy):
        cursor, workspace = _cursor_open(
            device_radial_case, tile_mode=mode, node_state_policy=policy
        )
        cursor.run_until("r0_reverse")
        source = np.array(cursor._state_field("reverse.source_adjoint"), copy=True)
        if mode == "tiled":
            assert workspace.tile_count == 2
            assert cursor.reverse_report()["radial_tile_launches"] == 4
        cursor.run_until("directed_forces")
        return {
            "source_adjoint": source,
            **{
                name: np.array(cursor._state_field(name), copy=True)
                for name in ("directed_forces", "node_forces", "stress")
            },
        }

    reference = run("untiled", "full-retention-v1")
    for policy, _ in POLICIES:
        tiled = run("tiled", policy)
        for field, expected in reference.items():
            assert np.all(np.isfinite(expected)) and np.any(expected), field
            np.testing.assert_allclose(
                tiled[field],
                expected,
                rtol=0,
                atol=_band(),
                err_msg=f"{policy} {field}",
            )


# The raw ABI fixture below allocates with cuda-python and uses the CUDA
# test launcher. Both devices exercise the native R0 kernels above.
@pytest.mark.cuda
def test_device_tiled_r0_reverse_artifact_matches_untiled(device_radial_case):
    """The layer-0 radial artifact's receiver-sliced kernel, through the loader.

    Launch the same entry as the cursor with a hand-built two-tile packet over a
    synthetic receiver-major graph and compare the tile-accumulated source
    adjoint and directed forces against the untiled packet on the same device
    inputs. Distinct per-node values make a wrong receiver base visible.
    """

    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk
    from symmetrix.mh1_pipeline_stages import _radial_render_payload
    from symmetrix.mh1_pipeline_walk import _radial_extents

    holder = device_radial_case
    evaluator = holder["evaluator"]
    data = holder["data"]
    interaction = _radial_render_payload(data, 0)["interaction"]
    extents = _radial_extents(interaction)
    channels = extents["channels"]
    edge_harmonics = extents["edge_harmonics"]
    source_width = extents["source_harmonics"] * channels
    output_width = extents["output_components"] * channels
    functions = extents["density_function"] + channels + 8

    num_nodes = 63
    tile_rows = 32
    rng = np.random.default_rng(20261207)
    # A deterministic receiver-major CSR with a few receivers that own no
    # edges, so the tile walk sees holes as well as rows.
    counts = np.array(
        [2 if receiver % 7 else 0 for receiver in range(num_nodes)],
        dtype=np.int32,
    )
    receiver_offsets = np.zeros(num_nodes + 1, dtype=np.int32)
    receiver_offsets[1:] = np.cumsum(counts)
    num_edges = int(receiver_offsets[-1])
    assert num_edges > 0 and int((counts > 0).sum()) > tile_rows
    neigh_indices = np.empty(num_edges, dtype=np.int32)
    for receiver in range(num_nodes):
        for edge in range(
            int(receiver_offsets[receiver]), int(receiver_offsets[receiver + 1])
        ):
            neigh_indices[edge] = (
                receiver * 5 + (edge - int(receiver_offsets[receiver]))
            ) % num_nodes
    node_types = np.zeros(num_nodes, dtype=np.int32)
    neigh_types = np.zeros(num_edges, dtype=np.int32)
    radius = rng.uniform(0.5, 1.5, num_edges).astype(np.float64)
    directions = rng.standard_normal((num_edges, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    xyz = directions.astype(np.float32)
    harmonics = rng.standard_normal(num_edges * edge_harmonics).astype(np.float32)
    features = rng.standard_normal(num_nodes * source_width).astype(np.float32)
    output_adjoint = rng.standard_normal(num_nodes * output_width).astype(np.float32)
    output_mask = np.ones(output_width, dtype=np.float32)
    density_adjoint = rng.standard_normal(num_nodes).astype(np.float32)

    walker = Mh1DeviceWalk(
        {"r0_reverse": holder["records"]["r0_reverse"]}, precision="float32"
    )
    try:

        def device(array):
            return walker._alloc(array)

        def empty(dtype, count):
            return device(np.zeros(count, dtype=dtype))

        node_types_ptr = device(node_types)
        neigh_indices_ptr = device(neigh_indices)
        neigh_types_ptr = device(neigh_types)
        receiver_offsets_ptr = device(receiver_offsets)
        radius_ptr = device(radius)
        xyz_ptr = device(xyz)
        harmonics_ptr = device(harmonics)
        features_ptr = device(features)
        output_adjoint_ptr = device(output_adjoint)
        output_mask_ptr = device(output_mask)
        density_adjoint_ptr = device(density_adjoint)
        coefficients_ptr = device(rng.standard_normal(4 * functions).astype(np.float32))
        spline = _spline_struct(coefficients_ptr, functions)

        def run(first, rows, tile_stride):
            source_adjoint_ptr = empty(np.float32, num_nodes * source_width)
            directed_forces_ptr = empty(np.float64, 3 * num_edges)
            source, edge = _radial_packets(
                walker,
                num_nodes=num_nodes,
                num_edges=num_edges,
                first=first,
                rows=rows,
                tile_stride=tile_stride,
                node_types_ptr=node_types_ptr,
                receiver_offsets_ptr=receiver_offsets_ptr,
                neigh_indices_ptr=neigh_indices_ptr,
                neigh_types_ptr=neigh_types_ptr,
                radius_ptr=radius_ptr,
                xyz_ptr=xyz_ptr,
                harmonics_ptr=harmonics_ptr,
                features_ptr=features_ptr,
                output_adjoint_ptr=output_adjoint_ptr,
                output_mask_ptr=output_mask_ptr,
                density_adjoint_ptr=density_adjoint_ptr,
                source_adjoint_ptr=source_adjoint_ptr,
                directed_forces_ptr=directed_forces_ptr,
                spline=spline,
            )
            evaluator._launch_mh1_stage_for_testing(
                "r0_reverse",
                "symmetrix_mh1_r0_reverse_unfactored",
                bytes(walker._struct_buffer(source)),
                bytes(walker._struct_buffer(edge)),
            )
            return source_adjoint_ptr, directed_forces_ptr

        untiled_source, untiled_forces = run(0, num_nodes, 0)
        walker._sync()
        tiled_source = empty(np.float32, num_nodes * source_width)
        tiled_forces = empty(np.float64, 3 * num_edges)
        for first in range(0, num_nodes, tile_rows):
            rows = min(tile_rows, num_nodes - first)
            source, edge = _radial_packets(
                walker,
                num_nodes=num_nodes,
                num_edges=num_edges,
                first=first,
                rows=rows,
                tile_stride=num_nodes,
                node_types_ptr=node_types_ptr,
                receiver_offsets_ptr=receiver_offsets_ptr,
                neigh_indices_ptr=neigh_indices_ptr,
                neigh_types_ptr=neigh_types_ptr,
                radius_ptr=radius_ptr,
                xyz_ptr=xyz_ptr,
                harmonics_ptr=harmonics_ptr,
                features_ptr=features_ptr,
                output_adjoint_ptr=output_adjoint_ptr,
                output_mask_ptr=output_mask_ptr,
                density_adjoint_ptr=density_adjoint_ptr,
                source_adjoint_ptr=tiled_source,
                directed_forces_ptr=tiled_forces,
                spline=spline,
            )
            evaluator._launch_mh1_stage_for_testing(
                "r0_reverse",
                "symmetrix_mh1_r0_reverse_unfactored",
                bytes(walker._struct_buffer(source)),
                bytes(walker._struct_buffer(edge)),
            )
        walker._sync()
        untiled_source_host = walker._copy_out(
            untiled_source, np.empty(num_nodes * source_width, dtype=np.float32)
        )
        untiled_forces_host = walker._copy_out(
            untiled_forces, np.empty(3 * num_edges, dtype=np.float64)
        )
        band = _band()
        assert np.any(untiled_source_host != 0.0)
        assert np.any(untiled_forces_host != 0.0)
        np.testing.assert_allclose(
            walker._copy_out(
                tiled_source, np.empty(num_nodes * source_width, dtype=np.float32)
            ),
            untiled_source_host,
            rtol=0,
            atol=band,
            err_msg="tiled source adjoint",
        )
        np.testing.assert_allclose(
            walker._copy_out(tiled_forces, np.empty(3 * num_edges, dtype=np.float64)),
            untiled_forces_host,
            rtol=0,
            atol=band,
            err_msg="tiled directed forces",
        )
    finally:
        walker.close()
