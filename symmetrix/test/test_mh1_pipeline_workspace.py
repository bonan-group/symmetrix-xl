"""MH1 walk workspace + packet wiring (M5 Task 3).

The walk's substrate is native state, not a Python allocation: one
Kokkos-backed workspace owns the payload every slot shares, the per-layer
stage scratch, and one arena per packet dynamic field.
This file pins the three properties T4/T5 build on:

- **Declared extents.** Every buffer's element count is derivable from the
  packet topology (the parameter arenas), the declared stage widths (the
  payload and scratch), and the graph extents — no literals.
- **Growth-only sizing.** A second `ensure` on a graph the capacities already
  cover moves no buffer, so a launch never sees its data pointer change (R3);
  a larger graph grows the capacities.
- **One packet mapping.** `packet()` builds `SymmetrixMh1PipelineArgsV1` from
  the workspace's own arenas through the single production mapping: each
  arena's pointer is the member view's data pointer and each extent is the
  declared topology's logical element count.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

from symmetrix.mace_nonlinear_execution_contract import make_execution_mh1_v4_contract
from symmetrix.mh1_pipeline_topology import (
    MH1_PIPELINE_ABI_VERSION,
    mh1_packet_extents,
    mh1_packet_field_elements,
)
from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation, density_path_value_count

TEST_DIRECTORY = Path(__file__).resolve().parent

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
NUM_NODES = 37
NUM_EDGES = 211

# The tile-row policy reads the walk device's free/total bytes. A host build
# has no device memory info, so the fixture supplies it through the same
# override the whole-module exposes as `execution_geometry_device_free_/
# total_`; these values leave room for the largest candidate.
free_bytes = 48 * 1024**3
total_bytes = 64 * 1024**3


def _native():
    import symmetrix

    return symmetrix


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


@pytest.fixture(scope="module")
def mh1_model():
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    return data, make_execution_mh1_v4_contract(data)


@pytest.fixture(scope="module")
def packet_extents(mh1_model):
    _, contract = mh1_model
    return mh1_packet_extents(contract)


@pytest.fixture(scope="module")
def stage_widths(mh1_model):
    data, _ = mh1_model
    preparation = Mh1WalkPreparation(data)
    widths = []
    for layer in (0, 1):
        prepared = preparation.layers[layer]
        pack = prepared["pack"]
        widths.append(
            {
                "layer_input": int(pack["linears"]["skip"]["input_dimension"]),
                "messages": int(prepared["messages_extent"]),
                "edge_weights": int(prepared["extents_m"]["weight"]),
                "up": int(pack["linears"]["linear_up"]["output_dimension"]),
                "pre_gate": int(pack["linears"]["linear_res"]["output_dimension"]),
                "interaction_output": int(
                    pack["linears"]["linear_2"]["output_dimension"]
                ),
                "layer_output": int(pack["product"]["output_dimension"]),
                "gated": int(pack["gate"]["output_dimension"]),
                "density_path_values": density_path_value_count(pack),
            }
        )
    return widths


# The tile-row policy reads the walk device's free/total bytes. A host build
# has no device memory info, so the fixture supplies it through the same
# override the whole-module exposes as `execution_geometry_device_free_/
# total_`; these values leave room for the largest candidate.
free_bytes = 48 * 1024**3
total_bytes = 64 * 1024**3


@pytest.fixture
def workspace(packet_extents, stage_widths):
    workspace = _native()._mh1_pipeline_workspace(
        packet_extents, stage_widths, NUM_NODES, NUM_EDGES
    )
    workspace.set_device_memory_info(free_bytes, total_bytes)
    return workspace


def _expected_bytes(packet_extents, widths, scalar_size=4):
    nodes = NUM_NODES
    edges = NUM_EDGES
    harmonics_extent = (int(packet_extents["l_max"]) + 1) ** 2
    total = 0
    for layer, entry in enumerate(widths):
        # payload: the forward embeddings/messages/density/node program plus
        # the readout's node-program adjoint. The payload's other three
        # adjoints are duplicates of the layer scratch and are not sized. No
        # per-edge weight row is carried: the conditioning slots are
        # superseded, so no launched stage writes or reads one.
        total += (
            nodes
            * (entry["layer_input"] + entry["messages"] + 1 + 2 * entry["layer_output"])
            * scalar_size
        )
        # stage scratch: up, pre_gate, interaction_output, previous adjoint,
        # message adjoint, up adjoint, density adjoint, then the Host reverse
        # schedule's full-stage phase state (pre_gate, gated, interaction,
        # contracted, and up-input adjoints), then the l-major forward body's
        # gate, skip and folded-correlation slabs (both backends)
        total += (
            nodes
            * (
                entry["up"]
                + entry["pre_gate"]
                + entry["interaction_output"]
                + entry["layer_input"]
                + entry["messages"]
                + entry["up"]
                + 1
                + entry["pre_gate"]
                + entry["gated"]
                + entry["interaction_output"]
                + entry["layer_output"]
                + entry["layer_input"]
                + entry["gated"]
                + 2 * entry["layer_output"]
            )
            * scalar_size
        )
        # Layer 1's register-resident gate writes one `linear_res` row into
        # `residual_output`; layer 0's residual is the reduced table.
        if layer != 0:
            total += nodes * entry["pre_gate"] * scalar_size
        if not _is_host_space():
            total += (
                nodes * (entry["pre_gate"] + entry["interaction_output"])
                + 1  # `density_path_values` is a one-element ABI stub
            ) * scalar_size
    # model-wide: layer-0 embedding table, energies, forces, directed forces
    total += nodes * widths[0]["layer_input"] * scalar_size
    total += nodes * 8 + 3 * nodes * 8 + 3 * edges * 8
    # the device-compacted graph: active/candidate CSR and counts, the 64-bit
    # offsets, compact rows, type segmentation, diagnostic words, and
    # previous-row reuse state. Positions-route atom displacements and the ZBL
    # displacement view are allocated only by the routes that read them.
    # Element counts follow `Mh1PipelineCompactGraphT::ensure`.
    compact_bytes = (
        (nodes + 1) * 4  # receiver offsets
        + nodes * 4  # active counts
        + (nodes + 1) * 4  # candidate offsets
        + edges * 8  # compact index
        + edges * 8  # candidate of edge
        + edges * 4  # active flags
        + edges * 4  # sources
        + edges * 4  # compact neighbour types
        + 2 * nodes * (int(packet_extents["types"]) + 1) * 4  # type offsets/counts
        + edges * 4  # type-sorted compact edges
        + edges * 8  # FP64 radius
        + 3 * edges * scalar_size  # unit directions
        + edges * harmonics_extent * scalar_size  # harmonics
        + nodes * 4  # compact node types
        + nodes * 4  # global node types
        + edges * 4  # global neighbour types
        + 3 * edges * 8  # compact directed forces
        + 2 * 8  # diagnostic words
        + nodes * 4  # previous node types
        + edges * 4  # previous sources
        + edges * 4  # previous neighbour types
        + 8  # previous active-edge count
    )
    # A device build's host mirror is lazy (`ensure_host_mirror`): sizing
    # allocates the launch-side view only, so a buffer-backed term counts once
    # on both builds until a view or an assignment materialises its mirror.
    # `mirror_bytes()` reports the materialised half separately.
    buffer_bytes = total + (
        sum(mh1_packet_field_elements(packet_extents).values()) * scalar_size
    )
    return buffer_bytes + compact_bytes


def test_workspace_sizes_every_buffer_from_declared_extents(
    workspace, packet_extents, stage_widths
):
    assert workspace.num_nodes == NUM_NODES
    assert workspace.num_edges == NUM_EDGES
    scratch_views = 12 if _is_host_space() else 18
    # payload + stage scratch + the device-compacted graph's 18 views + the
    # packet's dynamic parameter arenas.
    compact_views = 18
    assert workspace.view_count == (2 * 8 + 4 + 2 * scratch_views + compact_views + 29)
    assert workspace.bytes == _expected_bytes(packet_extents, stage_widths)
    # Sizing allocates no host mirror: the whole carrier is launch-side.
    assert workspace.mirror_bytes == 0

    payload = workspace.payload
    assert payload.num_nodes == NUM_NODES
    assert payload.num_edges == NUM_EDGES
    assert payload.layer_count == 2
    for layer in (0, 1):
        entry = stage_widths[layer]
        record = payload.layer(layer)
        assert record.embeddings.size == NUM_NODES * entry["layer_input"]
        assert record.messages.size == NUM_NODES * entry["messages"]
        assert record.densities.size == NUM_NODES
        assert record.node_program.size == NUM_NODES * entry["layer_output"]
        # The payload's three adjoint fields duplicate the layer scratch's
        # adjoints and are retired: they exist on the observation surface but
        # hold no storage.
        assert record.embeddings_adjoint.size == 0
        assert record.messages_adjoint.size == 0
        assert record.densities_adjoint.size == 0
        assert record.node_program_adjoint.size == NUM_NODES * entry["layer_output"]
    assert payload.node_embeddings.size == NUM_NODES * stage_widths[0]["layer_input"]
    assert payload.node_energies.size == NUM_NODES
    assert payload.node_forces.size == 3 * NUM_NODES
    assert payload.directed_forces.size == 3 * NUM_EDGES


def test_the_per_edge_weight_width_sizes_nothing(packet_extents, stage_widths):
    """The declared per-edge weight width is not a workspace sizing input.

    The conditioning slots are superseded, so no launched stage reads or
    writes a per-edge weight table; the width survives only because the
    reverse's one-time message proof sizes its own arena from it. Two
    workspaces that differ in nothing but that width must therefore carry
    the same bytes and the same views.
    """

    wider_widths = [dict(entry) for entry in stage_widths]
    for entry in wider_widths:
        entry["edge_weights"] = 2 * entry["edge_weights"]

    baseline = _native()._mh1_pipeline_workspace(
        packet_extents, stage_widths, NUM_NODES, NUM_EDGES
    )
    widened = _native()._mh1_pipeline_workspace(
        packet_extents, wider_widths, NUM_NODES, NUM_EDGES
    )

    assert widened.bytes == baseline.bytes
    assert widened.view_count == baseline.view_count


def test_parameter_arenas_are_sized_by_the_packet_field_table(
    workspace, packet_extents
):
    elements = mh1_packet_field_elements(packet_extents)
    assert len(elements) == 29
    for name, count in elements.items():
        assert workspace.parameter(name).size == count


def test_host_mirror_is_allocated_on_first_use(workspace, packet_extents, stage_widths):
    """The equivalent-size host mirror is not paid for by a walk it never
    serves: it materialises with the first view and is counted apart."""

    name = "layer_0.linear_up"
    elements = mh1_packet_field_elements(packet_extents)[name]
    assert workspace.mirror_bytes == 0
    sized = workspace.bytes

    view = workspace.parameter(name)
    assert view.size == elements

    if _is_host_space():
        # Host builds alias one allocation, so there is never a mirror.
        assert workspace.mirror_bytes == 0
        assert workspace.bytes == sized
        return

    assert workspace.mirror_bytes == elements * view.itemsize
    assert workspace.bytes == sized + elements * view.itemsize
    # A second view reuses the materialised mirror.
    workspace.parameter(name)
    assert workspace.mirror_bytes == elements * view.itemsize


def _is_host_space():
    return _native()._kokkos_default_execution_space() in ("OpenMP", "Serial")


def test_packet_points_at_the_workspace_arenas(workspace, packet_extents):
    if not _is_host_space():
        pytest.skip(
            "device packet pointers address device memory; the field -> "
            "member pointer mapping itself is pinned by "
            "test_mh1_pipeline_packet.py"
        )
    linear_up = np.arange(
        mh1_packet_field_elements(packet_extents)["layer_0.linear_up"],
        dtype=np.float32,
    )
    workspace.set_parameter("layer_0.linear_up", linear_up)
    radial_basis = np.linspace(1.0, 2.0, 8)
    atomic_energies = np.zeros(4)
    workspace.set_read_only_tables(radial_basis, atomic_energies, 4.5, 1.25, -0.5)
    packet = workspace.packet()

    # struct_size: 2 uint32 header, 6 int32 scalars, 2 int32 per-layer
    # correlation, 29 arena pointers, 2 read-only table pointers, 3 doubles.
    assert packet["struct_size"] == 2 * 4 + 6 * 4 + 2 * 4 + 31 * 8 + 3 * 8
    assert packet["abi_version"] == MH1_PIPELINE_ABI_VERSION
    assert packet["layers"] == 2
    for axis in ("types", "channels", "l_max", "radial", "edge_channels"):
        assert packet[axis] == packet_extents[axis]
    assert packet["product_correlation"] == [
        packet_extents["layer_0"]["product_correlation"],
        packet_extents["layer_1"]["product_correlation"],
    ]

    elements = mh1_packet_field_elements(packet_extents)
    arena = workspace.parameter("layer_0.linear_up")
    assert arena.ctypes.data == packet["arenas"]["layer_0.linear_up"]["pointer"]
    assert arena.tolist() == linear_up.tolist()
    for name, count in elements.items():
        assert packet["arenas"][name]["elements"] == count
    assert packet["radial_basis"] == radial_basis.ctypes.data
    assert packet["atomic_energies"] == atomic_energies.ctypes.data
    assert packet["cutoff"] == 4.5
    assert packet["scale"] == 1.25
    assert packet["shift"] == -0.5


def test_packet_rejects_unset_read_only_tables(workspace):
    # The workspace fixture never binds the evaluator tables unless a test
    # asks; the builder names the missing table instead of emitting a packet
    # whose stage would dereference null.
    with pytest.raises(ValueError, match="radial_basis"):
        workspace.packet()


def test_ensure_is_growth_only(packet_extents, stage_widths):
    workspace = _native()._mh1_pipeline_workspace(
        packet_extents, stage_widths, NUM_NODES, NUM_EDGES
    )
    arena = workspace.parameter("layer_0.linear_up")
    address = arena.ctypes.data
    driven = workspace.payload.directed_forces
    directed_address = driven.ctypes.data
    bytes_before = workspace.bytes

    # A smaller graph keeps every allocation (and every data pointer).
    workspace.ensure(packet_extents, stage_widths, NUM_NODES - 5, NUM_EDGES - 7)
    assert workspace.bytes == bytes_before
    assert workspace.parameter("layer_0.linear_up").ctypes.data == address
    assert workspace.payload.directed_forces.ctypes.data == directed_address
    assert workspace.num_nodes == NUM_NODES - 5
    assert workspace.payload.num_nodes == NUM_NODES - 5

    # A larger graph grows the graph-backed buffers.
    workspace.ensure(packet_extents, stage_widths, NUM_NODES * 2, NUM_EDGES * 2)
    assert workspace.bytes > bytes_before
    assert workspace.num_nodes == NUM_NODES * 2
    assert workspace.payload.directed_forces.size == 3 * NUM_EDGES * 2
    assert workspace.payload.layer(0).densities.size == NUM_NODES * 2


def test_reuse_follows_each_layer_width_not_the_maximum(packet_extents, stage_widths):
    """A per-layer width change re-sizes that layer; the maximum decides nothing.

    The qualified shape's message widths are 36 and 84, so layer 0 can move
    without changing the pair's maximum. A reuse gate that compared that
    maximum would call the two walks the same and keep layer 0's stale walk
    buffers.
    """

    workspace = _native()._mh1_pipeline_workspace(
        packet_extents, stage_widths, NUM_NODES, NUM_EDGES
    )
    narrow = int(stage_widths[0]["messages"])
    maximum = int(stage_widths[1]["messages"])
    assert narrow < maximum, "the qualified shape must leave headroom"

    # One layer moves; the maximum and the other layer do not.
    wider = copy.deepcopy(stage_widths)
    wider[0]["messages"] = narrow + 1
    assert max(int(entry["messages"]) for entry in wider) == maximum

    workspace.ensure(packet_extents, wider, NUM_NODES, NUM_EDGES)
    assert workspace.payload.layer(0).messages.size == NUM_NODES * (narrow + 1)
    assert workspace.payload.layer(1).messages.size == NUM_NODES * maximum


# --------------------------------------------------------------------------
# Full-FP64 workspaces (Task 2A): the same carrier in the double scalar.
# --------------------------------------------------------------------------


@pytest.fixture
def workspace64(packet_extents, stage_widths):
    return _native()._mh1_pipeline_workspace(
        packet_extents, stage_widths, NUM_NODES, NUM_EDGES, "float64"
    )


def test_float64_workspace_declares_float64_arenas(
    workspace64, packet_extents, stage_widths
):
    """The pipeline scalar is double end to end: every arena, view, and byte.

    The energy/force/stress accumulators keep their own widths (double) in
    both precisions, which is why the byte count is the FP32 sizing with only
    the Scalar buffers widened.
    """

    assert workspace64.precision == "float64"
    assert workspace64.num_nodes == NUM_NODES
    assert workspace64.num_edges == NUM_EDGES
    assert workspace64.bytes == _expected_bytes(
        packet_extents, stage_widths, scalar_size=8
    )
    assert workspace64.bytes > _expected_bytes(packet_extents, stage_widths)
    elements = mh1_packet_field_elements(packet_extents)
    assert len(elements) == 29
    for name, count in elements.items():
        view = workspace64.parameter(name)
        assert view.dtype == np.float64, name
        assert view.size == count, name
    # The Python-walk qualification carrier is the FP32 harness; an FP64
    # workspace refuses rather than exposing a float32 payload.
    with pytest.raises(ValueError, match="float64 MH1 workspace"):
        workspace64.payload


def test_float64_workspace_round_trips_float64_parameters(workspace64, packet_extents):
    """Values are preserved exactly and a float32 array is refused, not cast."""

    name = "layer_0.linear_up"
    count = mh1_packet_field_elements(packet_extents)[name]
    values = np.linspace(1.0 / 3.0, 2.0 / 3.0, count, dtype=np.float64)
    workspace64.set_parameter(name, values)
    assert workspace64.parameter(name).tolist() == values.tolist()

    # A float32 array would silently quantize in an FP64 arena: refuse it.
    downcast = np.asarray(values, dtype=np.float32)
    with pytest.raises(TypeError, match="float64"):
        workspace64.set_parameter(name, downcast)
    # The rejected write did not disturb the arena.
    assert workspace64.parameter(name).tolist() == values.tolist()


def test_float32_workspace_refuses_a_float64_parameter(workspace, packet_extents):
    """The strictness is symmetric: FP32 never widens a double array silently."""

    name = "layer_0.linear_up"
    count = mh1_packet_field_elements(packet_extents)[name]
    with pytest.raises(TypeError, match="float32"):
        workspace.set_parameter(name, np.zeros(count, dtype=np.float64))


def test_float64_workspace_packet_declares_the_double_field_width(
    workspace64, packet_extents
):
    """The packet maps the same 29 fields with an 8-byte stride per element."""

    workspace64.set_read_only_tables(
        np.linspace(1.0, 2.0, 8),
        np.zeros(4),
        4.5,
        1.25,
        -0.5,
    )
    packet = workspace64.packet()
    assert packet["field_type"] == "float64"
    assert packet["field_type_size"] == 8
    elements = mh1_packet_field_elements(packet_extents)
    for name, count in elements.items():
        entry = packet["arenas"][name]
        assert entry["elements"] == count
    # A one-element difference in a field is a scalar-size stride apart.
    first = packet["arenas"]["layer_0.linear_up"]["pointer"]
    second = packet["arenas"]["layer_0.readout"]["pointer"]
    assert (second - first) % 8 == 0
    if _is_host_space():
        # Host builds alias one allocation, so the packet's launch pointer is
        # the numpy view's address. On a device build the packet addresses the
        # CUDA allocation while `parameter()` exposes the host mirror (the
        # observation side), so the two addresses differ by design.
        assert packet["arenas"]["layer_0.linear_up"]["pointer"] == (
            workspace64.parameter("layer_0.linear_up").ctypes.data
        )


def test_float64_workspace_ensure_is_growth_only(packet_extents, stage_widths):
    workspace = _native()._mh1_pipeline_workspace(
        packet_extents, stage_widths, NUM_NODES, NUM_EDGES, "float64"
    )
    address = workspace.parameter("layer_0.linear_up").ctypes.data
    bytes_before = workspace.bytes
    workspace.ensure(packet_extents, stage_widths, NUM_NODES - 5, NUM_EDGES - 7)
    assert workspace.bytes == bytes_before
    assert workspace.parameter("layer_0.linear_up").ctypes.data == address
    workspace.ensure(packet_extents, stage_widths, NUM_NODES * 2, NUM_EDGES * 2)
    assert workspace.bytes > bytes_before
    assert workspace.num_nodes == NUM_NODES * 2


# --------------------------------------------------------------------------
# Staged node tiling (Task 1): the workspace mode, the fixed per-walk grid,
# and the tile-row policy.
# --------------------------------------------------------------------------


def test_tile_grid_is_fixed_for_the_walk(workspace):
    workspace.tile_mode = "tiled"
    first = workspace.select_tile_rows(5000, free_bytes, total_bytes)
    assert first == 1024
    workspace.begin_walk(5000)
    assert workspace.tile_rows == first
    # With the empty Task-1 byte model both sizes select 1024 rows, so the
    # tile count is what pins the per-walk re-selection: ceil(5000/1024) = 5.
    assert workspace.tile_count == 5
    # a second walk on a different size re-selects and fences
    workspace.begin_walk(9000)
    assert workspace.tile_rows == workspace.select_tile_rows(
        9000, free_bytes, total_bytes
    )
    # ceil(9000/1024) = 9
    assert workspace.tile_count == 9


def test_tile_policy_throws_when_nothing_fits(workspace):
    workspace.tile_mode = "tiled"
    with pytest.raises(RuntimeError, match="tile arena requires at least"):
        workspace.select_tile_rows(5000, free_bytes=1 << 20, total_bytes=1 << 21)


def test_tile_policy_picks_the_largest_candidate_that_fits(workspace):
    workspace.tile_mode = "tiled"
    rows = workspace.select_tile_rows(
        5000, free_bytes=free_bytes, total_bytes=total_bytes
    )
    assert rows in (1024, 768, 512, 384, 256)


def test_untiled_mode_sizes_no_tile_scratch(workspace):
    workspace.tile_mode = "untiled"
    workspace.ensure(nodes=NUM_NODES, edges=NUM_EDGES)
    assert workspace.byte_report()["l0.tile.fwd.pre_gate"] == 0


def test_node_state_policy_controls_residency(workspace):
    workspace.tile_mode = "tiled"
    for policy, pre_gate_resident, interaction_resident in (
        ("full-retention-v1", True, True),
        ("retain-interaction-v1", False, True),
        ("recompute-v1", False, False),
    ):
        workspace.node_state_policy = policy
        assert workspace.field_is_resident(0, "pre_gate") is pre_gate_resident
        assert (
            workspace.field_is_resident(0, "interaction_output") is interaction_resident
        )


def test_alias_policy_is_refused_by_name(workspace):
    # No staged stage overwrites a dead forward row with its adjoint, so the
    # alias would retain exactly what full retention retains; the vocabulary
    # names the whole-module route that does implement it.
    with pytest.raises(ValueError, match="whole-module route implements it"):
        workspace.node_state_policy = "reuse-adjoints-v1"


def test_unknown_node_state_policy_is_refused(workspace):
    with pytest.raises(ValueError, match="node_state_policy"):
        workspace.node_state_policy = "fast-v1"


def test_factory_applies_node_state_policy_before_sizing(packet_extents, stage_widths):
    """The factory's ``node_state_policy`` keyword is installed before the
    first sizing, so the carrier reports (and sizes for) the configured policy
    rather than the memory-space default."""

    workspace = _native()._mh1_pipeline_workspace(
        packet_extents,
        stage_widths,
        NUM_NODES,
        NUM_EDGES,
        node_state_policy="retain-interaction-v1",
    )
    assert workspace.node_state_policy == "retain-interaction-v1"
    # The residency seams reflect the configured policy: pre_gate is recomputed
    # (not resident), interaction_output is retained.
    workspace.tile_mode = "tiled"
    assert workspace.field_is_resident(0, "pre_gate") is False
    assert workspace.field_is_resident(0, "interaction_output") is True


def test_factory_default_node_state_policy_matches_memory_space(
    packet_extents, stage_widths
):
    """No policy keyword keeps the whole-module's memory-space default:
    recompute-v1 on host, full-retention-v1 on device."""

    workspace = _native()._mh1_pipeline_workspace(
        packet_extents, stage_widths, NUM_NODES, NUM_EDGES
    )
    backend = str(_native()._backend_build_info()["backend"])
    expected = "recompute-v1" if backend == "cpu" else "full-retention-v1"
    assert workspace.node_state_policy == expected


# --------------------------------------------------------------------------
# Staged node tiling (Task 2): the two tile scratch sets and the live-byte
# model the tile-row policy reads.
# --------------------------------------------------------------------------


def test_tile_scratch_is_growth_only(workspace):
    workspace.tile_mode = "tiled"
    workspace.ensure(nodes=5000, edges=514000)
    before = workspace.byte_report()
    workspace.ensure(nodes=5000, edges=514000)
    assert workspace.byte_report() == before


def test_tile_byte_model_excludes_the_untiled_fields(workspace):
    workspace.tile_mode = "tiled"
    # The default policy is backend-dependent (`recompute-v1` on host,
    # `full-retention-v1` on device, mirroring the whole-module), so pin the
    # recomputing policy this test is about. Under a retaining policy
    # `pre_gate` is resident and correctly absent from the tile model.
    workspace.node_state_policy = "recompute-v1"
    workspace.ensure(nodes=5000, edges=514000)
    report = workspace.byte_report()
    assert report["l0.tile.fwd.pre_gate"] > 0
    assert report["l0.scratch.pre_gate"] == 0
    # the whole-module's seven dead views are not budgeted here
    assert "l0.tile.fwd.linear_1_adjoint" not in report


def test_retained_policy_moves_the_seam_out_of_the_tile_model(workspace):
    workspace.tile_mode = "tiled"
    workspace.node_state_policy = "full-retention-v1"
    workspace.ensure(nodes=5000, edges=514000)
    report = workspace.byte_report()
    assert report["l0.tile.fwd.pre_gate"] == 0
    assert report["l0.scratch.pre_gate"] > 0
    recompute_bytes = workspace.tile_bytes_for_rows(512)
    workspace.node_state_policy = "recompute-v1"
    workspace.ensure(nodes=5000, edges=514000)
    assert workspace.tile_bytes_for_rows(512) > recompute_bytes


def test_density_path_arena_is_an_abi_stub(workspace):
    """`density_path_values` is a loader vestige no stage reads: a tiled
    packet does not require it at all, and an untiled one requires only a
    non-null pointer. It is therefore one element on the device, never the
    full node-by-path extent the widths table carries."""

    for mode in ("untiled", "tiled"):
        workspace.tile_mode = mode
        workspace.node_state_policy = "full-retention-v1"
        workspace.ensure(nodes=5000, edges=514000)
        report = workspace.byte_report()
        # `density_adjoint` is one element per node, so it measures the scalar.
        scalar = report["l0.scratch.density_adjoint"] // 5000
        for layer in (0, 1):
            assert report[f"l{layer}.scratch.density_path_values"] <= scalar, mode


def test_node_state_policy_change_resizes_unchanged_keeps_layout(workspace):
    """An unchanged policy re-runs ``ensure`` without moving a buffer; a changed
    policy re-sizes the tile set instead of silently keeping the old layout."""

    workspace.tile_mode = "tiled"
    workspace.node_state_policy = "full-retention-v1"
    workspace.ensure(nodes=5000, edges=514000)
    address = workspace.parameter("layer_0.linear_up").ctypes.data
    # Measured after the view, so a materialised mirror cannot make an
    # unchanged policy look like a re-sizing.
    retained = workspace.byte_report()
    workspace.ensure(nodes=5000, edges=514000)
    assert workspace.byte_report() == retained
    assert workspace.parameter("layer_0.linear_up").ctypes.data == address
    # Under full retention `pre_gate` stays full-N and is absent from the tile
    # model; under recompute it moves into the tile set, so the sizing differs.
    assert retained["l0.tile.fwd.pre_gate"] == 0
    workspace.node_state_policy = "recompute-v1"
    workspace.ensure(nodes=5000, edges=514000)
    changed = workspace.byte_report()
    assert changed != retained
    assert changed["l0.tile.fwd.pre_gate"] > 0


def test_set_read_only_tables_uploads_atomic_energies_device_mirror(workspace):
    """Device builds must mirror ``atomic_energies`` into launch-space memory
    rather than letting the energy-tail kernel dereference the host pointer."""

    radial_basis = np.linspace(1.0, 2.0, 8, dtype=np.float64)
    atomic_energies = np.array([-1.5, -2.25, -3.75, -4.125], dtype=np.float64)
    workspace.set_read_only_tables(radial_basis, atomic_energies, 4.5, 1.25, -0.5)
    packet = workspace.packet()
    assert packet["atomic_energies"] == atomic_energies.ctypes.data
    if _is_host_space():
        assert packet["atomic_energies_device"] == 0
    else:
        assert packet["atomic_energies_device"] != 0
        assert packet["atomic_energies_device"] != atomic_energies.ctypes.data
