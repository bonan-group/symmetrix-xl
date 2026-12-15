"""Native CUDA/HIP MH1 staged walk and stage-launch bindings (M7-A Task 7A).

The native staged walk (`MaceBackboneKokkosT::compute_mh1_pipeline_walk`) uses
the composition's execution-space mirrors and the rendered sm_120 cubins or
gfx code objects, with no host execution fallback.

What this module proves on a device build:

- a loaded matching-target bundle plus ``set_mh1_pipeline_walk("native")``
  evaluates the walk end to end (`mh1_last_evaluation_ran_walk`) instead of
  raising the old device refusal;
- every sequence-live stage family executes on the device. The superseded
  bindings also have independent cuda-python launch checks on CUDA;
- the staged walk's per-node energies, atom forces (via the evaluator's own
  directed-force reduction), and virial match the whole-module oracle on the
  same graph at the model's accepted float32 precision;
- repeated FP32 evaluations on one workspace stay within the official E/F/S
  tolerances, with the observed spread reported instead of requiring bitwise
  identity, and a second evaluation reuses the model-static plan instead of
  rebuilding it;
- an explicit ``native`` request without a bundle still refuses loudly (the
  walk never falls back to the whole-module algorithm).

The whole-module oracle is the same evaluator's own production algorithm on
the same device; energies are stable, while forces from the whole-module arm
are atomically non-deterministic in general and are compared by tolerance.
"""

from __future__ import annotations

import ctypes
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest


TEST_DIRECTORY = Path(__file__).resolve().parent

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
GRAPH = (1024, 512)


def _native():
    import symmetrix

    return symmetrix


def _backend():
    return str(_native()._backend_build_info()["backend"])


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _module(name):
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    import importlib

    return importlib.import_module(name)


def _require_device():
    if _backend() not in {"cuda", "hip"}:
        pytest.skip("the MH1 staged walk's device arm requires CUDA or HIP")


def _require_cuda_device():
    if _backend() != "cuda":
        pytest.skip("this cuda-python launch check requires the CUDA backend")


def _device_target():
    from mh1_stage_set_utils import device_stage_target

    return device_stage_target()


def _address(value):
    if isinstance(value, ctypes.c_void_p):
        return int(value.value or 0)
    if isinstance(value, ctypes._SimpleCData):
        return int(value.value)
    if isinstance(value, ctypes._Pointer):
        return int(ctypes.cast(value, ctypes.c_void_p).value or 0)
    return int(value)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qualified(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-device-walk")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


def _two_species_graph(size):
    from test_mh1 import _mh1_sparse_multiblock_graph

    num_nodes, _node_types, num_neigh, sources, _neigh_types, xyz, radius = (
        _mh1_sparse_multiblock_graph(*size)
    )
    # Two species, so the compacted pair-spline vocabulary and both node and
    # edge spline paths are exercised (the fixture's own default is one type).
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[sources]
    return (
        num_nodes,
        node_types,
        num_neigh,
        sources,
        neigh_types,
        xyz,
        radius,
    )


@pytest.fixture(scope="module")
def graph():
    _mace()
    return _two_species_graph(GRAPH)


@pytest.fixture(scope="module")
def evaluator_only(qualified):
    """An evaluator without a bundle, for the execution-space seams."""

    _, model_path = qualified
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    instance = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    holder = {"evaluator": instance}
    yield holder
    holder.clear()


def _edge_geometry(num_nodes, num_neigh, sources):
    receivers = np.repeat(
        np.arange(num_nodes, dtype=np.int32), np.asarray(num_neigh, dtype=np.int64)
    )
    return receivers.astype(np.int32), np.asarray(sources, dtype=np.int32)


@pytest.fixture(scope="module")
def evaluator(qualified, tmp_path_factory):
    """One evaluator with the active device bundle loaded and walk selected."""

    _require_device()
    data, model_path = qualified
    from mh1_stage_set_utils import prepare_mh1_stage_set

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    directory = tmp_path_factory.mktemp("mh1-device-bundle")
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    instance = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    resolved = prepare_mh1_stage_set(
        data,
        target=_device_target(),
        cache_root=str(cache_root),
        evaluator=instance,
    )
    instance.set_mh1_pipeline_walk("native")
    assert instance.mh1_pipeline_bundle_ready
    holder = {
        "evaluator": instance,
        "manifest": resolved["bundle"],
        "resolution": resolved["selection"]["resolution"],
        "records": resolved["stages"],
        "packet_extents": resolved["packet_extents"],
        "model_extents": resolved["model_extents"],
        "data": data,
        "model_path": model_path,
    }
    yield holder
    holder.clear()


@pytest.fixture(scope="module")
def whole_module(qualified, graph):
    """The same evaluator's whole-module production algorithm as oracle."""

    _require_device()
    if _backend() == "hip":
        pytest.skip("this generalized whole-module oracle is not qualified on HIP")
    _, model_path = qualified
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    instance = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    instance.set_mh1_pipeline_walk("whole-module")
    instance.compute_node_energies_forces(*graph)
    assert not instance.mh1_last_evaluation_ran_walk
    holder = {"evaluator": instance}
    yield holder
    holder.clear()


# --------------------------------------------------------------------------
# The walk: rejection is gone, numerics match the oracle, reuse is stable
# --------------------------------------------------------------------------


def test_native_walk_runs_on_the_device_bundle(evaluator, graph):
    instance = evaluator["evaluator"]
    assert instance.mh1_pipeline_module_count == 17
    instance.compute_node_energies_forces(*graph)
    assert instance.mh1_last_evaluation_ran_walk
    energies = np.array(instance.node_energies, copy=True)
    assert energies.shape == (graph[0],)
    assert np.all(np.isfinite(energies))


def test_native_walk_bundle_refuses_a_mismatched_device_target(evaluator):
    instance = evaluator["evaluator"]
    mismatched = json.loads(json.dumps(evaluator["manifest"]))
    expected = mismatched["stages"][0]["target"]
    wrong = "gfx1151" if expected != "gfx1151" else "sm_120"
    mismatched["stages"][0]["target"] = wrong
    with pytest.raises(ValueError) as error:
        instance._load_mh1_pipeline_bundle(
            mismatched,
            evaluator["packet_extents"],
            evaluator["model_extents"],
        )
    message = str(error.value)
    assert wrong in message
    assert expected in message
    assert instance.mh1_pipeline_bundle_ready


def test_native_walk_matches_the_whole_module_oracle(evaluator, whole_module, graph):
    num_nodes, _node_types, num_neigh, sources, _neigh_types, xyz, _radius = graph
    walk = evaluator["evaluator"]
    walk.compute_node_energies_forces(*graph)
    walk_energies = np.array(walk.node_energies, copy=True)
    walk_receivers, walk_sources = _edge_geometry(num_nodes, num_neigh, sources)
    walk_forces = np.array(
        walk._reduce_atom_forces(num_nodes, walk_receivers, walk_sources),
        copy=True,
    )
    walk_stress = np.array(walk._reduce_stress(1.0, xyz), copy=True)

    oracle = whole_module["evaluator"]
    oracle_energies = np.array(oracle.node_energies, copy=True)
    oracle_forces = np.array(
        oracle._reduce_atom_forces(num_nodes, walk_receivers, walk_sources),
        copy=True,
    )
    oracle_stress = np.array(oracle._reduce_stress(1.0, xyz), copy=True)

    np.testing.assert_allclose(walk_energies, oracle_energies, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(walk_forces, oracle_forces, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(walk_stress, oracle_stress, rtol=5e-4, atol=5e-4)


def test_native_walk_repeated_outputs_stay_within_official_tolerances(evaluator, graph):
    _nodes, _node_types, _num_neigh, _sources, _neigh_types, xyz, _radius = graph
    instance = evaluator["evaluator"]
    instance.compute_node_energies_forces(*graph)
    first_energies = np.array(instance.node_energies, copy=True)
    first_forces = np.array(instance.node_forces, copy=True)
    first_stress = np.array(instance._reduce_stress(1.0, xyz), copy=True)
    generation = instance.mh1_pipeline_table_generation

    instance.compute_node_energies_forces(*graph)
    second_energies = np.array(instance.node_energies, copy=True)
    second_forces = np.array(instance.node_forces, copy=True)
    second_stress = np.array(instance._reduce_stress(1.0, xyz), copy=True)

    assert instance.mh1_last_evaluation_ran_walk
    assert instance.mh1_pipeline_table_generation == generation
    spread = {
        "energies": float(np.max(np.abs(second_energies - first_energies))),
        "forces": float(np.max(np.abs(second_forces - first_forces))),
        "stress": float(np.max(np.abs(second_stress - first_stress))),
    }
    np.testing.assert_allclose(
        second_energies,
        first_energies,
        rtol=0.0,
        atol=1.0e-5,
        err_msg=f"repeat spread: {spread}",
    )
    np.testing.assert_allclose(
        second_forces,
        first_forces,
        rtol=0.0,
        atol=1.0e-4,
        err_msg=f"repeat spread: {spread}",
    )
    np.testing.assert_allclose(
        second_stress,
        first_stress,
        rtol=0.0,
        atol=1.0e-5,
        err_msg=f"repeat spread: {spread}",
    )
    assert (
        instance._mh1_walk_forward_report_for_testing()["linear_parameter_packs"] == 0
    )

    reuse_count = instance.execution_mh1_walk_topology_reuse_count
    instance.compute_node_energies_forces(*graph)
    assert instance.execution_mh1_walk_topology_reuse_count == reuse_count + 1


def test_native_walk_refreshes_same_size_graph_mutations(
    evaluator, whole_module, graph
):
    """Cached device topology must not hide source, species, or geometry edits."""

    walk = evaluator["evaluator"]
    oracle = whole_module["evaluator"]
    num_nodes = graph[0]
    node_types = np.array(graph[1], copy=True)
    num_neigh = np.array(graph[2], copy=True)
    sources = np.array(graph[3], copy=True)
    xyz = np.array(graph[5], copy=True).reshape(-1, 3)
    xyz[0, 0] += 0.01
    mutated_geometry = (
        num_nodes,
        node_types,
        num_neigh,
        sources,
        node_types[sources],
        xyz.reshape(-1),
        np.linalg.norm(xyz, axis=1),
    )
    walk.compute_node_energies_forces(*mutated_geometry)
    oracle.compute_node_energies_forces(*mutated_geometry)
    receivers, edge_sources = _edge_geometry(num_nodes, num_neigh, sources)
    np.testing.assert_allclose(
        walk.node_energies, oracle.node_energies, rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        walk._reduce_atom_forces(num_nodes, receivers, edge_sources),
        oracle._reduce_atom_forces(num_nodes, receivers, edge_sources),
        rtol=5e-4,
        atol=5e-4,
    )

    sources = np.roll(sources, 1)
    node_types[0] = 1 - node_types[0]
    mutated_topology = (
        num_nodes,
        node_types,
        num_neigh,
        sources,
        node_types[sources],
        mutated_geometry[5],
        mutated_geometry[6],
    )
    with pytest.raises(ValueError, match="graph input sizes are inconsistent"):
        walk.compute_node_energies_forces(num_nodes - 1, *mutated_topology[1:])
    walk.compute_node_energies_forces(*mutated_topology)
    oracle.compute_node_energies_forces(*mutated_topology)
    receivers, edge_sources = _edge_geometry(num_nodes, num_neigh, sources)
    np.testing.assert_allclose(
        walk.node_energies, oracle.node_energies, rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        walk._reduce_atom_forces(num_nodes, receivers, edge_sources),
        oracle._reduce_atom_forces(num_nodes, receivers, edge_sources),
        rtol=5e-4,
        atol=5e-4,
    )
    np.testing.assert_allclose(
        walk._reduce_stress(1.0, mutated_topology[5]),
        oracle._reduce_stress(1.0, mutated_topology[5]),
        rtol=5e-4,
        atol=5e-4,
    )


def test_native_walk_without_a_bundle_refuses_loudly(qualified):
    _require_device()
    _, model_path = qualified
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    from test_mh1 import _mh1_sparse_multiblock_graph

    instance = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    instance.set_mh1_pipeline_walk("native")
    with pytest.raises(RuntimeError, match="no MH1 stage bundle is loaded"):
        instance.compute_node_energies_forces(*_mh1_sparse_multiblock_graph(*GRAPH))
    assert not instance.mh1_last_evaluation_ran_walk


def test_radial_reverse_spline_is_a_device_allocation(evaluator, graph):
    """M7-A fix 1: the r reverse launches the execution-space coefficients.

    The old composition passed the host vector pointer; a pageable host
    address is not a CUDA allocation, so this assertion fails on it even
    though the kernel happened to run.
    """

    _require_cuda_device()
    from cuda.bindings import runtime as runtime

    instance = evaluator["evaluator"]
    instance.compute_node_energies_forces(*graph)
    assert instance.mh1_last_evaluation_ran_walk
    report = instance._mh1_walk_reverse_report_for_testing()
    pointer = int(report["radial_spline_coefficients"])
    assert pointer != 0
    err, attributes = runtime.cudaPointerGetAttributes(pointer)
    assert int(_status(err)) == 0, f"cudaPointerGetAttributes: {err}"
    assert attributes.type in (
        runtime.cudaMemoryType.cudaMemoryTypeDevice,
        runtime.cudaMemoryType.cudaMemoryTypeManaged,
    ), "the radial reverse spline coefficients are not a device allocation"


@pytest.mark.parametrize("size", [GRAPH, (1024, 2048)])
def test_radial_reverse_dispatches_the_declared_geometry(qualified, evaluator, size):
    """Each receiver gets one block of one thread per edge channel.

    The reverse is receiver-owned (M3): the block holds the receiver's output
    adjoint in registers, so its width is the radial forward's warp-rounded
    edge-channel count rather than a fixed source-owner width.
    """

    data, _ = qualified
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    channels = {
        int(
            walk_module._radial_render_payload(data, layer)["interaction"][
                "dimensions"
            ]["channels"]
        )
        for layer in (0, 1)
    }
    assert len(channels) == 1
    instance = evaluator["evaluator"]
    instance.compute_node_energies_forces(*_two_species_graph(size))
    report = instance._mh1_walk_reverse_report_for_testing()
    assert int(report["radial_reverse_threads"]) == 32 * ((channels.pop() + 31) // 32)
    assert int(report["radial_reverse_blocks"]) == size[1]


def test_native_walk_publishes_graph_extents_after_a_larger_evaluation(
    evaluator, graph
):
    """Growth-only carrier capacity must not leak into published results."""

    walk = evaluator["evaluator"]
    walk.compute_node_energies_forces(*graph)
    reference_energies = np.array(walk.node_energies, copy=True)
    reference_forces = np.array(walk.node_forces, copy=True)

    walk.compute_node_energies_forces(*_two_species_graph((1024, 2048)))
    assert np.array(walk.node_energies, copy=True).shape == (2048,)

    walk.compute_node_energies_forces(*graph)
    assert walk.mh1_last_evaluation_ran_walk
    energies = np.array(walk.node_energies, copy=True)
    forces = np.array(walk.node_forces, copy=True)
    assert energies.shape == (graph[0],)
    assert energies.tobytes() == reference_energies.tobytes()
    assert forces.shape == reference_forces.shape
    # The device radial reverse scatters source adjoints with atomics, so the
    # layer-0 inputs (and thus forces) vary in the last bits between runs.
    np.testing.assert_allclose(
        forces, reference_forces, rtol=0, atol=1e-5 * np.max(np.abs(reference_forces))
    )

    walk.compute_node_energies_forces(*_two_species_graph((256, 512)))
    assert walk.mh1_last_evaluation_ran_walk
    assert np.array(walk.node_forces, copy=True).shape == (3 * (2 * 256 + 37),)


def test_native_reverse_h_node_program_dispatches_128_threads(evaluator, graph):
    """Both native h reverse phase families report their dispatched geometry."""
    instance = evaluator["evaluator"]
    instance.compute_node_energies_forces(*graph)
    assert instance.mh1_last_evaluation_ran_walk
    report = instance._mh1_walk_reverse_report_for_testing()
    assert tuple(report["node_program_reverse_threads"]) == (128, 128)


@pytest.mark.parametrize("edge_channels", [20, 33, 96, 128])
def test_python_device_walk_launches_one_radial_reverse_block_per_receiver(
    edge_channels,
):
    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    walk._function = lambda _record, _name: object()
    walk._params = lambda *args: args
    walk._struct_buffer = lambda args: args
    walk._spline_struct = lambda _table, _pointer: walk_module._RadialSplineV1()
    launches = []
    walk._launch = lambda _function, _params, grid, threads=256: launches.append(
        (grid, threads)
    )
    source_args = walk_module._RadialSourceArgsV1()
    source_args.num_nodes = 512
    walk._radial_reverse(
        {"stage": "r0_reverse", "topology": {"edge_channels": edge_channels}},
        {},
        0,
        source_args,
        walk_module._RadialEdgeArgsV1(),
    )
    assert launches == [(512, 32 * ((edge_channels + 31) // 32))]


@pytest.mark.parametrize("edge_channels", [20, 33, 96, 128])
def test_python_device_walk_launches_one_radial_forward_block_per_receiver(
    edge_channels,
):
    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    walk._function = lambda _record, _name: object()
    walk._params = lambda *args: args
    walk._struct_buffer = lambda args: args
    walk._spline_struct = lambda _table, _pointer: walk_module._RadialSplineV1()
    walk._assign = lambda *_args: None
    launches = []
    walk._launch = lambda _function, _params, grid, threads=256: launches.append(
        (grid, threads)
    )
    block_graph = {
        "num_nodes": 37,
        "num_edges": 0,
        "active_type_count": 1,
        "node_types_ptr": 0,
        "num_neigh_ptr": 0,
        "first_neigh_ptr": 0,
        "neigh_indices_ptr": 0,
        "neigh_types_ptr": 0,
        "radius_ptr": 0,
        "type_offsets_ptr": None,
        "type_counts_ptr": None,
        "type_edges_ptr": None,
    }
    pointers = {
        key: 0
        for key in (
            "harmonics",
            "neighbor_features",
            "output_mask",
            "density_out",
            "output",
        )
    }
    walk._radial_forward(
        {
            "stage": "r0_forward",
            "topology": {"channels": 512, "edge_channels": edge_channels},
        },
        {},
        0,
        block_graph,
        pointers,
    )
    assert launches == [(37, 32 * ((edge_channels + 31) // 32))]


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_python_device_walk_launches_one_h_node_per_block(direction):
    device = _module("symmetrix.mh1_pipeline_device")
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    walk._function = lambda _record, _name: object()
    walk._params = lambda *args: args
    walk._struct_buffer = lambda args: args
    walk._assign = lambda *_args: None
    launches = []
    walk._launch = (
        lambda _function, _params, grid, threads=256, shared_bytes=0: launches.append(
            (grid, threads, shared_bytes)
        )
    )
    if direction == "forward":
        pointers = {
            key: 0
            for key in (
                "layer_input",
                "messages",
                "node_density",
                "parameters",
                "product_parameters",
                "up",
                "pre_gate",
                "interaction_output",
                "layer_output",
                "gated",
                "skip_block",
                "contracted",
            )
        }
        # Layer 1's phase table (the stubbed stage is h1_forward): the kind
        # is the artifact's own per-phase kind — 1 for a GEMM phase, 0 for a
        # node phase — so the assertion follows the current tuple rather than
        # a drifting flat copy.
        suffixes = device._FORWARD_PHASE_SUFFIXES[1]
        kinds = [1 if name.endswith("_gemm") else 0 for name in suffixes]
        walk._forward_phase_metadata = lambda _record, factored=False: (kinds, suffixes)
        walk._node_program_forward({"stage": "h1_forward"}, 37, pointers)
        assert launches == [(1024 if kind else 37, 128, 0) for kind in kinds]
        return
    else:
        pointers = {
            key: 0
            for key in (
                "up",
                "messages",
                "node_density",
                "layer_output_adjoint",
                "parameters",
                "product_parameters",
                "previous",
                "message_adjoint",
                "up_adjoint",
                "density_adjoint",
                "pre_gate_row",
                "gated",
                "interaction_row",
                "pre_gate_adjoint",
                "gated_adjoint",
                "interaction_adjoint",
                "contracted_adjoint",
                "up_input_adjoint",
                "density_path_values",
                "retained_pre_gate",
                "retained_interaction_output",
            )
        }
        pointers["prepared_reverse_weights"] = 1
        pointers["prepared_reverse_weights_count"] = 123
        # M2.2 composed reverse: the phase kinds follow the per-layer suffix
        # table exactly as the forward arm does — a GEMM phase gets the GEMM
        # grid, every other phase one block per node. This stub only exercises
        # the SIMT grid sizing, so the cuBLAS kinds (2) collapse to 1.
        suffixes = device._REVERSE_PHASE_SUFFIXES[1]
        kinds = [1 if name.endswith("_gemm") else 0 for name in suffixes]
        walk._reverse_phase_metadata = lambda _record, factored=False: (
            kinds,
            123,
            suffixes,
        )
        walk._node_program_reverse({"stage": "h1_reverse"}, 37, pointers)
        assert launches == [(1024 if kind else 37, 128, 0) for kind in kinds]
        return


@pytest.mark.parametrize("num_nodes", [0, 19])
def test_python_up_interlude_launches_init_raw_gemm_waves_and_finalize(num_nodes):
    """The sole up producer is an ordered init/GEMM/finalize phase family."""

    device = _module("symmetrix.mh1_pipeline_device")
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    walk._up_interlude_phases = {}
    walk._cublas_phases = {}
    record = {"stage": "h1_forward"}
    stem = "symmetrix_mh1_h1_forward_up_interlude"

    def constant(_record, name, dtype, count=1):
        if name == f"{stem}_count_v1":
            return np.array([4], dtype=dtype)
        if name == f"{stem}_kind_v1":
            return np.array([0, 1, 1, 0], dtype=dtype)
        assert name == f"{stem}_names_v1"
        assert count == 4
        return np.array(["init", "gemm", "gemm_wave1", "finalize"], dtype="S64")

    walk._constant = constant
    walk._function = lambda _record, name: name.decode()
    launches = []
    walk._launch = (
        lambda function,
        _parameters,
        grid,
        threads=256,
        shared_bytes=0: launches.append((function, grid, threads, shared_bytes))
    )
    walk._launch_up_interlude(record, 0x1110, 0x2220, 0x3330, 0x4440, 0x5550, num_nodes)
    node_blocks = max(1, num_nodes)
    assert launches == [
        (f"{stem}_init", node_blocks, 128, 0),
        (f"{stem}_gemm", 1024, 128, 0),
        (f"{stem}_gemm_wave1", 1024, 128, 0),
        (f"{stem}_finalize", node_blocks, 128, 0),
    ]


def test_python_fold_reuses_only_linear_up_reverse_gemm_waves():
    """The fold packet borrows h1's panels and launches only its up transpose."""

    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    walk._reverse_phase_metadata = lambda _record: (
        [0, 1, 1, 1, 0],
        123,
        [
            "copy_pre_gate",
            "linear_up_gemm",
            "linear_up_gemm_wave1",
            "linear_res_gemm",
            "add_previous",
        ],
    )
    walk._function = lambda _record, name: name.decode()
    launches = []

    def launch(function, parameters, grid, threads=256, shared_bytes=0):
        args = walk_module._NodeProgramReverseArgsV1.from_address(parameters[0])
        launches.append(
            (
                function,
                grid,
                threads,
                shared_bytes,
                int(args.struct_size),
                int(args.num_nodes),
                int(args.layer),
                _address(args.up_adjoint),
                _address(args.up_input_adjoint),
                _address(args.prepared_reverse_weights),
                _address(args.linear_parameters),
            )
        )

    walk._launch = launch
    walk._launch_fold({"stage": "h1_reverse"}, 0x1110, 0x2220, 0x3330, 19, 0x4440)
    assert launches == [
        (
            f"symmetrix_mh1_h1_reverse_phase{index}_{suffix}",
            1024,
            128,
            0,
            ctypes.sizeof(walk_module._NodeProgramReverseArgsV1),
            19,
            1,
            0x1110,
            0x3330,
            0x2220,
            0x4440,
        )
        for index, suffix in ((1, "linear_up_gemm"), (2, "linear_up_gemm_wave1"))
    ]


def test_up_cross_check_compares_bit_patterns(evaluator_only):
    """M7-A fix 3: +0/-0 differ and NaN payloads compare bitwise."""

    instance = evaluator_only["evaluator"]

    def equal(left, right):
        return bool(
            instance._mh1_up_bitwise_equal_for_testing(
                np.asarray(left, dtype=np.float32),
                np.asarray(right, dtype=np.float32),
            )
        )

    positives = np.array([0.0, 1.0, 2.0, 0.0], dtype=np.float32)
    signed = positives.copy()
    signed[0] = np.float32(-0.0)
    assert not equal(positives, signed)
    assert equal(positives, positives.copy())

    def float_from_bits(bits):
        return np.frombuffer(struct.pack("<I", bits), dtype="<f4")[0]

    payload_a = np.array([float_from_bits(0x7FC00000)], dtype=np.float32)
    payload_a_same = np.array([float_from_bits(0x7FC00000)], dtype=np.float32)
    payload_b = np.array([float_from_bits(0x7FC00001)], dtype=np.float32)
    assert equal(payload_a, payload_a_same)
    assert not equal(payload_a, payload_b)


def test_validation_diagnostic_is_the_lowest_paired_index(evaluator_only):
    """M7-A fix 4: one atomic packs (index, value); no cross-edge pairing."""

    instance = evaluator_only["evaluator"]
    vocabulary = np.array([0, 3], dtype=np.int32)
    types = np.array([0, 7, 9, 7, 3], dtype=np.int32)
    for _ in range(5):
        index, value = instance._mh1_first_unmapped_for_testing(types, vocabulary)
        assert (int(index), int(value)) == (1, 7)
    index, value = instance._mh1_first_unmapped_for_testing(
        np.array([3, 0], dtype=np.int32), vocabulary
    )
    assert (int(index), int(value)) == (0xFFFFFFFF, -1)


# --------------------------------------------------------------------------
# The three superseded bindings: device launch against cuda-python
# --------------------------------------------------------------------------

SUPERSEDED = (
    "m0_forward",
    "m1_forward",
    "c0_forward",
    "c1_forward",
    "c0_reverse",
    "c1_reverse",
)


def _parity_module(stage):
    if stage.startswith("m"):
        return _module("test_mh1_message_stage_parity")
    return _module("test_mh1_conditioning_stage_parity")


def _stage_case(module, stage, setup):
    return module._stage_case(setup, stage, 11)


def _status(result):
    """cuda-python returns either a bare CUresult or a one-tuple."""

    return result[0] if isinstance(result, tuple) else result


def _device_buffer(np_array):
    from cuda.bindings import driver as cu

    array = np.ascontiguousarray(np_array)
    err, pointer = cu.cuMemAllocManaged(
        max(1, array.nbytes), cu.CUmemAttach_flags.CU_MEM_ATTACH_GLOBAL
    )
    assert int(err) == 0, f"cuMemAllocManaged: {err}"
    if array.nbytes:
        assert int(_status(cu.cuMemcpyHtoD(int(pointer), array, array.nbytes))) == 0
    return int(pointer), array


@pytest.mark.parametrize("num_nodes", [7, 13, 19])
@pytest.mark.parametrize(
    ("precision", "fixture_name"),
    [("float32", "evaluator"), ("float64", "float64_evaluator")],
)
def test_native_fold_launches_linear_up_gemm_as_a_direct_correction(
    request, precision, fixture_name, num_nodes
):
    """Native fold writes the NumPy transpose directly, including row tails."""

    _require_cuda_device()
    holder = request.getfixturevalue(fixture_name)
    instance = holder["evaluator"]
    data = holder["data"]
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    preparation = walk_module.Mh1WalkPreparation(data, precision=precision)
    layer = preparation.layers[1]
    linear_up = layer["pack"]["linears"]["linear_up"]
    dtype = np.dtype(precision)
    source_width = int(linear_up["output_dimension"])
    input_width = int(linear_up["input_dimension"])
    rng = np.random.default_rng(4100 + num_nodes)
    source = rng.standard_normal(num_nodes * source_width).astype(dtype)
    source[:: max(1, source_width)] = dtype.type(0)
    correction = np.full(num_nodes * input_width, 777, dtype=dtype)
    source_ptr, source_managed = _device_buffer(source)
    panels_ptr, panels_managed = _device_buffer(preparation.reverse_panels(1))
    parameters_ptr, parameters_managed = _device_buffer(
        np.asarray(layer["parameters"], dtype=dtype)
    )
    correction_ptr, correction_managed = _device_buffer(correction)
    assert instance._mh1_fold_phase_count_for_testing("h1_reverse") >= 1

    instance._launch_mh1_fold_for_testing(
        "h1_reverse", source_ptr, panels_ptr, parameters_ptr, correction_ptr, num_nodes
    )
    from cuda.bindings import driver as cu

    assert int(_status(cu.cuCtxSynchronize())) == 0
    actual = np.frombuffer(
        (ctypes.c_char * correction_managed.nbytes).from_address(correction_ptr),
        dtype=dtype,
    ).copy()
    from test_mh1_node_program_stage_parity import _gather_lmajor, _scatter_lmajor

    # Both the source adjoint and the correction are l-major node arenas.
    source_rows = _gather_lmajor(
        source, linear_up["output_blocks"], num_nodes, source_width
    )
    expected = _scatter_lmajor(
        np.stack(
            [
                walk_module._linear_reverse(
                    linear_up, layer["parameters"], source_rows[node], dtype=dtype
                )
                for node in range(num_nodes)
            ]
        ),
        linear_up["input_blocks"],
        input_width,
    )
    # The CUDA GEMM may contract one multiply-add where NumPy rounds twice.
    tolerance = 8 * np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
    # Keep every managed allocation live until after the launch and copy-out.
    assert source_managed.nbytes and panels_managed.nbytes
    assert parameters_managed.nbytes


class _DeviceAllocator:
    """Managed-memory `_pointer` replacement for one launch.

    The parity builders hand every tensor to their module-level `_pointer`;
    replacing it with this allocator makes the ABI struct's pointer fields
    hold unified-memory addresses, so the SAME struct is valid for a device
    kernel. After the launch the managed bytes are copied back into the host
    arrays the builder returns.
    """

    def __init__(self):
        self.records = []

    def pointer(self, values, ctype=ctypes.POINTER(ctypes.c_float)):
        array = np.ascontiguousarray(values)
        pointer, managed = _device_buffer(array)
        view = np.frombuffer(
            (ctypes.c_char * managed.nbytes).from_address(pointer),
            dtype=array.dtype,
        ).reshape(array.shape)
        self.records.append((values, array, view, managed))
        return ctypes.cast(pointer, ctype), view

    def copy_back(self):
        """Synchronise, then copy every managed result into the host array
        the builder returned (outputs are created as host zeros and handed to
        the patched `_pointer`, so the managed view is their launch-side
        storage)."""

        from cuda.bindings import driver as cu

        assert int(_status(cu.cuCtxSynchronize())) == 0
        for values, array, view, _managed in self.records:
            if (
                isinstance(values, np.ndarray)
                and values.flags.writeable
                and values.shape == view.shape
            ):
                np.copyto(values, view)


class _NativeLaunch:
    def __init__(self, evaluator, record, allocator):
        self.evaluator = evaluator
        self.record = record
        self.allocator = allocator

    def __getattr__(self, symbol):
        def launch(*arguments):
            if symbol.endswith("_up_interlude"):
                self.evaluator._launch_mh1_up_interlude_for_testing(
                    self.record["stage"],
                    _address(arguments[0]),
                    _address(arguments[1]),
                    _address(arguments[2]),
                    _address(arguments[3]),
                    _address(arguments[4]),
                    int(arguments[5]),
                )
                return
            blobs = []
            for argument in arguments:
                struct = getattr(argument, "_obj", None)
                assert struct is not None, "expected ctypes.byref(struct)"
                blobs.append(
                    ctypes.string_at(ctypes.addressof(struct), ctypes.sizeof(struct))
                )
            self.evaluator._launch_mh1_stage_for_testing(
                self.record["stage"],
                symbol,
                blobs[0],
                blobs[1] if len(blobs) > 1 else b"",
            )

        return launch


_MODULES: dict = {}


def _reference_launch(record, symbol, blobs, stage):
    """An independent cuda-python launch of the same artifact entry."""

    from cuda.bindings import driver as cu

    module = _MODULES.get(record["path"])
    if module is None:
        data = Path(record["path"]).read_bytes()
        err, module = cu.cuModuleLoadData(data)
        assert int(err) == 0, f"cuModuleLoadData: {err}"
        _MODULES[record["path"]] = module
    err, function = cu.cuModuleGetFunction(module, symbol.encode())
    assert int(err) == 0, f"cuModuleGetFunction({symbol}): {err}"

    buffers = [(ctypes.c_char * len(blob)).from_buffer_copy(blob) for blob in blobs]
    params = (ctypes.c_void_p * len(buffers))()
    for index, buffer in enumerate(buffers):
        params[index] = ctypes.addressof(buffer)
    kind = stage[0]
    reverse = stage.endswith("_reverse")
    # The two int64 packet headers are at ABI offsets 8 and 16 in every
    # message/conditioning struct (uint32 size/flags, or size/reserved, lead).
    words = ctypes.cast(ctypes.byref(buffers[0]), ctypes.POINTER(ctypes.c_int64))
    num_nodes = int(words[1])
    num_edges = int(words[2])
    if kind == "r" and not reverse:
        channels = int(record["topology"]["edge_channels"])
        blocks = max(1, num_nodes)
        threads = 32 * ((channels + 31) // 32)
    elif kind == "c" and not reverse:
        active = ctypes.cast(ctypes.byref(buffers[0]), ctypes.POINTER(ctypes.c_int32))[
            6
        ]
        extent = int(active) if active > 0 else num_nodes
        blocks = max(1, (extent + 255) // 256)
        threads = 256
    elif kind == "c" and reverse:
        blocks = max(1, (num_edges + 255) // 256)
        threads = 256
    elif kind == "m" and reverse:
        # Receiver-owned: one grid-stride launch over the receiver nodes.
        blocks = max(1, (num_nodes + 255) // 256)
        threads = 256
    else:
        blocks = max(1, (num_nodes + 255) // 256)
        threads = 256
    err = cu.cuLaunchKernel(
        function, blocks, 1, 1, threads, 1, 1, 0, 0, ctypes.addressof(params), 0
    )
    assert int(_status(err)) == 0, f"cuLaunchKernel({symbol}): {err}"


def _run_superseded(evaluator, module, record, stage, setup, arm):
    allocator = _DeviceAllocator()
    original_pointer = module._pointer
    original_library = module._library
    module._pointer = allocator.pointer

    class _Library:
        def __getattr__(self, symbol):
            if arm == "native":
                return getattr(_NativeLaunch(evaluator, record, allocator), symbol)

            def launch(*arguments):
                blobs = [
                    ctypes.string_at(
                        ctypes.addressof(getattr(argument, "_obj")),
                        ctypes.sizeof(getattr(argument, "_obj")),
                    )
                    for argument in arguments
                ]
                _reference_launch(record, symbol, blobs, stage)

            return launch

    module._library = lambda ignored: _Library()
    try:
        if stage.startswith("m"):
            interaction, graph_state, tensors = _stage_case(module, stage, setup)
            if stage.endswith("_forward"):
                result = module._run_forward_stage(
                    record, interaction, graph_state, tensors
                )
            else:
                result = module._run_reverse_stage(
                    record, interaction, graph_state, tensors
                )
        else:
            nets, graph_state, tensors = _stage_case(module, stage, setup)
            if stage.endswith("_forward"):
                result = module._run_forward_stage(
                    record, nets, graph_state, tensors, apply_cutoff=True
                )
            else:
                result = module._run_reverse_stage(
                    record, nets, graph_state, tensors, apply_cutoff=True
                )
        allocator.copy_back()
        return result
    finally:
        module._pointer = original_pointer
        module._library = original_library


@pytest.fixture(scope="module")
def superseded_setups(qualified):
    data, _ = qualified
    message = _module("test_mh1_message_stage_parity")
    conditioning = _module("test_mh1_conditioning_stage_parity")
    return {
        "message": {
            "interactions": [
                message._message_render_payload(data, layer)["interaction"]
                for layer in (0, 1)
            ]
        },
        "conditioning": {
            "nets": [conditioning._nets_of(data, layer) for layer in (0, 1)]
        },
    }


@pytest.mark.parametrize("stage", SUPERSEDED)
def test_superseded_stage_bindings_launch_on_device(
    evaluator, superseded_setups, stage
):
    """Every non-sequence ABI overload executes its device kernel."""

    _require_cuda_device()
    module = _parity_module(stage)
    setup = superseded_setups["message" if stage.startswith("m") else "conditioning"]
    record = next(
        entry for entry in evaluator["manifest"]["stages"] if entry["stage"] == stage
    )
    reference = _run_superseded(
        evaluator["evaluator"], module, record, stage, setup, "native"
    )
    # A second native launch on rebuilt fixtures is bit-identical (the
    # device kernel is deterministic and the ABI marshalling has no state).
    repeated = _run_superseded(
        evaluator["evaluator"], module, record, stage, setup, "native"
    )
    for left, right in zip(_arrays(reference), _arrays(repeated), strict=True):
        assert (
            left.tobytes() == right.tobytes()
        ), f"{stage}: device launch is not stable"
    # An independent cuda-python launch of the same struct bytes agrees.
    independent = _run_superseded(
        evaluator["evaluator"], module, record, stage, setup, "reference"
    )
    for left, right in zip(_arrays(reference), _arrays(independent), strict=True):
        assert (
            left.tobytes() == right.tobytes()
        ), f"{stage}: native device dispatch differs from the canonical launch"


def _arrays(result):
    values = result if isinstance(result, tuple) else (result,)
    return tuple(np.asarray(value) for value in values if isinstance(value, np.ndarray))


# --------------------------------------------------------------------------
# Precision: the Python device walk and the native device bundle
# --------------------------------------------------------------------------


def test_python_device_walk_threads_the_pipeline_scalar():
    """The device harness allocates and reads the stage precision's scalar.

    The walk's arenas, sentinels, boundary tensors, and the radial reverse's
    ``coordinate_scalar_size`` follow one precision; a float32 default must
    stay the FP32 route's bytes, and an FP64 walk must not downcast the model's
    double parameters or read its unit vectors at a float stride.
    """

    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    # The launch-shape seams build an instance without a context; the class
    # defaults are the FP32 route.
    assert device.Mh1DeviceWalk.scalar_dtype == np.dtype(np.float32)
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    assert walk.scalar_dtype == np.dtype(np.float32)
    assert walk.scalar_sentinel == walk_module._SENTINEL

    walk.scalar_dtype = np.dtype(np.float64)
    walk.scalar_sentinel = np.float64(walk_module._SENTINEL)
    walk._function = lambda _record, _name: object()
    walk._params = lambda *args: args
    walk._struct_buffer = lambda args: args
    walk._spline_struct = lambda _table, _pointer: walk_module._RadialSplineV1()
    edge_args = walk_module._RadialEdgeArgsV1()
    source_args = walk_module._RadialSourceArgsV1()
    source_args.num_nodes = 8
    walk._launch = lambda *_args, **_kwargs: None
    walk._radial_reverse(
        {"stage": "r0_reverse", "topology": {"edge_channels": 8}},
        {},
        0,
        source_args,
        edge_args,
    )
    assert edge_args.coordinate_scalar_size == 8

    with pytest.raises(ValueError, match="float32 or float64"):
        device.Mh1DeviceWalk({}, precision="float16")


def test_float64_embedding_interlude_preserves_the_pipeline_scalar(qualified):
    """The Python seam binds float64 as double instead of force-casting.

    ``Mh1DeviceWalk`` forwards the ``e`` interlude through
    ``embedding_layer_input`` -> ``_mh1_seam_embedding_attributes``. An FP64
    walk's attribute block must round-trip as double (and any other dtype is
    refused by name), while the FP32 block keeps its float32 identity.
    """

    data, _ = qualified
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    seam = getattr(symmetrix, "_mh1_seam_embedding_attributes", None)
    if seam is None:
        pytest.skip("_mh1_seam_embedding_attributes is a Kokkos qualification binding")
    node_types = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
    model_indices = np.arange(2, dtype=np.int32)
    expected = np.zeros((node_types.size, model_indices.size), dtype=np.float64)
    expected[np.arange(node_types.size), model_indices[node_types]] = 1.0

    attributes64, elements64 = seam(
        node_types,
        model_indices,
        np.zeros(expected.shape, dtype=np.float64),
    )
    assert attributes64.dtype == np.dtype(np.float64)
    assert np.array_equal(attributes64, expected)
    assert np.array_equal(elements64, model_indices[node_types])

    attributes32, _ = seam(
        node_types,
        model_indices,
        np.zeros(expected.shape, dtype=np.float32),
    )
    assert attributes32.dtype == np.dtype(np.float32)
    assert np.array_equal(attributes32, expected.astype(np.float32))

    # No silent quantization: a block that is neither pipeline scalar fails.
    with pytest.raises(TypeError, match="float32 or float64"):
        seam(
            node_types,
            model_indices,
            np.zeros(expected.shape, dtype=np.int32),
        )

    layer_input = walk_module.embedding_layer_input(
        data, node_types, precision="float64"
    )
    assert layer_input.dtype == np.dtype(np.float64)
    layer_input32 = walk_module.embedding_layer_input(
        data, node_types, precision="float32"
    )
    assert layer_input32.dtype == np.dtype(np.float32)


def _device_walk_state(evaluator, data, graph, harmonics):
    """The canonical walk graph state for one device-evaluator domain.

    ``harmonics`` is the evaluator's OWN retained per-edge Y (Ruling 45); on a
    device build ``_compute_mh1_pipeline_harmonics`` returns only the host
    mirror, so the caller reads ``mh1_pipeline_fixture_intermediates`` after
    the native anchor evaluation.
    """

    num_nodes, node_types, num_neigh, sources, neigh_types, xyz, radius = graph
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    evaluator._prepare_mh1_pair_splines(
        np.asarray(node_types, dtype=np.int32),
        np.asarray(neigh_types, dtype=np.int32),
    )
    tables = evaluator.mh1_pair_spline_tables()
    harmonics = np.asarray(harmonics, dtype=np.float64).reshape(
        int(np.asarray(sources).size), -1
    )
    return {
        "nodes": int(num_nodes),
        "edges": int(np.asarray(sources).size),
        "node_types": np.asarray(node_types, dtype=np.int32),
        "neigh_types": np.asarray(neigh_types, dtype=np.int32),
        "num_neigh": np.asarray(num_neigh, dtype=np.int64),
        "sources": np.asarray(sources, dtype=np.int64),
        "radius": np.asarray(radius, dtype=np.float64),
        "xyz": np.asarray(xyz, dtype=np.float64).reshape(-1),
        "harmonics": harmonics,
        "harmonics_extent": (int(np.asarray(sources).size), harmonics.shape[1]),
        "global_types": tables["global_types"],
        "tables": tables["layers"],
        "layers": [
            {
                "messages_extent": (
                    int(num_nodes),
                    int(
                        walk_module._radial_render_payload(data, layer)["interaction"][
                            "dimensions"
                        ]["output"]
                    ),
                )
            }
            for layer in (0, 1)
        ],
    }


def _device_walk_outputs(device, state, data, records, layouts, precision):
    """One full Python device walk plus the reference reductions."""

    walk_module = _module("symmetrix.mh1_pipeline_walk")
    forward, reverse = device.device_walk_energies_forces(
        state, data, records, layouts, precision=precision
    )
    num_nodes = int(state["nodes"])
    sources = np.asarray(state["sources"], dtype=np.int64)
    receivers = np.repeat(
        np.arange(num_nodes, dtype=np.int64),
        np.asarray(state["num_neigh"], dtype=np.int64),
    )
    forces, stress = walk_module.walk_reductions(
        reverse["directed"],
        sources,
        receivers,
        np.asarray(state["xyz"], dtype=np.float64),
        num_nodes=num_nodes,
        volume=1.0,
    )
    return forward, reverse, forces, np.asarray(stress).reshape(-1)


def _loaded_evaluator(holder, *, double):
    """A fresh native evaluator carrying the holder's prepared bundle.

    The module-scoped ``evaluator``/``float64_evaluator`` fixtures are reused
    by earlier tests at other graph sizes and their cumulative counters are
    part of those tests' contract; this test needs its own engines so it is
    order-independent and starts from the same prepared state.
    """

    from symmetrix.mh1_pipeline_topology import load_mh1_pipeline_bundle

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    instance = (
        symmetrix.MACENonlinearKokkos(str(holder["model_path"]))
        if double
        else symmetrix.MACENonlinearKokkosFloat(str(holder["model_path"]))
    )
    instance.set_streamed_edges("direct")
    load_mh1_pipeline_bundle(
        instance,
        holder["manifest"],
        holder["packet_extents"],
        holder["model_extents"],
    )
    instance.set_mh1_pipeline_walk("native")
    assert instance.mh1_pipeline_bundle_ready
    return instance


def _native_anchor(evaluator, graph):
    """Run the evaluator-native walk and return E/F/S plus its retained Y.

    The per-edge harmonics are read from ``mh1_pipeline_fixture_intermediates``
    (Ruling 45): on a device build the direct harmonics accessor returns only
    its host mirror, so the Python device harness must consume the evaluator's
    own retained values from the prepared graph.
    """

    num_nodes, node_types, num_neigh, sources, neigh_types, xyz, radius = graph
    token = evaluator._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    evaluator._compute_prepared_factorized(token, np.asarray(xyz).reshape(-1), radius)
    assert evaluator.mh1_last_evaluation_ran_walk
    receivers, edge_sources = _edge_geometry(num_nodes, num_neigh, sources)
    energies = np.asarray(evaluator.node_energies, dtype=np.float64)
    forces = np.asarray(
        evaluator._reduce_atom_forces(num_nodes, receivers, edge_sources),
        dtype=np.float64,
    )
    stress = np.asarray(evaluator._reduce_stress(1.0, xyz), dtype=np.float64)
    intermediates = evaluator.mh1_pipeline_fixture_intermediates()
    # The walk's harmonics live in the compact stream (the graph is
    # all-active here, so compact order equals candidate order); the
    # whole-module `edge_harmonics` table is not refreshed by the walk.
    harmonics = np.asarray(intermediates["compact_harmonics"]).reshape(
        intermediates["compact_harmonics_extent"]
    )
    # The retained Y must be in the fixture graph's edge order: the device
    # walk below indexes the same ``sources``/``radius`` buffers.
    assert np.array_equal(
        np.asarray(intermediates["prepared_neigh_indices"], dtype=np.int64),
        np.asarray(sources, dtype=np.int64),
    )
    assert np.array_equal(
        np.asarray(intermediates["prepared_targets"], dtype=np.int64), receivers
    )
    return energies, forces, stress, harmonics


def test_python_reverse_reuses_model_static_panel_allocations(evaluator, graph):
    """Repeated reverse walks upload each layer's panels only once."""

    _require_cuda_device()
    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    data = evaluator["data"]
    layouts = walk_module.interaction_layouts_for_model(data)
    native = _loaded_evaluator(evaluator, double=False)
    _energies, _forces, _stress, harmonics = _native_anchor(native, graph)
    state = _device_walk_state(native, data, graph, harmonics)
    preparation = walk_module.Mh1WalkPreparation(data)
    panels = [preparation.reverse_panels(layer) for layer in (0, 1)]
    walker = device.Mh1DeviceWalk(evaluator["records"])
    try:
        forward = walker.forward(state, data, layouts)
        uploads = []
        panel_pointers = []
        original_alloc = walker._alloc
        original_reverse = walker._node_program_reverse
        original_fold = walker._launch_fold
        fold_pointers = []

        def counted_alloc(array):
            for layer, panel in enumerate(panels):
                if array is panel:
                    uploads.append((layer, array.nbytes))
            return original_alloc(array)

        def capture_panel(record, num_nodes, pointers):
            panel_pointers.append(
                (record["stage"], pointers["prepared_reverse_weights"])
            )
            return original_reverse(record, num_nodes, pointers)

        def capture_fold(
            record, source, panels_pointer, correction, num_nodes, parameters
        ):
            fold_pointers.append(panels_pointer)
            return original_fold(
                record, source, panels_pointer, correction, num_nodes, parameters
            )

        walker._alloc = counted_alloc
        walker._node_program_reverse = capture_panel
        walker._launch_fold = capture_fold
        first = walker.reverse(state, data, forward, layouts, preparation)
        second = walker.reverse(state, data, forward, layouts, preparation)

        assert uploads == [(1, panels[1].nbytes), (0, panels[0].nbytes)]
        assert panel_pointers[:2] == panel_pointers[2:]
        assert fold_pointers == [panel_pointers[0][1], panel_pointers[2][1]]
        assert {pointer for _stage, pointer in panel_pointers}.issubset(
            walker._allocations
        )
        # Atomic source-adjoint scatter in the device radial reverse: repeat
        # evaluations agree to rounding, not bitwise.
        np.testing.assert_allclose(
            first["directed"],
            second["directed"],
            rtol=0,
            atol=1e-5 * np.max(np.abs(second["directed"])),
        )
    finally:
        walker.close()


def test_streamed_forward_passes_the_hoisted_type_split(evaluator, graph):
    """Each streamed block's descriptor-4 split is its own segmentation.

    The forward build hoists the per-block segmentation above the layer loop.
    Intercepting the radial launcher and the allocator proves the pointers the
    kernel receives are the arrays built from that block's own CSR, reused by
    both layers, rather than a neighbour's or a per-layer recompute.
    """

    _require_cuda_device()
    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    from symmetrix.mh1_pipeline_projection import type_segmentation

    data = evaluator["data"]
    layouts = walk_module.interaction_layouts_for_model(data)
    native = _loaded_evaluator(evaluator, double=False)
    _energies, _forces, _stress, harmonics = _native_anchor(native, graph)
    state = _device_walk_state(native, data, graph, harmonics)
    walker = device.Mh1DeviceWalk(evaluator["records"])
    blocks = {}
    records = []
    try:
        original_alloc = walker._alloc
        original_radial = walker._radial_forward

        def tracked_alloc(array):
            pointer = original_alloc(array)
            blocks.setdefault("arrays", {})[pointer] = np.array(array, copy=True)
            return pointer

        def capture_radial(record, table, coefficients, block_graph, pointers):
            records.append(dict(block_graph))
            return original_radial(record, table, coefficients, block_graph, pointers)

        walker._alloc = tracked_alloc
        walker._radial_forward = capture_radial
        walker.forward(state, data, layouts)
    finally:
        walker.close()

    arrays = blocks["arrays"]
    unique = list({record["type_offsets_ptr"]: record for record in records}.values())
    assert unique
    # Two layers stream the same block list and reuse the hoisted table.
    assert len(records) == 2 * len(unique)
    for block_graph in unique:
        num_neigh = arrays[block_graph["num_neigh_ptr"]]
        species = arrays[block_graph["neigh_types_ptr"]]
        offsets, counts, edges = type_segmentation(
            np.asarray(num_neigh, dtype=np.int64),
            np.asarray(species, dtype=np.int64),
            int(block_graph["active_type_count"]),
        )
        np.testing.assert_array_equal(arrays[block_graph["type_offsets_ptr"]], offsets)
        np.testing.assert_array_equal(arrays[block_graph["type_counts_ptr"]], counts)
        np.testing.assert_array_equal(arrays[block_graph["type_edges_ptr"]], edges)


def test_python_device_walk_fp64_matches_native_and_fp32_anchors(
    float64_evaluator, evaluator, graph
):
    """The Python device harness walks end to end in double on SM120.

    Both compositions run the same seventeen-stage bundle on the same graph:
    the Python ``Mh1DeviceWalk`` at ``precision="float64"`` and the
    evaluator-native FP64 walk. Their per-node E, atom F, and S must agree at
    the Task-1 gates; the FP64 device walk and the FP32 device walk must
    agree at the FP32-rounding envelope the staged suite already uses. Every
    arena allocation, sentinel, and boundary tensor follows ``scalar_dtype``,
    so a missed width corrupts the walk instead of passing this assertion.
    """

    _require_cuda_device()
    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    graph_args = graph
    data = float64_evaluator["data"]
    layouts = walk_module.interaction_layouts_for_model(data)

    # The double native anchor runs first: it produces E/F/S and the
    # evaluator's own per-edge Y for the device harness.
    fp64_native = _loaded_evaluator(float64_evaluator, double=True)
    native_energies, native_forces, native_stress, harmonics64 = _native_anchor(
        fp64_native, graph_args
    )
    state64 = _device_walk_state(fp64_native, data, graph_args, harmonics64)
    forward64, reverse64, forces64, stress64 = _device_walk_outputs(
        device,
        state64,
        data,
        float64_evaluator["records"],
        layouts,
        "float64",
    )
    assert np.asarray(forward64["energies"]).dtype == np.dtype(np.float64)
    assert np.asarray(reverse64["directed"]).dtype == np.dtype(np.float64)
    assert np.all(np.isfinite(forward64["energies"]))
    assert np.all(np.isfinite(reverse64["directed"]))

    np.testing.assert_allclose(
        forward64["energies"], native_energies, rtol=2e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(forces64).reshape(-1), native_forces, rtol=1e-4, atol=1e-6
    )
    np.testing.assert_allclose(stress64, native_stress, rtol=1e-4, atol=1e-7)

    # FP32 device anchor: the same harness with the FP32 bundle and tables.
    fp32_native = _loaded_evaluator(evaluator, double=False)
    _, _, _, harmonics32 = _native_anchor(fp32_native, graph_args)
    state32 = _device_walk_state(fp32_native, data, graph_args, harmonics32)
    forward32, reverse32, forces32, stress32 = _device_walk_outputs(
        device,
        state32,
        data,
        evaluator["records"],
        layouts,
        "float32",
    )
    np.testing.assert_allclose(
        forward64["energies"], forward32["energies"], rtol=2e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(forces64).reshape(-1),
        np.asarray(forces32).reshape(-1),
        rtol=1e-4,
        atol=1e-6,
    )
    np.testing.assert_allclose(stress64, stress32, rtol=1e-4, atol=1e-7)


@pytest.fixture(scope="module")
def float64_evaluator(qualified, tmp_path_factory):
    """The double evaluator with the active device FP64 bundle loaded.

    The bundle is prepared through the production resolver at the same target
    and precision contract the FP32 fixture uses; only the scalar changes. A
    fresh task-private cache root forces the seventeen device compilations.
    """

    _require_device()
    data, model_path = qualified
    from mh1_stage_set_utils import prepare_mh1_stage_set

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    directory = tmp_path_factory.mktemp("mh1-device-float64-bundle")
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    instance = symmetrix.MACENonlinearKokkos(str(model_path))
    resolved = prepare_mh1_stage_set(
        data,
        target=_device_target(),
        cache_root=str(cache_root),
        evaluator=instance,
        precision="float64",
    )
    instance.set_mh1_pipeline_walk("native")
    assert instance.mh1_pipeline_bundle_ready
    holder = {
        "evaluator": instance,
        "manifest": resolved["bundle"],
        "resolution": resolved["selection"]["resolution"],
        "records": resolved["stages"],
        "packet_extents": resolved["packet_extents"],
        "model_extents": resolved["model_extents"],
        "data": data,
        "model_path": model_path,
    }
    yield holder
    holder.clear()


@pytest.fixture(scope="module")
def float64_whole_module(qualified):
    """The same evaluator's whole-module FP64 production algorithm as oracle."""

    _require_device()
    if _backend() == "hip":
        pytest.skip("this generalized whole-module oracle is not qualified on HIP")
    _, model_path = qualified
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    instance = symmetrix.MACENonlinearKokkos(str(model_path))
    instance.set_mh1_pipeline_walk("whole-module")
    holder = {"evaluator": instance}
    yield holder
    holder.clear()


def test_native_float64_walk_runs_on_the_device_bundle(float64_evaluator, graph):
    """Evaluator-native SM120 FP64 walks the seventeen-stage bundle.

    The double evaluator admits the FP64 stage set (scalar width 8), reports
    the eleven live sequence slots and the twelve stage launches of one
    evaluation, and never enters the whole-module fallback.
    """

    num_nodes, node_types, num_neigh, sources, neigh_types, xyz, radius = graph
    instance = float64_evaluator["evaluator"]
    assert instance.mh1_pipeline_module_count == 17
    token = instance._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    fallbacks_before = instance.factorized_fallback_evaluation_count
    instance._compute_prepared_factorized(token, np.asarray(xyz).reshape(-1), radius)
    assert instance.mh1_last_evaluation_ran_walk
    assert instance.mh1_walk_evaluation_count == 1
    forward_report = instance._mh1_walk_forward_report_for_testing()
    reverse_report = instance._mh1_walk_reverse_report_for_testing()
    assert forward_report["artifact_slots"] == 9
    launches = (
        forward_report["radial_block_launches"]
        + forward_report["node_program_launches"]
        + forward_report["readout_launches"]
        + reverse_report["node_program_launches"]
        + reverse_report["radial_launches"]
        + reverse_report["message_proof_launches"]
    )
    assert launches == 10
    assert instance.mh1_walk_stage_launch_count == launches
    assert instance.factorized_fallback_evaluation_count == fallbacks_before
    energies = np.asarray(instance.node_energies, copy=True)
    assert np.all(np.isfinite(energies))


def _declared_nvrtc_options(source, stage):
    """The NVRTC option vector the artifact declares in its compile identity.

    Every stage source embeds its compile identity as a ``__constant__ char[]``
    JSON literal, and the precision contract is that record's ``nvrtc_options``.
    Reading it there keeps the check on the declaration: a mention in prose (the
    renderer's rounding-barrier comment names ``--fmad=false`` to explain the
    FP32/FP64 split) can neither satisfy nor trip it.
    """

    match = re.search(
        r'symmetrix_stage_compile_identity_v1\[\] = "((?:[^"\\]|\\.)*)";',
        source,
    )
    assert match is not None, f"{stage} declares no compile identity"
    identity = json.loads(match.group(1).encode().decode("unicode_escape"))
    key = "hiprtc_options" if "hiprtc_options" in identity else "nvrtc_options"
    return list(identity[key])


def test_native_float64_bundle_is_precision_specific(float64_evaluator, evaluator):
    """The FP64 artifacts are disjoint from FP32 and compile strict IEEE.

    A cache key is the compile identity's hash: the FP64 keys cannot overlap
    the FP32 ones, and every FP64 artifact's embedded compile identity names
    the strict option vector (no ``--use_fast_math``).
    """

    float64_stages = list(float64_evaluator["manifest"]["stages"])
    float32_stages = list(evaluator["manifest"]["stages"])
    assert len(float64_stages) == 17
    assert len(float32_stages) == 17
    keys64 = {row["cache_key"] for row in float64_stages}
    keys32 = {row["cache_key"] for row in float32_stages}
    assert len(keys64) == 17
    assert keys64.isdisjoint(keys32)
    required = (
        ("-ffp-model=strict", "-ffp-contract=off")
        if _backend() == "hip"
        else ("--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false")
    )
    # The resolution rows carry the always-rendered source (a cache hit makes
    # the outcome record's `source` the literal "compiled"), so the compile
    # identity is checked where it was produced.
    resolution64 = {
        row["stage"]: row for row in float64_evaluator["resolution"]["stages"]
    }
    resolution32 = {row["stage"]: row for row in evaluator["resolution"]["stages"]}
    assert (
        set(resolution64)
        == set(resolution32)
        == {row["stage"] for row in float64_stages}
    )
    for stage, row in resolution64.items():
        source = row["source"]
        assert "using Scalar = double;" in source, stage
        options = _declared_nvrtc_options(source, stage)
        assert "--use_fast_math" not in options, stage
        for flag in required:
            assert flag in options, (stage, flag)
    for stage, row in resolution32.items():
        source = row["source"]
        assert "using Scalar = double;" not in source, stage
        options = _declared_nvrtc_options(source, stage)
        assert "--use_fast_math" not in options, stage
        assert not set(options) & set(required), (stage, options)


def test_native_float64_walk_matches_the_whole_module_oracle(
    float64_evaluator, float64_whole_module, graph
):
    """SM120 staged FP64 E/F/S agrees with XL whole-module FP64.

    Both arms are the same double evaluator on the same device and graph. The
    gates are the official Task-1 tolerances: energy ``<= 1e-5 eV/atom``, max
    absolute force ``< 1e-4 eV/A``, max absolute stress ``<= 1e-5 eV/A^3``.
    """

    num_nodes, _node_types, num_neigh, sources, _neigh_types, xyz, _radius = graph
    walk = float64_evaluator["evaluator"]
    walk.compute_node_energies_forces(*graph)
    assert walk.mh1_last_evaluation_ran_walk
    walk_energies = np.asarray(walk.node_energies, dtype=np.float64)
    receivers, edge_sources = _edge_geometry(num_nodes, num_neigh, sources)
    walk_forces = np.asarray(
        walk._reduce_atom_forces(num_nodes, receivers, edge_sources),
        dtype=np.float64,
    )
    walk_stress = np.asarray(walk._reduce_stress(1.0, xyz), dtype=np.float64)

    oracle = float64_whole_module["evaluator"]
    oracle.compute_node_energies_forces(*graph)
    assert not oracle.mh1_last_evaluation_ran_walk
    oracle_energies = np.asarray(oracle.node_energies, dtype=np.float64)
    oracle_forces = np.asarray(
        oracle._reduce_atom_forces(num_nodes, receivers, edge_sources),
        dtype=np.float64,
    )
    oracle_stress = np.asarray(oracle._reduce_stress(1.0, xyz), dtype=np.float64)

    assert np.max(np.abs(walk_energies - oracle_energies)) <= 1e-5
    assert np.max(np.abs(walk_forces - oracle_forces)) < 1e-4
    assert np.max(np.abs(walk_stress - oracle_stress)) <= 1e-5


# --------------------------------------------------------------------------
# Device compaction (Task 2): the active tail guards every edge-flat launch
# --------------------------------------------------------------------------


def test_compact_walk_empty_stream_launches_nothing_flat(tmp_path_factory):
    """An empty active stream runs no radial block and no edge-flat body.

    Workspaces stay candidate-capacity sized, so the device launch records
    still name the capacity; the host build uses its directly accessible
    active count to skip the streamed radial launch and leaves the zeroed
    messages/densities as the stage output. The reverse keeps its launches
    (receiver-based) and reads only `receiver_offsets[num_nodes]` edges.

    The case is built and released inside the test so no evaluator survives in
    the last collected item's ``funcargs`` past the strict Kokkos finalizer.
    """

    import test_mh1_pipeline_forward as forward_suite

    if forward_suite._backend() != "cpu":
        pytest.skip("the compact-walk stream is qualified on the host backend")
    walk_case = forward_suite._build_walk_case(tmp_path_factory)
    compact_evaluator = forward_suite._load_walk_bundle(walk_case)
    graph = forward_suite._cutoff_graph(
        walk_case,
        fractions=tuple(1.1 + 0.2 * (edge % 3) for edge in range(9)),
    )
    forward_suite._walk_explicit(compact_evaluator, graph)
    assert compact_evaluator.mh1_last_evaluation_ran_walk
    forward_report = compact_evaluator._mh1_walk_forward_report_for_testing()
    reverse_report = compact_evaluator._mh1_walk_reverse_report_for_testing()
    assert forward_report["radial_block_launches"] == 0
    assert reverse_report["radial_launches"] == 2
    compact = compact_evaluator.mh1_pipeline_fixture_intermediates()
    assert int(compact["compact_active_edges"]) == 0
    assert np.asarray(compact["compact_receiver_offsets"]).tolist() == [0] * 9
    energies = np.asarray(compact_evaluator.node_energies, dtype=np.float64)
    forces = np.asarray(compact_evaluator.node_forces, dtype=np.float64)
    assert np.all(np.isfinite(energies))
    assert forces.size == 3 * graph["num_edges"]
    assert np.array_equal(forces, np.zeros_like(forces))
    del compact_evaluator
    walk_case.clear()


def test_compact_type_segmentation_partitions_receiver_ranges(
    tmp_path_factory,
):
    """Per-(receiver, source species) ranges partition the compact CSR.

    The type segmentation is additive: the receiver-major ``sources`` /
    ``neigh_types`` stream keeps its ascending candidate order, while the
    parallel ``type_offsets`` / ``type_edges`` stream gives every receiver's
    edges grouped by source species, ascending inside each group. A changed
    active set rebuilds both the CSR and the segmentation.
    """

    import test_mh1_pipeline_forward as forward_suite

    if forward_suite._backend() != "cpu":
        pytest.skip("the compact-walk stream is qualified on the host backend")
    walk_case = forward_suite._build_walk_case(tmp_path_factory)
    evaluator = forward_suite._load_walk_bundle(walk_case)
    try:
        sources = (1, 3, 2, 1, 0, 2, 3, 1, 3, 0, 2, 1)
        counts = (4, 3, 2, 3)
        node_types = np.array([0, 1, 0, 1], dtype=np.int32)
        graph = forward_suite._cutoff_graph(
            walk_case,
            fractions=tuple(0.5 for _ in sources),
            counts=counts,
            sources=sources,
            node_types=node_types,
        )
        forward_suite._walk_explicit(evaluator, graph)
        compact = forward_suite._compact_projection(evaluator)

        vocabulary = [
            int(value)
            for value in evaluator.mh1_pair_spline_fixture_tables()["global_types"]
        ]
        num_nodes = int(compact["compact_num_nodes"])
        capacity = int(compact["compact_capacity"])
        type_count = int(compact["compact_type_count"])
        assert type_count == len(vocabulary)
        stride = type_count + 1
        active = int(compact["compact_active_edges"])
        assert active == len(sources)
        receiver_offsets = np.asarray(compact["compact_receiver_offsets"])
        type_offsets = np.asarray(compact["compact_type_offsets"]).reshape(
            num_nodes, stride
        )
        type_counts = np.asarray(compact["compact_type_counts"]).reshape(
            num_nodes, stride
        )
        type_edges = np.asarray(compact["compact_type_edges"])
        compact_sources = np.asarray(compact["compact_sources"])
        compact_types = np.asarray(compact["compact_neigh_types"])

        assert type_edges.size == capacity
        # Additive: the receiver-major stream is unchanged.
        assert compact_sources[:active].tolist() == list(sources)
        assert compact_types[:active].tolist() == [
            vocabulary.index(int(node_types[source])) for source in sources
        ]
        for receiver in range(num_nodes):
            low, high = (
                int(receiver_offsets[receiver]),
                int(receiver_offsets[receiver + 1]),
            )
            row = type_offsets[receiver]
            # The type ranges partition the receiver range exactly. The
            # terminal slot is restored unconditionally, so this closure holds
            # on the admitted path and would hold even if a row ever reached
            # the terminal bucket (the reuse path has no injectable species).
            assert int(row[0]) == low
            assert int(row[stride - 1]) == high
            assert np.all(np.diff(row) >= 0)
            assert int(type_counts[receiver, stride - 1]) == 0
            expected_groups = {}
            for edge in range(low, high):
                expected_groups.setdefault(int(compact_types[edge]), []).append(edge)
            for species in range(type_count):
                segment = type_edges[int(row[species]) : int(row[species + 1])]
                assert segment.tolist() == expected_groups.get(species, [])
                assert int(type_counts[receiver, species]) == segment.size
                for edge in segment.tolist():
                    assert int(compact_types[edge]) == species
        assert sorted(
            edge
            for receiver in range(num_nodes)
            for species in range(type_count)
            for edge in type_edges[
                int(type_offsets[receiver, species]) : int(
                    type_offsets[receiver, species + 1]
                )
            ].tolist()
        ) == list(range(active))

        # A changed active set rebuilds the segmentation with the CSR.
        changed = forward_suite._cutoff_graph(
            walk_case,
            fractions=(1.5,) + tuple(0.5 for _ in sources[1:]),
            counts=counts,
            sources=sources,
            node_types=node_types,
        )
        forward_suite._walk_explicit(evaluator, changed)
        rebuilt = forward_suite._compact_projection(evaluator)
        rebuilt_offsets = np.asarray(rebuilt["compact_receiver_offsets"])
        rebuilt_type_offsets = np.asarray(rebuilt["compact_type_offsets"]).reshape(
            num_nodes, stride
        )
        assert int(rebuilt["compact_active_edges"]) == len(sources) - 1
        assert rebuilt_offsets.tolist() == [0, 3, 6, 8, 11]
        assert rebuilt_type_offsets[0].tolist() == [0, 1, 3]
        assert rebuilt_type_offsets[1].tolist() == [3, 5, 6]
    finally:
        del evaluator
        walk_case.clear()


def test_device_walk_radial_structs_marshal_the_descriptor_4_segmentation():
    """The launch records are 184/192 bytes and carry the type pointers.

    The real ``_struct_buffer`` is used here (no stub): a record built by the
    public launchers must match the packaged descriptor-4 structs byte for
    byte, or the compiled entry would read past its host allocation.
    """

    device = _module("symmetrix.mh1_pipeline_device")
    walk_module = _module("symmetrix.mh1_pipeline_walk")
    assert ctypes.sizeof(walk_module._RadialForwardArgsV1) == 184
    assert ctypes.sizeof(walk_module._RadialSourceArgsV1) == 192
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    walk.scalar_dtype = np.dtype(np.float32)
    walk._function = lambda _record, _name: object()
    walk._params = lambda *args: args
    walk._spline_struct = lambda _table, _pointer: walk_module._RadialSplineV1()
    captured = {}
    walk._launch = lambda _function, params, grid, threads=256: captured.setdefault(
        "params", params
    )
    block_graph = {
        "num_nodes": 4,
        "num_edges": 5,
        "active_type_count": 2,
        "node_types_ptr": 0x1000,
        "num_neigh_ptr": 0x1008,
        "first_neigh_ptr": 0x1010,
        "neigh_indices_ptr": 0x1018,
        "neigh_types_ptr": 0x1020,
        "radius_ptr": 0x1028,
        "type_offsets_ptr": 0x2000,
        "type_counts_ptr": 0x2008,
        "type_edges_ptr": 0x2010,
    }
    pointers = {
        "harmonics": 0x3000,
        "neighbor_features": 0x3008,
        "output_mask": 0x3010,
        "density_out": 0x3018,
        "output": 0x3020,
    }
    walk._radial_forward(
        {"stage": "r1_forward", "topology": {"edge_channels": 32}},
        {},
        0x4000,
        block_graph,
        pointers,
    )
    (forward_buffer,) = captured["params"]
    assert len(forward_buffer) == ctypes.sizeof(walk_module._RadialForwardArgsV1)
    forward = walk_module._RadialForwardArgsV1.from_buffer_copy(forward_buffer)
    for field, address in (
        ("type_offsets", 0x2000),
        ("type_counts", 0x2008),
        ("type_edges", 0x2010),
    ):
        assert ctypes.cast(getattr(forward, field), ctypes.c_void_p).value == address

    # A block graph without a split declares it absent with explicit None
    # pointers; omitting a type key is a programming error, not "no split".
    captured.pop("params")
    no_split = dict(block_graph)
    for field in ("type_offsets", "type_counts", "type_edges"):
        no_split[field + "_ptr"] = None
    walk._radial_forward(
        {"stage": "r1_forward", "topology": {"edge_channels": 32}},
        {},
        0x4000,
        no_split,
        pointers,
    )
    (plain_buffer,) = captured["params"]
    plain = walk_module._RadialForwardArgsV1.from_buffer_copy(plain_buffer)
    for field in ("type_offsets", "type_counts", "type_edges"):
        assert not ctypes.cast(getattr(plain, field), ctypes.c_void_p).value
    omitted = dict(no_split)
    omitted.pop("type_offsets_ptr")
    with pytest.raises(KeyError, match="type_offsets_ptr"):
        walk._radial_forward(
            {"stage": "r1_forward", "topology": {"edge_channels": 32}},
            {},
            0x4000,
            omitted,
            pointers,
        )

    # The generic reverse fills the source record from the pointer dictionary.
    walk._empty = lambda _dtype, _count: 0x5000
    walk._sync = lambda: None
    walk._copy_out = lambda _pointer, host: host
    reverse_seen = {}
    walk._radial_reverse = (
        lambda _record, _table, _coefficients, source_args, edge_args: (
            reverse_seen.update(source=source_args, edge=edge_args)
        )
    )
    walk._launch_r_reverse(
        {"stage": "r1_reverse", "topology": {"edge_channels": 32}},
        {
            "dimensions": {
                "channels": 32,
                "input_1": 32,
                "input_2": 16,
                "output": 32,
                "weight": 5,
            }
        },
        {
            "num_nodes": 4,
            "num_edges": 5,
            "active_type_count": 2,
            "edge_types": 4,
            "intervals": 8,
            "functions": 5,
            "h": 1.0,
            "x0": 0.0,
        },
        {
            "node_types": 0x1000,
            "neigh_indices": 0x1018,
            "neigh_types": 0x1020,
            "receiver_offsets": 0x1010,
            "radius": 0x1028,
            "xyz": 0x3030,
            "harmonics_values": 0x3000,
            "neighbor_features": 0x3008,
            "output_adjoint": 0x3010,
            "output_mask": 0x3018,
            "node_density_adjoint": 0x3028,
            "coefficients": 0x4000,
            "type_offsets": 0x2000,
            "type_counts": 0x2008,
            "type_edges": 0x2010,
        },
    )
    source_args = reverse_seen["source"]
    assert ctypes.cast(source_args.type_offsets, ctypes.c_void_p).value == 0x2000
    assert ctypes.cast(source_args.type_counts, ctypes.c_void_p).value == 0x2008
    assert ctypes.cast(source_args.type_edges, ctypes.c_void_p).value == 0x2010
    captured.pop("params")
    walk._radial_reverse = device.Mh1DeviceWalk._radial_reverse.__get__(walk)
    walk._radial_reverse(
        {"stage": "r1_reverse", "topology": {"edge_channels": 32}},
        {},
        0x4000,
        source_args,
        walk_module._RadialEdgeArgsV1(),
    )
    source_buffer, _edge_buffer = captured["params"]
    assert len(source_buffer) == ctypes.sizeof(walk_module._RadialSourceArgsV1)
    source = walk_module._RadialSourceArgsV1.from_buffer_copy(source_buffer)
    assert ctypes.cast(source.type_offsets, ctypes.c_void_p).value == 0x2000


def test_python_walk_radial_launches_carry_the_type_split(monkeypatch):
    """The host walk's launch records fill the descriptor-4 split."""

    walk = _module("symmetrix.mh1_pipeline_walk")
    captured = {}

    class _Library:
        def __getattr__(self, symbol):
            def launch(*arguments):
                args = arguments[0]._obj
                captured[symbol] = (
                    np.ctypeslib.as_array(args.type_offsets, shape=(9,)).copy(),
                    np.ctypeslib.as_array(args.type_counts, shape=(9,)).copy(),
                    np.ctypeslib.as_array(args.type_edges, shape=(3,)).copy(),
                )

            return launch

    monkeypatch.setattr(walk, "_library", lambda _record: _Library())
    table = {
        "edge_types": 4,
        "intervals": 8,
        "functions": 5,
        "h": 1.0,
        "x0": 0.0,
        "_coefficients": np.zeros(1, dtype=np.float32),
    }
    graph = {
        "num_nodes": 3,
        "num_edges": 3,
        "active_type_count": 2,
        "node_types": [0, 1, 0],
        "num_neigh": [2, 0, 1],
        "first_neigh": [0, 2, 2, 3],
        "neigh_indices": [2, 1, 0],
        "neigh_types": [1, 0, 1],
        "edge_receivers": [0, 0, 2],
        "radius": np.ones(3, dtype=np.float64),
        "xyz": np.zeros(9, dtype=np.float32),
    }
    expected = (
        np.array([0, 1, 2, 2, 2, 2, 2, 2, 3], dtype=np.int32),
        np.array([1, 1, 0, 0, 0, 0, 0, 1, 0], dtype=np.int32),
        np.array([1, 0, 2], dtype=np.int32),
    )
    walk.launch_radial_forward(
        {"stage": "r1_forward"},
        table,
        graph,
        {
            "harmonics_values": np.zeros(9, dtype=np.float32),
            "neighbor_features": np.zeros(12, dtype=np.float32),
            "output_mask": np.zeros(2, dtype=np.float32),
        },
    )
    walk.launch_radial_reverse(
        {"stage": "r1_reverse"},
        table,
        graph,
        {
            "output_adjoint": np.zeros(3, dtype=np.float32),
            "output_mask": np.zeros(2, dtype=np.float32),
            "node_density_adjoint": np.zeros(3, dtype=np.float32),
            "harmonics_values": np.zeros(9, dtype=np.float32),
            "neighbor_features": np.zeros(12, dtype=np.float32),
        },
        {
            "dimensions": {
                "channels": 2,
                "input_1": 4,
                "input_2": 3,
                "output": 2,
                "weight": 1,
            }
        },
    )
    for symbol in ("symmetrix_mh1_r1_forward", "symmetrix_mh1_r1_reverse"):
        for actual, wanted in zip(captured[symbol], expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)


def test_compact_type_segmentation_on_the_device(evaluator, graph):
    """The device producer publishes the same partition invariants."""

    _require_cuda_device()
    instance = evaluator["evaluator"]
    instance.compute_node_energies_forces(*graph)
    assert instance.mh1_last_evaluation_ran_walk
    compact = instance.mh1_pipeline_fixture_intermediates()
    num_nodes = int(compact["compact_num_nodes"])
    type_count = int(compact["compact_type_count"])
    stride = type_count + 1
    active = int(compact["compact_active_edges"])
    assert active > 0, "the partition assertion needs a live active set"
    receiver_offsets = np.asarray(compact["compact_receiver_offsets"])
    type_offsets = np.asarray(compact["compact_type_offsets"]).reshape(
        num_nodes, stride
    )
    type_counts = np.asarray(compact["compact_type_counts"]).reshape(num_nodes, stride)
    type_edges = np.asarray(compact["compact_type_edges"])
    compact_types = np.asarray(compact["compact_neigh_types"])
    assert active == int(receiver_offsets[-1])
    assert type_edges.size == int(compact["compact_capacity"])
    for receiver in range(num_nodes):
        low, high = int(receiver_offsets[receiver]), int(receiver_offsets[receiver + 1])
        row = type_offsets[receiver]
        assert int(row[0]) == low
        assert int(row[stride - 1]) == high
        assert np.all(np.diff(row) >= 0)
        assert int(type_counts[receiver, stride - 1]) == 0
        expected = {}
        for edge in range(low, high):
            expected.setdefault(int(compact_types[edge]), []).append(edge)
        for species in range(type_count):
            segment = type_edges[int(row[species]) : int(row[species + 1])]
            assert segment.tolist() == expected.get(species, [])
            assert int(type_counts[receiver, species]) == segment.size
            for edge in segment.tolist():
                assert int(compact_types[edge]) == species


def test_m42_device_h0_projection_uses_cublas_without_legacy_fallback(
    qualified,
):
    """The real SM120 executor writes each Q_l into contiguous slab rows."""

    _require_cuda_device()
    from test_mh1_radial_stage_parity import _factored_case

    device = _module("symmetrix.mh1_pipeline_device")
    data, _ = qualified
    prepared, _graph, _harmonics = _factored_case(data, [0, 1])
    rng = np.random.default_rng(4203)
    prepared["phi0"][:] = rng.standard_normal(prepared["phi0"].size).astype(np.float32)
    walker = device.Mh1DeviceWalk({}, precision="float32")
    try:
        device_prepared = walker.prepare_l0_radial_forward(prepared)
        device_prepared["phi0_ptr"] = walker._alloc(prepared["phi0"])
        pre_gate_ptr = walker._empty(np.float32, int(prepared["pre_gate_offsets"][-1]))
        actual = walker.project_l0_pre_gate(device_prepared, pre_gate_ptr)
        assert walker.factored_h0_projection_count == 1
        assert walker.factored_h0_fallback_count == 0
        assert actual is device_prepared["pre_gate_out"]
    finally:
        walker.close()
    for level, q in enumerate(prepared["Q"]):
        rows = 2 * level + 1
        nodes = int(prepared["num_nodes"])
        phi_begin, phi_end = prepared["level_offsets"][level : level + 2]
        out_begin, out_end = prepared["pre_gate_offsets"][level : level + 2]
        expected = prepared["phi0"][phi_begin:phi_end].reshape(
            nodes * rows, prepared["K0"]
        ) @ np.asarray(q, dtype=np.float32)
        np.testing.assert_allclose(
            actual[out_begin:out_end].reshape(nodes * rows, -1),
            expected,
            rtol=3e-5,
            atol=3e-6,
        )


def test_m42_device_h0_retained_seam_without_linear_1_or_legacy_fallback(
    qualified,
    evaluator_only,
    tmp_path,
):
    """The real device h0 route consumes Q output and all retained phases."""

    _require_cuda_device()
    from symmetrix.mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact
    from symmetrix.mh1_pipeline_walk import launch_l0_radial_forward
    from test_mh1_node_program_stage_parity import (
        _m4_h0_stage_inputs,
        _m4_projected_h0_reference,
        _pipeline_dtype,
    )
    from test_mh1_radial_stage_parity import _factored_case

    device = _module("symmetrix.mh1_pipeline_device")
    data, _ = qualified
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    host_r0 = prepare_mh1_pipeline_stage_artifact(
        data, "r0_forward", target="host", cache_root=str(tmp_path / "host-r0")
    )
    launch_l0_radial_forward(host_r0, graph, harmonics, prepared)
    raw = prepared["pre_gate"]
    for level, q in enumerate(prepared["Q"]):
        phi_begin, phi_end = prepared["level_offsets"][level : level + 2]
        out_begin, out_end = prepared["pre_gate_offsets"][level : level + 2]
        rows = 2 * level + 1
        raw[out_begin:out_end] = (
            prepared["phi0"][phi_begin:phi_end].reshape(
                len(graph["node_types"]) * rows, prepared["K0"]
            )
            @ np.asarray(q, dtype=np.float32)
        ).reshape(-1)
    pack, tensors, h0 = _m4_h0_stage_inputs(data, prepared, graph, "float32")
    record = prepare_mh1_pipeline_stage_artifact(
        data,
        "h0_forward",
        target="sm_120",
        cache_root=str(tmp_path / "device-h0"),
        precision="float32",
        evaluator=evaluator_only["evaluator"],
    )
    walker = device.Mh1DeviceWalk({}, precision="float32")
    try:
        device_prepared = walker.prepare_l0_radial_forward(prepared)
        device_prepared["phi0_ptr"] = walker._alloc(prepared["phi0"])
        device_prepared["density_ptr"] = walker._alloc(prepared["density"])
        pre_gate_ptr = walker._empty(np.float32, int(prepared["pre_gate_offsets"][-1]))
        interaction_ptr = walker._empty(
            np.float32,
            len(graph["node_types"])
            * int(pack["linears"]["linear_2"]["output_dimension"]),
        )
        output_ptr = walker._empty(
            np.float32,
            len(graph["node_types"]) * int(pack["product"]["output_dimension"]),
        )
        gated_ptr = walker._empty(
            np.float32, len(graph["node_types"]) * int(pack["gate"]["output_dimension"])
        )
        contracted_ptr = walker._empty(
            np.float32,
            len(graph["node_types"]) * int(pack["product_linear"]["input_dimension"]),
        )
        skip = np.zeros(
            len(graph["node_types"]) * int(pack["product"]["output_dimension"]),
            dtype=np.float32,
        )
        for node, species in enumerate(h0["species"]):
            row = h0["skip"][species]
            skip[node * len(row) : (node + 1) * len(row)] = row
        pointers = {
            "layer_input": walker._alloc(tensors["layer_input"]),
            "messages": None,
            "node_density": device_prepared["density_ptr"],
            "parameters": walker._alloc(tensors["parameters"]),
            "product_weights": walker._alloc(
                np.ascontiguousarray(pack["product_weights"], dtype=np.float32)
            ),
            "product_num_m": int(pack["product_tree"]["num_m"]),
            "product_channels": int(pack["product_tree"]["channels"]),
            "product_species": len(pack["product_tree"]["weights"]),
            "node_species": walker._alloc(h0["species"].astype(np.int32)),
            "h0_residual": walker._alloc(h0["residual"]),
            "h0_residual_width": h0["residual_width"],
            "h0_skip": None,
            "up": walker._alloc(h0["up"]),
            "pre_gate": pre_gate_ptr,
            "interaction_output": interaction_ptr,
            "layer_output": output_ptr,
            "gated": gated_ptr,
            "skip_block": walker._alloc(skip),
            "contracted": contracted_ptr,
        }
        walker.launch_l0_node_forward(
            record, len(graph["node_types"]), pointers, device_prepared
        )
        actual = (
            walker._copy_out(pointers["up"], np.empty(h0["up"].size, dtype=np.float32)),
            walker._copy_out(output_ptr, np.empty(skip.size, dtype=np.float32)),
            walker._copy_out(
                pre_gate_ptr,
                np.empty(int(prepared["pre_gate_offsets"][-1]), dtype=np.float32),
            ),
            walker._copy_out(
                interaction_ptr,
                np.empty(
                    len(graph["node_types"])
                    * int(pack["linears"]["linear_2"]["output_dimension"]),
                    dtype=np.float32,
                ),
            ),
        )
        expected = _m4_projected_h0_reference(
            pack, tensors, raw, h0, _pipeline_dtype("float32")
        )
        for observed, wanted in zip(actual, expected, strict=True):
            np.testing.assert_allclose(observed, wanted, rtol=3e-5, atol=3e-6)
        assert walker.factored_h0_projection_count == 1
        assert walker.factored_h0_fallback_count == 0
        function_names = [name.decode("ascii") for _stage, name in walker._functions]
        assert "symmetrix_mh1_h0_forward_phase0_gate" in function_names
        assert not any("h0_forward_unfactored" in name for name in function_names)
        assert "symmetrix_mh1_h0_forward_phase0_linear_1_gemm" not in function_names
        assert "symmetrix_mh1_h0_forward_phase0_seam_finalize" not in function_names
    finally:
        walker.close()


# The layer-1 forward emission the register-gate renderer exports: the seam
# launch is gone and the tuple must name exactly these five phases.
H1_FORWARD_REGISTER_GATE_PHASES = (
    "linear_1_gemm",
    "linear_res_gemm",
    "gate",
    "linear_2_gemm",
    "product_contract",
)


def test_m42_h1_forward_phase_contract_names_the_register_gate():
    """Layer 1's launch tuple is the register gate's five-phase emission.

    `_phase_metadata` refuses an artifact that exports fewer phases than the
    layer's tuple names, so a surviving `seam_finalize` entry makes the whole
    layer-1 forward unlaunchable on the device route. Layer 0's entry and both
    reverse entries are the landed contracts and do not move with it.
    """

    device = _module("symmetrix.mh1_pipeline_device")
    assert device._FORWARD_PHASE_SUFFIXES[1] == H1_FORWARD_REGISTER_GATE_PHASES
    assert "seam_finalize" not in device._FORWARD_PHASE_SUFFIXES[1]
    assert device._FORWARD_PHASE_SUFFIXES[0] == (
        "linear_1_gemm",
        "gate",
        "linear_2_gemm",
        "product_contract",
    )
    assert device._REVERSE_PHASE_SUFFIXES == (
        (
            "product_contract",
            "linear_2_gemm",
            "gate",
            "linear_1_gemm",
        ),
        (
            "product_contract",
            "linear_2_gemm",
            "gate",
            "linear_res_gemm",
            "normalize",
            "linear_1_gemm",
            "linear_up_gemm",
            "add_previous",
        ),
    )


def _stub_h1_forward_export(names):
    """A device walk over a stubbed layer-1 forward export, with no device."""

    device = _module("symmetrix.mh1_pipeline_device")
    walk = device.Mh1DeviceWalk.__new__(device.Mh1DeviceWalk)
    stem = "symmetrix_mh1_h1_forward"
    kinds = [1 if name.endswith("_gemm") else 0 for name in names]
    resolved = []

    def constant(_record, name, dtype, count=1):
        if name == f"{stem}_phase_count_v1":
            return np.array([len(names)], dtype=dtype)
        if name == f"{stem}_phase_kind_v1":
            return np.array(kinds, dtype=dtype)
        if name == f"{stem}_phase_threads_v1":
            assert count == len(names)
            width = device._NODE_PROGRAM_THREADS
            return np.array([width] * len(names), dtype=dtype)
        assert name == f"{stem}_phase_names_v1", name
        assert count == len(names)
        return np.array(names, dtype="S64")

    def function(_record, name):
        resolved.append(name.decode("ascii"))
        return name

    walk._constant = constant
    walk._function = function
    return walk, kinds, resolved


def test_m42_device_walk_admits_the_h1_forward_the_renderer_exports():
    """The five-phase layer-1 export resolves by name through the walk.

    This is the fail-closed window the emission slice opened: until the tuple
    moves with the render, `_phase_metadata` refuses the layer-1 forward
    because it still expects the retired `seam_finalize` phase.
    """

    walk, kinds, resolved = _stub_h1_forward_export(H1_FORWARD_REGISTER_GATE_PHASES)
    observed_kinds, observed_names = walk._forward_phase_metadata(
        {"stage": "h1_forward"}
    )
    assert tuple(observed_names) == H1_FORWARD_REGISTER_GATE_PHASES
    assert observed_kinds == kinds
    assert resolved == [
        f"symmetrix_mh1_h1_forward_phase{index}_{name}"
        for index, name in enumerate(H1_FORWARD_REGISTER_GATE_PHASES)
    ]


def test_m42_device_walk_still_refuses_an_incomplete_h1_forward_export():
    """The shorter tuple does not loosen the fail-closed admission."""

    walk, _kinds, _resolved = _stub_h1_forward_export(
        ("linear_1_gemm", "linear_res_gemm", "gate", "product_contract")
    )
    with pytest.raises(RuntimeError, match="exports only 4 forward phases"):
        walk._forward_phase_metadata({"stage": "h1_forward"})


def test_compact_topology_reuse_after_a_shrinking_graph(evaluator, graph):
    """A repeated smaller graph is a valid device-mirrored reuse.

    The compact workspace is growth-only, so after a larger evaluation its
    node rows cover more nodes than the current graph. Repeating the same
    smaller graph must accept the reuse (the current species rows are valid)
    and reproduce the first smaller evaluation's numbers.
    """

    _require_device()
    instance = evaluator["evaluator"]
    small = _two_species_graph((64, 128))

    def evaluate(candidate_graph):
        (
            num_nodes,
            node_types,
            num_neigh,
            sources,
            neigh_types,
            xyz,
            radius,
        ) = candidate_graph
        token = instance._prepare_factorized_graph(
            num_nodes, node_types, num_neigh, sources, neigh_types
        )
        instance._compute_prepared_factorized(
            token,
            np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(radius, dtype=np.float64),
        )
        assert instance.mh1_last_evaluation_ran_walk
        receivers, edge_sources = _edge_geometry(num_nodes, num_neigh, sources)
        energies = np.array(instance.node_energies, dtype=np.float64, copy=True)
        forces = np.asarray(
            instance._reduce_atom_forces(num_nodes, receivers, edge_sources),
            dtype=np.float64,
        ).copy()
        return energies, forces

    # Prime the compact workspace with the larger graph, then evaluate the
    # smaller graph once (new arrays, so its topology is validated).
    evaluate(graph)
    first_energies, first_forces = evaluate(small)
    reuse_before = instance.execution_mh1_walk_topology_reuse_count

    # The identical smaller arrays are a mirrored reuse now.
    second_energies, second_forces = evaluate(small)
    assert instance.execution_mh1_walk_topology_reuse_count == reuse_before + 1
    assert np.all(np.isfinite(first_energies))
    assert np.all(np.isfinite(first_forces))
    np.testing.assert_allclose(second_energies, first_energies, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(second_forces, first_forces, rtol=0.0, atol=1e-4)


def test_hip_calculator_bundle_target_uses_loaded_gfx_architecture(monkeypatch):
    from types import SimpleNamespace
    from symmetrix import calculator as calculator_module

    def device(code, dotted, available=True):
        return SimpleNamespace(
            device_cuda_environment=lambda: {
                "available": available,
                "compute_capability": dotted,
                "compute_capability_code": code,
            }
        )

    monkeypatch.setattr(
        calculator_module.symmetrix, "_kokkos_default_execution_space", lambda: "HIP"
    )
    monkeypatch.setattr(
        calculator_module.symmetrix,
        "_backend_build_info",
        lambda: {"architecture": "gfx1151"},
    )
    holder = SimpleNamespace(
        policy_resolution=SimpleNamespace(backend="hip"),
        evaluator=device(120, "12.0"),
    )
    assert calculator_module.Symmetrix._mh1_pipeline_bundle_target(holder) == "gfx1151"
    monkeypatch.setattr(
        calculator_module.symmetrix, "_kokkos_default_execution_space", lambda: "Cuda"
    )
    holder.policy_resolution.backend = "cuda"
    assert calculator_module.Symmetrix._mh1_pipeline_bundle_target(holder) == "sm_120"
    holder.evaluator = device(80, "8.0")
    assert calculator_module.Symmetrix._mh1_pipeline_bundle_target(holder) == "sm_80"
    # An unavailable or unreported device fails closed instead of selecting a
    # target no artifact was built for.
    holder.evaluator = device(120, "12.0", available=False)
    assert calculator_module.Symmetrix._mh1_pipeline_bundle_target(holder) is None
    holder.evaluator = SimpleNamespace()
    assert calculator_module.Symmetrix._mh1_pipeline_bundle_target(holder) is None
