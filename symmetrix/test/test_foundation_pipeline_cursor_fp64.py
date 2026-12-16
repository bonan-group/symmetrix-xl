"""FP64 staged precision: cursor, workspace and stage-set identity.

The staged MH0 route is templated on ``Precision`` exactly as the whole-module
evaluator is, so an FP64 session must never reuse an FP32 render body, an FP32
byte count, or an FP32 workspace arena. These tests pin the identity and policy
edges of that seam; the numerical session parity lives beside them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import symmetrix
from symmetrix import symmetrix as native
from symmetrix.neighbor_graph import build_host_neighbor_graph
from foundation_stage_test_utils import _pipeline_capture_model, _water_atoms
from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
from test_foundation_pipeline_stages import _compact_model
from test_mh0_stage_registry import _policy


def _host_resolution():
    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    policy = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
    return model, policy, symmetrix._resolve_mh0_stage_set(model, policy)


def test_retarget_of_a_float32_resolution_to_float64_is_refused_by_name():
    """A precision change needs a re-render, never a re-spelled header.

    ``retarget_mh0_stage_set`` retains every FP32 render body and only
    re-emits the ABI header, the identity symbols and the metadata. A
    precision-changing retarget would therefore publish an FP64 header over an
    FP32 body, and the module's declared scalar width would disagree with the
    arithmetic it performs. The refusal must arrive before any stage is
    rebuilt.
    """

    _model, policy, resolution = _host_resolution()
    assert resolution["precision"] == "float32"

    double_policy = dict(policy)
    double_policy["precision"] = "float64"
    with pytest.raises(ValueError, match="cannot change precision"):
        symmetrix._retarget_mh0_stage_set(resolution, double_policy)


def test_retarget_at_the_resolution_precision_still_reuses_every_body():
    """The refusal is about the precision change, not about retargeting."""

    _model, policy, resolution = _host_resolution()
    retargeted = symmetrix._retarget_mh0_stage_set(resolution, dict(policy))
    assert retargeted["precision"] == resolution["precision"]
    assert retargeted["body_reuse_count"] == len(resolution["stages"])
    for previous, current in zip(resolution["stages"], retargeted["stages"]):
        assert previous["stage"] == current["stage"]
        assert previous["stage_fingerprint"] == current["stage_fingerprint"]


# --- Task 1: the staged workspace and its byte fields follow Precision ------


def _topology(model):
    """The estimator's model inputs, read off the model document.

    ``phi_components`` stays zero because the staged report derives it from the
    uploaded R1 path table, which only an admitted stage bundle materializes;
    the estimator formula is still exercised end to end at the shape it is
    quoted for before that upload.
    """
    return {
        "types": len(model["atomic_numbers"]),
        "channels": int(model["num_channels"]),
        "edge_harmonics": (int(model["l_max"]) + 1) ** 2,
        "hidden": (int(model["L_max"]) + 1) ** 2,
        "phi_components": 0,
        "basis": int(model["execution_contracts"]["R0"]["radial_embedding"]),
        "single_layer": bool(model.get("single_layer_readout")),
        "field_coupling": bool(model.get("has_field_coupling")),
    }


def _expected_logical_workspace_bytes(topology, nodes, edges, scalar_size, reuse):
    """The FP32 estimator formula with ``scalar_size`` bytes per scalar."""
    channels = topology["channels"]
    phi0 = nodes * topology["edge_harmonics"] * topology["types"] * topology["basis"]
    a0 = nodes * topology["edge_harmonics"] * channels
    m0 = nodes * topology["hidden"] * channels
    phi1 = nodes * topology["phi_components"] * channels
    scalar = nodes * channels
    assert not topology["field_coupling"], "the fixture is field-free"
    floats = 2 * phi0 + 4 * a0 + 4 * m0 + 2 * phi1 + 3 * scalar
    if reuse:
        # The bound adjoint slabs are counted per node (the estimator
        # subtracts nodes * bound): phi0/a0/m0 always, plus the a0/m0/phi1
        # pair on the two-layer route.
        bound = (
            topology["edge_harmonics"] * topology["types"] * topology["basis"]
            + topology["edge_harmonics"] * channels
            + topology["hidden"] * channels
        )
        if not topology["single_layer"]:
            bound += (
                topology["edge_harmonics"] * channels
                + topology["hidden"] * channels
                + topology["phi_components"] * channels
            )
        floats -= nodes * bound
    # Compact active stream: four compact identity arrays plus the receiver
    # adapter slot, the packed geometry with its R0 coordinate and interval,
    # the R1 coordinate and interval, and three directed-force scalars.
    per_edge = (
        4 * 4
        + 4
        + (4 * scalar_size + scalar_size + 4)
        + (scalar_size + 4)
        + 3 * scalar_size
    )
    stream = (
        (nodes + 1) * 4 + 2 * nodes * (topology["types"] + 1) * 4 + edges * per_edge
    )
    maps = 2 * nodes * 4
    return floats * scalar_size + 4 * nodes * scalar_size + stream + maps


@pytest.fixture(scope="module")
def two_layer_model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("fp64-workspace") / "capture.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def double_staged(two_layer_model_path):
    """The double evaluator with the staged policy, behind a clearing holder.

    ``streamed_edges="direct"`` needs a qualified R1 execution artifact
    before a graph is prepared, so the evaluator is built through the
    calculator's deferred-JIT route exactly as the staged FP32 fixtures are.
    The evaluator travels in a holder the teardown empties: Kokkos refuses
    to finalize while an evaluator is alive, and pytest retains a fixture's
    yielded value for the whole session (the polar-delta suite does the
    same for its per-precision evaluators).
    """
    from symmetrix import Symmetrix

    calculator = Symmetrix(
        str(two_layer_model_path),
        dtype="float64",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    holder = {"evaluator": calculator.evaluator}
    holder["evaluator"]._set_direct_foundation(True)
    holder["evaluator"]._set_direct_foundation_pipeline(True)
    calculator.configure_direct_jit()
    yield holder
    holder.clear()
    calculator.evaluator = None


def _prepared_edge_count(evaluator, atoms):
    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    node_types = np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)
    evaluator._prepare_factorized_graph(
        len(atoms),
        node_types,
        graph.num_neigh,
        graph.sources.astype(np.int32),
        graph.neighbor_types(node_types),
    )
    return len(graph.sources)


def test_fp64_workspace_bytes_count_doubles(double_staged, two_layer_model_path):
    """A double evaluator's staged report counts eight bytes per scalar."""
    evaluator = double_staged["evaluator"]
    model = json.loads(two_layer_model_path.read_text())
    atoms = _water_atoms()
    edges = _prepared_edge_count(evaluator, atoms)
    report = evaluator.foundation_pipeline_report
    assert report["requested"] == "true"
    expected = _expected_logical_workspace_bytes(
        _topology(model),
        len(atoms),
        edges,
        8,
        reuse=report["state_policy"] == "reuse-adjoints-v1",
    )
    assert int(report["logical_workspace_bytes"]) == expected


def test_a_double_evaluator_binds_the_double_cursor(double_staged):
    """The binding builds the cursor of the evaluator's precision.

    No production-loadable FP64 stage bundle exists at this tip, so the
    double cursor refuses admission by name; a cast through the float class
    would have failed earlier, with a pybind argument-type error.
    """
    assert "_FoundationPipelineCursor" in dir(native)
    assert "_FoundationPipelineCursorDouble" in dir(native)
    with pytest.raises(ValueError, match="admitted complete stage set"):
        native._make_foundation_pipeline_cursor(
            double_staged["evaluator"], np.zeros(0), np.zeros(0), None
        )
