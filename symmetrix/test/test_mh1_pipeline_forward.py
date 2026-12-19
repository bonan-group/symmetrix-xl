"""MH1 forward composition: layer 0 bitwise, layer 1 under the schedule band.

The Python walk (`mh1_pipeline_walk.walk_forward`) is the reference the
composition must reproduce: its per-layer chain (`e` interlude, up interlude,
h probe, streamed r block loop with the oracle's 1024-edge accumulation
order, h, readout) is what the staging parity evidence pins, and the forward
energies are final. The native composition runs the same loaded host
artifacts through the T1 launch bindings over the T3 workspace.

The production layer-1 launch is one block per receiver, which removes the
walk's 1024-edge stream and reassociates every receiver whose edges straddle a
1024 boundary. This module therefore asserts:

- layer 0 stays BYTE FOR BYTE (its r0 stream is unchanged): `messages`,
  `densities`, `up`, and the layer output,
- layer 1 keeps the `up` interlude BYTE FOR BYTE (it consumes no radial
  messages) and holds `messages`, `densities`, and the layer output at the
  design band: `|delta| <= 1e-6 * max|reference|` with `rtol=0` for the
  radial outputs, 1e-6 relative with an array-scale floor for the layer
  output,
- the final energies per fixture at the same 1e-6 downstream band, and
- the executed slot order/accounting the composition reports (the sequence-v3
  executor's own 10-entry order, with the eight superseded slots skipped).

The fixtures' layer 0 and `up` are still bitwise, so a whole-graph radial
reduction that ignored the walk's block association would be caught there. The
three-block graph (more than one 1024-edge receiver block) is the fixture that
exercises the layer-1 reassociation: its first 37 receivers own 9 edges and the
rest 8, so the 1024-edge walk boundary falls inside receiver 123's edge span
`[1021, 1029)` and the one-block launch accumulates that receiver in one run.

The nonzero-beta native-plan regression drives the production
`compute_node_energies_forces` entry point rather than the workspace
composition API and uses 1e-6 numerical parity with the walk.

Host-only, like the T1 bindings: the host artifacts export pointer-shaped
entries. The module skips on a device backend.
"""

from __future__ import annotations

import json
import math
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from mh1_stage_set_utils import device_stage_target, prepare_mh1_stage_set

from symmetrix.mace_nonlinear_execution_contract import make_execution_mh1_v4_contract
from symmetrix.mh1_pipeline_projection import interaction_layouts
from symmetrix.mh1_pipeline_stages import _radial_render_payload
from symmetrix.mh1_pipeline_native import (
    embedding_interlude_program,
    walk_workspace_widths,
)
from symmetrix.mh1_pipeline_walk import (
    Mh1WalkPreparation,
    node_program_pack,
    packed_node_program_parameters,
    packed_readout_parameters,
    walk_forward,
)

TEST_DIRECTORY = Path(__file__).resolve().parent

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])

# (label, block_size, num_nodes) for `_mh1_sparse_multiblock_graph`:
# edge_count = 2 * block_size + 37, so the second and third fixtures span
# more than one 1024-edge walk block.
#
# The last block of labels covers the counts below the 256-node qualification
# scale, including a non-multiple of 64 (`nodes-100`) and a dense graph
# (`dense-8`: 2085 edges over 8 receivers, ~261 edges per node). Those counts
# used to abort inside the Python walk's Ruling-40 probe because the M4
# fixture emitted SOURCE indices 17..227 for graphs with fewer nodes, and the
# per-node activation of the dense graph overflowed `expf` in the fast-math
# host artifact (both fixed at their owners, M5 Task 9 item C). The fixtures
# keep the gate honest at every count.
FIXTURES = (
    ("small", 64, 256),
    ("multiblock", 1024, 256),
    ("scale-512", 1024, 512),
    ("nodes-8", 1024, 8),
    ("nodes-64", 1024, 64),
    ("nodes-96", 1024, 96),
    ("nodes-100", 1024, 100),
    ("nodes-128", 1024, 128),
    ("nodes-192", 1024, 192),
)


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _native():
    import symmetrix

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    return symmetrix


def _backend():
    return str(_native()._backend_build_info()["backend"])


def _digest(values, dtype):
    return sha256(np.asarray(values, dtype=dtype).tobytes()).hexdigest()


def _bits(values):
    return np.ascontiguousarray(np.asarray(values)).view(np.uint32)


# The one-block layer-1 launch (`edge_block_size=0`) removes the 1024-edge
# stream the walk oracle still applies to the global edge array, so every
# receiver whose edges straddle a 1024 boundary is reassociated. The design's
# band is array scale: `|delta| <= 1e-6 * max|reference|` with `rtol=0` for
# messages/densities, and 1e-6 relative for the downstream layer outputs and
# energies. The relative form is ill-conditioned at a cancellation (an FP32
# element near zero has no meaningful relative denominator), so the array-scale
# term is also the absolute floor where the relative form is used. The
# fixtures' layers are compared with this contract; layer 0 and every `up`
# tensor keep their bitwise gates because their schedule is unchanged.
_BAND = 1e-6


def _assert_reassociated_band(actual, expected, label, *, rtol=0.0):
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    expected = np.asarray(expected, dtype=np.float64).reshape(-1)
    assert (
        actual.shape == expected.shape
    ), f"{label}: {actual.shape} != {expected.shape}"
    scale = float(np.max(np.abs(expected), initial=0.0))
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=rtol,
        atol=_BAND * scale,
        err_msg=f"{label} outside the {_BAND:g} array-scale band",
    )


def _embedding_program(data, *, precision="float32"):
    """The production `e` interlude table (`mh1_pipeline_native`)."""

    return embedding_interlude_program(data, precision=precision)


def _fill_parameters(workspace, data, *, precision="float32"):
    dtype = np.float64 if precision == "float64" else np.float32
    readout_pack, readout_parameters = packed_readout_parameters(
        data, precision=precision
    )
    for layer in (0, 1):
        artifact_linear, artifact_product = packed_node_program_parameters(
            data, layer, precision=precision
        )
        pack = node_program_pack(data, layer)
        for name in ("linear_up", "linear_res", "skip", "linear_1", "linear_2"):
            entry = pack["linears"][name]
            start = int(entry["weight_offset"])
            end = start + int(entry["parameter_count"])
            workspace.set_parameter(
                f"layer_{layer}.{name}",
                np.ascontiguousarray(artifact_linear[start:end], dtype=dtype),
            )
        entry = pack["product_linear"]
        start = int(entry["weight_offset"])
        end = start + int(entry["parameter_count"])
        workspace.set_parameter(
            f"layer_{layer}.product_linear",
            np.ascontiguousarray(artifact_linear[start:end], dtype=dtype),
        )
        assert end == int(pack["normalization_offset"])
        workspace.set_parameter(
            f"layer_{layer}.normalization_alpha_beta",
            np.ascontiguousarray(
                artifact_linear[int(pack["normalization_offset"]) :],
                dtype=dtype,
            ),
        )
        workspace.set_parameter(
            f"layer_{layer}.folded_correlation_coefficients",
            np.ascontiguousarray(artifact_product, dtype=dtype),
        )
        workspace.set_parameter(
            f"layer_{layer}.product_tree_weights",
            np.ascontiguousarray(pack["product_weights"], dtype=dtype),
        )
        workspace.set_parameter(
            f"layer_{layer}.readout",
            np.ascontiguousarray(readout_parameters[layer], dtype=dtype),
        )
    return readout_pack


def _expected_order():
    manifest = json.loads(_native()._mh1_pipeline_sequence())
    return list(manifest["executed_stages"]), list(manifest["superseded_stages"])


def _build_walk_case(tmp_path_factory):
    """One qualified model, one prepared host bundle, one loaded evaluator.

    A plain builder rather than fixture-only state: each consuming module owns
    its own module-scoped fixture (and therefore finalizer), so an imported
    fixture definition can never schedule the evaluator's teardown against a
    module node the running session did not collect.
    """

    if _backend() != "cpu":
        pytest.skip("the forward composition requires the host (CPU) backend")
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-forward")
    model_path = directory / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)

    native = _native()
    evaluator = native.MACENonlinearKokkosFloat(str(model_path))
    prepared = prepare_mh1_stage_set(
        data,
        target="host",
        cache_root=str(cache_root),
        evaluator=evaluator,
    )
    assert evaluator.mh1_pipeline_bundle_ready
    records = {stage: dict(record) for stage, record in prepared["stages"].items()}
    layouts = {
        layer: interaction_layouts(_radial_render_payload(data, layer)["interaction"])
        for layer in (0, 1)
    }
    return {
        "data": data,
        "model_path": model_path,
        "evaluator": evaluator,
        "records": records,
        "layouts": layouts,
        "preparation": Mh1WalkPreparation(data),
        "contract": make_execution_mh1_v4_contract(data),
        "bundle": prepared["bundle"],
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
    }


@pytest.fixture(scope="module")
def walk_case(tmp_path_factory):
    """The module's own walk case; teardown drops the evaluator explicitly."""

    holder = _build_walk_case(tmp_path_factory)
    evaluator = holder["evaluator"]
    yield holder
    holder.clear()
    del evaluator


def _graph(label, block_size, num_nodes):
    from test_mh1 import _mh1_sparse_multiblock_graph

    (
        count,
        _node_types,
        num_neigh,
        sources,
        _neigh_types,
        xyz,
        radius,
    ) = _mh1_sparse_multiblock_graph(block_size, num_nodes)
    edges = sources.size
    # Both species in play, so the compacted pair-spline vocabulary and the
    # species map are exercised rather than an all-one-type graph. The edge
    # species IS the source node's own element: the MH-1 graph contract ties
    # them, and the factored layer-0 route folds the per-source-species
    # `h0_up` rows into Q by that element, so an edge whose declared species
    # disagrees with its source node is not a valid model graph.
    node_types = (np.arange(count, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = np.asarray(node_types, dtype=np.int32)[np.asarray(sources)]
    return {
        "label": label,
        "num_nodes": count,
        "num_edges": edges,
        "node_types": node_types,
        "neigh_types": neigh_types,
        "num_neigh": np.asarray(num_neigh, dtype=np.int32),
        "sources": np.asarray(sources, dtype=np.int32),
        "radius": np.asarray(radius, dtype=np.float64),
        "xyz": np.asarray(xyz, dtype=np.float64),
    }


def _prepare_graph_state(walk_case, graph):
    """Run the evaluator's own spline preparation for this graph's species."""

    evaluator = walk_case["evaluator"]
    evaluator.set_streamed_edges("direct")
    evaluator._prepare_mh1_pair_splines(graph["node_types"], graph["neigh_types"])
    tables = evaluator.mh1_pair_spline_fixture_tables()
    for layer in (0, 1):
        assert tables["layers"][layer]["ready"]
    harmonics = np.asarray(
        evaluator._compute_mh1_pipeline_harmonics(graph["xyz"]),
        dtype=np.float32,
    )
    global_types = [int(value) for value in tables["global_types"]]
    graph_state = {
        "nodes": graph["num_nodes"],
        "edges": graph["num_edges"],
        "num_neigh": graph["num_neigh"],
        "sources": graph["sources"],
        "node_types": graph["node_types"],
        "neigh_types": graph["neigh_types"],
        "radius": graph["radius"],
        "harmonics": harmonics,
        "harmonics_extent": harmonics.shape,
        "tables": {},
        "global_types": global_types,
    }
    for layer in (0, 1):
        table = dict(tables["layers"][layer])
        table["_coefficients"] = np.asarray(table["coefficients"], dtype=np.float32)
        graph_state["tables"][layer] = table
    return graph_state


def _widths(preparation):
    """The production workspace widths (`mh1_pipeline_native`)."""

    return walk_workspace_widths(preparation)


def _fill_h0_tables(workspace, preparation, model_data, *, precision="float32"):
    """Fill the model-static layer-0 per-element tables once (M2.1)."""

    dtype = np.float64 if precision == "float64" else np.float32
    reduced = preparation.reduced_arrays
    indices = np.ascontiguousarray(
        np.asarray(model_data["model_indices"]), dtype=np.int32
    )
    rows = int(indices.size)

    def _rows(name):
        values = np.ascontiguousarray(np.asarray(reduced[name]), dtype=dtype)
        return values.reshape(rows, values.size // rows)

    workspace.set_h0_tables(
        _rows("h0_up"), _rows("h0_skip"), _rows("h0_residual"), indices
    )


def _fill_h1_tables(workspace, preparation, model_data, *, precision="float32"):
    """Fill the composed H1_bias and atomic-energy shift once (M2.2).

    The direct `_execute_mh1_pipeline_forward` route takes a caller-owned
    workspace, so the test helper mirrors `Mh1NativePipeline._ensure_workspace`
    exactly: the reduced model's per-species rows, with the GEMM-bound H1_bias
    in the pipeline precision and the FP64 tail's energy shift kept FP64.
    """

    dtype = np.float64 if precision == "float64" else np.float32
    reduced = preparation.reduced_arrays
    rows = len(model_data["model_indices"])
    h1_bias = np.ascontiguousarray(np.asarray(reduced["H1_bias"]), dtype=dtype)
    workspace.set_h1_tables(
        h1_bias.reshape(rows, h1_bias.size // rows),
        np.ascontiguousarray(
            np.asarray(reduced["atomic_energy_shift"]), dtype=np.float64
        ).reshape(-1),
    )


def _make_workspace(walk_case, graph, *, precision="float32"):
    data = walk_case["data"]
    workspace = _native()._mh1_pipeline_workspace(
        walk_case["packet_extents"],
        _widths(walk_case["preparation"]),
        graph["num_nodes"],
        graph["num_edges"],
        precision,
    )
    workspace.set_read_only_tables(
        np.linspace(1.0, 2.0, 8),
        np.asarray(data["atomic_energies"]["values"], dtype=np.float64),
        float(data["r_cut"]),
        float(data["scale_shift"]["scale"]["values"][0]),
        float(data["scale_shift"]["shift"]["values"][0]),
    )
    _fill_parameters(workspace, data, precision=precision)
    _fill_h0_tables(workspace, walk_case["preparation"], data, precision=precision)
    _fill_h1_tables(workspace, walk_case["preparation"], data, precision=precision)
    return workspace


def _ensure_workspace(workspace, walk_case, graph):
    """Declare the graph before the sequence (growth-only sizing)."""

    workspace.ensure(
        walk_case["packet_extents"],
        _widths(walk_case["preparation"]),
        graph["num_nodes"],
        graph["num_edges"],
    )


def _tables_for(walk_case, graph_state, *, precision="float32"):
    dtype = np.float64 if precision == "float64" else np.float32
    tables = []
    for layer in (0, 1):
        artifact = graph_state["tables"][layer]
        tables.append(
            {
                "coefficients": np.asarray(artifact["_coefficients"], dtype=dtype),
                "edge_types": int(artifact["edge_types"]),
                "intervals": int(artifact["intervals"]),
                "functions": int(artifact["functions"]),
                "h": float(artifact["h"]),
                "x0": float(artifact["x0"]),
                "global_types": np.asarray(graph_state["global_types"], dtype=np.int32),
                "output_mask": np.asarray(
                    walk_case["preparation"].layers[layer]["mask_ir_mul"],
                    dtype=dtype,
                ),
            }
        )
    return tables


def _run_native(walk_case, graph, workspace=None):
    """One composition call, on a fresh workspace or a caller's reused one."""

    graph_state = _prepare_graph_state(walk_case, graph)
    tables = _tables_for(walk_case, graph_state)
    if workspace is None:
        workspace = _make_workspace(walk_case, graph)
    else:
        _ensure_workspace(workspace, walk_case, graph)

    program = _embedding_program(walk_case["data"])
    report = walk_case["evaluator"]._execute_mh1_pipeline_forward(
        workspace,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        graph_state["harmonics"].reshape(graph["num_edges"], -1),
        program["model_indices"],
        program["instructions"],
        program["path_weights"],
        program["weights"],
        program["output_mask"],
        tables,
    )

    payload = workspace.payload
    observed = {
        "energies": np.array(payload.node_energies, copy=True),
        "node_embeddings": np.array(payload.node_embeddings, copy=True),
        "layers": [],
    }
    for layer in (0, 1):
        record = payload.layer(layer)
        scratch = workspace.layer_scratch(layer)
        observed["layers"].append(
            {
                "messages": np.array(record.messages, copy=True),
                "up": np.array(scratch["up"], copy=True),
                "densities": np.array(record.densities, copy=True),
                "pre_gate": np.array(scratch["pre_gate"], copy=True),
                "interaction_output": np.array(
                    scratch["interaction_output"], copy=True
                ),
                "node_program": np.array(record.node_program, copy=True),
            }
        )
    return observed, report


def _run_both(walk_case, graph, workspace=None):
    graph_state = _prepare_graph_state(walk_case, graph)
    reference = walk_forward(
        graph_state,
        walk_case["data"],
        walk_case["records"],
        walk_case["layouts"],
        preparation=walk_case["preparation"],
    )
    observed, report = _run_native(walk_case, graph, workspace)
    return reference, observed, report


@pytest.fixture(scope="module", params=FIXTURES, ids=[item[0] for item in FIXTURES])
def forward_case(request, walk_case):
    graph = _graph(*request.param)
    reference, observed, report = _run_both(walk_case, graph)
    return {
        "label": request.param[0],
        "graph": graph,
        "reference": reference,
        "observed": observed,
        "report": report,
        # The walk's own `e` interlude output (the walk memoizes it).
        "embedding": walk_case["preparation"].embedding(graph["node_types"]),
    }


def test_forward_energies_match_the_walk(forward_case):
    """The load-bearing gate: final energies under the reassociation band.

    Layer 0 keeps the walk's 1024-edge stream and is bitwise elsewhere in this
    module; the one-block layer 1 reassociates every straddling receiver, so
    the final energies are compared at the design's 1e-6 downstream band
    (relative, with the array-scale floor for near-zero elements).
    """

    reference = np.asarray(forward_case["reference"]["energies"], dtype=np.float64)
    observed = np.asarray(forward_case["observed"]["energies"], dtype=np.float64)
    assert observed.shape == reference.shape
    _assert_reassociated_band(
        observed,
        reference,
        f"{forward_case['label']}: forward energies",
        rtol=_BAND,
    )
    label = forward_case["label"]
    assert np.isfinite(observed).all(), f"{label}: non-finite energies"


def test_forward_density_fold_uses_reduced_native_scalars(walk_case, tmp_path):
    """The native plan packs beta/alpha, not the runtime's raw beta."""

    data = json.loads(json.dumps(walk_case["data"]))
    for layer, interaction in enumerate(data["interactions"]):
        interaction["alpha"] = 3.0 + layer
        interaction["beta"] = 0.75 + 0.25 * layer
    model_path = tmp_path / "nonzero-beta.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    case = dict(
        walk_case,
        data=data,
        model_path=model_path,
        preparation=Mh1WalkPreparation(data),
    )
    case["evaluator"] = _load_walk_bundle(case)
    graph = _graph("nonzero-beta", 1024, 512)
    graph["neigh_types"] = graph["node_types"][graph["sources"]]
    graph_state = _prepare_graph_state(case, graph)
    reference = walk_forward(
        graph_state,
        case["data"],
        case["records"],
        case["layouts"],
        preparation=case["preparation"],
    )
    case["evaluator"].set_streamed_edges("direct")
    case["evaluator"].compute_node_energies_forces(
        graph["num_nodes"],
        graph["node_types"],
        graph["num_neigh"],
        graph["sources"],
        graph["neigh_types"],
        graph["xyz"].reshape(-1),
        graph["radius"],
    )
    assert case["evaluator"].mh1_last_evaluation_ran_walk
    expected = np.asarray(reference["energies"], dtype=np.float64)
    actual = np.asarray(case["evaluator"].node_energies, dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_forward_layer_boundaries_hold_the_schedule_contract(forward_case):
    """Layer 0 stays bitwise; layer 1 holds the reassociation band.

    The one-block layer-1 launch reassociates every receiver that straddles a
    1024-edge walk block, so its messages, densities, and layer output are
    compared at the design band. The `up` interlude is the h artifact's own
    linear (it consumes no radial messages), so it stays bitwise on both
    layers, and layer 0, which keeps the walk's 1024-edge stream, stays
    bitwise: weakening it would hide an r0 regression.
    """

    reference = forward_case["reference"]
    observed = forward_case["observed"]
    expected_embedding = np.asarray(forward_case["embedding"], dtype=np.float32)
    assert np.array_equal(
        _bits(observed["node_embeddings"]), _bits(expected_embedding)
    ), f"{forward_case['label']}: e interlude output differs bitwise"
    for layer in (0, 1):
        state = reference["states"][layer]
        entry = observed["layers"][layer]
        for name in ("messages", "densities", "up"):
            expected = np.asarray(state[name], dtype=np.float32).reshape(-1)
            actual = np.asarray(entry[name], dtype=np.float32).reshape(-1)
            assert actual.shape == expected.shape, (
                f"{forward_case['label']} layer {layer} {name}: "
                f"{actual.shape} != {expected.shape}"
            )
            if layer == 0 or name == "up":
                assert np.array_equal(
                    _bits(actual), _bits(expected)
                ), f"{forward_case['label']} layer {layer} {name} differs bitwise"
            else:
                _assert_reassociated_band(
                    actual,
                    expected,
                    f"{forward_case['label']} layer {layer} {name}",
                )
        expected_output = np.asarray(
            reference["layer_outputs"][layer], dtype=np.float32
        ).reshape(-1)
        if layer == 0:
            assert np.array_equal(
                _bits(entry["node_program"]), _bits(expected_output)
            ), f"{forward_case['label']} layer {layer} layer output differs"
        else:
            _assert_reassociated_band(
                entry["node_program"],
                expected_output,
                f"{forward_case['label']} layer {layer} layer output",
                rtol=_BAND,
            )


def test_forward_h0_skip_seed_uses_the_product_lmajor_layout(walk_case):
    """Layer 0's table seed matches the emitted epilogue's slab addressing.

    The product epilogue reads ``skip_block`` at
    ``nodes * level_prefix + node * level_extent + index``. Its leading l=0
    slab is therefore packed at the reduced table's scalar-row width, not at
    the full layer-output width; every higher-level element must be zero.
    Everything through ``interaction_output`` is independent of that seed, so
    this smallest two-species graph isolates the seed at the first divergent
    intermediate (the layer output).
    """

    reference, observed, _report = _run_both(
        walk_case, _graph("h0-skip-layout", 1024, 8)
    )
    state = reference["states"][0]
    entry = observed["layers"][0]
    for name in (
        "messages",
        "densities",
        "up",
        "pre_gate",
        "interaction_output",
    ):
        expected = np.asarray(state[name], dtype=np.float32).reshape(-1)
        actual = np.asarray(entry[name], dtype=np.float32).reshape(-1)
        assert np.array_equal(
            _bits(actual), _bits(expected)
        ), f"layer 0 {name} diverged before the product epilogue"
    expected_output = np.asarray(
        reference["layer_outputs"][0], dtype=np.float32
    ).reshape(-1)
    actual_output = np.asarray(entry["node_program"], dtype=np.float32).reshape(-1)
    assert np.array_equal(
        _bits(actual_output), _bits(expected_output)
    ), "layer 0 output differs: the h0 skip seed used the wrong slab stride"


def test_forward_reports_the_sequence_v3_executed_order(forward_case):
    """The composition is reporting-compatible with the executor harness."""

    executed, superseded = _expected_order()
    report = forward_case["report"]
    assert report["order"] == executed
    assert report["superseded"] == superseded
    assert report["artifact_slots"] == 9
    assert report["interlude_slots"] == 1
    assert report["up_interludes"] == 1
    assert report["node_program_launches"] == 3
    assert report["up_validation_launches"] == 1
    assert report["readout_launches"] == 1
    graph = forward_case["graph"]
    expected_radial_launches = 2 if graph["num_edges"] else 0
    assert report["radial_block_launches"] == expected_radial_launches


def test_radial_forward_launches_one_block_per_receiver_on_layer_1(walk_case):
    """The production radial launch is one block per receiver on layer 1.

    Layer 0 and the factored r0 route keep the oracle's 1024-edge streamed
    blocks; layer 1 passes 0, which the stage resolves to ``num_edges``, so
    its receiver body runs one block spanning all of the receiver's edges.
    """

    _observed, report = _run_native(walk_case, _graph("edge-block", 1024, 64))
    assert report["radial_edge_block_size"] == [1024, 0]


def _assert_same_observation(left, right, label):
    assert np.array_equal(
        np.asarray(left["energies"]).view(np.uint64),
        np.asarray(right["energies"]).view(np.uint64),
    ), f"{label}: energies differ"
    assert np.array_equal(
        _bits(left["node_embeddings"]), _bits(right["node_embeddings"])
    ), f"{label}: e interlude output differs"
    for layer in (0, 1):
        for name in (
            "messages",
            "up",
            "densities",
            "node_program",
        ):
            assert np.array_equal(
                _bits(left["layers"][layer][name]),
                _bits(right["layers"][layer][name]),
            ), f"{label}: layer {layer} {name} differs"


def test_forward_reuses_one_workspace_without_stale_accumulators(walk_case):
    """Two evaluations on one workspace equal two fresh-workspace runs.

    The forward composition zeroes its accumulators per evaluation; a reused
    workspace that kept the previous block sums would differ from the fresh
    run (the first regression this cell pins). The second evaluation then
    swaps to a smaller graph inside the same capacities, so both the
    same-graph repeat and the growth-only `ensure` path are covered.
    """

    graph = _graph("multiblock", 1024, 256)
    workspace = _make_workspace(walk_case, graph)
    _, first, first_report = _run_both(walk_case, graph, workspace)
    _, second, second_report = _run_both(walk_case, graph, workspace)
    _, fresh, fresh_report = _run_both(walk_case, graph)
    assert first_report["node_program_launches"] == 3
    assert second_report["node_program_launches"] == 2
    assert first_report["up_validation_launches"] == 1
    assert second_report["up_validation_launches"] == 0
    assert first_report["linear_parameter_packs"] == 2
    assert second_report["linear_parameter_packs"] == 0
    assert fresh_report["node_program_launches"] == 3
    assert fresh_report["up_validation_launches"] == 1
    assert fresh_report["linear_parameter_packs"] == 2
    _assert_same_observation(second, fresh, "same-graph reuse")
    _assert_same_observation(first, fresh, "first evaluation")

    walk_case["evaluator"]._load_mh1_pipeline_bundle(
        walk_case["bundle"],
        walk_case["packet_extents"],
        walk_case["model_extents"],
    )
    _, reloaded, reloaded_report = _run_both(walk_case, graph, workspace)
    assert reloaded_report["node_program_launches"] == 3
    assert reloaded_report["up_validation_launches"] == 1
    assert reloaded_report["linear_parameter_packs"] == 2
    _assert_same_observation(reloaded, fresh, "bundle reload reuse")

    # A smaller graph inside the same capacities (one 1024-edge block).
    smaller = _graph("small", 64, 256)
    _, reused, reused_report = _run_both(walk_case, smaller, workspace)
    _, fresh_small, fresh_small_report = _run_both(walk_case, smaller)
    assert reused_report["node_program_launches"] == 2
    assert reused_report["up_validation_launches"] == 0
    assert reused_report["linear_parameter_packs"] == 0
    assert fresh_small_report["node_program_launches"] == 3
    assert fresh_small_report["up_validation_launches"] == 1
    assert fresh_small_report["linear_parameter_packs"] == 2
    _assert_same_observation(reused, fresh_small, "smaller-graph reuse")

    second_evaluator = type(walk_case["evaluator"])(str(walk_case["model_path"]))
    second_evaluator._load_mh1_pipeline_bundle(
        walk_case["bundle"],
        walk_case["packet_extents"],
        walk_case["model_extents"],
    )
    second_case = {**walk_case, "evaluator": second_evaluator}
    _, cross_evaluator, cross_report = _run_both(second_case, graph, workspace)
    assert cross_report["node_program_launches"] == 3
    assert cross_report["up_validation_launches"] == 1
    _assert_same_observation(cross_evaluator, fresh, "cross-evaluator reuse")

    larger = _graph("multiblock", 2048, 256)
    _, grown, grown_report = _run_both(second_case, larger, workspace)
    _, fresh_grown, fresh_grown_report = _run_both(walk_case, larger)
    assert grown_report["linear_parameter_packs"] == 0
    assert fresh_grown_report["linear_parameter_packs"] == 2
    _assert_same_observation(grown, fresh_grown, "larger-graph reuse")


def test_forward_rejects_an_embedding_of_the_wrong_width(walk_case):
    """The `e` interlude's output width must be layer 0's `layer_input`."""

    graph = _graph("multiblock", 1024, 256)
    workspace = _make_workspace(walk_case, graph)
    graph_state = _prepare_graph_state(walk_case, graph)
    tables = _tables_for(walk_case, graph_state)
    program = _embedding_program(walk_case["data"])
    with pytest.raises(ValueError, match="embedding output dimension"):
        walk_case["evaluator"]._execute_mh1_pipeline_forward(
            workspace,
            graph["node_types"],
            graph["num_neigh"],
            graph["neigh_types"],
            graph["sources"],
            graph["radius"],
            graph_state["harmonics"].reshape(graph["num_edges"], -1),
            program["model_indices"],
            program["instructions"],
            program["path_weights"],
            program["weights"],
            program["output_mask"][:-1],
            tables,
        )


def test_sparse_multiblock_fixture_keeps_senders_inside_the_graph():
    """The M4 fixture's sender vocabulary is a NODE index for every sized graph.

    Below 228 nodes the literal 17..227 stride vocabulary used to index past
    the graph, so the walk's radial artifacts gathered out of bounds and the
    Ruling-40 probe compared NaN against NaN (M5 Task 9 item C: 64 nodes gave
    NaN energies, 96/128 a mismatch). The fold is the identity on the
    qualified 256/512-node shapes, and the monolith's own ingestion check
    ("invalid edge index") is the reference the fixture must satisfy.
    """

    from test_mh1 import _mh1_sparse_multiblock_graph

    for num_nodes in (1, 2, 7, 8, 16, 48, 64, 96, 100, 128, 130, 192, 227, 256, 512):
        for block_size in (8, 64, 1024):
            (
                count,
                node_types,
                num_neigh,
                sources,
                neigh_types,
                xyz,
                radius,
            ) = _mh1_sparse_multiblock_graph(block_size, num_nodes)
            assert count == num_nodes
            assert sources.size == 2 * block_size + 37
            assert node_types.size == count
            assert neigh_types.size == sources.size
            assert xyz.size == 3 * sources.size
            assert radius.size == sources.size
            assert num_neigh.size == count
            assert int(num_neigh.sum()) == sources.size
            assert int(sources.min()) >= 0
            assert int(sources.max()) < count


def test_walk_refuses_out_of_graph_senders(walk_case):
    """An out-of-graph sender is a descriptive refusal, never an OOB gather.

    The monolith validates the graph at ingestion; the staged walk reads the
    graph arrays directly, so the same class has to be refused at the walk's
    entry (a silent gather surfaced as NaN energies before, M5 Task 9 item C).
    Comparison-only validation: no NaN/Inf probe (R-M5.3).
    """

    graph = _graph("nodes-64", 1024, 64)
    graph_state = _prepare_graph_state(walk_case, graph)
    graph_state["sources"] = np.asarray(graph_state["sources"], dtype=np.int32)
    bad = dict(graph_state)
    sources = np.array(graph_state["sources"], copy=True)
    sources[0] = graph_state["nodes"]
    bad["sources"] = sources
    with pytest.raises(ValueError, match="source indices"):
        walk_forward(
            bad,
            walk_case["data"],
            walk_case["records"],
            walk_case["layouts"],
            preparation=walk_case["preparation"],
        )
    negative = np.array(graph_state["sources"], copy=True)
    negative[-1] = -1
    bad["sources"] = negative
    with pytest.raises(ValueError, match="source indices"):
        walk_forward(
            bad,
            walk_case["data"],
            walk_case["records"],
            walk_case["layouts"],
            preparation=walk_case["preparation"],
        )


# The forward composition's fixed timing record (`mh1_pipeline_forward.hpp`).
# One name per stage seam, in the evaluator's own forward order; the reverse
# and staged suites read the same tuple so the vocabulary cannot drift.
FORWARD_STAGE_TIMING_NAMES = (
    "begin",
    "e",
    "h0_up_interlude",
    "h0_forward_probe",
    "r0_forward",
    "h0_forward",
    "h1_up_interlude",
    "h1_forward_probe",
    "r1_forward",
    "h1_forward",
    "readout",
    "energy_tail",
)


def _assert_stage_timing(timing, names, label, *, not_executed=()):
    """One enabled report: every fixed name, finite seconds, honest counts.

    A stage that did not run keeps ``count == 0`` and no time: an absent
    observation is never rendered as a zero duration that reads like a
    measurement.
    """

    assert isinstance(timing, dict), f"{label}: stage_timing is not a mapping"
    assert set(timing) == set(
        names
    ), f"{label}: reported stages {sorted(timing)} != {sorted(names)}"
    for name in names:
        entry = timing[name]
        assert set(entry) == {
            "count",
            "last_seconds",
            "cumulative_seconds",
        }, f"{label}: {name} entries are {sorted(entry)}"
        count = int(entry["count"])
        last = float(entry["last_seconds"])
        cumulative = float(entry["cumulative_seconds"])
        assert math.isfinite(last), f"{label}: {name} last is not finite"
        assert math.isfinite(cumulative), f"{label}: {name} cumulative is not finite"
        if name in not_executed:
            assert count == 0, f"{label}: {name} ran but should be memoized"
            assert (
                last == 0.0 and cumulative == 0.0
            ), f"{label}: {name} did not run but reports a duration"
        else:
            assert count >= 1, f"{label}: {name} never recorded"
            assert (
                0.0 <= last <= cumulative
            ), f"{label}: {name} last {last} outside [0, {cumulative}]"


def _without_stage_timing(report):
    return {key: value for key, value in report.items() if key != "stage_timing"}


def test_stage_timing_construction_default_follows_the_environment(
    walk_case, monkeypatch
):
    """The constructor reads the env once; the setter overrides the instance."""

    native = _native()
    model_path = str(walk_case["model_path"])
    unset = native.MACENonlinearKokkosFloat(model_path)
    assert unset.mh1_stage_timing_enabled is False
    monkeypatch.setenv("SYMMETRIX_MH1_STAGE_TIMING", "1")
    requested = native.MACENonlinearKokkosFloat(model_path)
    assert requested.mh1_stage_timing_enabled is True
    requested.set_mh1_stage_timing_enabled(False)
    assert requested.mh1_stage_timing_enabled is False
    monkeypatch.setenv("SYMMETRIX_MH1_STAGE_TIMING", "0")
    disabled = native.MACENonlinearKokkosFloat(model_path)
    assert disabled.mh1_stage_timing_enabled is False


def test_forward_stage_timing_is_opt_in_and_bit_identical(walk_case):
    """The native timer is opt-in and changes nothing in the fast path."""

    evaluator = walk_case["evaluator"]
    assert evaluator.mh1_stage_timing_enabled is False
    graph = _graph("multiblock", 1024, 256)
    plain, plain_report = _run_native(walk_case, graph)
    assert plain_report["stage_timing"] is None
    evaluator.set_mh1_stage_timing_enabled(True)
    try:
        timed, timed_report = _run_native(walk_case, graph)
    finally:
        evaluator.set_mh1_stage_timing_enabled(False)
    _assert_same_observation(plain, timed, "stage timing")
    assert _without_stage_timing(plain_report) == _without_stage_timing(timed_report)
    _assert_stage_timing(
        timed_report["stage_timing"],
        FORWARD_STAGE_TIMING_NAMES,
        "forward",
        not_executed=("h0_up_interlude", "h0_forward_probe"),
    )


def test_forward_stage_timing_reports_no_probe_on_a_warm_evaluation(walk_case):
    """The memoized h probe is absent on a warm evaluation, not zero-timed."""

    evaluator = walk_case["evaluator"]
    graph = _graph("multiblock", 1024, 256)
    workspace = _make_workspace(walk_case, graph)
    evaluator.set_mh1_stage_timing_enabled(True)
    try:
        _, first_report = _run_native(walk_case, graph, workspace)
        _, second_report = _run_native(walk_case, graph, workspace)
    finally:
        evaluator.set_mh1_stage_timing_enabled(False)
    _assert_stage_timing(
        first_report["stage_timing"],
        FORWARD_STAGE_TIMING_NAMES,
        "forward first evaluation",
        not_executed=("h0_up_interlude", "h0_forward_probe"),
    )
    _assert_stage_timing(
        second_report["stage_timing"],
        FORWARD_STAGE_TIMING_NAMES,
        "forward warm evaluation",
        not_executed=(
            "h0_up_interlude",
            "h0_forward_probe",
            "h1_forward_probe",
        ),
    )
    assert first_report["up_validation_launches"] == 1
    assert second_report["up_validation_launches"] == 0


# --------------------------------------------------------------------------
# Device compaction (Task 2): the evaluator-owned count/scan/fill stream
# --------------------------------------------------------------------------
#
# One compact producer serves every geometry route. These cases drive it
# through the native walk (an evaluator with the host bundle loaded) and read
# the stream through the fixture-intermediates qualification projection, which
# is the only observation surface for the compact arrays.
#
# The candidate geometry is explicit: `_compute_prepared_factorized` hands the
# evaluator one displacement triple and one FP64 distance per candidate, so the
# cutoff boundary, interleaved active/inactive rows, zero-neighbor receivers,
# and the empty stream are all exact.

# Eight receivers, nine candidates: receiver 0 owns three, receiver 2 two,
# receiver 3 one, receiver 5 two, receiver 7 one, and receivers 1, 4, and 6 own
# none (a zero-neighbor receiver must publish an empty range).
CUTOFF_COUNTS = (3, 0, 2, 1, 0, 2, 0, 1)
CUTOFF_SOURCES = (1, 2, 3, 4, 5, 6, 7, 0, 1)
# Candidates interleave active and inactive rows; 1.0 is exactly the cutoff and
# equality is inactive (strict FP64 `r < cutoff`).
CUTOFF_FRACTIONS = (0.45, 1.0, 0.8, 1.6, 0.5, 2.0, 0.7, 0.9, 1.0)
CUTOFF_DIRECTIONS = np.array(
    (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, -1.0, 0.0),
        (1.0, 0.0, -1.0),
    )
)


def _load_walk_bundle(walk_case):
    """A fresh evaluator with the host bundle loaded and the walk selected."""

    from symmetrix.mh1_pipeline_topology import load_mh1_pipeline_bundle

    evaluator = _native().MACENonlinearKokkosFloat(str(walk_case["model_path"]))
    evaluator.set_streamed_edges("direct")
    load_mh1_pipeline_bundle(
        evaluator,
        walk_case["bundle"],
        walk_case["packet_extents"],
        walk_case["model_extents"],
    )
    evaluator.set_mh1_pipeline_walk("native")
    assert evaluator.mh1_pipeline_bundle_ready
    return evaluator


@pytest.fixture(scope="module")
def compact_evaluator(walk_case):
    if _backend() != "cpu":
        pytest.skip("the compact-walk stream is qualified on the host backend")
    evaluator = _load_walk_bundle(walk_case)
    yield evaluator
    del evaluator


def _unit_displacements(radii):
    radii = np.asarray(radii, dtype=np.float64)
    xyz = np.zeros((radii.size, 3), dtype=np.float64)
    for edge in range(radii.size):
        direction = CUTOFF_DIRECTIONS[edge % CUTOFF_DIRECTIONS.shape[0]]
        xyz[edge] = direction / np.linalg.norm(direction) * radii[edge]
    return xyz


def _cutoff_graph(
    walk_case,
    *,
    fractions=CUTOFF_FRACTIONS,
    counts=CUTOFF_COUNTS,
    sources=CUTOFF_SOURCES,
    node_types=None,
):
    cutoff = float(walk_case["data"]["r_cut"])
    sources = np.asarray(sources, dtype=np.int32)
    if node_types is None:
        node_types = (np.arange(len(counts), dtype=np.int32) % 2).astype(np.int32)
    node_types = np.asarray(node_types, dtype=np.int32)
    radii = np.asarray(fractions, dtype=np.float64) * cutoff
    xyz = _unit_displacements(radii)
    return {
        "label": "cutoff",
        "num_nodes": int(node_types.size),
        "num_edges": int(sources.size),
        "node_types": node_types,
        "neigh_types": node_types[sources],
        "num_neigh": np.asarray(counts, dtype=np.int32),
        "sources": sources,
        "radius": radii,
        "xyz": xyz.ravel(),
    }


def _walk_explicit(evaluator, graph):
    """One prepared-graph evaluation on explicit candidate geometry."""

    token = evaluator._prepare_factorized_graph(*_graph_inputs(graph))
    evaluator._compute_prepared_factorized(
        token,
        np.ascontiguousarray(graph["xyz"], dtype=np.float64),
        np.ascontiguousarray(graph["radius"], dtype=np.float64),
    )
    return token


def _graph_inputs(graph):
    return (
        graph["num_nodes"],
        graph["node_types"],
        graph["num_neigh"],
        graph["sources"],
        graph["neigh_types"],
    )


def _compact_projection(evaluator):
    return evaluator.mh1_pipeline_fixture_intermediates()


def test_spline_reuse_tracks_species_across_rebuilds(walk_case):
    """Changing the edge order preserves tables. Changing the species invalidates them."""

    reused = _load_walk_bundle(walk_case)
    mixed = np.arange(len(CUTOFF_COUNTS), dtype=np.int32) % 2
    for step, types in enumerate(
        (mixed, mixed, np.zeros_like(mixed), np.ones_like(mixed), mixed)
    ):
        graph = _cutoff_graph(
            walk_case, node_types=types, sources=np.roll(CUTOFF_SOURCES, step)
        )
        receivers = np.repeat(np.arange(types.size, dtype=np.int32), graph["num_neigh"])
        fresh = _load_walk_bundle(walk_case)
        outputs = []
        for evaluator in (reused, fresh):
            token = _walk_explicit(evaluator, graph)
            table = evaluator.mh1_pair_spline_fixture_tables()
            np.testing.assert_array_equal(table["global_types"], np.unique(types))
            directed = np.asarray(evaluator.node_forces).reshape(-1, 3)
            forces = evaluator._reduce_atom_forces(
                types.size, receivers, graph["sources"], token
            )
            virial = directed.T @ graph["xyz"].reshape(-1, 3)
            outputs.append(
                (np.array(evaluator.node_energies), np.array(forces), virial)
            )
        for actual, expected in zip(*outputs):
            np.testing.assert_array_equal(actual, expected)


def test_compact_graph_filters_cutoff_and_preserves_candidate_order(
    compact_evaluator, walk_case
):
    """Count/scan/fill publishes only strict-cutoff actives, in candidate order."""

    graph = _cutoff_graph(walk_case)
    _walk_explicit(compact_evaluator, graph)
    compact = _compact_projection(compact_evaluator)
    cutoff = float(walk_case["data"]["r_cut"])

    capacity = int(compact["compact_capacity"])
    active = int(compact["compact_active_edges"])
    assert capacity == graph["num_edges"]
    # Fractions below 1.0 are active, exactly 1.0 and above are not.
    assert active == 5
    # Per receiver: r0 sees edges 0 (0.45c) and 2 (0.8c); r2 sees edge 4
    # (0.5c); r5 sees edges 6 (0.7c) and 7 (0.9c); r3 and r7 hold only
    # candidates at or above the cutoff, and r1/r4/r6 hold none.
    assert np.asarray(compact["compact_active_counts"]).tolist() == [
        2,
        0,
        1,
        0,
        0,
        2,
        0,
        0,
    ]
    assert np.asarray(compact["compact_receiver_offsets"]).tolist() == [
        0,
        2,
        2,
        3,
        3,
        3,
        5,
        5,
        5,
    ]
    assert np.asarray(compact["compact_receiver_offsets"])[-1] == active
    assert np.asarray(compact["compact_sources"])[:active].tolist() == [
        1,
        3,
        5,
        7,
        0,
    ]
    assert np.asarray(compact["compact_candidate_of_edge"])[:active].tolist() == [
        0,
        2,
        4,
        6,
        7,
    ]
    np.testing.assert_allclose(
        np.asarray(compact["compact_radius"])[:active],
        np.asarray((0.45, 0.8, 0.5, 0.7, 0.9)) * cutoff,
        rtol=0.0,
        atol=1e-12,
    )
    vocabulary = [
        int(value)
        for value in compact_evaluator.mh1_pair_spline_fixture_tables()["global_types"]
    ]
    expected_species = [
        vocabulary.index(int(graph["node_types"][source])) for source in (1, 3, 5, 7, 0)
    ]
    assert np.asarray(compact["compact_neigh_types"])[:active].tolist() == (
        expected_species
    )
    assert np.asarray(compact["compact_node_types"]).tolist() == [
        vocabulary.index(int(value)) for value in graph["node_types"]
    ]
    # Unit directions are emitted for active edges only, from the FP64
    # displacement; the direction rows of inactive candidates are untouched.
    expected_unit = np.zeros((active, 3))
    for edge, candidate in enumerate((0, 2, 4, 6, 7)):
        direction = CUTOFF_DIRECTIONS[candidate % CUTOFF_DIRECTIONS.shape[0]]
        expected_unit[edge] = direction / np.linalg.norm(direction)
    np.testing.assert_allclose(
        np.asarray(compact["compact_unit_xyz"]).reshape(-1, 3)[:active],
        expected_unit,
        rtol=0.0,
        atol=5e-7,
    )
    # The compact stream is capacity-sized and the harmonic rows name the
    # compact edge, not the candidate.
    assert tuple(compact["compact_harmonics_extent"]) == (
        capacity,
        compact["num_lm"],
    )
    harmonics = np.asarray(compact["compact_harmonics"]).reshape(
        capacity, compact["num_lm"]
    )
    assert np.all(np.isfinite(harmonics[:active]))
    # Repeatability: the same geometry produces the same stream.
    _walk_explicit(compact_evaluator, graph)
    repeated = _compact_projection(compact_evaluator)
    assert np.array_equal(
        np.asarray(repeated["compact_receiver_offsets"]),
        np.asarray(compact["compact_receiver_offsets"]),
    )
    assert np.array_equal(
        np.asarray(repeated["compact_sources"])[:active],
        np.asarray(compact["compact_sources"])[:active],
    )
    assert np.array_equal(
        np.asarray(repeated["compact_harmonics"])[: active * compact["num_lm"]],
        np.asarray(compact["compact_harmonics"])[: active * compact["num_lm"]],
    )


def test_compact_graph_handles_an_empty_active_stream(compact_evaluator, walk_case):
    """An all-inactive candidate set is a valid, empty compact stream."""

    fractions = tuple(1.0 + 0.25 * (edge % 3) for edge in range(len(CUTOFF_SOURCES)))
    graph = _cutoff_graph(walk_case, fractions=fractions)
    _walk_explicit(compact_evaluator, graph)
    compact = _compact_projection(compact_evaluator)
    assert int(compact["compact_capacity"]) == graph["num_edges"]
    assert int(compact["compact_active_edges"]) == 0
    assert np.asarray(compact["compact_receiver_offsets"]).tolist() == [0] * 9
    assert np.asarray(compact["compact_active_counts"]).tolist() == [0] * 8


@pytest.mark.parametrize(
    ("label", "value"),
    (
        ("zero", 0.0),
        ("negative", -1.0),
        ("nan", float("nan")),
        ("infinite", float("inf")),
    ),
)
def test_compact_graph_rejects_invalid_inactive_geometry(
    compact_evaluator, walk_case, label, value
):
    """An inactive candidate's invalid radius is an error, not a discard."""

    fractions = list(CUTOFF_FRACTIONS)
    # Candidate 5 is inactive on its valid geometry (2.0 x cutoff).
    fractions[5] = value
    graph = _cutoff_graph(walk_case, fractions=tuple(fractions))
    with pytest.raises(ValueError, match="radius"):
        _walk_explicit(compact_evaluator, graph)


def test_compact_graph_rejects_invalid_inactive_topology(walk_case):
    """Invalid inactive sources/species are refused before the producer.

    The prepared-graph validation owns these descriptive errors (the source
    index and neighbor-type checks run on graph preparation), so an inactive
    candidate is never silently discarded: the evaluation never reaches the
    compact count/scan/fill. This does not claim direct producer coverage.
    """

    evaluator = _load_walk_bundle(walk_case)
    try:
        graph = _cutoff_graph(walk_case)
        sources = np.array(graph["sources"], copy=True)
        # Candidate 5 is inactive on every evaluation; its source is still
        # validated on new topology.
        sources[5] = graph["num_nodes"]
        graph["sources"] = sources
        with pytest.raises(
            (ValueError, IndexError), match="source index is out of range"
        ):
            _walk_explicit(evaluator, graph)

        graph = _cutoff_graph(walk_case)
        types = np.array(graph["neigh_types"], copy=True)
        types[5] = 7
        graph["neigh_types"] = types
        with pytest.raises(
            (ValueError, IndexError), match="neighbor type is inconsistent"
        ):
            _walk_explicit(evaluator, graph)
    finally:
        del evaluator


# ---------------------------------------------------------------------------
# M4.4 Task 5A: the explicit native factored layer-0 forward
# ---------------------------------------------------------------------------
#
# These tests drive the explicit route directly: a caller-owned FP64
# workspace, the Task-1 prepared l0 tables, and the dedicated binding. The
# legacy composition stays the independent oracle; the Python factored route
# is the independent oracle for the permuted/gapped active-set mapping.


@pytest.fixture(scope="module")
def factored_case(walk_case, tmp_path_factory):
    """One FP64 evaluator + FP64 host bundle for the explicit factored arm."""

    if _backend() != "cpu":
        pytest.skip("the explicit factored forward is qualified on host/FP64")
    native = _native()
    if not hasattr(native, "MACENonlinearKokkos"):
        pytest.skip("the FP64 evaluator is unavailable in this extension")
    evaluator = native.MACENonlinearKokkos(str(walk_case["model_path"]))
    cache_root = tmp_path_factory.mktemp("mh1-factored-64-cache")
    cache_root.chmod(0o700)
    prepared = prepare_mh1_stage_set(
        walk_case["data"],
        target="host",
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float64",
    )
    assert evaluator.mh1_pipeline_bundle_ready
    holder = {
        "walk": walk_case,
        "evaluator": evaluator,
        "records": {
            stage: dict(record) for stage, record in prepared["stages"].items()
        },
        "bundle": prepared["bundle"],
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
    }
    yield holder
    holder.clear()
    del evaluator


def _prepare_graph_state_precision(evaluator, graph, precision):
    """Production spline tables at the requested pipeline precision."""

    dtype = np.float64 if precision == "float64" else np.float32
    evaluator.set_streamed_edges("direct")
    evaluator._prepare_mh1_pair_splines(graph["node_types"], graph["neigh_types"])
    tables = evaluator.mh1_pair_spline_fixture_tables()
    harmonics = np.asarray(
        evaluator._compute_mh1_pipeline_harmonics(graph["xyz"]), dtype=np.float32
    )
    graph_state = {
        "nodes": graph["num_nodes"],
        "edges": graph["num_edges"],
        "num_neigh": graph["num_neigh"],
        "sources": graph["sources"],
        "node_types": graph["node_types"],
        "neigh_types": graph["neigh_types"],
        "radius": graph["radius"],
        "harmonics": harmonics,
        "harmonics_extent": harmonics.shape,
        "tables": {},
        "global_types": [int(value) for value in tables["global_types"]],
    }
    for layer in (0, 1):
        entry = dict(tables["layers"][layer])
        entry["_coefficients"] = np.asarray(entry["coefficients"], dtype=dtype)
        graph_state["tables"][layer] = entry
    return graph_state, harmonics.astype(dtype)


def _observe(workspace, graph, widths):
    """The width-neutral observation surface (the FP64 carrier has no payload).

    The carrier's buffers are capacity-sized (grow-only), so an observation is
    the prefix this graph's extents name: the active-node rows, never the
    leftover rows of a previous, larger graph.
    """

    nodes = int(graph["num_nodes"])
    observed = {
        "energies": np.array(
            workspace.reduction_buffers()["node_energies"][:nodes], copy=True
        ),
        "layers": [],
    }
    for layer in (0, 1):
        scratch = workspace.layer_scratch(layer)
        width = widths[layer]
        observed["layers"].append(
            {
                "densities": np.array(scratch["densities"][:nodes], copy=True),
                "pre_gate": np.array(
                    scratch["pre_gate"][: nodes * int(width["pre_gate"])],
                    copy=True,
                ),
                "interaction_output": np.array(
                    scratch["interaction_output"][
                        : nodes * int(width["interaction_output"])
                    ],
                    copy=True,
                ),
                "node_program": np.array(
                    scratch["node_program"][: nodes * int(width["layer_output"])],
                    copy=True,
                ),
            }
        )
    return observed


def _execute_precision(
    evaluator,
    walk,
    graph,
    *,
    precision,
    prepared_l0=None,
    factored=False,
    workspace=None,
    harmonics=None,
):
    dtype = np.float64 if precision == "float64" else np.float32
    graph_state, computed_harmonics = _prepare_graph_state_precision(
        evaluator, graph, precision
    )
    if harmonics is None:
        harmonics = computed_harmonics
    else:
        # A device build cannot compute the caller's harmonic table through the
        # host-only qualification seam; the caller supplies the exact input
        # both routes consume.
        harmonics = np.ascontiguousarray(harmonics, dtype=dtype)
    tables = _tables_for(walk, graph_state, precision=precision)
    if workspace is None:
        workspace = _make_workspace(walk, graph, precision=precision)
    else:
        _ensure_workspace(workspace, walk, graph)
    program = _embedding_program(walk["data"], precision=precision)
    common = (
        workspace,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        harmonics.reshape(graph["num_edges"], -1),
        program["model_indices"],
        program["instructions"],
        program["path_weights"],
        program["weights"],
        program["output_mask"],
        tables,
    )
    if factored:
        report = evaluator._execute_mh1_pipeline_forward_factored(*common, prepared_l0)
    else:
        report = evaluator._execute_mh1_pipeline_forward(*common)
    del dtype
    return _observe(workspace, graph, _widths(walk["preparation"])), report, workspace


def _active_model_indices(walk, graph):
    """Map graph-local species rows through the exported model-element table."""

    model_indices = np.asarray(walk["data"]["model_indices"], dtype=np.int32)
    local_types = np.concatenate(
        [np.asarray(graph["node_types"]), np.asarray(graph["neigh_types"])]
    )
    return sorted({int(model_indices[value]) for value in local_types})


def _prepared_l0(walk, graph, active=None):
    data = walk["data"]
    if active is None:
        active = _active_model_indices(walk, graph)
    return _native()._mh1_prepare_l0_tables(
        json.dumps(data, separators=(",", ":")), list(active)
    )


def _isolate_receiver(graph, receiver):
    counts = np.asarray(graph["num_neigh"], dtype=np.int32).copy()
    keep = np.ones(int(graph["num_edges"]), dtype=bool)
    start = 0
    for index, count in enumerate(np.asarray(graph["num_neigh"], dtype=np.int64)):
        if index == receiver:
            keep[start : start + count] = False
        start += int(count)
    counts[receiver] = 0
    out = dict(graph)
    out["num_neigh"] = counts
    out["sources"] = np.asarray(graph["sources"])[keep]
    out["neigh_types"] = np.asarray(graph["neigh_types"])[keep]
    out["radius"] = np.asarray(graph["radius"])[keep]
    out["xyz"] = np.asarray(graph["xyz"]).reshape(-1, 3)[keep].reshape(-1)
    out["num_edges"] = int(keep.sum())
    return out


def _assert_close(actual, expected, label, *, dtype):
    tolerance = 1.0e-8 if dtype == np.float64 else 2.0e-5
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        rtol=tolerance,
        atol=tolerance,
        err_msg=label,
    )


def _assert_factored_matches_legacy(actual, reference, *, dtype):
    _assert_close(
        actual["energies"], reference["energies"], "forward energy", dtype=dtype
    )
    for layer in (0, 1):
        for name in ("densities", "pre_gate", "interaction_output", "node_program"):
            _assert_close(
                actual["layers"][layer][name],
                reference["layers"][layer][name],
                f"layer {layer} {name}",
                dtype=dtype,
            )


def test_factored_native_forward_matches_legacy_and_launches_factored_symbols(
    factored_case,
):
    """Parity on density, retained seam, h0, and energy; factored-only launches."""

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    graph = _graph("factored-nodes-64", 1024, 64)
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]

    legacy, legacy_report, _ = _execute_precision(
        evaluator, walk, graph, precision="float64", factored=False
    )
    factored, report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["l0_fallback_reason"] == ""
    assert report["factored_r0_launches"] == 1
    assert report["factored_h0_launches"] == 1
    assert report["legacy_l0_r0_launches"] == 0
    assert report["legacy_l0_h0_launches"] == 0
    assert report["projection_gemms"] == int(prepared_l0["Q"].__len__())
    assert legacy_report["l0_route"] == "legacy"
    _assert_factored_matches_legacy(factored, legacy, dtype=np.float64)


@pytest.mark.parametrize("label", ["t1", "isolated"])
def test_factored_native_forward_t1_and_isolated_receivers(factored_case, label):
    """T=1 and an isolated receiver must compute, never skip or read stale rows."""

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    graph = _graph(f"factored-{label}", 1024, 64)
    if label == "t1":
        graph = dict(graph)
        graph["node_types"] = np.zeros_like(graph["node_types"])
        graph["neigh_types"] = np.zeros_like(graph["neigh_types"])
    else:
        receiver = int(np.argmax(np.asarray(graph["num_neigh"])))
        graph = _isolate_receiver(graph, receiver)
        assert int(graph["num_neigh"][receiver]) == 0
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    if label == "t1":
        assert int(prepared_l0["T"]) == 1

    legacy, _, _ = _execute_precision(
        evaluator, walk, graph, precision="float64", factored=False
    )
    factored, report, workspace = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    _assert_factored_matches_legacy(factored, legacy, dtype=np.float64)
    scratch = workspace.factored_scratch()
    assert scratch["available"]
    phi0 = scratch["phi0"]
    assert np.all(np.isfinite(phi0))
    assert int(scratch["phi0_capacity_nodes"]) >= int(graph["num_nodes"])


def test_factored_native_forward_uses_model_index_compact_rows(factored_case):
    """A gapped active set and permuted export must select model-index rows."""

    from symmetrix.mh1_pipeline_walk import (
        launch_l0_radial_forward,
        prepare_l0_radial_forward,
    )
    from test_mh1_radial_stage_parity import _factored_case

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    data = walk["data"]
    oracle_prepared, oracle_graph, oracle_harmonics = _factored_case(
        data, [0, 1], precision="float64"
    )
    assert oracle_prepared["available"]
    one = np.ones_like(np.asarray(oracle_graph["node_types"], dtype=np.int32))
    oracle_graph["node_types"] = one
    oracle_graph["neigh_types"] = np.ones_like(
        np.asarray(oracle_graph["neigh_types"], dtype=np.int32)
    )
    # The synthetic oracle graph names its topology as per-receiver edge lists;
    # the composition's spline preparation reads the CSR form, so derive it
    # from the very same edges (the oracle keeps its own numerical route).
    oracle_graph["num_neigh"] = np.asarray(
        [len(edges) for edges in oracle_graph["edges_of_receiver"]],
        dtype=np.int32,
    )
    oracle_graph["sources"] = np.asarray(oracle_graph["neigh_indices"], dtype=np.int32)
    # The Python route's graph carries its own random harmonics; the native
    # composition computes the evaluator's harmonics from the same geometry,
    # so the oracle must be fed that exact table for a meaningful comparison.
    _, oracle_harmonics = _prepare_graph_state_precision(
        evaluator, oracle_graph, "float64"
    )
    # The prepared launcher binds its node/neigh-type pointers when it is
    # prepared; the single-species rewrite above happens afterwards, so the
    # oracle must be re-prepared for the exact graph it is launched on.
    oracle_prepared = prepare_l0_radial_forward(
        data, oracle_graph, [0, 1], precision="float64"
    )
    assert oracle_prepared["available"], oracle_prepared["unavailable_reason"]
    ref_phi, ref_density = launch_l0_radial_forward(
        factored_case["records"]["r0_forward"],
        oracle_graph,
        oracle_harmonics.reshape(-1),
        oracle_prepared,
    )

    # The native graph has the same nodes/edges/geometry as the oracle. Local
    # row 0 names model element 1 through the permuted export installed below.
    native_graph = {
        "label": "gapped",
        "num_nodes": int(oracle_graph["num_nodes"]),
        "num_edges": int(oracle_graph["num_edges"]),
        "node_types": np.zeros(int(oracle_graph["num_nodes"]), dtype=np.int32),
        "neigh_types": np.zeros(int(oracle_graph["num_edges"]), dtype=np.int32),
        "num_neigh": np.asarray(
            [len(edges) for edges in oracle_graph["edges_of_receiver"]],
            dtype=np.int32,
        ),
        "sources": np.asarray(oracle_graph["neigh_indices"], dtype=np.int32),
        "radius": np.asarray(oracle_graph["radius"], dtype=np.float64),
        "xyz": np.asarray(oracle_graph["xyz"], dtype=np.float64),
    }
    workspace = _make_workspace(walk, native_graph, precision="float64")
    # A permuted exported species table with rows swapped is the same model:
    # element 1 must still select its own model-index basis row.
    indices = np.asarray(data["model_indices"], dtype=np.int32)
    rows = int(indices.size)
    reduced = walk["preparation"].reduced_arrays

    def rows_of(name):
        values = np.ascontiguousarray(reduced[name], dtype=np.float64)
        return values.reshape(rows, values.size // rows)

    order = np.arange(rows)[::-1].copy()
    permutation = indices[order]
    assert permutation.tolist() == [1, 0] or permutation.tolist() == list(
        reversed(indices.tolist())
    )
    workspace.set_h0_tables(
        np.ascontiguousarray(rows_of("h0_up")[order]),
        np.ascontiguousarray(rows_of("h0_skip")[order]),
        np.ascontiguousarray(rows_of("h0_residual")[order]),
        np.ascontiguousarray(permutation, dtype=np.int32),
    )
    prepared_l0 = _prepared_l0(walk, native_graph, active=[0, 1])
    observed, report, workspace = _execute_precision(
        evaluator,
        walk,
        native_graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        workspace=workspace,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    scratch = workspace.factored_scratch()
    nodes = int(native_graph["num_nodes"])
    stride = int(scratch["phi0_stride"])
    phi0 = np.asarray(scratch["phi0"], dtype=np.float64)[: nodes * stride]
    _assert_close(phi0, ref_phi, "gapped-active-set Phi0", dtype=np.float64)
    _assert_close(
        observed["layers"][0]["densities"][:nodes],
        np.asarray(ref_density, dtype=np.float64)[:nodes],
        "gapped-active-set density",
        dtype=np.float64,
    )


def test_factored_native_forward_absent_state_selects_named_legacy(
    factored_case,
):
    """An absent prepared set names the legacy route and computes identically."""

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    graph = _graph("factored-fallback", 1024, 64)
    legacy, _, _ = _execute_precision(
        evaluator, walk, graph, precision="float64", factored=False
    )
    fallback, report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=None,
        factored=True,
    )
    assert report["l0_route"] == "legacy"
    assert report["l0_fallback_reason"].startswith(
        "no prepared layer-0 table set was supplied"
    )
    assert report["factored_r0_launches"] == 0
    assert report["factored_h0_launches"] == 0
    assert report["legacy_l0_r0_launches"] >= 1
    assert report["legacy_l0_h0_launches"] == 1
    for key in ("energies",):
        np.testing.assert_array_equal(fallback[key], legacy[key])
    for layer in (0, 1):
        for name in ("densities", "pre_gate", "interaction_output", "node_program"):
            np.testing.assert_array_equal(
                fallback["layers"][layer][name],
                legacy["layers"][layer][name],
            )


def _factored_storage_state(scratch):
    """The allocation identity of every grow-only factored buffer."""

    return {
        name: (
            int(scratch[f"{name}_generation"]),
            int(scratch[f"{name}_address"]),
        )
        for name in (
            "phi0",
            "dphi0",
            "node_compact_types",
            "neigh_compact_types",
        )
    }


def _assert_bitwise_legacy_fallback(actual, reference):
    """A named legacy fallback must reproduce the pure legacy layer bitwise."""

    np.testing.assert_array_equal(actual["energies"], reference["energies"])
    for layer in (0, 1):
        for name in ("densities", "pre_gate", "interaction_output", "node_program"):
            np.testing.assert_array_equal(
                actual["layers"][layer][name],
                reference["layers"][layer][name],
                err_msg=f"layer {layer} {name}",
            )


def test_factored_native_forward_reuses_grow_only_phi0(factored_case):
    """Phi0/dPhi0/types keep both capacity and allocation identity when reused."""

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    large = _graph("factored-large", 1024, 128)
    small = _graph("factored-small", 1024, 8)
    huge = _graph("factored-huge", 1024, 256)
    large_prepared = _prepared_l0(walk, large)
    small_prepared = _prepared_l0(walk, small)
    huge_prepared = _prepared_l0(walk, huge)
    assert (
        large_prepared["available"]
        and small_prepared["available"]
        and huge_prepared["available"]
    )

    _, large_report, workspace = _execute_precision(
        evaluator,
        walk,
        large,
        precision="float64",
        prepared_l0=large_prepared,
        factored=True,
    )
    assert large_report["l0_route"] == "factored"
    large_scratch = workspace.factored_scratch()
    large_capacity = int(large_scratch["phi0_capacity_nodes"])
    large_bytes = int(workspace.bytes)
    large_storage = _factored_storage_state(large_scratch)
    assert large_capacity >= int(large["num_nodes"])
    # The first factored preparation allocated each buffer exactly once; the
    # generation counter is not advanced by the preparation or the launches.
    for name, (generation, address) in large_storage.items():
        assert generation >= 1, (name, generation)
        assert address != 0, (name, address)

    legacy_small, _, _ = _execute_precision(
        evaluator, walk, small, precision="float64", factored=False
    )
    observed_small, report, workspace = _execute_precision(
        evaluator,
        walk,
        small,
        precision="float64",
        prepared_l0=small_prepared,
        factored=True,
        workspace=workspace,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    small_scratch = workspace.factored_scratch()
    assert int(small_scratch["phi0_capacity_nodes"]) == large_capacity
    assert int(workspace.bytes) == large_bytes
    # Larger -> smaller must not move or reallocate any grow-only buffer. A
    # capacity counter alone cannot prove this (a same-capacity realloc would
    # pass); the generation/address pair does, and it covers dPhi0 and the
    # compact-type scratch too.
    assert _factored_storage_state(small_scratch) == large_storage
    _assert_factored_matches_legacy(observed_small, legacy_small, dtype=np.float64)

    # A repeated same-size evaluation is steady state: still nothing allocates.
    observed_again, report, workspace = _execute_precision(
        evaluator,
        walk,
        small,
        precision="float64",
        prepared_l0=small_prepared,
        factored=True,
        workspace=workspace,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert _factored_storage_state(workspace.factored_scratch()) == large_storage
    assert int(workspace.bytes) == large_bytes
    _assert_factored_matches_legacy(observed_again, legacy_small, dtype=np.float64)
    np.testing.assert_array_equal(
        observed_again["energies"], observed_small["energies"]
    )

    # The counters are not vacuous: a graph past the node capacity reallocates
    # exactly the node-extent buffers once, while the edge-extent scratch (the
    # candidate count is unchanged) keeps its allocation.
    legacy_huge, _, _ = _execute_precision(
        evaluator, walk, huge, precision="float64", factored=False
    )
    observed_huge, report, workspace = _execute_precision(
        evaluator,
        walk,
        huge,
        precision="float64",
        prepared_l0=huge_prepared,
        factored=True,
        workspace=workspace,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    huge_scratch = workspace.factored_scratch()
    huge_storage = _factored_storage_state(huge_scratch)
    assert int(huge_scratch["phi0_capacity_nodes"]) >= int(huge["num_nodes"])
    assert int(huge_scratch["phi0_capacity_nodes"]) > large_capacity
    for name in ("phi0", "dphi0", "node_compact_types"):
        assert huge_storage[name][0] == large_storage[name][0] + 1, name
    assert (
        huge_storage["neigh_compact_types"][0]
        == large_storage["neigh_compact_types"][0]
    )
    _assert_factored_matches_legacy(observed_huge, legacy_huge, dtype=np.float64)


def _with_inactive_edges(graph, inactive, cutoff):
    """A copy of `graph` whose `inactive` candidate radii are past the cutoff."""

    radius = np.array(graph["radius"], dtype=np.float64, copy=True)
    radius[list(inactive)] = cutoff + 1.0
    out = dict(graph)
    out["radius"] = radius
    return out


def test_factored_compact_type_mapping_follows_the_compact_generation(
    factored_case,
):
    """The L0 compact-type mapping is derived once per compact stream.

    Two evaluations whose active-set builds publish the same stream consume
    the derived mapping; a same-size active set with different members
    invalidates it and the rebuilt mapping reproduces the legacy oracle.
    """

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    graph = _graph("factored-compact-generation", 1024, 64)
    num_neigh = np.asarray(graph["num_neigh"], dtype=np.int64)
    cutoff = float(walk["data"]["r_cut"])
    # Two inactive candidates in both graphs, but different members: the
    # active-set size is identical while the set (and the compact order)
    # changes.
    base = _with_inactive_edges(graph, (0, int(num_neigh[0])), cutoff)
    changed = _with_inactive_edges(graph, (1, int(num_neigh[0]) + 1), cutoff)
    prepared_l0 = _prepared_l0(walk, base)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]

    first, first_report, workspace = _execute_precision(
        evaluator,
        walk,
        base,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
    )
    assert first_report["l0_route"] == "factored", first_report["l0_fallback_reason"]
    scratch = workspace.factored_scratch()
    assert int(scratch["compact_type_builds"]) == 1
    assert int(scratch["compact_type_hits"]) == 0
    cached_generation = int(scratch["compact_type_generation"])
    assert cached_generation != 0
    cached_nodes = np.array(scratch["node_compact_types"], copy=True)
    cached_edges = np.array(scratch["neigh_compact_types"], copy=True)

    # The second evaluation rebuilds the compact stream from identical input:
    # the published stream is unchanged, so the mapping is consumed instead
    # of re-derived.
    second, second_report, _ = _execute_precision(
        evaluator,
        walk,
        base,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        workspace=workspace,
    )
    assert second_report["l0_route"] == "factored", second_report["l0_fallback_reason"]
    scratch = workspace.factored_scratch()
    assert int(scratch["compact_type_builds"]) == 1
    assert int(scratch["compact_type_hits"]) >= 1
    assert int(scratch["compact_type_generation"]) == cached_generation
    np.testing.assert_array_equal(scratch["node_compact_types"], cached_nodes)
    np.testing.assert_array_equal(scratch["neigh_compact_types"], cached_edges)
    np.testing.assert_array_equal(second["energies"], first["energies"])

    # A same-size active set with different members must invalidate, and the
    # rebuilt mapping must still match the independent legacy oracle.
    legacy, _, _ = _execute_precision(
        evaluator, walk, changed, precision="float64", factored=False
    )
    rebuilt, rebuilt_report, _ = _execute_precision(
        evaluator,
        walk,
        changed,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        workspace=workspace,
    )
    assert rebuilt_report["l0_route"] == "factored", rebuilt_report[
        "l0_fallback_reason"
    ]
    scratch = workspace.factored_scratch()
    assert int(scratch["compact_type_builds"]) == 2
    assert int(scratch["compact_type_generation"]) != cached_generation
    _assert_factored_matches_legacy(rebuilt, legacy, dtype=np.float64)


def _extend_candidates(graph, extra, cutoff, source=0):
    """Append `extra` inactive candidates to the last receiver."""

    num_neigh = np.asarray(graph["num_neigh"], dtype=np.int32).copy()
    num_neigh[-1] += extra
    species = int(np.asarray(graph["node_types"])[source])
    out = dict(graph)
    out["num_neigh"] = num_neigh
    out["sources"] = np.concatenate(
        [graph["sources"], np.full(extra, source, dtype=np.int32)]
    )
    out["neigh_types"] = np.concatenate(
        [graph["neigh_types"], np.full(extra, species, dtype=np.int32)]
    )
    out["radius"] = np.concatenate(
        [graph["radius"], np.full(extra, cutoff + 1.0, dtype=np.float64)]
    )
    out["xyz"] = np.concatenate([graph["xyz"], np.tile([1.0, 0.0, 0.0], extra)])
    out["num_edges"] = int(graph["num_edges"]) + extra
    return out


def test_factored_compact_type_mapping_invalidates_on_scratch_growth(
    factored_case,
):
    """A derived-array reallocation invalidates the key, not the row compare.

    The compact workspace is pre-grown past the factored scratch (a larger
    graph created the workspace, tables were first bound at a small graph).
    Evaluating a larger candidate list with the same active rows reallocates
    the derived arrays while the published rows are unchanged; the hit path
    must not consume the zero-filled buffers.
    """

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    # The constructor's workspace is large enough that a later growth of the
    # compact capacity is a no-op, isolating the scratch reallocation.
    large = _graph("scratch-growth-large", 8192, 256)
    small = _graph("scratch-growth-small", 1024, 64)
    cutoff = float(walk["data"]["r_cut"])
    medium = _extend_candidates(small, 1000, cutoff)
    assert int(medium["num_edges"]) <= int(large["num_edges"])
    assert int(small["num_edges"]) < int(medium["num_edges"])

    prepared_l0 = _prepared_l0(walk, small)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]

    # 1. The workspace is created at the large graph, so the compact capacity
    #    already covers the medium candidate count; tables first bind at the
    #    small graph and size the derived scratch to that extent.
    workspace = _make_workspace(walk, large, precision="float64")
    assert int(workspace.factored_scratch()["neigh_capacity"]) == 0
    first, first_report, _ = _execute_precision(
        evaluator,
        walk,
        small,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        workspace=workspace,
    )
    assert first_report["l0_route"] == "factored", first_report["l0_fallback_reason"]
    assert int(workspace.factored_scratch()["neigh_capacity"]) == int(
        small["num_edges"]
    )
    assert int(workspace.factored_scratch()["compact_type_builds"]) == 1

    # 2. The medium graph has the same active rows but a larger candidate
    #    extent: the compact stream is unchanged, while the derived arrays
    #    reallocate.
    legacy, _, _ = _execute_precision(
        evaluator, walk, medium, precision="float64", factored=False
    )
    grown, grown_report, _ = _execute_precision(
        evaluator,
        walk,
        medium,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        workspace=workspace,
    )
    assert grown_report["l0_route"] == "factored", grown_report["l0_fallback_reason"]
    scratch = workspace.factored_scratch()
    assert int(scratch["neigh_capacity"]) == int(medium["num_edges"])
    assert int(scratch["compact_type_builds"]) == 2
    _assert_factored_matches_legacy(grown, legacy, dtype=np.float64)
    np.testing.assert_array_equal(grown["energies"], first["energies"])


def test_factored_compact_type_mapping_invalidates_on_table_rebind(
    factored_case,
):
    """Table identity is part of the key: an identical rebind hits, a changed
    prepared table set re-derives on the unchanged compact stream."""

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    graph = _graph("factored-table-rebind", 1024, 64)
    active = _active_model_indices(walk, graph)
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]

    first, first_report, workspace = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
    )
    assert first_report["l0_route"] == "factored", first_report["l0_fallback_reason"]
    assert int(workspace.factored_scratch()["compact_type_builds"]) == 1

    # Re-publishing the identical h0 tables is not an invalidation.
    _fill_h0_tables(workspace, walk["preparation"], walk["data"], precision="float64")
    second, second_report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        workspace=workspace,
    )
    assert second_report["l0_route"] == "factored", second_report["l0_fallback_reason"]
    assert int(workspace.factored_scratch()["compact_type_builds"]) == 1

    # A rebind of a different prepared table set (the model-element map is
    # permuted; the compact stream is unchanged) must re-derive, not hit.
    cached_nodes = np.array(
        workspace.factored_scratch()["node_compact_types"], copy=True
    )
    cached_generation = int(workspace.factored_scratch()["compact_type_generation"])
    swapped = dict(prepared_l0)
    assert sorted(active) == [0, 1], active
    mapping = np.array(swapped["model_index_to_compact"], dtype=np.int32)
    assert mapping.size >= 2
    mapping[[0, 1]] = mapping[[1, 0]]
    swapped["model_index_to_compact"] = np.ascontiguousarray(mapping)
    third, third_report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=swapped,
        factored=True,
        workspace=workspace,
    )
    assert third_report["l0_route"] == "factored", third_report["l0_fallback_reason"]
    scratch = workspace.factored_scratch()
    assert int(scratch["compact_type_builds"]) == 2
    # The compact stream is identical, so the invalidation came from the table
    # side: the re-derived mapping names the same row generation and the
    # derived values changed.
    assert int(scratch["compact_type_generation"]) == cached_generation
    assert not np.array_equal(scratch["node_compact_types"], cached_nodes)
    np.testing.assert_array_equal(second["energies"], first["energies"])


@pytest.fixture(scope="module")
def legacy_only_factored_artifacts(factored_case, tmp_path_factory):
    """FP64 r0/h0 host artifacts with the optional factored entry removed.

    The declared descriptor entry (the legacy `_unfactored` symbol) is intact;
    only the secondary factored export is gone, which is exactly the
    legacy-only artifact the route must fall back for instead of throwing.
    """

    from symmetrix.mh1_pipeline_artifact import (
        mh1_stage_fingerprint,
        prepare_mh1_pipeline_stage_artifact,
    )
    from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage

    data = factored_case["walk"]["data"]
    cache_root = tmp_path_factory.mktemp("mh1-legacy-only-artifacts")
    records = {}
    for stage in ("r0_forward", "h0_forward"):
        fingerprint = mh1_stage_fingerprint(
            stage,
            variant="baseline",
            model_data=data,
            target="host",
            precision="float64",
        )
        source = render_mh1_pipeline_stage(
            data,
            stage,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            stage_fingerprint=fingerprint["digest"],
            target="host",
            precision="float64",
        )
        entry = f"symmetrix_mh1_{stage}"
        declaration = f'extern "C" void {entry}('
        assert source.count(declaration) == 1, (stage, source.count(declaration))
        source = source.replace(declaration, f'extern "C" void {entry}_disabled(')
        assert f'extern "C" void {entry}(' not in source
        records[stage] = prepare_mh1_pipeline_stage_artifact(
            data,
            stage,
            target="host",
            precision="float64",
            cache_root=str(cache_root),
            source_override=source,
        )
    return records


def _bundle_evaluator(
    factored_case, replacements, *, evaluator_class=None, model_path=None
):
    """A fresh evaluator over the frozen bundle with stage substitutions."""

    from symmetrix.mh1_pipeline_topology import (
        load_mh1_pipeline_bundle,
        mh1_pipeline_artifact_stages,
        mh1_pipeline_bundle_json,
    )

    merged = {stage: dict(record) for stage, record in factored_case["records"].items()}
    merged.update({stage: dict(record) for stage, record in replacements.items()})
    stages = []
    for stage in mh1_pipeline_artifact_stages():
        record = dict(merged[stage])
        record.setdefault(
            "artifact_sha256",
            record.get("so_sha256") or record.get("cubin_sha256"),
        )
        stages.append(record)
    bundle = mh1_pipeline_bundle_json(factored_case["packet_extents"], stages)
    factory = evaluator_class or _native().MACENonlinearKokkos
    path = model_path or factored_case["walk"]["model_path"]
    evaluator = factory(str(path))
    try:
        load_mh1_pipeline_bundle(
            evaluator,
            bundle,
            factored_case["packet_extents"],
            factored_case["model_extents"],
        )
        assert evaluator.mh1_pipeline_bundle_ready
    except BaseException:
        evaluator = None
        raise
    return evaluator


@pytest.mark.parametrize(
    ("missing", "reason"),
    [
        (
            "both",
            "factored l0 requires the radial forward artifact's factored entry",
        ),
        (
            "r0-only",
            (
                "factored l0 requires the node-program forward artifact's "
                "factored entry"
            ),
        ),
        (
            "h0-only",
            "factored l0 requires the radial forward artifact's factored entry",
        ),
    ],
)
def test_factored_native_forward_missing_secondary_entry_selects_named_legacy(
    factored_case, legacy_only_factored_artifacts, missing, reason
):
    """A legacy-only, r0-only, or h0-only artifact set computes on legacy."""

    walk = factored_case["walk"]
    graph = _graph("factored-entry-fallback", 1024, 64)
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    replacements = {
        "both": legacy_only_factored_artifacts,
        "r0-only": {"h0_forward": legacy_only_factored_artifacts["h0_forward"]},
        "h0-only": {"r0_forward": legacy_only_factored_artifacts["r0_forward"]},
    }[missing]
    evaluator = _bundle_evaluator(factored_case, replacements)
    try:
        legacy, _, _ = _execute_precision(
            evaluator, walk, graph, precision="float64", factored=False
        )
        fallback, report, _ = _execute_precision(
            evaluator,
            walk,
            graph,
            precision="float64",
            prepared_l0=prepared_l0,
            factored=True,
        )
    finally:
        del evaluator
    assert report["l0_route"] == "legacy"
    assert report["l0_fallback_reason"] == reason
    assert report["factored_r0_launches"] == 0
    assert report["factored_h0_launches"] == 0
    assert report["projection_gemms"] == 0
    assert report["legacy_l0_r0_launches"] >= 1
    assert report["legacy_l0_h0_launches"] == 1
    _assert_bitwise_legacy_fallback(fallback, legacy)


def test_factored_native_forward_source_species_mismatch_selects_named_legacy(
    factored_case,
):
    """An edge species that disagrees with its source node computes on legacy."""

    walk = factored_case["walk"]
    evaluator = factored_case["evaluator"]
    graph = dict(_graph("factored-species-mismatch", 1024, 64))
    nodes = np.asarray(graph["node_types"], dtype=np.int32)
    sources = np.asarray(graph["sources"], dtype=np.int32)
    neigh = np.asarray(graph["neigh_types"], dtype=np.int32).copy()
    edge = 0
    source_element = int(nodes[int(sources[edge])])
    assert int(neigh[edge]) == source_element
    declared = (source_element + 1) % 2
    neigh[edge] = declared
    graph["neigh_types"] = neigh
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]

    legacy, _, _ = _execute_precision(
        evaluator, walk, graph, precision="float64", factored=False
    )
    fallback, report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
    )
    assert report["l0_route"] == "legacy"
    expected = (
        f"factored l0 edge {edge} declares model element {declared} but its "
        f"source node {int(sources[edge])} names {source_element}"
    )
    assert report["l0_fallback_reason"] == expected
    assert report["factored_r0_launches"] == 0
    assert report["factored_h0_launches"] == 0
    assert report["projection_gemms"] == 0
    assert report["legacy_l0_r0_launches"] >= 1
    assert report["legacy_l0_h0_launches"] == 1
    _assert_bitwise_legacy_fallback(fallback, legacy)


def _permute_native_tree_species_rows(model_data, indices, permutation):
    """Keep declared tree rows aligned with a permuted species export."""

    from symmetrix.mh1_pipeline_projection import (
        native_tree_arrays_digest,
        native_tree_source_digest,
    )

    declaration = dict(model_data["native_tree_stage"])
    stages = dict(declaration["stages"])
    for layer, name in enumerate(("M0", "M1")):
        stage = dict(stages[name])
        weights = np.asarray(stage["weights"])
        if not declaration["species_agnostic"]:
            reordered = np.empty_like(weights)
            reordered[permutation] = weights[indices]
            stage["weights"] = reordered.tolist()
        stage["source_digest"] = native_tree_source_digest(model_data, layer)
        stage["arrays_digest"] = native_tree_arrays_digest(stage)
        stages[name] = stage
    declaration["stages"] = stages
    model_data["native_tree_stage"] = declaration
    return model_data


def test_factored_native_forward_nonidentity_model_indices_maps_active_set(
    factored_case, tmp_path
):
    """The active set maps graph-local rows through non-identity model indices.

    A permuted export moves model element 1 to local row 0. The graph names
    that local row, so preparation must select the model element it exports.
    """

    from symmetrix.mh1_pipeline_walk import (
        launch_l0_radial_forward,
        prepare_l0_radial_forward,
    )
    from test_mh1_radial_stage_parity import _factored_case

    walk = factored_case["walk"]
    data = walk["data"]
    indices = np.asarray(data["model_indices"], dtype=np.int32)
    assert indices.size >= 2
    # The export map must be non-identity for the two directions to differ; if
    # the model's own export is already permuted, keep it rather than
    # reversing it back to identity.
    if indices.tolist() == list(range(int(indices.size))):
        permutation = np.ascontiguousarray(indices[::-1].copy(), dtype=np.int32)
    else:
        permutation = np.ascontiguousarray(indices.copy(), dtype=np.int32)
    element = next(
        value
        for value in range(int(permutation.size))
        if int(permutation[value]) != value
    )
    assert int(permutation[element]) != element
    model_element = int(permutation[element])

    permuted_model = dict(data)
    permuted_model["model_indices"] = permutation.tolist()
    # Preserve each exported row's physical species under the new model-element
    # numbering. Changing only model_indices would be schema-inconsistent and
    # would leave the legacy evaluator's pair splines on the original element.
    old_numbers = np.asarray(data["model_atomic_numbers"], dtype=np.int32)
    new_numbers = np.empty_like(old_numbers)
    new_numbers[permutation] = old_numbers[indices]
    permuted_model["model_atomic_numbers"] = new_numbers.tolist()
    permuted_model = _permute_native_tree_species_rows(
        permuted_model, indices, permutation
    )
    model_path = tmp_path / "permuted.json"
    model_path.write_text(json.dumps(permuted_model, separators=(",", ":")))
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    permuted_evaluator = _native().MACENonlinearKokkos(str(model_path))
    prepared = prepare_mh1_stage_set(
        permuted_model,
        target="host",
        cache_root=str(cache_root),
        evaluator=permuted_evaluator,
        precision="float64",
    )
    assert permuted_evaluator.mh1_pipeline_bundle_ready
    permuted_walk = dict(walk)
    permuted_walk.update(
        data=permuted_model,
        model_path=model_path,
        evaluator=permuted_evaluator,
        preparation=Mh1WalkPreparation(permuted_model),
        records={stage: dict(record) for stage, record in prepared["stages"].items()},
        bundle=prepared["bundle"],
        packet_extents=prepared["packet_extents"],
        model_extents=prepared["model_extents"],
    )

    oracle_prepared, oracle_graph, oracle_harmonics = _factored_case(
        data, [model_element], precision="float64"
    )
    assert oracle_prepared["available"]
    # The oracle uses its single compact active id; the native graph names the
    # local export row, which maps to model_element through permutation.
    oracle_graph["node_types"] = np.zeros_like(
        np.asarray(oracle_graph["node_types"], dtype=np.int32)
    )
    oracle_graph["neigh_types"] = np.zeros_like(
        np.asarray(oracle_graph["neigh_types"], dtype=np.int32)
    )
    oracle_graph["num_neigh"] = np.asarray(
        [len(edges) for edges in oracle_graph["edges_of_receiver"]],
        dtype=np.int32,
    )
    oracle_graph["sources"] = np.asarray(oracle_graph["neigh_indices"], dtype=np.int32)
    _, oracle_harmonics = _prepare_graph_state_precision(
        permuted_evaluator, oracle_graph, "float64"
    )
    oracle_prepared = prepare_l0_radial_forward(
        data, oracle_graph, [model_element], precision="float64"
    )
    assert oracle_prepared["available"], oracle_prepared["unavailable_reason"]
    ref_phi, ref_density = launch_l0_radial_forward(
        factored_case["records"]["r0_forward"],
        oracle_graph,
        oracle_harmonics.reshape(-1),
        oracle_prepared,
    )

    native_graph = {
        "label": "nonidentity-single-model-element",
        "num_nodes": int(oracle_graph["num_nodes"]),
        "num_edges": int(oracle_graph["num_edges"]),
        "node_types": np.full(int(oracle_graph["num_nodes"]), element, dtype=np.int32),
        "neigh_types": np.full(int(oracle_graph["num_edges"]), element, dtype=np.int32),
        "num_neigh": np.asarray(
            [len(edges) for edges in oracle_graph["edges_of_receiver"]],
            dtype=np.int32,
        ),
        "sources": np.asarray(oracle_graph["neigh_indices"], dtype=np.int32),
        "radius": np.asarray(oracle_graph["radius"], dtype=np.float64),
        "xyz": np.asarray(oracle_graph["xyz"], dtype=np.float64),
    }
    prepared_l0 = _prepared_l0(permuted_walk, native_graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    assert list(prepared_l0["sorted_active_model_indices"]) == [model_element]
    assert int(prepared_l0["T"]) == 1

    workspace = _make_workspace(permuted_walk, native_graph, precision="float64")
    rows = int(indices.size)
    reduced = permuted_walk["preparation"].reduced_arrays

    def rows_of(name):
        values = np.ascontiguousarray(reduced[name], dtype=np.float64)
        return values.reshape(rows, values.size // rows)

    workspace.set_h0_tables(
        rows_of("h0_up"),
        rows_of("h0_skip"),
        rows_of("h0_residual"),
        permutation,
    )
    legacy, _, _ = _execute_precision(
        permuted_evaluator,
        permuted_walk,
        native_graph,
        precision="float64",
        factored=False,
        workspace=workspace,
    )
    observed, report, workspace = _execute_precision(
        permuted_evaluator,
        permuted_walk,
        native_graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        workspace=workspace,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    scratch = workspace.factored_scratch()
    nodes = int(native_graph["num_nodes"])
    stride = int(scratch["phi0_stride"])
    phi0 = np.asarray(scratch["phi0"], dtype=np.float64)[: nodes * stride]
    _assert_close(phi0, ref_phi, "non-identity active-set Phi0", dtype=np.float64)
    _assert_close(
        observed["layers"][0]["densities"][:nodes],
        np.asarray(ref_density, dtype=np.float64)[:nodes],
        "non-identity active-set density",
        dtype=np.float64,
    )
    # The compact ids follow the sorted active model sequence: the single
    # active element is compact type 0 on every node and active edge.
    assert set(np.asarray(scratch["node_compact_types"])[:nodes].tolist()) == {0}
    active_edges = int(np.sum(native_graph["num_neigh"]))
    assert set(np.asarray(scratch["neigh_compact_types"])[:active_edges].tolist()) == {
        0
    }
    _assert_factored_matches_legacy(observed, legacy, dtype=np.float64)


# ---------------------------------------------------------------------------
# M4.4 5A review finding 1: the explicit factored layer-0 route on SM120/FP32.
# The host/FP64 route above is the qualified host arm; these cases drive the
# same native composition on the CUDA device arm with float32 pipeline tables.
# They skip only when the CUDA backend is unavailable; once the arm is
# selected every preparation and execution failure is a test failure.
# ---------------------------------------------------------------------------


def _require_device_backend():
    if _backend() not in {"cuda", "hip"}:
        pytest.skip("the FP32 factored route requires CUDA or HIP")


def _device_target():
    # The target follows the loaded device, as the resolver derives it: a
    # literal here would exercise one architecture and refuse the others.
    return device_stage_target()


def _device_harmonics(graph, *, seed=5052, extent=9):
    """The caller-supplied harmonic input table for a device execution.

    The host-only qualification seam (`_compute_mh1_pipeline_harmonics`)
    returns an empty host mirror on a device build, so the device cases pass
    the exact input table both routes consume. The table is deterministic, so
    repeated runs and the Python radial oracle compare the same values.
    """

    rng = np.random.default_rng(seed)
    return rng.standard_normal((int(graph["num_edges"]), extent)).astype(np.float32)


def _build_device_case(tmp_path_factory, label, evaluator_class, precision):
    """One SM120 bundle and evaluator, resolved through the production path."""

    _require_device_backend()
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp(f"mh1-forward-{label}")
    model_path = directory / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = evaluator_class(str(model_path))
    resolved = prepare_mh1_stage_set(
        data,
        target=_device_target(),
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision=precision,
    )
    evaluator.set_mh1_pipeline_walk("native")
    assert evaluator.mh1_pipeline_bundle_ready
    return {
        "data": data,
        "model_path": model_path,
        "evaluator": evaluator,
        "records": {
            stage: dict(record) for stage, record in resolved["stages"].items()
        },
        "preparation": Mh1WalkPreparation(data),
        "packet_extents": resolved["packet_extents"],
        "model_extents": resolved["model_extents"],
    }


@pytest.fixture(scope="module")
def sm120_case(tmp_path_factory):
    holder = _build_device_case(
        tmp_path_factory,
        "sm120-fp32",
        _native().MACENonlinearKokkosFloat,
        "float32",
    )
    yield holder
    evaluator = holder["evaluator"]
    holder.clear()
    del evaluator


@pytest.fixture(scope="module")
def sm120_fp64_case(tmp_path_factory):
    holder = _build_device_case(
        tmp_path_factory,
        "sm120-fp64",
        _native().MACENonlinearKokkos,
        "float64",
    )
    yield holder
    evaluator = holder["evaluator"]
    holder.clear()
    del evaluator


def test_factored_native_forward_sm120_fp32_runs_device_route(sm120_case):
    """SM120/FP32 selects the factored arm and the cuBLAS device projection."""

    if _backend() == "hip":
        pytest.skip(
            "the factored l0 arm is refused by name on HIP builds "
            "(approved disposition)"
        )

    walk = sm120_case
    evaluator = walk["evaluator"]
    graph = _graph("sm120-factored-64", 1024, 64)
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    device_harmonics = _device_harmonics(graph)

    legacy, legacy_report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float32",
        factored=False,
        harmonics=device_harmonics,
    )
    factored, report, workspace = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float32",
        prepared_l0=prepared_l0,
        factored=True,
        harmonics=device_harmonics,
    )
    # 1. The SM120/FP32 arm is the factored route, with no named fallback.
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["l0_fallback_reason"] == ""
    # 2. Both secondary symbols launch; the legacy layer-0 pair never runs.
    assert report["factored_r0_launches"] == 1
    assert report["factored_h0_launches"] == 1
    assert report["legacy_l0_r0_launches"] == 0
    assert report["legacy_l0_h0_launches"] == 0
    # 3. One projection per prepared Q level, through the cuBLAS executor (a
    # host Kokkos projection over device pointers could not run at all).
    assert report["projection_gemms"] == int(prepared_l0["Q"].__len__())
    assert report["l0_projection_backend"] == "cublas"
    assert legacy_report["l0_route"] == "legacy"
    # 4. Pre-gate, h0 output, densities, and energies match the independent
    # legacy composition at the established FP32 tolerance.
    _assert_factored_matches_legacy(factored, legacy, dtype=np.float32)
    scratch = workspace.factored_scratch()
    assert scratch["available"]
    assert np.all(np.isfinite(np.asarray(scratch["phi0"], dtype=np.float32)))


@pytest.mark.parametrize("label", ["t1", "isolated"])
def test_factored_native_forward_sm120_t1_and_isolated_receivers(sm120_case, label):
    """T=1 and an isolated receiver compute and match legacy on the device."""

    if _backend() == "hip":
        pytest.skip(
            "the factored l0 arm is refused by name on HIP builds "
            "(approved disposition)"
        )

    walk = sm120_case
    evaluator = walk["evaluator"]
    graph = _graph(f"sm120-factored-{label}", 1024, 64)
    if label == "t1":
        graph = dict(graph)
        graph["node_types"] = np.zeros_like(graph["node_types"])
        graph["neigh_types"] = np.zeros_like(graph["neigh_types"])
    else:
        receiver = int(np.argmax(np.asarray(graph["num_neigh"])))
        graph = _isolate_receiver(graph, receiver)
        assert int(graph["num_neigh"][receiver]) == 0
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    if label == "t1":
        assert int(prepared_l0["T"]) == 1
    device_harmonics = _device_harmonics(graph)

    legacy, _, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float32",
        factored=False,
        harmonics=device_harmonics,
    )
    factored, report, workspace = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float32",
        prepared_l0=prepared_l0,
        factored=True,
        harmonics=device_harmonics,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["l0_projection_backend"] == "cublas"
    assert report["projection_gemms"] == int(prepared_l0["Q"].__len__())
    assert report["factored_r0_launches"] == 1
    assert report["factored_h0_launches"] == 1
    _assert_factored_matches_legacy(factored, legacy, dtype=np.float32)
    scratch = workspace.factored_scratch()
    phi0 = np.asarray(scratch["phi0"], dtype=np.float32)
    assert np.all(np.isfinite(phi0))


def test_factored_native_forward_sm120_matches_the_python_radial_route(
    sm120_case,
):
    """SM120 Phi0/density match the independent basis evaluation.

    The graph is the nontrivial synthetic radial fixture (both species, a
    gapped/permuted-friendly active set, an isolated receiver), so this is
    not an energy-only comparison: every Phi0 row and the density are checked
    against a pure-NumPy evaluation of the same prepared tables.
    """

    if _backend() == "hip":
        pytest.skip(
            "the factored l0 arm is refused by name on HIP builds "
            "(approved disposition)"
        )

    from test_mh1_radial_stage_parity import _factored_case, _reference_factored

    walk = sm120_case
    evaluator = walk["evaluator"]
    data = walk["data"]
    prepared, oracle_graph, oracle_harmonics = _factored_case(
        data, [0, 1], precision="float32"
    )
    assert prepared["available"], prepared["unavailable_reason"]
    oracle_graph["num_neigh"] = np.asarray(
        [len(edges) for edges in oracle_graph["edges_of_receiver"]],
        dtype=np.int32,
    )
    oracle_graph["sources"] = np.asarray(oracle_graph["neigh_indices"], dtype=np.int32)
    native_graph = {
        "label": "sm120-oracle",
        "num_nodes": int(oracle_graph["num_nodes"]),
        "num_edges": int(oracle_graph["num_edges"]),
        "node_types": np.asarray(oracle_graph["node_types"], dtype=np.int32),
        "neigh_types": np.asarray(oracle_graph["neigh_types"], dtype=np.int32),
        "num_neigh": np.asarray(oracle_graph["num_neigh"], dtype=np.int32),
        "sources": np.asarray(oracle_graph["sources"], dtype=np.int32),
        "radius": np.asarray(oracle_graph["radius"], dtype=np.float64),
        "xyz": np.asarray(oracle_graph["xyz"], dtype=np.float64),
    }
    prepared_l0 = _prepared_l0(walk, native_graph, active=[0, 1])
    observed, report, workspace = _execute_precision(
        evaluator,
        walk,
        native_graph,
        precision="float32",
        prepared_l0=prepared_l0,
        factored=True,
        harmonics=oracle_harmonics,
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["l0_projection_backend"] == "cublas"
    assert report["projection_gemms"] == int(prepared_l0["Q"].__len__())
    expected_phi, expected_density = _reference_factored(
        prepared,
        oracle_graph,
        np.asarray(oracle_harmonics).reshape(-1),
        np.float32,
    )
    scratch = workspace.factored_scratch()
    nodes = int(native_graph["num_nodes"])
    stride = int(scratch["phi0_stride"])
    _assert_close(
        np.asarray(scratch["phi0"], dtype=np.float32)[: nodes * stride],
        expected_phi,
        "SM120 factored Phi0",
        dtype=np.float32,
    )
    _assert_close(
        observed["layers"][0]["densities"][:nodes],
        expected_density,
        "SM120 factored density",
        dtype=np.float32,
    )


def test_factored_native_forward_sm120_fp64_selects_named_legacy(
    sm120_fp64_case,
):
    """CUDA/FP64 is not a supported factored precision: named legacy fallback."""

    walk = sm120_fp64_case
    evaluator = walk["evaluator"]
    graph = _graph("sm120-fp64-fallback", 1024, 64)
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    device_harmonics = _device_harmonics(graph)

    legacy, legacy_report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        factored=False,
        harmonics=device_harmonics,
    )
    fallback, report, _ = _execute_precision(
        evaluator,
        walk,
        graph,
        precision="float64",
        prepared_l0=prepared_l0,
        factored=True,
        harmonics=device_harmonics,
    )
    # 5. The unsupported precision names the fallback and computes legacy.
    assert legacy_report["l0_route"] == "legacy"
    assert report["l0_route"] == "legacy"
    assert report["l0_fallback_reason"] == (
        "factored l0 requires the FP32 pipeline scalar on a "
        + ("HIP" if _backend() == "hip" else "CUDA")
        + " build"
    )
    assert report["factored_r0_launches"] == 0
    assert report["factored_h0_launches"] == 0
    assert report["projection_gemms"] == 0
    assert report["l0_projection_backend"] == ""
    assert report["legacy_l0_r0_launches"] >= 1
    assert report["legacy_l0_h0_launches"] == 1
    _assert_bitwise_legacy_fallback(fallback, legacy)


def _sm120_legacy_only_r0(sm120_case, tmp_path_factory):
    """An SM120 r0 artifact with its optional factored export renamed away."""

    from symmetrix.mh1_pipeline_artifact import (
        mh1_stage_fingerprint,
        prepare_mh1_pipeline_stage_artifact,
    )
    from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage

    data = sm120_case["data"]
    cache_root = tmp_path_factory.mktemp("mh1-sm120-legacy-only-r0")
    fingerprint = mh1_stage_fingerprint(
        "r0_forward",
        variant="baseline",
        model_data=data,
        target=_device_target(),
        precision="float32",
    )
    source = render_mh1_pipeline_stage(
        data,
        "r0_forward",
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint=fingerprint["digest"],
        target=_device_target(),
        precision="float32",
    )
    entry = "symmetrix_mh1_r0_forward"
    declaration = f"void {entry}("
    assert source.count(declaration) == 1, (source.count(declaration),)
    source = source.replace(declaration, f"void {entry}_disabled(")
    assert f"void {entry}(" not in source
    return prepare_mh1_pipeline_stage_artifact(
        data,
        "r0_forward",
        target=_device_target(),
        precision="float32",
        cache_root=str(cache_root),
        source_override=source,
        evaluator=sm120_case["evaluator"],
    )


def test_factored_native_forward_sm120_missing_secondary_selects_legacy(
    sm120_case, tmp_path_factory
):
    """An SM120 r0 artifact without the factored export falls back pre-launch."""

    legacy_r0 = _sm120_legacy_only_r0(sm120_case, tmp_path_factory)
    evaluator = _bundle_evaluator(
        sm120_case,
        {"r0_forward": legacy_r0},
        evaluator_class=_native().MACENonlinearKokkosFloat,
        model_path=sm120_case["model_path"],
    )
    graph = _graph("sm120-missing-secondary", 1024, 64)
    prepared_l0 = _prepared_l0(sm120_case, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    device_harmonics = _device_harmonics(graph)
    try:
        legacy, _, _ = _execute_precision(
            evaluator,
            sm120_case,
            graph,
            precision="float32",
            factored=False,
            harmonics=device_harmonics,
        )
        fallback, report, _ = _execute_precision(
            evaluator,
            sm120_case,
            graph,
            precision="float32",
            prepared_l0=prepared_l0,
            factored=True,
            harmonics=device_harmonics,
        )
    finally:
        del evaluator
    # 6. The missing secondary is discovered before any factored launch.
    assert report["l0_route"] == "legacy"
    assert report["l0_fallback_reason"] == (
        "factored l0 requires the radial forward artifact's factored entry"
    )
    assert report["factored_r0_launches"] == 0
    assert report["factored_h0_launches"] == 0
    assert report["projection_gemms"] == 0
    assert report["legacy_l0_r0_launches"] >= 1
    assert report["legacy_l0_h0_launches"] == 1
    _assert_bitwise_legacy_fallback(fallback, legacy)


# ---------------------------------------------------------------------------
# Task 3: the tiled h forward launch.
# ---------------------------------------------------------------------------

# The provisional untiled-vs-tiled band. A tiled launch runs the SAME rendered
# h body over row tiles instead of one full-N launch, so on the host it is
# expected to be bitwise; the band admits exactly the reassociation the R1
# merge already grants the production one-block layer-1 launch (`_BAND`).
# Task 9 replaces this with the device-measured band: that substitution is the
# single assignment below.
PROVISIONAL_BAND = _BAND

# The tiled fixture's node count: two 512-row tiles under the host's default
# grid (no device memory information selects the whole-module's 512-row
# default), so the fixed grid is exercised rather than a single full tile.
TILED_FIXTURE_NODES = 700


def _run_forward(
    walk_case,
    *,
    nodes=None,
    tile_mode="untiled",
    begin_walk=True,
    node_state_policy=None,
):
    """One forward composition in the requested workspace mode and policy.

    The workspace is built and then re-declared for `tile_mode` (growth-only;
    a mode write resets the recorded grid and `ensure` sizes the other buffer
    set). Tiled mode then chooses the walk's fixed grid, exactly as a
    production walk does before its stages. The node-state policy is installed
    before the grid is chosen (it is frozen by `begin_walk`) so the
    resident-seam branches are reachable.
    """

    graph = _graph("tiled-h", 1024, TILED_FIXTURE_NODES if nodes is None else nodes)
    workspace = _make_workspace(walk_case, graph)
    workspace.tile_mode = tile_mode
    if node_state_policy is not None:
        workspace.node_state_policy = node_state_policy
    _ensure_workspace(workspace, walk_case, graph)
    selected_rows = workspace.select_tile_rows(graph["num_nodes"], 0, 0)
    if tile_mode == "tiled" and begin_walk:
        workspace.begin_walk(graph["num_nodes"])
    observed, report = _run_native(walk_case, graph, workspace)
    launches = [int(count) for count in report["tile_launches"]]
    return {
        "nodes": graph["num_nodes"],
        "energies": observed["energies"],
        # The forward's per-layer numeric output (the next layer's and the
        # readout's input; forces are the reverse composition's, Tasks 4-5).
        "node_program": [layer["node_program"] for layer in observed["layers"]],
        "tile_rows": workspace.tile_rows,
        "tile_count": workspace.tile_count,
        "selected_rows": selected_rows,
        # Per tiled h layer; an untiled walk reports [0, 0].
        "tile_launch_counts": launches,
        "tile_launches": launches[0],
        "tile_node_rows": [int(rows) for rows in report["tile_node_rows"]],
        # The two seam-residency bits the tile packets carry (identical for
        # both layers under every policy).
        "resident_pre_gate": bool(workspace.field_is_resident(1, "pre_gate")),
        "resident_interaction": bool(
            workspace.field_is_resident(1, "interaction_output")
        ),
    }


def test_tiled_h_forward_matches_untiled_within_band(walk_case):
    untiled = _run_forward(walk_case, tile_mode="untiled")
    # One run per resident-seam combination: the host default retains neither
    # seam tensor, `retain-interaction-v1` retains only `interaction_output`,
    # and `full-retention-v1` retains both. The latter two take the resident
    # full-N addressing in the tile body (the device default is the both-bits
    # case, Task 9).
    for policy, resident in (
        ("recompute-v1", (False, False)),
        ("retain-interaction-v1", (False, True)),
        ("full-retention-v1", (True, True)),
    ):
        tiled = _run_forward(walk_case, tile_mode="tiled", node_state_policy=policy)
        assert tiled["resident_pre_gate"] is resident[0], policy
        assert tiled["resident_interaction"] is resident[1], policy
        np.testing.assert_allclose(
            tiled["energies"],
            untiled["energies"],
            rtol=0,
            atol=PROVISIONAL_BAND,
            err_msg=policy,
        )
        for tiled_layer, untiled_layer in zip(
            tiled["node_program"], untiled["node_program"]
        ):
            np.testing.assert_allclose(
                tiled_layer,
                untiled_layer,
                rtol=0,
                atol=PROVISIONAL_BAND,
                err_msg=policy,
            )


def test_tiled_h_forward_clamps_a_graph_smaller_than_one_tile(walk_case):
    for nodes in (1, 7):
        result = _run_forward(walk_case, nodes=nodes, tile_mode="tiled")
        assert np.all(np.isfinite(result["energies"]))
        # One tile, clamped to the graph: the grid's 512 rows are never
        # launched against a 1- or 7-node graph, and every launched tile rows
        # sum to exactly the graph's node count.
        assert result["tile_count"] == 1
        assert result["tile_launch_counts"] == [1, 1]
        assert result["tile_node_rows"] == [nodes, nodes]
    # A zero-node graph records a zero-tile grid, so no empty tile launch is
    # ever attempted; the composition itself refuses `num_nodes == 0` upstream
    # (the untiled contract, unchanged).
    zero = _make_workspace(walk_case, _graph("tiled-h-zero", 1024, 1))
    zero.tile_mode = "tiled"
    zero.ensure(
        walk_case["packet_extents"],
        _widths(walk_case["preparation"]),
        0,
        0,
    )
    zero.begin_walk(0)
    assert zero.tile_rows > 0
    assert zero.tile_count == 0


def test_tiled_h_forward_uses_the_fixed_grid(walk_case):
    result = _run_forward(walk_case, tile_mode="tiled")
    # Both h layers traverse the same fixed grid.
    assert result["tile_launch_counts"] == [result["tile_count"]] * 2
    assert result["tile_launches"] == result["tile_count"]
    assert result["tile_rows"] == result["selected_rows"]
    # Every row is launched exactly once per layer: the grid is fixed for the
    # walk, not re-selected per tile.
    assert result["tile_node_rows"] == [result["nodes"]] * 2
    assert result["tile_count"] == 2


def test_tiled_h_forward_refuses_a_zero_grid(walk_case):
    # R8: tiled mode refuses a zero grid by name instead of launching an empty
    # or default tile. Sizing prices the tile set but never chooses the grid;
    # only `begin_walk` does.
    graph = _graph("tiled-h-zero-grid", 1024, 7)
    workspace = _make_workspace(walk_case, graph)
    workspace.tile_mode = "tiled"
    _ensure_workspace(workspace, walk_case, graph)
    assert workspace.tile_rows == 0
    assert workspace.tile_count == 0
    with pytest.raises(ValueError, match="tile_rows is 0"):
        _run_native(walk_case, graph, workspace)
