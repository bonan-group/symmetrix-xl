"""Production MH1 native lifecycle: prepare, bounded cache, named fallback.

The numerical route itself is proven by the explicit forward/reverse files.
This module drives the production carrier (`Mh1NativePipeline.prepare` +
`run`) on the real native Host/FP64 composition and pins:

- service parity: the factored production route matches the already-prepared
  legacy route for energy, forces, and stress;
- preparation only in `prepare`: a warm `prepare` + `run` performs no timed
  preparation or workspace growth;
- token lifecycle: missing, stale (same-size species mutation), and evicted
  tokens compute the existing legacy route with exact named reasons;
- prepared unavailability/allocation failure are named legacy fallbacks;
- the per-carrier LRU is bounded by entries and bytes, skips pinned entries,
  and retains one oversize current entry;
- a 20-element active set computes resident and after a forced eviction.
"""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pytest
from mh1_stage_set_utils import prepare_mh1_stage_set

from symmetrix.mh1_pipeline_native import Mh1NativePipeline
from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation, prepare_walk
from test_mh1_pipeline_cursor import _prepared_cursor
from test_mh1_pipeline_forward import PROVISIONAL_BAND

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
VOLUME = 1000.0


def _mace():
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _native():
    import symmetrix

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    return symmetrix


def _require_host_fp64():
    if str(_native()._backend_build_info()["backend"]) != "cpu":
        pytest.skip("the production factored lifecycle is qualified on host/FP64")
    if not hasattr(_native(), "MACENonlinearKokkos"):
        pytest.skip("the FP64 evaluator is unavailable in this extension")


def _identity(data):
    return sha256(
        json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def _case(tmp_path_factory, *, num_elements=2, label="native", data=None):
    _require_host_fp64()
    _mace()
    if data is None:
        from test_mh1 import _make_generalized_mh1

        _, data = _make_generalized_mh1(QUALIFIED_SHAPE, num_elements=num_elements)
    directory = tmp_path_factory.mktemp(f"mh1-production-{label}")
    model_path = directory / "model.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = _native().MACENonlinearKokkos(str(model_path))
    prepared = prepare_mh1_stage_set(
        data,
        target="host",
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float64",
    )
    assert evaluator.mh1_pipeline_bundle_ready
    return {
        "data": data,
        "evaluator": evaluator,
        "model_path": model_path,
        "records": {
            stage: dict(record) for stage, record in prepared["stages"].items()
        },
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
        "identity": _identity(data),
    }


@pytest.fixture(scope="module")
def native_case(tmp_path_factory):
    holder = _case(tmp_path_factory, num_elements=2, label="two")
    yield holder
    holder.clear()


@pytest.fixture(scope="module")
def multi_element_case(tmp_path_factory):
    holder = _case(tmp_path_factory, num_elements=20, label="twenty")
    yield holder
    holder.clear()


def _pipeline(
    case, *, model_data=None, preparation=None, model_identity=None, **kwargs
):
    data = case["data"] if model_data is None else model_data
    preparation = (
        prepare_walk(data, precision="float64") if preparation is None else preparation
    )
    return Mh1NativePipeline(
        case["evaluator"],
        preparation,
        data,
        case["packet_extents"],
        case["evaluator"].r_cut,
        precision="float64",
        model_identity=(case["identity"] if model_identity is None else model_identity),
        **kwargs,
    )


def _graph(node_types, *, block_size=64):
    from test_mh1 import _mh1_sparse_multiblock_graph

    node_types = np.ascontiguousarray(node_types, dtype=np.int32)
    count, _, num_neigh, sources, _, xyz, radius = _mh1_sparse_multiblock_graph(
        block_size, node_types.size
    )
    return {
        "num_nodes": int(count),
        "num_edges": int(sources.size),
        "node_types": node_types,
        "neigh_types": np.ascontiguousarray(node_types[sources], dtype=np.int32),
        "num_neigh": np.asarray(num_neigh, dtype=np.int64),
        "sources": np.asarray(sources, dtype=np.int64),
        "radius": np.asarray(radius, dtype=np.float64),
        "xyz": np.asarray(xyz, dtype=np.float64),
    }


def _isolate(graph, receiver):
    counts = np.asarray(graph["num_neigh"], dtype=np.int64).copy()
    keep = np.ones(int(graph["num_edges"]), dtype=bool)
    start = 0
    for index, count in enumerate(counts):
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


def _embedding_in_blocks(data):
    from symmetrix.mh1_pipeline_walk import _irreps_blocks_with_offsets

    return _irreps_blocks_with_offsets(data["node_embedding"]["irreps_in"])


def _graph_state(case, graph):
    xyz = np.ascontiguousarray(graph["xyz"], dtype=np.float64)
    harmonics = np.asarray(
        case["evaluator"]._compute_mh1_pipeline_harmonics(xyz), dtype=np.float32
    )
    return {
        "nodes": int(graph["num_nodes"]),
        "edges": int(graph["num_edges"]),
        "node_types": np.ascontiguousarray(graph["node_types"], dtype=np.int32),
        "neigh_types": np.ascontiguousarray(graph["neigh_types"], dtype=np.int32),
        "num_neigh": np.ascontiguousarray(graph["num_neigh"], dtype=np.int64),
        "sources": np.ascontiguousarray(graph["sources"], dtype=np.int64),
        "radius": np.ascontiguousarray(graph["radius"], dtype=np.float64),
        "xyz": xyz,
        "harmonics": harmonics,
        "harmonics_extent": harmonics.shape,
    }


def _preprepare_legacy(native, graph_state):
    """Populate the spline cache and workspace without a factored token."""

    nodes = int(graph_state["nodes"])
    edges = int(graph_state["edges"])
    native._ensure_workspace(nodes, edges)
    native._layer_tables(graph_state)


def _run(native, graph_state):
    return native.run(
        graph_state,
        num_nodes=int(graph_state["nodes"]),
        num_edges=int(graph_state["edges"]),
        volume=VOLUME,
    )


def _prepare(native, graph_state):
    return native.prepare(
        graph_state,
        num_nodes=int(graph_state["nodes"]),
        num_edges=int(graph_state["edges"]),
    )


def _assert_same(actual, expected, label):
    for name, left, right in zip(("energies", "forces", "stress"), actual, expected):
        np.testing.assert_allclose(
            np.asarray(left, dtype=np.float64),
            np.asarray(right, dtype=np.float64),
            rtol=1.0e-8,
            atol=1.0e-8,
            err_msg=f"{label} {name}",
        )


def _assert_factored(diagnostics):
    assert diagnostics["route"] == "factored", diagnostics
    assert diagnostics["fallback_reason"] is None, diagnostics
    assert diagnostics["factored_r0_launches"] > 0, diagnostics
    assert diagnostics["factored_h0_launches"] > 0, diagnostics
    assert diagnostics["reverse_l0_route"] == "factored", diagnostics
    assert not diagnostics["reverse_l0_fallback_reason"], diagnostics
    assert diagnostics["reverse_factored_r0_reverse_launches"] > 0, diagnostics
    assert diagnostics["reverse_factored_h0_reverse_launches"] > 0, diagnostics
    assert diagnostics["timed_preparations"] == 0, diagnostics
    assert diagnostics["timed_workspace_growth_bytes"] == 0, diagnostics


def test_production_factored_route_matches_legacy_energy_forces_stress(
    native_case,
):
    native = _pipeline(native_case)
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    state = _graph_state(native_case, graph)
    _preprepare_legacy(native, state)
    legacy = _run(native, state)
    assert native.diagnostics()["fallback_reason"].startswith("l0_token_missing:")
    _prepare(native, state)
    factored = _run(native, state)
    _assert_same(factored, legacy, "production")
    diagnostics = native.diagnostics()
    _assert_factored(diagnostics)
    assert diagnostics["cache_hits"] == 0
    assert diagnostics["cache_misses"] == 1
    assert diagnostics["active_type_count"] == 2
    assert diagnostics["basis_width"] > 0
    assert diagnostics["level_widths"]


def test_configured_node_state_policy_reaches_the_workspace(native_case):
    """The configured policy is threaded into the carrier's first sizing, so
    the workspace reports it instead of the memory-space default."""

    native = _pipeline(native_case, node_state_policy="retain-interaction-v1")
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    state = _graph_state(native_case, graph)
    _prepare(native, state)
    assert native.workspace.node_state_policy == "retain-interaction-v1"


def test_resolved_node_state_policy_reports_the_workspace_value(native_case):
    """The calculator's read-back surfaces the workspace's actual policy."""

    from symmetrix.calculator import Symmetrix

    native = _pipeline(native_case, node_state_policy="full-retention-v1")
    calculator = object.__new__(Symmetrix)
    assert calculator.mh1_node_state_policy_resolved is None
    state = _graph_state(native_case, _graph(np.arange(64, dtype=np.int32) % 2))
    _prepare(native, state)
    calculator._mh1_pipeline_native = native
    assert (
        calculator.mh1_node_state_policy_resolved == native.workspace.node_state_policy
    )
    assert calculator.mh1_node_state_policy_resolved == "full-retention-v1"


def test_active_vocabulary_is_the_sorted_unique_species(native_case):
    """The l0 cache identity is the sorted unique local-species tuple.

    Built from the node and neighbour arrays, which repeat one entry per
    directed edge, so the reduction must stay exact while running in numpy.
    """

    native = _pipeline(native_case)
    graph = _graph(np.arange(64, dtype=np.int32) % 3)
    state = _graph_state(native_case, graph)
    vocabulary = native._active_vocabulary(state)
    reference = tuple(
        sorted(
            {
                int(value)
                for value in np.concatenate(
                    (state["node_types"].ravel(), state["neigh_types"].ravel())
                )
            }
        )
    )
    assert vocabulary == reference == (0, 1, 2)
    assert {type(value) for value in vocabulary} == {int}


def test_graph_vocabulary_is_computed_once_per_graph(native_case, monkeypatch):
    """The active and spline vocabularies are one reduction per graph.

    Both are the same sorted unique species set, taken over an array with one
    entry per directed edge, and a walk asks for it twice; reduction once per
    graph is what keeps that off the per-walk path.
    """

    from symmetrix import mh1_pipeline_native as native_module

    calls = []
    real = native_module._sorted_unique_species

    def counting(node_types, neigh_types):
        calls.append(1)
        return real(node_types, neigh_types)

    monkeypatch.setattr(native_module, "_sorted_unique_species", counting)
    native = _pipeline(native_case)
    state = _graph_state(native_case, _graph(np.arange(64, dtype=np.int32) % 3))
    active = native._active_vocabulary(state)
    spline = native._spline_vocabulary(state)
    rebuilt = dict(
        state,
        node_types=state["node_types"].copy(),
        neigh_types=state["neigh_types"].copy(),
    )
    again = native._active_vocabulary(rebuilt)
    assert active == spline == again == (0, 1, 2)
    assert len(calls) == 1


def test_graph_vocabulary_sees_an_in_place_type_change(native_case):
    """A cached vocabulary never outlives a change to the graph's species.

    The cache is keyed by the array contents, not their identity, so an
    alchemical swap that rewrites the same arrays is not served stale.
    """

    native = _pipeline(native_case)
    state = _graph_state(native_case, _graph(np.arange(64, dtype=np.int32) % 2))
    assert native._active_vocabulary(state) == (0, 1)
    state["node_types"][:] = 2
    state["neigh_types"][:] = 2
    assert native._active_vocabulary(state) == (2,)


@pytest.mark.parametrize("stage", ["r0_reverse", "h0_reverse"])
def test_production_legacy_only_reverse_preflights_whole_legacy_pair(
    native_case, tmp_path_factory, stage
):
    """The production carrier falls back before a factored forward launch."""

    from test_mh1_pipeline_forward import _bundle_evaluator
    from test_mh1_pipeline_reverse import _legacy_only_artifact

    record = _legacy_only_artifact(native_case, stage, tmp_path_factory)
    evaluator = _bundle_evaluator(
        native_case, {stage: record}, model_path=str(native_case["model_path"])
    )
    native = _pipeline(dict(native_case, evaluator=evaluator))
    state = _graph_state(native_case, _graph(np.arange(64, dtype=np.int32) % 2))
    try:
        _preprepare_legacy(native, state)
        expected = _run(native, state)
        _prepare(native, state)
        observed = _run(native, state)
        first_diagnostics = native.diagnostics()
        repeated = _run(native, state)
        diagnostics = native.diagnostics()
    finally:
        del native
        del evaluator
    _assert_same(observed, expected, f"production legacy-only {stage}")
    _assert_same(repeated, expected, f"production repeated legacy-only {stage}")
    assert diagnostics["fallback_reason"] == first_diagnostics["fallback_reason"]
    assert all(np.all(np.isfinite(values)) for values in observed)
    assert all(np.all(np.isfinite(values)) for values in repeated)
    assert diagnostics["route"] == "legacy"
    assert diagnostics["fallback_reason"].startswith("l0_prepare_unavailable:")
    assert "factored l0 requires the " in diagnostics["fallback_reason"]
    assert "reverse artifact's factored entry" in diagnostics["fallback_reason"]
    assert diagnostics["factored_r0_launches"] == 0
    assert diagnostics["factored_h0_launches"] == 0
    assert diagnostics["reverse_factored_r0_reverse_launches"] == 0
    assert diagnostics["reverse_factored_h0_reverse_launches"] == 0
    assert diagnostics["legacy_l0_r0_launches"] > 0
    assert diagnostics["legacy_l0_h0_launches"] > 0
    assert diagnostics["reverse_legacy_l0_r0_reverse_launches"] > 0
    assert diagnostics["reverse_legacy_l0_h0_reverse_launches"] > 0


@pytest.mark.parametrize("case_name", ["t1", "isolated"])
def test_production_factored_t1_and_isolated(native_case, case_name):
    native = _pipeline(native_case)
    if case_name == "t1":
        graph = _graph(np.zeros(64, dtype=np.int32))
    else:
        graph = _isolate(_graph(np.arange(64, dtype=np.int32) % 2), 3)
    state = _graph_state(native_case, graph)
    _preprepare_legacy(native, state)
    legacy = _run(native, state)
    _prepare(native, state)
    factored = _run(native, state)
    _assert_same(factored, legacy, case_name)
    _assert_factored(native.diagnostics())


def test_production_permuted_model_index_mapping(native_case, tmp_path_factory):
    data = dict(native_case["data"])
    indices = np.asarray(data["model_indices"], dtype=np.int32)
    reversed_indices = np.ascontiguousarray(
        np.arange(int(indices.size) - 1, -1, -1, dtype=np.int32)
    )
    permuted = dict(data)
    permuted["model_atomic_numbers"] = list(
        np.asarray(data["model_atomic_numbers"], dtype=np.int32)[::-1].tolist()
    )
    permuted["model_indices"] = reversed_indices.tolist()
    # The exported tree stage's source digest covers the model's species
    # numbering, so the declaration must be rebound to the permuted model
    # rather than left bound to the pre-permutation order.
    from test_mh1_pipeline_forward import _permute_native_tree_species_rows

    _permute_native_tree_species_rows(permuted, indices, reversed_indices)
    assert (
        permuted["native_tree_stage"]["stages"]["M0"]["source_digest"]
        != data["native_tree_stage"]["stages"]["M0"]["source_digest"]
    )
    local = next(
        value
        for value in range(int(reversed_indices.size))
        if int(reversed_indices[value]) != value
    )
    element = int(reversed_indices[local])
    permuted_case = _case(tmp_path_factory, label="permuted", data=permuted)
    native = _pipeline(permuted_case)

    # The single-local preparation proves the local->model derivation: local
    # row 0 prepares the mapped model element, not the raw row.
    local_state = _graph_state(
        permuted_case, _graph(np.full(64, local, dtype=np.int32))
    )
    _prepare(native, local_state)
    local_entry = native._l0_cache[native._prepared_token["key"]]
    assert local_entry["prepared"]["sorted_active_model_indices"].tolist() == [element]
    assert native._prepared_token["key"][2] == ((local, element),)

    # Full-export parity on the same permuted evaluator/bundle. The cache key
    # still carries the nonidentity local->model mapping.
    graph = _graph(np.arange(64, dtype=np.int32) % int(reversed_indices.size))
    state = _graph_state(permuted_case, graph)
    _preprepare_legacy(native, state)
    legacy = _run(native, state)
    _prepare(native, state)
    factored = _run(native, state)
    _assert_same(factored, legacy, "permuted")
    diagnostics = native.diagnostics()
    _assert_factored(diagnostics)
    assert diagnostics["active_type_count"] == int(reversed_indices.size)
    assert dict(native._prepared_token["key"][2]) == {
        0: 1,
        1: 0,
    }


def test_production_same_size_species_mutation_invalidates_token(native_case):
    native = _pipeline(native_case)
    graph_a = _graph(np.zeros(64, dtype=np.int32))
    graph_b = _graph(np.ones(64, dtype=np.int32))
    state_a = _graph_state(native_case, graph_a)
    state_b = _graph_state(native_case, graph_b)
    _prepare(native, state_a)
    reference_a = _run(native, state_a)
    _assert_factored(native.diagnostics())
    # Preprepare the mutated vocabulary's legacy splines without preparing a
    # new token, then run the same-size graph through the stale-token fallback.
    native._layer_tables(state_b)
    stale = _run(native, state_b)
    diagnostics = native.diagnostics()
    assert diagnostics["fallback_reason"].startswith("l0_token_stale:")
    assert diagnostics["timed_preparations"] == 0
    _prepare(native, state_b)
    reference_b = _run(native, state_b)
    _assert_same(reference_b, stale, "mutated legacy")
    _assert_factored(native.diagnostics())
    _prepare(native, state_a)
    _assert_same(reference_a, _run(native, state_a), "original after mutation")


def test_production_warm_prepare_and_run_has_zero_timed_work(native_case):
    native = _pipeline(native_case)
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    state = _graph_state(native_case, graph)
    _prepare(native, state)
    first = _run(native, state)
    first_diagnostics = native.diagnostics()
    workspace_bytes = native.workspace.bytes
    _prepare(native, state)
    second = _run(native, state)
    second_diagnostics = native.diagnostics()
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])
    assert native.workspace.bytes == workspace_bytes
    assert second_diagnostics["timed_preparations"] == 0
    assert second_diagnostics["timed_workspace_growth_bytes"] == 0
    assert second_diagnostics["cache_entries"] == first_diagnostics["cache_entries"]
    assert second_diagnostics["cache_bytes"] == first_diagnostics["cache_bytes"]
    assert second_diagnostics["cache_hits"] == 1
    assert second_diagnostics["selected_token"] == first_diagnostics["selected_token"]


def test_run_never_fits_tables_on_the_prepared_legacy_path(native_case, monkeypatch):
    native = _pipeline(native_case)
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    state = _graph_state(native_case, graph)
    _preprepare_legacy(native, state)
    before = native.diagnostics()

    def forbidden(*args, **kwargs):
        raise AssertionError("run attempted timed layer-table preparation")

    monkeypatch.setattr(native, "_layer_tables", forbidden)
    legacy = _run(native, state)
    after = native.diagnostics()
    _assert_no_timed_or_cache_work(before, after)
    assert after["fallback_reason"].startswith("l0_token_missing:")
    assert np.all(np.isfinite(legacy[0]))
    assert np.all(np.isfinite(legacy[1]))
    assert np.all(np.isfinite(legacy[2]))


def test_run_requires_prepare_and_never_fits_tables_on_miss(native_case, monkeypatch):
    native = _pipeline(native_case)
    graph_state = _graph_state(native_case, _graph(np.arange(64, dtype=np.int32) % 2))

    def forbidden(*args, **kwargs):
        raise AssertionError("run attempted to fit layer tables")

    monkeypatch.setattr(native, "_layer_tables", forbidden)
    with pytest.raises(RuntimeError, match=r"prepare\(\)"):
        _run(native, graph_state)
    assert native._spline_cache == {}
    assert native.diagnostics()["timed_preparations"] == 0

    # A workspace-only carrier still has no prepared layer tables.
    native._ensure_workspace(int(graph_state["nodes"]), int(graph_state["edges"]))
    with pytest.raises(RuntimeError, match=r"prepare\(\)"):
        _run(native, graph_state)
    assert native._spline_cache == {}
    assert native.diagnostics()["timed_preparations"] == 0


def _assert_no_timed_or_cache_work(before, after):
    assert after["timed_preparations"] == before["timed_preparations"]
    assert (
        after["timed_workspace_growth_bytes"] == before["timed_workspace_growth_bytes"]
    )
    assert after["preparations"] == before["preparations"]
    assert after["cache_entries"] == before["cache_entries"]
    assert after["cache_bytes"] == before["cache_bytes"]


def test_production_missing_stale_and_evicted_tokens_compute_legacy(native_case):
    native = _pipeline(native_case)
    graph_a = _graph(np.arange(64, dtype=np.int32) % 2)
    graph_b = _graph(np.zeros(64, dtype=np.int32))
    state_a = _graph_state(native_case, graph_a)
    state_b = _graph_state(native_case, graph_b)

    # Missing token on a preprepared legacy carrier.
    _preprepare_legacy(native, state_a)
    before = native.diagnostics()
    missing = _run(native, state_a)
    _assert_no_timed_or_cache_work(before, native.diagnostics())
    assert native.diagnostics()["fallback_reason"].startswith("l0_token_missing:")

    # Stale token: prepare A, preprepare B's splines, run B.
    _prepare(native, state_a)
    factored_a = _run(native, state_a)
    native._layer_tables(state_b)
    before = native.diagnostics()
    stale = _run(native, state_b)
    _assert_no_timed_or_cache_work(before, native.diagnostics())
    assert native.diagnostics()["fallback_reason"].startswith("l0_token_stale:")
    _prepare(native, state_b)
    factored_b = _run(native, state_b)
    _assert_same(factored_b, stale, "stale fallback")
    _assert_same(factored_a, missing, "missing fallback")

    # Evicted token: prepare A, drop its entry, run A again.
    _prepare(native, state_a)
    token_a = native._prepared_token
    entry = native._l0_cache.pop(token_a["key"])
    native._l0_cache_bytes -= entry["bytes"]
    before = native.diagnostics()
    evicted = _run(native, state_a)
    _assert_no_timed_or_cache_work(before, native.diagnostics())
    diagnostics = native.diagnostics()
    assert diagnostics["fallback_reason"].startswith("l0_entry_evicted:")
    _assert_same(factored_a, evicted, "evicted fallback")


def _legacy_reference(native_case):
    native = _pipeline(native_case)
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    state = _graph_state(native_case, graph)
    _preprepare_legacy(native, state)
    return native, state, _run(native, state)


def test_production_prepare_unavailable_computes_named_legacy(native_case, monkeypatch):
    from symmetrix import mh1_pipeline_native as native_module

    native, state, expected = _legacy_reference(native_case)

    def unavailable(model_json, active):
        return {
            "available": False,
            "unavailable_reason": "unsupported_shape: forced test layout",
        }

    monkeypatch.setattr(native_module.symmetrix, "_mh1_prepare_l0_tables", unavailable)
    _prepare(native, state)
    observed = _run(native, state)
    diagnostics = native.diagnostics()
    assert diagnostics["fallback_reason"].startswith("l0_prepare_unavailable:")
    assert diagnostics["timed_preparations"] == 0
    _assert_same(observed, expected, "unavailable fallback")


def test_production_prepare_allocation_failure_computes_named_legacy(
    native_case, monkeypatch
):
    from symmetrix import mh1_pipeline_native as native_module

    native, state, expected = _legacy_reference(native_case)

    def allocation_failure(model_json, active):
        return {
            "available": False,
            "unavailable_reason": "allocation_failure: forced test allocation",
        }

    monkeypatch.setattr(
        native_module.symmetrix, "_mh1_prepare_l0_tables", allocation_failure
    )
    _prepare(native, state)
    observed = _run(native, state)
    diagnostics = native.diagnostics()
    assert diagnostics["fallback_reason"].startswith("l0_prepare_allocation_failed:")
    assert diagnostics["timed_preparations"] == 0
    _assert_same(observed, expected, "allocation fallback")


def _prepare_vocabulary(native, native_case, node_types):
    graph = _graph(node_types)
    state = _graph_state(native_case, graph)
    _prepare(native, state)
    return state


def test_production_cache_entry_and_byte_bounds(native_case):
    entry_bounded = _pipeline(native_case, _cache_max_entries=2)
    _prepare_vocabulary(entry_bounded, native_case, np.zeros(64, np.int32))
    _prepare_vocabulary(entry_bounded, native_case, np.ones(64, np.int32))
    _prepare_vocabulary(entry_bounded, native_case, np.arange(64, dtype=np.int32) % 2)
    diagnostics = entry_bounded.diagnostics()
    assert diagnostics["cache_entries"] == 2
    assert diagnostics["cache_evictions"] >= 1
    assert diagnostics["preparations"] == 3
    state = _graph_state(native_case, _graph(np.arange(64, dtype=np.int32) % 2))
    _run(entry_bounded, state)
    _assert_factored(entry_bounded.diagnostics())

    byte_bounded = _pipeline(native_case, _cache_max_bytes=1)
    _prepare_vocabulary(byte_bounded, native_case, np.zeros(64, np.int32))
    state = _prepare_vocabulary(byte_bounded, native_case, np.ones(64, np.int32))
    diagnostics = byte_bounded.diagnostics()
    assert diagnostics["cache_entries"] == 1
    assert diagnostics["cache_bytes"] >= 1
    observed = _run(byte_bounded, state)
    assert np.all(np.isfinite(observed[0]))


def test_production_pinned_entry_skips_eviction(native_case):
    native = _pipeline(native_case, _cache_max_entries=1)
    _prepare_vocabulary(native, native_case, np.zeros(64, np.int32))
    pinned_key = next(iter(native._l0_cache))
    native._l0_cache[pinned_key]["pinned"] = 1
    _prepare_vocabulary(native, native_case, np.ones(64, np.int32))
    assert len(native._l0_cache) == 2
    assert pinned_key in native._l0_cache
    native._l0_cache[pinned_key]["pinned"] = 0
    state = _prepare_vocabulary(native, native_case, np.arange(64, dtype=np.int32) % 2)
    assert pinned_key not in native._l0_cache
    _run(native, state)
    _assert_factored(native.diagnostics())


def test_production_prebind_rebind_fences_on_native_path(native_case):
    native = _pipeline(native_case)
    _prepare_vocabulary(native, native_case, np.zeros(64, np.int32))
    prepared_a = native._l0_cache[native._prepared_token["key"]]["prepared"]
    state_b = _prepare_vocabulary(native, native_case, np.ones(64, np.int32))
    prepared_b = native._l0_cache[native._prepared_token["key"]]["prepared"]
    assert prepared_a is not None and prepared_b is not None
    # The prebind binding replaces an existing owner; this is the rebind path
    # that must fence before the previous composition's owner is dropped.
    native.evaluator._bind_mh1_pipeline_factored_l0(native.workspace, prepared_a)
    native.evaluator._bind_mh1_pipeline_factored_l0(native.workspace, prepared_b)
    native.prepare(state_b, num_nodes=64, num_edges=int(state_b["edges"]))
    _run(native, state_b)
    _assert_factored(native.diagnostics())


@pytest.mark.parametrize("active_types", [12, 20])
def test_production_large_active_species_compute_resident_evicted_and_reprepared(
    multi_element_case, active_types
):
    """Real T=12/T=20 active species: resident, evicted, and re-prepared."""

    case = multi_element_case
    native = _pipeline(case, _cache_max_entries=1, _cache_max_bytes=1)
    program = native.embedding_program
    # The e-linear emits one attribute row per declared model element. The
    # real T20 descriptor has weight 160 and output width 8: 20 rows, not 8.
    declared_domain = sum(
        int(block["multiplicity"]) * int(block["components"])
        for block in _embedding_in_blocks(case["data"])
    )
    assert declared_domain == len(case["data"]["model_indices"]) == 20
    assert program["model_indices"].size == declared_domain

    graph = _graph(np.arange(64, dtype=np.int32) % active_types)
    state = _graph_state(case, graph)
    _preprepare_legacy(native, state)
    legacy = _run(native, state)
    assert native.diagnostics()["fallback_reason"].startswith("l0_token_missing:")
    assert np.all(np.isfinite(legacy[0]))
    assert np.all(np.isfinite(legacy[1]))
    assert np.all(np.isfinite(legacy[2]))

    _prepare(native, state)
    resident = _run(native, state)
    diagnostics = native.diagnostics()
    _assert_factored(diagnostics)
    assert diagnostics["active_type_count"] == active_types
    assert diagnostics["cache_entries"] == 1
    assert diagnostics["cache_bytes"] >= 1
    _assert_same(resident, legacy, f"T={active_types} resident")
    token = native._prepared_token

    _prepare_vocabulary(native, case, np.zeros(64, np.int32))
    # Independently prepare the radial tables, which may exceed their own
    # cache limit. The L0 token remains evicted, so the run must use the
    # legacy L0 route with this graph's resident radial tables.
    native._layer_tables(state)
    native._prepared_token = token
    evicted = _run(native, state)
    assert native.diagnostics()["fallback_reason"].startswith("l0_entry_evicted:")
    _assert_same(evicted, legacy, f"T={active_types} evicted legacy")

    _prepare(native, state)
    after = _run(native, state)
    _assert_factored(native.diagnostics())
    _assert_same(after, legacy, f"T={active_types} re-prepared")
    assert np.all(np.isfinite(after[0]))
    assert np.all(np.isfinite(after[1]))
    assert np.all(np.isfinite(after[2]))


# ---------------------------------------------------------------------------
# Task 7: the tiled-vs-untiled production-walk parity band.
# ---------------------------------------------------------------------------


def _production_walk(case, *, tile_mode, node_state_policy=None):
    """One complete staged production walk (forward + reverse) in a mode.

    The staged route's production walk is the cursor's `run_all()`: the full
    production forward, then the reverse when a reverse plan is attached. The
    tiled route refuses the factored layer-0 route by design, so both modes
    run the legacy layer-0 route exactly as Tasks 3-6's parity tests do.
    """

    walk = dict(case, preparation=Mh1WalkPreparation(case["data"]))
    cursor, workspace, graph = _prepared_cursor(
        walk,
        tile_mode=tile_mode,
        node_state_policy=node_state_policy,
        precision="float64",
        reverse=True,
    )
    cursor.run_all()
    nodes = int(graph["num_nodes"])
    return {
        "energies": np.array(
            workspace.reduction_buffers()["node_energies"][:nodes], copy=True
        ),
        "tile_count": workspace.tile_count,
        "workspace": workspace,
    }


def test_tiled_and_untiled_production_walks_agree_within_band(native_case):
    untiled = _production_walk(native_case, tile_mode="untiled")
    assert untiled["tile_count"] == 0
    # One tiled walk per resident-seam combination, so both branches of the
    # tiled h body execute (the reverse replays or retains the seam
    # accordingly). The host default retains neither seam.
    residency = {
        "recompute-v1": (False, False),
        "retain-interaction-v1": (False, True),
        "full-retention-v1": (True, True),
    }
    for policy, expected in residency.items():
        tiled = _production_walk(
            native_case, tile_mode="tiled", node_state_policy=policy
        )
        workspace = tiled["workspace"]
        assert (
            workspace.field_is_resident(1, "pre_gate"),
            workspace.field_is_resident(1, "interaction_output"),
        ) == expected, policy
        # The host default grid splits the fixture into two tiles; both the
        # forward and the reverse walked them.
        assert tiled["tile_count"] == 2, policy
        np.testing.assert_allclose(
            tiled["energies"],
            untiled["energies"],
            rtol=0,
            atol=PROVISIONAL_BAND,
            err_msg=policy,
        )
