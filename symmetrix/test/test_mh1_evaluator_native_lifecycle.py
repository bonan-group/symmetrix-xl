"""Evaluator-native prepared-graph factored L0 lifecycle.

The Host/FP64 cases are the reference lifecycle. The SM120/FP32 cases at the
end drive the same production prepare/compute dispatch on the CUDA device arm
with float32 pipeline tables, and the FP64 device case pins the named legacy
fallback. Host-only cases skip on a device build; once an SM120 arm is
selected, a preparation or execution failure is a test failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from mh1_stage_set_utils import prepare_mh1_stage_set
from test_mh1_pipeline_native import _case, _graph, _isolate

VOLUME = 1000.0
SM120_QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])
SM120_TOLERANCE = 2.0e-5


@pytest.fixture(scope="module")
def native_case(tmp_path_factory):
    holder = _case(tmp_path_factory, num_elements=2, label="evaluator-native")
    holder["evaluator"].set_streamed_edges("direct")
    holder["evaluator"].set_mh1_pipeline_walk("native")
    yield holder
    holder.clear()


@pytest.fixture(scope="module")
def multi_element_case(tmp_path_factory):
    holder = _case(tmp_path_factory, num_elements=20, label="evaluator-native-t20")
    holder["evaluator"].set_streamed_edges("direct")
    holder["evaluator"].set_mh1_pipeline_walk("native")
    yield holder
    holder.clear()


def _results(evaluator, graph, token=0):
    receivers = np.repeat(
        np.arange(graph["num_nodes"], dtype=np.int32),
        np.asarray(graph["num_neigh"], dtype=np.int64),
    )
    forces = evaluator._reduce_atom_forces(
        graph["num_nodes"], receivers, graph["sources"], token
    )
    stress = evaluator._reduce_stress(
        VOLUME,
        graph["xyz"] if token == 0 else np.empty(0, dtype=np.float64),
        token,
    )
    return (
        np.array(evaluator.node_energies, copy=True),
        np.array(evaluator.node_forces, copy=True),
        np.asarray(forces, dtype=np.float64).copy(),
        np.asarray(stress, dtype=np.float64).copy(),
    )


def _legacy(evaluator, graph):
    evaluator.compute_node_energies_forces(
        graph["num_nodes"],
        graph["node_types"],
        graph["num_neigh"],
        graph["sources"],
        graph["neigh_types"],
        graph["xyz"],
        graph["radius"],
    )
    return _results(evaluator, graph)


def _prepare(evaluator, graph):
    return evaluator._prepare_factorized_graph(
        graph["num_nodes"],
        graph["node_types"],
        graph["num_neigh"],
        graph["sources"],
        graph["neigh_types"],
    )


def _run(evaluator, graph, token):
    evaluator._compute_prepared_factorized(token, graph["xyz"], graph["radius"])
    return _results(evaluator, graph, token)


def _assert_same(actual, expected, label):
    for name, left, right in zip(
        ("energies", "directed_forces", "forces", "stress"), actual, expected
    ):
        np.testing.assert_allclose(
            left, right, rtol=1.0e-8, atol=1.0e-8, err_msg=f"{label} {name}"
        )


def _assert_factored(diagnostics):
    evidence = json.dumps(diagnostics, indent=2)
    assert diagnostics["route"] == "factored", evidence
    assert diagnostics["fallback_reason"] is None, evidence
    assert diagnostics["factored_r0_launches"] > 0, evidence
    assert diagnostics["factored_h0_launches"] > 0, evidence
    assert diagnostics["reverse_l0_route"] == "factored", evidence
    assert diagnostics["reverse_factored_r0_reverse_launches"] > 0, evidence
    assert diagnostics["reverse_factored_h0_reverse_launches"] > 0, evidence
    assert diagnostics["timed_preparations"] == 0, evidence
    assert diagnostics["timed_workspace_growth_bytes"] == 0, evidence


def _assert_no_timed_or_cache_work(before, after):
    for key in (
        "timed_preparations",
        "timed_workspace_growth_bytes",
        "preparations",
        "cache_entries",
        "cache_bytes",
    ):
        assert after[key] == before[key], (key, before, after)


def test_evaluator_factored_prepared_route_matches_unfactored_walk_and_stays_warm(
    native_case,
):
    evaluator = native_case["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)
    before = evaluator.mh1_l0_diagnostics
    token = _prepare(evaluator, graph)
    actual = _run(evaluator, graph, token)
    _assert_same(actual, expected, "evaluator-native")
    diagnostics = evaluator.mh1_l0_diagnostics
    _assert_factored(diagnostics)
    assert diagnostics["fallback_evaluations"] == before["fallback_evaluations"]
    assert diagnostics["active_type_count"] == 2
    assert diagnostics["basis_width"] > 0
    assert diagnostics["level_widths"]
    assert diagnostics["cache_hits"] + diagnostics["cache_misses"] == (
        before["cache_hits"] + before["cache_misses"] + 1
    )

    first_workspace_bytes = diagnostics["workspace_bytes"]
    repeated_token = _prepare(evaluator, graph)
    assert repeated_token == token
    repeated = _run(evaluator, graph, token)
    _assert_same(repeated, expected, "warm evaluator-native")
    warm = evaluator.mh1_l0_diagnostics
    _assert_factored(warm)
    assert warm["preparations"] == diagnostics["preparations"]
    assert warm["cache_entries"] == diagnostics["cache_entries"]
    assert warm["cache_bytes"] == diagnostics["cache_bytes"]
    assert warm["cache_hits"] == diagnostics["cache_hits"]
    assert warm["workspace_bytes"] == first_workspace_bytes
    assert warm["factored_evaluations"] == diagnostics["factored_evaluations"] + 1


def test_evaluator_internal_forward_fallback_reports_executed_legacy_route(
    native_case, tmp_path_factory
):
    """A prepared request that computes legacy must not report factored."""

    from test_mh1_pipeline_forward import _bundle_evaluator
    from test_mh1_pipeline_reverse import _legacy_only_artifact

    stage = "r0_forward"
    record = _legacy_only_artifact(native_case, stage, tmp_path_factory)
    evaluator = _bundle_evaluator(
        native_case, {stage: record}, model_path=str(native_case["model_path"])
    )
    evaluator.set_streamed_edges("direct")
    evaluator.set_mh1_pipeline_walk("native")
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    try:
        expected = _legacy(evaluator, graph)
        before = evaluator.mh1_l0_diagnostics
        token = _prepare(evaluator, graph)
        actual = _run(evaluator, graph, token)
        diagnostics = evaluator.mh1_l0_diagnostics
    finally:
        del evaluator
    _assert_same(actual, expected, "internal forward fallback")
    reason = "factored l0 requires the radial forward artifact's factored entry"
    assert diagnostics["route"] == "legacy"
    assert diagnostics["fallback_reason"] == reason
    assert diagnostics["factored_r0_launches"] == 0
    assert diagnostics["factored_h0_launches"] == 0
    assert diagnostics["reverse_l0_route"] == "legacy"
    assert diagnostics["reverse_l0_fallback_reason"] == reason
    assert diagnostics["fallback_evaluations"] == before["fallback_evaluations"] + 1
    assert diagnostics["factored_evaluations"] == before["factored_evaluations"]


@pytest.mark.parametrize("stage", ["r0_reverse", "h0_reverse"])
def test_evaluator_legacy_only_reverse_preflights_whole_legacy_pair(
    native_case, tmp_path_factory, stage
):
    """Evaluator-native preflight protects both reverse secondary entries."""

    from test_mh1_pipeline_forward import _bundle_evaluator
    from test_mh1_pipeline_reverse import _legacy_only_artifact

    record = _legacy_only_artifact(native_case, stage, tmp_path_factory)
    evaluator = _bundle_evaluator(
        native_case, {stage: record}, model_path=str(native_case["model_path"])
    )
    evaluator.set_streamed_edges("direct")
    evaluator.set_mh1_pipeline_walk("native")
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    try:
        expected = _legacy(evaluator, graph)
        token = _prepare(evaluator, graph)
        actual = _run(evaluator, graph, token)
        first_diagnostics = evaluator.mh1_l0_diagnostics
        repeated = _run(evaluator, graph, token)
        diagnostics = evaluator.mh1_l0_diagnostics
    finally:
        del evaluator
    _assert_same(actual, expected, f"evaluator legacy-only {stage}")
    _assert_same(repeated, expected, f"evaluator repeated legacy-only {stage}")
    reverse_name = "radial reverse" if stage == "r0_reverse" else "node-program reverse"
    reason = f"factored l0 requires the {reverse_name} artifact's factored entry"
    assert first_diagnostics["route"] == "legacy"
    assert first_diagnostics["fallback_reason"] == reason
    assert first_diagnostics["reverse_l0_fallback_reason"] == reason
    assert diagnostics["route"] == "legacy"
    assert diagnostics["fallback_reason"] == reason
    assert diagnostics["reverse_l0_fallback_reason"] is None
    assert all(np.all(np.isfinite(values)) for values in actual)
    assert all(np.all(np.isfinite(values)) for values in repeated)
    assert diagnostics["factored_r0_launches"] == 0
    assert diagnostics["factored_h0_launches"] == 0
    assert diagnostics["reverse_l0_route"] == "legacy"
    assert diagnostics["reverse_factored_r0_reverse_launches"] == 0
    assert diagnostics["reverse_factored_h0_reverse_launches"] == 0
    assert diagnostics["legacy_l0_r0_launches"] > 0
    assert diagnostics["legacy_l0_h0_launches"] > 0
    assert diagnostics["reverse_legacy_l0_r0_reverse_launches"] > 0
    assert diagnostics["reverse_legacy_l0_h0_reverse_launches"] > 0


def test_evaluator_direct_call_after_prepared_factored_run_stays_legacy(native_case):
    evaluator = native_case["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)
    token = _prepare(evaluator, graph)
    factored = _run(evaluator, graph, token)
    _assert_same(factored, expected, "prepared before direct")
    _assert_factored(evaluator.mh1_l0_diagnostics)
    before_direct = evaluator.mh1_l0_diagnostics

    direct = _legacy(evaluator, graph)
    _assert_same(direct, expected, "direct after prepared")
    diagnostics = evaluator.mh1_l0_diagnostics
    evidence = json.dumps(diagnostics, indent=2)
    assert diagnostics["route"] == "legacy", evidence
    assert diagnostics["fallback_reason"] is None, evidence
    assert diagnostics["factored_evaluations"] == before_direct["factored_evaluations"]
    assert diagnostics["fallback_evaluations"] == before_direct["fallback_evaluations"]
    assert diagnostics["factored_r0_launches"] == 0, evidence
    assert diagnostics["factored_h0_launches"] == 0, evidence
    assert diagnostics["legacy_l0_r0_launches"] > 0, evidence
    assert diagnostics["legacy_l0_h0_launches"] > 0, evidence
    assert diagnostics["reverse_l0_route"] == "legacy", evidence
    assert diagnostics["reverse_factored_r0_reverse_launches"] == 0, evidence
    assert diagnostics["reverse_factored_h0_reverse_launches"] == 0, evidence
    assert diagnostics["reverse_legacy_l0_r0_reverse_launches"] > 0, evidence
    assert diagnostics["reverse_legacy_l0_h0_reverse_launches"] > 0, evidence

    repeated = _run(evaluator, graph, token)
    _assert_same(repeated, direct, "prepared after direct")
    _assert_factored(evaluator.mh1_l0_diagnostics)


@pytest.mark.parametrize("case_name", ["t1", "isolated"])
def test_evaluator_factored_t1_and_isolated(native_case, case_name):
    evaluator = native_case["evaluator"]
    graph = _graph(np.zeros(64, dtype=np.int32))
    if case_name == "isolated":
        graph = _isolate(_graph(np.arange(64, dtype=np.int32) % 2), 3)
    expected = _legacy(evaluator, graph)
    token = _prepare(evaluator, graph)
    _assert_same(_run(evaluator, graph, token), expected, case_name)
    _assert_factored(evaluator.mh1_l0_diagnostics)


def test_evaluator_nonidentity_local_to_model_mapping(native_case, tmp_path_factory):
    data = dict(native_case["data"])
    indices = np.asarray(data["model_indices"], dtype=np.int32)
    permuted = dict(data)
    permuted["model_atomic_numbers"] = list(
        np.asarray(data["model_atomic_numbers"], dtype=np.int32)[::-1].tolist()
    )
    permuted["model_indices"] = indices[::-1].tolist()
    holder = _case(tmp_path_factory, label="evaluator-permuted", data=permuted)
    evaluator = holder["evaluator"]
    evaluator.set_streamed_edges("direct")
    evaluator.set_mh1_pipeline_walk("native")
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)
    token = _prepare(evaluator, graph)
    _assert_same(_run(evaluator, graph, token), expected, "permuted")
    diagnostics = evaluator.mh1_l0_diagnostics
    _assert_factored(diagnostics)
    assert diagnostics["local_to_model"] == [[0, 1], [1, 0]]
    assert diagnostics["sorted_active_model_indices"] == [0, 1]
    holder.clear()


def test_evaluator_same_size_species_mutation_replaces_selection(native_case):
    evaluator = native_case["evaluator"]
    graph_a = _graph(np.zeros(64, dtype=np.int32))
    graph_b = _graph(np.ones(64, dtype=np.int32))
    expected_b = _legacy(evaluator, graph_b)
    token_a = _prepare(evaluator, graph_a)
    _run(evaluator, graph_a, token_a)
    _assert_factored(evaluator.mh1_l0_diagnostics)
    token_b = _prepare(evaluator, graph_b)
    assert token_b != token_a
    _assert_same(_run(evaluator, graph_b, token_b), expected_b, "species mutation")
    diagnostics = evaluator.mh1_l0_diagnostics
    _assert_factored(diagnostics)
    assert diagnostics["sorted_active_model_indices"] == [1]


def test_evaluator_missing_stale_and_evicted_selection_compute_named_legacy(
    native_case,
):
    evaluator = native_case["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)

    evaluator.set_mh1_pipeline_walk("whole-module")
    token = _prepare(evaluator, graph)
    evaluator.set_mh1_pipeline_walk("native")
    before = evaluator.mh1_l0_diagnostics
    _assert_same(_run(evaluator, graph, token), expected, "missing token")
    after = evaluator.mh1_l0_diagnostics
    assert after["fallback_reason"].startswith("l0_token_missing:")
    _assert_no_timed_or_cache_work(before, after)

    token = _prepare(evaluator, graph)
    factored = _run(evaluator, graph, token)
    _assert_factored(evaluator.mh1_l0_diagnostics)
    for reason in (
        "l0_token_stale: forced species mutation",
        "l0_entry_evicted: forced",
    ):
        evaluator._invalidate_mh1_l0_selection_for_testing(reason)
        before = evaluator.mh1_l0_diagnostics
        _assert_same(_run(evaluator, graph, token), expected, reason)
        after = evaluator.mh1_l0_diagnostics
        assert after["fallback_reason"] == reason
        _assert_no_timed_or_cache_work(before, after)
        token = _prepare(evaluator, graph)
        _assert_same(_run(evaluator, graph, token), factored, "reprepared")


@pytest.mark.parametrize(
    ("failure", "prefix"),
    [
        ("walk_plan_failure: forced walk plan", "l0_prepare_unavailable:"),
        ("pair_spline_failure: forced pair spline", "l0_prepare_unavailable:"),
        (
            "workspace_allocation_failure: forced workspace allocation",
            "l0_prepare_allocation_failed:",
        ),
        (
            "workspace_layout_failure: forced workspace layout",
            "l0_prepare_unavailable:",
        ),
        ("unsupported_shape: forced layout", "l0_prepare_unavailable:"),
        ("allocation_failure: forced allocation", "l0_prepare_allocation_failed:"),
    ],
)
def test_evaluator_prepare_failures_compute_named_legacy(
    native_case, tmp_path_factory, failure, prefix
):
    species = int(failure.startswith("allocation_failure:"))
    graph = _graph(np.full(64, species, dtype=np.int32))
    expected = _legacy(native_case["evaluator"], graph)
    holder = _case(tmp_path_factory, num_elements=2, label="evaluator-prepare-failure")
    evaluator = holder["evaluator"]
    evaluator.set_streamed_edges("direct")
    evaluator.set_mh1_pipeline_walk("native")
    evaluator._arm_mh1_l0_prepare_failure_for_testing(failure)
    token = _prepare(evaluator, graph)
    prepared = evaluator.mh1_l0_diagnostics
    if failure.startswith(("walk_plan_failure:", "pair_spline_failure:", "workspace_")):
        assert prepared["workspace_bytes"] == 0, prepared
    before = prepared
    _assert_same(_run(evaluator, graph, token), expected, failure)
    after = evaluator.mh1_l0_diagnostics
    assert after["fallback_reason"].startswith(prefix)
    assert failure in after["fallback_reason"]
    _assert_no_timed_or_cache_work(before, after)
    holder.clear()


def test_evaluator_host_fp32_uses_named_legacy(native_case, tmp_path_factory):
    native = pytest.importorskip("symmetrix")
    directory = tmp_path_factory.mktemp("evaluator-host-fp32")
    model_path = directory / "model.json"
    model_path.write_text(json.dumps(native_case["data"], separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = native.MACENonlinearKokkosFloat(str(model_path))
    evaluator.set_streamed_edges("direct")
    prepare_mh1_stage_set(
        native_case["data"],
        target="host",
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float32",
    )
    evaluator.set_mh1_pipeline_walk("native")
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)
    token = _prepare(evaluator, graph)
    _assert_same(_run(evaluator, graph, token), expected, "Host/FP32 legacy")
    diagnostics = evaluator.mh1_l0_diagnostics
    assert diagnostics["route"] == "legacy"
    assert "FP64" in diagnostics["fallback_reason"]
    assert diagnostics["timed_preparations"] == 0
    assert diagnostics["timed_workspace_growth_bytes"] == 0


def test_evaluator_cache_entry_bound_retains_current_shared_owner(native_case):
    evaluator = native_case["evaluator"]
    graphs = [
        _graph(np.zeros(64, dtype=np.int32)),
        _graph(np.ones(64, dtype=np.int32)),
        _graph(np.arange(64, dtype=np.int32) % 2),
    ]
    evaluator._invalidate_mh1_l0_selection_for_testing("l0_entry_evicted: reset")
    evaluator._set_mh1_l0_cache_limits_for_testing(2, 2 * 1024**3, clear=True)
    try:
        for graph in graphs:
            token = _prepare(evaluator, graph)
            _run(evaluator, graph, token)
            _assert_factored(evaluator.mh1_l0_diagnostics)
        diagnostics = evaluator.mh1_l0_diagnostics
        assert diagnostics["cache_entries"] == 2
        assert diagnostics["cache_evictions"] >= 1
        assert diagnostics["preparations"] == 3
    finally:
        evaluator._set_mh1_l0_cache_limits_for_testing(16, 2 * 1024**3, clear=True)


def test_evaluator_cache_byte_pressure_evicts_exact_lru_entry(native_case):
    evaluator = native_case["evaluator"]
    graphs = [
        _graph(np.zeros(64, dtype=np.int32)),
        _graph(np.ones(64, dtype=np.int32)),
        _graph(np.arange(64, dtype=np.int32) % 2),
    ]
    try:
        sizes = []
        for graph in graphs:
            evaluator._invalidate_mh1_l0_selection_for_testing(
                "l0_entry_evicted: byte measurement reset"
            )
            evaluator._set_mh1_l0_cache_limits_for_testing(16, 2 * 1024**3, clear=True)
            _prepare(evaluator, graph)
            sizes.append(evaluator.mh1_l0_diagnostics["cache_bytes"])
        assert all(size > 0 for size in sizes)

        evaluator._invalidate_mh1_l0_selection_for_testing(
            "l0_entry_evicted: byte LRU reset"
        )
        evaluator._set_mh1_l0_cache_limits_for_testing(16, sum(sizes) - 1, clear=True)
        _prepare(evaluator, graphs[0])
        _prepare(evaluator, graphs[1])
        _prepare(evaluator, graphs[0])  # A is MRU; B is the exact LRU victim.
        before = evaluator.mh1_l0_diagnostics
        assert before["cache_entries"] == 2
        assert before["cache_bytes"] == sizes[0] + sizes[1]
        assert before["cache_evictions"] == 0

        _prepare(evaluator, graphs[2])
        after = evaluator.mh1_l0_diagnostics
        assert after["cache_evictions"] == before["cache_evictions"] + 1
        assert after["cache_entries"] == 2
        assert after["cache_bytes"] == sizes[0] + sizes[2]
        assert after["preparations"] == 3
    finally:
        evaluator._set_mh1_l0_cache_limits_for_testing(16, 2 * 1024**3, clear=True)


def test_evaluator_oversize_current_entry_remains_factored(native_case):
    evaluator = native_case["evaluator"]
    graph = _graph(np.ones(64, dtype=np.int32))
    expected = _legacy(evaluator, graph)
    evaluator._set_mh1_l0_cache_limits_for_testing(16, 1, clear=True)
    try:
        token = _prepare(evaluator, graph)
        _assert_same(_run(evaluator, graph, token), expected, "oversize current")
        diagnostics = evaluator.mh1_l0_diagnostics
        assert diagnostics["cache_entries"] == 1
        assert diagnostics["cache_bytes"] > 1
        _assert_factored(diagnostics)
    finally:
        evaluator._set_mh1_l0_cache_limits_for_testing(16, 2 * 1024**3, clear=True)


def test_evaluator_active_and_cache_only_in_use_markers_block_eviction(native_case):
    evaluator = native_case["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)
    evaluator._invalidate_mh1_l0_selection_for_testing(
        "l0_entry_evicted: active eviction reset"
    )
    evaluator._set_mh1_l0_cache_limits_for_testing(1, 1, clear=True)
    try:
        token = _prepare(evaluator, graph)
        resident = _run(evaluator, graph, token)
        _assert_same(resident, expected, "before active eviction")
        evaluator._evict_mh1_l0_cache_for_testing()
        before = evaluator.mh1_l0_diagnostics
        assert before["cache_entries"] == 1
        active = _run(evaluator, graph, token)
        _assert_same(active, expected, "active eviction")
        after = evaluator.mh1_l0_diagnostics
        _assert_factored(after)
        assert after["test_active_eviction_observed"]
        assert after["test_active_eviction_in_use"] == 1
        assert after["test_active_eviction_entries"] == 1
        assert after["test_active_eviction_delta"] == 0
        assert after["cache_in_use"] == 0

        evaluator._invalidate_mh1_l0_selection_for_testing(
            "l0_entry_evicted: cache-only in-use check"
        )
        before = evaluator.mh1_l0_diagnostics
        evaluator._evict_mh1_l0_cache_for_testing()
        after = evaluator.mh1_l0_diagnostics
        assert after["test_cache_only_eviction_observed"]
        assert after["test_cache_only_eviction_in_use"] == 1
        assert after["test_cache_only_eviction_entries"] == 1
        assert after["test_cache_only_eviction_delta"] == 0
        assert after["cache_entries"] == 0
        assert after["cache_evictions"] == before["cache_evictions"] + 1
    finally:
        evaluator._set_mh1_l0_cache_limits_for_testing(16, 2 * 1024**3, clear=True)


@pytest.mark.parametrize("active_types", [12, 20])
def test_evaluator_real_large_active_set_survives_forced_eviction_and_reprepares(
    multi_element_case, active_types
):
    evaluator = multi_element_case["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % active_types)
    expected = _legacy(evaluator, graph)
    evaluator._set_mh1_l0_cache_limits_for_testing(1, 1, clear=True)
    try:
        token = _prepare(evaluator, graph)
        resident = _run(evaluator, graph, token)
        _assert_same(resident, expected, f"T{active_types} resident")
        diagnostics = evaluator.mh1_l0_diagnostics
        _assert_factored(diagnostics)
        assert diagnostics["active_type_count"] == active_types
        assert diagnostics["cache_entries"] == 1
        evaluator._evict_mh1_l0_cache_for_testing()
        assert evaluator.mh1_l0_diagnostics["cache_entries"] == 1
        _assert_same(_run(evaluator, graph, token), expected, f"T{active_types} pinned")
        _assert_factored(evaluator.mh1_l0_diagnostics)

        evaluator._invalidate_mh1_l0_selection_for_testing(
            f"l0_entry_evicted: forced T{active_types} eviction"
        )
        evaluator._evict_mh1_l0_cache_for_testing()
        before = evaluator.mh1_l0_diagnostics
        evicted = _run(evaluator, graph, token)
        _assert_same(evicted, expected, f"T{active_types} evicted legacy")
        after = evaluator.mh1_l0_diagnostics
        assert after["fallback_reason"].startswith("l0_entry_evicted:")
        _assert_no_timed_or_cache_work(before, after)

        token = _prepare(evaluator, graph)
        reprepared = _run(evaluator, graph, token)
        _assert_same(reprepared, expected, f"T{active_types} reprepared")
        _assert_factored(evaluator.mh1_l0_diagnostics)
    finally:
        evaluator._set_mh1_l0_cache_limits_for_testing(16, 2 * 1024**3, clear=True)


# ---------------------------------------------------------------------------
# SM120 evaluator-native lifecycle
# ---------------------------------------------------------------------------
#
# The Host/FP64 cases above are the reference lifecycle. The cases below drive
# the same production prepare/compute dispatch (`_prepare_factorized_graph` ->
# `_compute_prepared_factorized` -> the native walk) on the SM120 CUDA arm with
# float32 pipeline tables, using the task's own owner-only artifact cache under
# `$HOME/tmp`. They skip when the CUDA/sm120 build is absent; once an arm is
# selected, every preparation or execution failure is a test failure. The
# reviewed SM120/FP32 tolerance is 2e-5 for every compared field; no bitwise
# identity is required. The FP64 case pins the named legacy fallback.


def _native():
    import symmetrix

    return symmetrix


def _sm120_require():
    native = _native()
    info = native._backend_build_info()
    if str(info["backend"]) != "cuda":
        pytest.skip("the SM120 lifecycle arms require the CUDA backend")
    if str(info.get("architecture")) != "sm120":
        pytest.skip("the SM120 lifecycle arms require an sm120 build")
    if not hasattr(native, "MACENonlinearKokkosFloat"):
        pytest.skip("the FP32 evaluator is unavailable in this extension")


def _sm120_cache_root(label):
    """The task's own owner-only artifact cache, never the shared root."""

    root = Path.home() / "tmp" / "m4-5c2-sm120-lifecycle" / label
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    assert root.stat().st_mode & 0o077 == 0, root
    return root


def _sm120_case(num_elements, label, evaluator_class, precision):
    _sm120_require()
    from test_mh1 import _make_generalized_mh1, mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")
    native = _native()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    _, data = _make_generalized_mh1(SM120_QUALIFIED_SHAPE, num_elements=num_elements)
    directory = _sm120_cache_root(f"{label}-{precision}")
    model_path = directory / "model.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    cache_root = directory / "stages"
    cache_root.mkdir(exist_ok=True)
    cache_root.chmod(0o700)
    evaluator = getattr(native, evaluator_class)(str(model_path))
    prepare_mh1_stage_set(
        data,
        target="sm_120",
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision=precision,
    )
    evaluator.set_streamed_edges("direct")
    evaluator.set_mh1_pipeline_walk("native")
    assert evaluator.mh1_pipeline_bundle_ready
    return {
        "data": data,
        "evaluator": evaluator,
        "model_path": model_path,
        "num_elements": num_elements,
    }


@pytest.fixture(scope="module")
def sm120_two_species():
    holder = _sm120_case(2, "two-species", "MACENonlinearKokkosFloat", "float32")
    yield holder
    holder.clear()


@pytest.fixture(scope="module")
def sm120_fp64():
    holder = _sm120_case(2, "fp64-legacy", "MACENonlinearKokkos", "float64")
    yield holder
    holder.clear()


@pytest.fixture(params=(12, 20), ids=("t12", "t20"))
def sm120_large_active(request):
    holder = _sm120_case(
        request.param, f"large-t{request.param}", "MACENonlinearKokkosFloat", "float32"
    )
    yield holder
    holder.clear()


def _max_abs_delta(actual, expected):
    left = np.asarray(actual, dtype=np.float64)
    right = np.asarray(expected, dtype=np.float64)
    if left.size == 0:
        return 0.0
    return float(np.max(np.abs(left - right)))


def _assert_same_sm120(actual, expected, label, tolerance=SM120_TOLERANCE):
    maxima = {}
    for name, left, right in zip(
        ("energies", "directed_forces", "forces", "stress"), actual, expected
    ):
        maxima[name] = _max_abs_delta(left, right)
        np.testing.assert_allclose(
            np.asarray(left, dtype=np.float64),
            np.asarray(right, dtype=np.float64),
            rtol=tolerance,
            atol=tolerance,
            err_msg=f"{label} {name} max_abs={maxima[name]:.3e}",
        )
    print(f"SM120 evidence {label}: {json.dumps(maxima)}")
    return maxima


def _assert_cublas_projection(diagnostics):
    """The admitted CUDA factored route is the cuBLAS Q-projection route.

    `mh1_pipeline_forward.cpp::prepare_factored_l0` admits the factored arm on
    a CUDA build only for the FP32 pipeline scalar with the binding-time device
    projection tables ready; the admitted branch runs every prepared Q level
    through the M1 cuBLAS executor and reports `l0_projection_backend =
    "cublas"`. The evaluator-native diagnostics expose the selected route and
    the factored launch counts (not the forward report's backend string), so
    the factored route together with the executor capability and the consumed
    projection levels are the observable contract for this lifecycle.
    """

    evidence = json.dumps(diagnostics, indent=2)
    assert str(_native()._backend_build_info()["backend"]) == "cuda", evidence
    assert _native()._mh1_cublas_available() is True, evidence
    assert diagnostics["basis_width"] > 0, evidence
    assert diagnostics["level_widths"], evidence


def test_sm120_factored_prepared_route_matches_direct_walk_and_stays_warm(
    sm120_two_species,
):
    evaluator = sm120_two_species["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)
    before = evaluator.mh1_l0_diagnostics

    token = _prepare(evaluator, graph)
    actual = _run(evaluator, graph, token)
    _assert_same_sm120(actual, expected, "SM120 two-species factored")
    diagnostics = evaluator.mh1_l0_diagnostics
    _assert_factored(diagnostics)
    _assert_cublas_projection(diagnostics)
    assert diagnostics["active_type_count"] == 2, json.dumps(diagnostics)
    assert diagnostics["fallback_evaluations"] == 0
    assert diagnostics["cache_hits"] + diagnostics["cache_misses"] == (
        before["cache_hits"] + before["cache_misses"] + 1
    )

    first_workspace_bytes = diagnostics["workspace_bytes"]
    repeated_token = _prepare(evaluator, graph)
    assert repeated_token == token
    warm = _run(evaluator, graph, token)
    _assert_same_sm120(warm, expected, "SM120 two-species warm")
    warm_diagnostics = evaluator.mh1_l0_diagnostics
    _assert_factored(warm_diagnostics)
    _assert_cublas_projection(warm_diagnostics)
    assert warm_diagnostics["fallback_evaluations"] == 0
    _assert_no_timed_or_cache_work(diagnostics, warm_diagnostics)
    assert warm_diagnostics["cache_hits"] == diagnostics["cache_hits"]
    assert warm_diagnostics["workspace_bytes"] == first_workspace_bytes
    assert (
        warm_diagnostics["factored_evaluations"]
        == diagnostics["factored_evaluations"] + 1
    )


def test_sm120_direct_call_after_prepared_factored_run_then_reprepares(
    sm120_two_species,
):
    evaluator = sm120_two_species["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)

    token = _prepare(evaluator, graph)
    factored = _run(evaluator, graph, token)
    _assert_same_sm120(factored, expected, "SM120 prepared before direct")
    _assert_factored(evaluator.mh1_l0_diagnostics)
    _assert_cublas_projection(evaluator.mh1_l0_diagnostics)

    direct = _legacy(evaluator, graph)
    _assert_same_sm120(direct, expected, "SM120 direct after prepared")
    diagnostics = evaluator.mh1_l0_diagnostics
    evidence = json.dumps(diagnostics, indent=2)
    assert diagnostics["factored_r0_launches"] == 0, evidence
    assert diagnostics["factored_h0_launches"] == 0, evidence
    assert diagnostics["legacy_l0_r0_launches"] > 0, evidence
    assert diagnostics["legacy_l0_h0_launches"] > 0, evidence
    assert diagnostics["reverse_l0_route"] == "legacy", evidence
    assert diagnostics["reverse_factored_r0_reverse_launches"] == 0, evidence
    assert diagnostics["reverse_factored_h0_reverse_launches"] == 0, evidence
    assert diagnostics["reverse_legacy_l0_r0_reverse_launches"] > 0, evidence
    assert diagnostics["reverse_legacy_l0_h0_reverse_launches"] > 0, evidence

    repeated = _run(evaluator, graph, token)
    _assert_same_sm120(repeated, direct, "SM120 prepared after direct")
    _assert_factored(evaluator.mh1_l0_diagnostics)
    _assert_cublas_projection(evaluator.mh1_l0_diagnostics)


def test_sm120_real_large_active_set_survives_forced_eviction_and_reprepares(
    sm120_large_active,
):
    holder = sm120_large_active
    evaluator = holder["evaluator"]
    active_types = holder["num_elements"]
    graph = _graph(np.arange(64, dtype=np.int32) % active_types)
    expected = _legacy(evaluator, graph)
    evaluator._set_mh1_l0_cache_limits_for_testing(1, 1, clear=True)
    try:
        token = _prepare(evaluator, graph)
        resident = _run(evaluator, graph, token)
        _assert_same_sm120(resident, expected, f"SM120 T{active_types} resident")
        diagnostics = evaluator.mh1_l0_diagnostics
        _assert_factored(diagnostics)
        _assert_cublas_projection(diagnostics)
        assert diagnostics["active_type_count"] == active_types
        assert diagnostics["cache_entries"] == 1
        evaluator._evict_mh1_l0_cache_for_testing()
        assert evaluator.mh1_l0_diagnostics["cache_entries"] == 1
        pinned = _run(evaluator, graph, token)
        _assert_same_sm120(pinned, expected, f"SM120 T{active_types} pinned")
        _assert_factored(evaluator.mh1_l0_diagnostics)

        evaluator._invalidate_mh1_l0_selection_for_testing(
            f"l0_entry_evicted: forced T{active_types} eviction"
        )
        evaluator._evict_mh1_l0_cache_for_testing()
        before = evaluator.mh1_l0_diagnostics
        evicted = _run(evaluator, graph, token)
        _assert_same_sm120(evicted, expected, f"SM120 T{active_types} evicted legacy")
        after = evaluator.mh1_l0_diagnostics
        assert after["fallback_reason"].startswith("l0_entry_evicted:")
        assert after["factored_r0_launches"] == 0
        assert after["factored_h0_launches"] == 0
        assert after["legacy_l0_r0_launches"] > 0
        assert after["legacy_l0_h0_launches"] > 0
        _assert_no_timed_or_cache_work(before, after)

        token = _prepare(evaluator, graph)
        reprepared = _run(evaluator, graph, token)
        _assert_same_sm120(reprepared, expected, f"SM120 T{active_types} reprepared")
        _assert_factored(evaluator.mh1_l0_diagnostics)
        _assert_cublas_projection(evaluator.mh1_l0_diagnostics)
    finally:
        evaluator._set_mh1_l0_cache_limits_for_testing(16, 2 * 1024**3, clear=True)


def test_sm120_fp64_prepared_path_selects_named_legacy(sm120_fp64):
    evaluator = sm120_fp64["evaluator"]
    graph = _graph(np.arange(64, dtype=np.int32) % 2)
    expected = _legacy(evaluator, graph)

    token = _prepare(evaluator, graph)
    actual = _run(evaluator, graph, token)
    _assert_same_sm120(actual, expected, "SM120 FP64 legacy", tolerance=1.0e-8)
    diagnostics = evaluator.mh1_l0_diagnostics
    evidence = json.dumps(diagnostics, indent=2)
    assert diagnostics["route"] == "legacy", evidence
    assert "FP32" in diagnostics["fallback_reason"], evidence
    assert diagnostics["factored_r0_launches"] == 0, evidence
    assert diagnostics["factored_h0_launches"] == 0, evidence
    assert diagnostics["legacy_l0_r0_launches"] > 0, evidence
    assert diagnostics["legacy_l0_h0_launches"] > 0, evidence
    assert diagnostics["reverse_l0_route"] == "legacy", evidence
    assert diagnostics["reverse_factored_r0_reverse_launches"] == 0, evidence
    assert diagnostics["reverse_factored_h0_reverse_launches"] == 0, evidence
    assert diagnostics["reverse_legacy_l0_r0_reverse_launches"] > 0, evidence
    assert diagnostics["reverse_legacy_l0_h0_reverse_launches"] > 0, evidence
    assert diagnostics["factored_evaluations"] == 0, evidence
    assert diagnostics["fallback_evaluations"] == 1, evidence
    assert diagnostics["timed_preparations"] == 0, evidence
    assert diagnostics["timed_workspace_growth_bytes"] == 0, evidence
