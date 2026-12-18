"""MH1 forward native cursor (Task 2).

The forward cursor is the persistent, step-addressable owner of the sequence-v3
forward transition order. These cases pin the consumer-visible contract:

- a stepped cursor and the full-forward compatibility entry agree bitwise (the
  production full forward IS the cursor's `run_all()`);
- each transition makes exactly the fields its registry row names valid, with
  route-specific validity for the factored layer-0 arm;
- the four folded forward slots appear in coverage metadata, never as no-op
  steps;
- legacy and factored routes both step and compute on the active backend;
- an unknown, pre-`begin`, backward, or already-reached `run_until` target is
  refused before any launch and leaves the workspace untouched;
- `reset()` returns to `initial` without reallocating or forgetting the
  pack/probe memos.

Every comparison goes through the Task-1 native state descriptors and native
reductions: no capture fixture is read and no device payload is downloaded for
a cursor-to-cursor verdict. The one host-payload comparison (CPU only) anchors
the cursor's own workspace against the independent full-forward entry.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from mh1_stage_set_utils import DENSITY_BETAS, prepare_mh1_stage_set
from test_mh1_pipeline_forward import (
    PROVISIONAL_BAND,
    QUALIFIED_SHAPE,
    TILED_FIXTURE_NODES,
    _backend,
    _bits,
    _build_device_case,
    _build_walk_case,
    _device_harmonics,
    _embedding_program,
    _ensure_workspace,
    _graph,
    _make_workspace,
    _native,
    _observe,
    _prepare_graph_state_precision,
    _prepared_l0,
    _tables_for,
    _widths,
    _without_stage_timing,
)
from test_mh1_pipeline_reverse import (
    STRESS_VOLUME,
    _fold_descriptor,
    _reverse_graph_state,
    _reverse_tables,
)

# The cursor's transition order (`mh1_pipeline_cursor.hpp`). `forward_complete`
# is the terminal forward accounting checkpoint; Task 3 owns the post-reverse
# `finished` state.
CURSOR_CHECKPOINTS = (
    "begin",
    "embedding",
    "h0_up",
    "h0_route",
    "r0_forward",
    "h0_forward",
    "h1_up",
    "h1_probe",
    "r1_forward",
    "h1_forward",
    "retained_product",
    "readout",
    "energy_tail",
    "forward_complete",
)

# Forward slots sequence v3 folds into later slots: coverage metadata only.
FORWARD_COVERAGE = ("c0_forward", "m0_forward", "c1_forward", "m1_forward")

# Fields each transition makes valid, by route. `h0_up`/`h1_up` carry the pack;
# `h1_probe` carries no logical field (its probe identity is process-local
# metadata); r0's validity is where the two routes diverge (the factored arm
# writes the pre-gate slab and never `messages`).
_LEGACY_VALIDITY = {
    "begin": set(),
    "embedding": {"node_embeddings"},
    "h0_up": {"l0.up"},
    "h0_route": {
        "l0.route_factored",
        "l0.route_evaluated",
        "l0.route_requested",
        "l0.projection_gemms",
        "l0.projection_backend",
    },
    "r0_forward": {"l0.messages", "l0.densities"},
    "h0_forward": {
        "l0.node_program",
        "l0.interaction_output",
        "l0.pre_gate",
    },
    "h1_up": {"l1.up"},
    "h1_probe": set(),
    "r1_forward": {"l1.messages", "l1.densities"},
    "h1_forward": {
        "l1.node_program",
        "l1.interaction_output",
        "l1.pre_gate",
    },
    # The retained basis is not a compare-visible state field: the composition
    # publishes `retained_layer_products`, which the state view does not carry.
    "retained_product": set(),
    "readout": {
        "l0.node_program_adjoint",
        "l1.node_program_adjoint",
        "node_energies",
    },
    "energy_tail": set(),
    "forward_complete": set(),
}

_FACTORED_VALIDITY = {
    **_LEGACY_VALIDITY,
    "r0_forward": {"l0.densities", "l0.pre_gate"},
    "h0_forward": {"l0.node_program", "l0.interaction_output"},
}

# Raw resource generations are process-local ownership, staleness, memoization,
# and same-session transition-integrity metadata. They are never compare-visible
# logical fields; `field_signatures()` still reduces them for transition checks.
_PROCESS_LOCAL_GENERATION_FIELDS = (
    "l0.pack_generation",
    "l1.pack_generation",
    "l1.probe_generation",
    "l1.probe_artifact_generation",
    "reverse.h0_validation_generation",
    "reverse.h0_validation_artifact_generation",
)

BITWISE = {"atol": 0.0, "rtol": 0.0}
HOST_TOLERANCE = 1.0e-8
DEVICE_TOLERANCE = 2.0e-5


def _backend_name():
    backend = _backend()
    if backend in {"cuda", "hip"}:
        native = _native()
        if not native._kokkos_is_initialized():
            native._init_kokkos()
        environment = native._execution_device_execution_environment()
        target = str(environment["architecture"])
        assert target.startswith("sm_" if backend == "cuda" else "gfx")
        return target
    return "host"


def _backend_tolerance():
    if _backend() in {"cuda", "hip"}:
        return DEVICE_TOLERANCE
    return HOST_TOLERANCE


def _precision_dtype(precision):
    return np.float64 if precision == "float64" else np.float32


def _build_hip_cursor_case(tmp_path_factory):
    """Build the same cursor fixture through HIP's production bundle path."""

    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation
    from test_mh1 import _make_generalized_mh1

    native = _native()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-cursor-hip")
    model_path = directory / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = native.MACENonlinearKokkosFloat(str(model_path))
    resolved = prepare_mh1_stage_set(
        data,
        target=_backend_name(),
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float32",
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
def cursor_walk(tmp_path_factory):
    """One live qualified bundle for the active backend (own finalizer)."""

    backend = _backend()
    if backend == "cpu":
        holder = _build_walk_case(tmp_path_factory)
    elif backend == "cuda":
        holder = _build_device_case(
            tmp_path_factory,
            "mh1-cursor-sm120",
            _native().MACENonlinearKokkosFloat,
            "float32",
        )
    elif backend == "hip":
        holder = _build_hip_cursor_case(tmp_path_factory)
    else:
        pytest.skip(f"the MH1 forward cursor is not qualified on {backend!r}")
    yield holder
    evaluator = holder["evaluator"]
    holder.clear()
    del evaluator


def _fp64_case(walk, tmp_path_factory):
    """An independent FP64 host evaluator + bundle (the host factored arm)."""

    native = _native()
    if not hasattr(native, "MACENonlinearKokkos"):
        pytest.skip("the FP64 evaluator is unavailable in this extension")
    evaluator = native.MACENonlinearKokkos(str(walk["model_path"]))
    cache_root = tmp_path_factory.mktemp("mh1-cursor-factored-cache")
    cache_root.chmod(0o700)
    prepared = prepare_mh1_stage_set(
        walk["data"],
        target="host",
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float64",
    )
    assert evaluator.mh1_pipeline_bundle_ready
    return {
        "evaluator": evaluator,
        "records": {
            stage: dict(record) for stage, record in prepared["stages"].items()
        },
    }


@pytest.fixture(scope="module")
def route_cases(cursor_walk, tmp_path_factory):
    """The legacy and factored evaluator/precision pairs for this backend."""

    if _backend() == "cpu":
        # The Task-1 native comparison requires matching dtype descriptors, so
        # both route arms run on the independent FP64 evaluator/precision; the
        # cross-route comparison is then descriptor-compatible and native.
        fp64 = _fp64_case(cursor_walk, tmp_path_factory)
        routes = {
            "legacy": {"evaluator": fp64["evaluator"], "precision": "float64"},
            "factored": {"evaluator": fp64["evaluator"], "precision": "float64"},
        }
        yield routes
        routes.clear()
        evaluator = fp64["evaluator"]
        fp64.clear()
        del evaluator
    else:
        # The SM120 factored arm is FP32: the legacy and factored routes share
        # one evaluator, differing only in the requested route.
        routes = {
            "legacy": {"evaluator": cursor_walk["evaluator"], "precision": "float32"},
            "factored": {"evaluator": cursor_walk["evaluator"], "precision": "float32"},
        }
        yield routes
        routes.clear()


def _graph_harmonics(evaluator, graph, precision):
    graph_state, harmonics = _prepare_graph_state_precision(evaluator, graph, precision)
    if _backend() in {"cuda", "hip"}:
        harmonics = _device_harmonics(graph)
    return graph_state, np.ascontiguousarray(
        harmonics, dtype=_precision_dtype(precision)
    )


def _configure_reverse(
    walk,
    evaluator,
    cursor,
    graph,
    *,
    precision,
    request_factored=False,
    volume=STRESS_VOLUME,
    reverse_tables=None,
):
    """Bind reverse inputs to a forward cursor without rebuilding its workspace."""

    graph_state = _reverse_graph_state(
        walk, graph, precision=precision, evaluator=evaluator
    )
    dtype = _precision_dtype(precision)
    harmonics = np.ascontiguousarray(graph_state["harmonics"], dtype=dtype)
    if reverse_tables is None:
        reverse_tables = _reverse_tables(walk, graph_state, precision=precision)
    instructions, path_weights = _fold_descriptor(
        walk["preparation"], precision=precision
    )
    evaluator._mh1_pipeline_configure_reverse(
        cursor,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        np.ascontiguousarray(graph["xyz"], dtype=np.float64),
        harmonics,
        reverse_tables,
        instructions,
        path_weights,
        volume,
        request_factored,
    )


def _make_cursor(
    walk,
    evaluator,
    graph,
    *,
    precision,
    request_factored=False,
    prepared_l0=None,
    use_bound=False,
    workspace=None,
    reverse=False,
    reverse_volume=STRESS_VOLUME,
    reverse_tables=None,
    shared_harmonics=None,
    retain_candidate_topology=False,
):
    """One persistent cursor over a live workspace (and its marshalled plan)."""

    graph_state, harmonics = _graph_harmonics(evaluator, graph, precision)
    if shared_harmonics is not None:
        harmonics = np.ascontiguousarray(
            shared_harmonics, dtype=_precision_dtype(precision)
        )
    tables = _tables_for(walk, graph_state, precision=precision)
    program = _embedding_program(walk["data"], precision=precision)
    if harmonics.ndim != 2:
        harmonics = harmonics.reshape(graph["num_edges"], -1)
    if workspace is None:
        workspace = _make_workspace(walk, graph, precision=precision)
    else:
        _ensure_workspace(workspace, walk, graph)
    if retain_candidate_topology:
        positions = np.zeros(3 * graph["num_nodes"], dtype=np.float64)
        candidate_geometry = (
            graph["sources"],
            graph["num_neigh"],
            graph["neigh_types"],
            positions,
            positions,
            np.ascontiguousarray(graph["xyz"], dtype=np.float64).reshape(-1),
            np.eye(3, dtype=np.float64),
            np.eye(3, dtype=np.float64),
            np.zeros(3, dtype=np.int32),
        )
    else:
        candidate_geometry = (None,) * 9
    cursor = evaluator._mh1_pipeline_forward_cursor(
        workspace,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        harmonics,
        *candidate_geometry,
        program["model_indices"],
        program["instructions"],
        program["path_weights"],
        program["weights"],
        program["output_mask"],
        tables,
        prepared_l0,
        request_factored,
        use_bound,
    )
    if reverse:
        _configure_reverse(
            walk,
            evaluator,
            cursor,
            graph,
            precision=precision,
            request_factored=request_factored,
            volume=reverse_volume,
            reverse_tables=reverse_tables,
        )
    return cursor, workspace


def _valid_fields(view):
    return {name for name, field in view["fields"].items() if field["valid"]}


def _assert_forward_policy(view):
    """Every forward field declares the reference bitwise policy.

    The ``sm_120`` declaration is unconditional: the comparison lookup resolves
    every CUDA ``sm_<arch>`` name through that class. A CUDA or HIP build also
    declares the runtime's own backend name, which on ``sm_120`` is the same
    key, so the key set is exactly the reference key there.
    """

    backend_name = _backend_name()
    assert view["backend"] == backend_name
    assert view["fields"], "a forward state view must declare its fields"
    expected = {"sm_120"}
    if _backend() in {"cuda", "hip"}:
        expected.add(backend_name)
    for name, field in view["fields"].items():
        assert (
            field["determinism"] == "deterministic"
        ), f"{name}: forward fields are never atomic/atomic-dependent"
        declared = field["declared_policies"]
        assert set(declared) == expected, f"{name}: {sorted(declared)}"
        for key in expected:
            assert declared[key]["atol"] == 0.0, (name, key)
            assert declared[key]["rtol"] == 0.0, (name, key)


def _assert_no_payload_download(report, label):
    assert report["device_to_host_payload_bytes"] == 0, label


def _assert_states_bitwise(development, reference, label, fields=None):
    report = development.compare(reference, BITWISE, fields)
    _assert_no_payload_download(report, label)
    assert report["structural_errors"] == [], (label, report["structural_errors"])
    for name in report["failing_fields"]:
        field = report["fields"][name]
        print(
            f"{label}: {name}: index={field['first_mismatch_index']} "
            f"reference={field['first_reference']} candidate={field['first_candidate']} "
            f"max_abs={field['max_abs_error']}"
        )
    assert report["failing_fields"] == [], (
        label,
        {
            name: {
                key: report["fields"][name][key]
                for key in (
                    "compared_elements",
                    "first_mismatch_index",
                    "first_reference",
                    "first_candidate",
                    "max_abs_error",
                )
            }
            for name in report["failing_fields"]
        },
    )
    assert report["ok"], label
    return report


def _assert_states_within(development, reference, tolerance, label, fields=None):
    report = development.compare(
        reference, {"atol": tolerance, "rtol": tolerance}, fields
    )
    _assert_no_payload_download(report, label)
    assert report["structural_errors"] == [], (label, report["structural_errors"])
    selected = report["fields"] if fields is None else fields
    for name in selected:
        field = report["fields"][name]
        if field["exact"]:
            assert field["policy_source"] == "exact", (label, name, field)
            continue
        assert field["policy_source"] == "override", (label, name, field)
        assert field["atol"] == tolerance, (label, name, field)
        assert field["rtol"] == tolerance, (label, name, field)
    assert report["failing_fields"] == [], (
        label,
        {name: report["fields"][name] for name in report["failing_fields"]},
    )
    assert report["ok"], label
    return report


def _assert_workspace_payload_bitwise(left, right, graph, walk, label):
    """CPU-only anchor: the two live workspaces hold the same final payload."""

    if _backend() != "cpu":
        return
    widths = _widths(walk["preparation"])
    left_observed = _observe(left, graph, widths)
    right_observed = _observe(right, graph, widths)
    assert np.array_equal(
        np.asarray(left_observed["energies"]).view(np.uint64),
        np.asarray(right_observed["energies"]).view(np.uint64),
    ), f"{label}: energies differ bitwise"
    for layer in (0, 1):
        for name in ("densities", "pre_gate", "interaction_output", "node_program"):
            assert np.array_equal(
                _bits(left_observed["layers"][layer][name]),
                _bits(right_observed["layers"][layer][name]),
            ), f"{label}: layer {layer} {name} differs bitwise"
    for layer in (0, 1):
        left_state = left.payload.layer(layer)
        right_state = right.payload.layer(layer)
        for name in ("messages", "densities", "node_program"):
            assert np.array_equal(
                _bits(getattr(left_state, name)),
                _bits(getattr(right_state, name)),
            ), f"{label}: layer {layer} {name} payload differs"
        left_up = left.layer_scratch(layer)["up"]
        right_up = right.layer_scratch(layer)["up"]
        assert np.array_equal(
            _bits(left_up), _bits(right_up)
        ), f"{label}: layer {layer} up payload differs"


@pytest.mark.parametrize(
    "label,block_size,num_nodes",
    [("small", 64, 256), ("multiblock", 1024, 256), ("scale-512", 1024, 512)],
)
def test_forward_cursor_matches_full_forward_under_route_policy(
    cursor_walk, label, block_size, num_nodes
):
    """The stepped cursor and the full-forward entry agree bitwise, field by field."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    precision = "float32"
    graph = _graph(label, block_size, num_nodes)

    # 1. The independent full-forward control: the real production entry, and
    #    the native state capture of the workspace it filled.
    full_report, full_state, full_workspace = _full_forward_state(
        walk, evaluator, graph, precision=precision
    )
    assert full_state.checkpoint == "forward_complete"

    # 2. The same transitions stepped one at a time on a fresh workspace.
    cursor_step, workspace_step = _make_cursor(
        walk, evaluator, graph, precision=precision
    )
    for name in CURSOR_CHECKPOINTS:
        info = cursor_step.step()
        assert info["checkpoint"] == name
        assert cursor_step.position() == name
    cursor_report_step = cursor_step.report()

    # 3. The accounting and the stepped/full state agree; the state reference is
    #    the full-forward workspace's own native capture, never another cursor.
    assert _without_stage_timing(cursor_report_step) == _without_stage_timing(
        full_report
    ), f"{label}: stepped report differs from the full-forward entry"
    _assert_forward_policy(cursor_step.state_view())
    _assert_states_bitwise(cursor_step, full_state, f"{label}: stepped vs full")
    _assert_workspace_payload_bitwise(
        full_workspace, workspace_step, graph, walk, f"{label}: payload"
    )


def test_forward_cursor_declares_the_reference_policy_key_set(
    cursor_walk,
):
    """The declared policy key set is the reference key plus the runtime name.

    ``sm_120`` is declared unconditionally because every CUDA ``sm_<arch>``
    name resolves through its comparison class; a device build adds its own
    derived backend name, and on ``sm_120`` that is the same key, so the key
    set there is unchanged. The forward view is declarative, so this holds
    before the first transition.
    """

    graph = _graph("cursor-forward-policy", 64, 64)
    cursor, _ = _make_cursor(
        cursor_walk, cursor_walk["evaluator"], graph, precision="float32"
    )
    view = cursor.state_view()
    _assert_forward_policy(view)
    keys = {
        key for field in view["fields"].values() for key in field["declared_policies"]
    }
    expected = {"sm_120"}
    if _backend() in {"cuda", "hip"}:
        expected.add(_backend_name())
    assert keys == expected, sorted(keys)


def test_forward_cursor_exposes_up_probe_radial_and_readout_states(cursor_walk):
    """Every transition makes exactly its registry row valid; warm probes memoize."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    precision = "float32"
    graph = _graph("cursor-states", 1024, 64)
    widths = _widths(walk["preparation"])
    nodes = int(graph["num_nodes"])
    cursor, workspace = _make_cursor(walk, evaluator, graph, precision=precision)

    expected = set()
    for name in CURSOR_CHECKPOINTS:
        info = cursor.step()
        # The retention seam computes the composed per-layer product only when
        # a consumer asked for the features; this walk installs no publisher,
        # so the step is a declared no-op rather than an executed transition.
        seam_no_op = name == "retained_product"
        assert info["executed"] is (not seam_no_op)
        assert info["memoized"] is False
        expected |= _LEGACY_VALIDITY[name]
        view = cursor.state_view()
        assert view["checkpoint"] == name
        assert (
            _valid_fields(view) == expected
        ), f"{name}: valid field set differs: {sorted(_valid_fields(view) ^ expected)}"
        for field_name, field in view["fields"].items():
            assert field["capacity_elements"] >= field["active_elements"], field_name
            assert field["capacity_elements"] >= int(
                np.prod(field["shape"])
            ), field_name
        # The layer-1 densities appear only once the radial stage wrote them.
        if name in ("h0_up", "r0_forward"):
            assert not view["fields"]["l1.densities"]["valid"]
        if name == "h0_up":
            assert view["fields"]["l0.up"]["shape"] == [nodes, widths[0]["up"]]
            assert view["fields"]["l0.up"]["active_elements"] == (
                nodes * int(widths[0]["up"])
            )
            assert "l0.pack_generation" not in view["fields"]
        if name == "r0_forward":
            assert view["fields"]["l0.messages"]["shape"] == [
                nodes,
                widths[0]["messages"],
            ]
            assert view["fields"]["l0.densities"]["shape"] == [nodes]
        if name == "h0_forward":
            assert view["fields"]["l0.pre_gate"]["shape"] == [
                nodes,
                widths[0]["pre_gate"],
            ]
        if name == "readout":
            assert view["fields"]["node_energies"]["dtype"] == "float64"
            assert view["fields"]["node_energies"]["partial_validity"] == "readout_seed"
        if name == "energy_tail":
            assert view["fields"]["node_energies"]["partial_validity"] == ""

    metadata = cursor.state_metadata()
    assert metadata["l0_pack_generation"] == metadata["bundle_generation"]
    assert metadata["l1_pack_generation"] == metadata["bundle_generation"]
    assert metadata["h1_probe_generation"] == metadata["bundle_generation"]
    assert metadata["h1_probe_artifact_generation"] == 0
    assert metadata["l0_route"] == "legacy"

    # A second cursor on the warm workspace must rerun no validation and no
    # pack, and its memoized probe step is still a reported checkpoint.
    warm, _ = _make_cursor(
        walk, evaluator, graph, precision=precision, workspace=workspace
    )
    warm.run_until("h1_up")
    before_signatures = warm.field_signatures()
    before_report = warm.report()
    info = warm.step()
    assert info == {
        "checkpoint": "h1_probe",
        "executed": False,
        "memoized": True,
    }
    # A memoized transition launches nothing and touches no valid payload: the
    # fields that were valid before the step keep their exact checksums. The
    # probe identity is process-local metadata, not a compare-visible field.
    after_signatures = warm.field_signatures()
    for name, signature in before_signatures.items():
        assert after_signatures[name] == signature, f"memoized probe mutated {name}"
    assert warm.report() == before_report
    warm_report = warm.run_all()
    assert warm_report["up_validation_launches"] == 0
    assert warm_report["linear_parameter_packs"] == 0
    assert warm_report["node_program_launches"] == 2


def test_resource_generations_are_metadata_not_compared_fields(cursor_walk):
    """Process-local generations stay metadata and transition-integrity inputs."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-generation-metadata", 64, 64)
    cursor, _workspace = _make_cursor(
        walk, evaluator, graph, precision="float32", reverse=True
    )
    cursor.run_all()
    assert cursor.finished

    view = cursor.state_view()
    assert view["checkpoint"] == "finished"
    for name in _PROCESS_LOCAL_GENERATION_FIELDS:
        assert name not in view["fields"], name
        assert name not in _valid_fields(view), name

    metadata = cursor.state_metadata()
    for name in (
        "bundle_generation",
        "l0_pack_generation",
        "l1_pack_generation",
        "h1_probe_generation",
        "h1_probe_artifact_generation",
    ):
        assert name in metadata, name
    assert metadata["l0_pack_generation"] == metadata["bundle_generation"]
    assert metadata["l1_pack_generation"] == metadata["bundle_generation"]
    assert metadata["h1_probe_generation"] == metadata["bundle_generation"]
    assert metadata["h1_probe_artifact_generation"] == 0

    # Deterministic route scalars and completion stay exact logical fields.
    for name in (
        "l0.route_factored",
        "l0.route_evaluated",
        "l0.route_requested",
        "l0.projection_gemms",
        "l0.projection_backend",
        "finished",
    ):
        assert view["fields"][name]["valid"] is True, name

    # Same-session transition integrity still reduces every resource identity:
    # a read-only declaration on a generation remains observable as a mutation.
    signatures = cursor.field_signatures()
    assert set(_PROCESS_LOCAL_GENERATION_FIELDS) <= set(signatures)


def test_forward_superseded_slots_are_coverage_only(cursor_walk):
    """The folded forward slots are coverage metadata, never no-op steps."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-coverage", 64, 64)
    cursor, _workspace = _make_cursor(walk, evaluator, graph, precision="float32")
    assert cursor.checkpoints() == list(CURSOR_CHECKPOINTS)
    assert len(cursor.checkpoints()) == 14
    assert cursor.coverage() == list(FORWARD_COVERAGE)
    for name in FORWARD_COVERAGE:
        assert name not in cursor.checkpoints()
    assert cursor.position() == "initial"
    for name in CURSOR_CHECKPOINTS:
        assert cursor.step()["checkpoint"] == name
    assert cursor.position() == "forward_complete"
    assert cursor.coverage() == list(FORWARD_COVERAGE)
    with pytest.raises(ValueError):
        cursor.step()


def test_candidate_retaining_factored_cursor_uses_host_topology(
    cursor_walk, route_cases
):
    """CUDA factored setup must not dereference device candidate mirrors."""

    walk = cursor_walk
    graph = _graph("cursor-retained-candidates-factored", 1024, 64)
    selected = route_cases["factored"]
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    cursor, _workspace = _make_cursor(
        walk,
        selected["evaluator"],
        graph,
        precision=selected["precision"],
        prepared_l0=prepared_l0,
        request_factored=True,
        retain_candidate_topology=True,
    )
    report = cursor.run_until("r0_forward")
    if _backend() == "hip":
        assert report["l0_route"] == "legacy"
        assert report["l0_fallback_reason"].startswith(
            "factored l0 requires a host or CUDA build"
        )
    else:
        assert report["l0_route"] == "factored"
        assert report["l0_fallback_reason"] == ""
    assert cursor.active_edges() == graph["num_edges"]


def test_factored_and_legacy_forward_cursor_routes(cursor_walk, route_cases):
    """Both routes step and compute; their validity boundaries stay distinct."""

    walk = cursor_walk
    graph = _graph("cursor-routes", 1024, 64)
    tolerance = _backend_tolerance()

    # ---- legacy route ----------------------------------------------------
    legacy = route_cases["legacy"]
    cursor_legacy, _workspace_legacy = _make_cursor(
        walk, legacy["evaluator"], graph, precision=legacy["precision"]
    )
    cursor_legacy.run_until("r0_forward")
    view = cursor_legacy.state_view()
    assert view["fields"]["l0.pre_gate"]["valid"] is False
    assert view["fields"]["l0.messages"]["valid"] is True
    cursor_legacy.run_all()
    legacy_report = cursor_legacy.report()
    assert legacy_report["l0_route"] == "legacy"
    assert legacy_report["legacy_l0_r0_launches"] == 1
    assert legacy_report["legacy_l0_h0_launches"] == 1
    assert legacy_report["factored_r0_launches"] == 0
    assert legacy_report["factored_h0_launches"] == 0
    legacy_state = cursor_legacy.capture_state()

    # ---- factored route --------------------------------------------------
    factored = route_cases["factored"]
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    cursor_factored, _workspace_factored = _make_cursor(
        walk,
        factored["evaluator"],
        graph,
        precision=factored["precision"],
        prepared_l0=prepared_l0,
        request_factored=True,
    )
    cursor_factored.run_until("r0_forward")
    view = cursor_factored.state_view()
    hip_fallback = _backend() == "hip"
    if hip_fallback:
        # The approved HIP disposition refuses the factored arm by name and
        # steps the legacy route, so the factored request is reported as a
        # fallback and the legacy fields carry the state.
        assert view["fields"]["l0.pre_gate"]["valid"] is False
        assert view["fields"]["l0.messages"]["valid"] is True
    else:
        assert view["fields"]["l0.pre_gate"]["valid"] is True
        assert view["fields"]["l0.messages"]["valid"] is False
    metadata = cursor_factored.state_metadata()
    if hip_fallback:
        assert metadata["l0_route"] == "legacy"
        assert metadata["l0_route_reason"].startswith(
            "factored l0 requires a host or CUDA build"
        )
        assert metadata["l0_route_requested"] is True
        # The route decision is evaluated even when it refuses the factored
        # arm; `evaluated` reports the decision, not a factored launch.
        assert metadata["l0_route_evaluated"] is True
    else:
        assert metadata["l0_route"] == "factored"
        assert metadata["l0_route_reason"] == ""
        assert metadata["l0_route_requested"] is True
        assert metadata["l0_route_evaluated"] is True
    factored_report_stepped = cursor_factored.run_all()
    if hip_fallback:
        assert factored_report_stepped["l0_route"] == "legacy"
        assert factored_report_stepped["l0_fallback_reason"].startswith(
            "factored l0 requires a host or CUDA build"
        )
        assert factored_report_stepped["factored_r0_launches"] == 0
        assert factored_report_stepped["factored_h0_launches"] == 0
        assert factored_report_stepped["legacy_l0_r0_launches"] == 1
        assert factored_report_stepped["legacy_l0_h0_launches"] == 1
    else:
        assert factored_report_stepped["l0_route"] == "factored"
        assert factored_report_stepped["l0_fallback_reason"] == ""
        assert factored_report_stepped["factored_r0_launches"] == 1
        assert factored_report_stepped["factored_h0_launches"] == 1
        assert factored_report_stepped["legacy_l0_r0_launches"] == 0
        assert factored_report_stepped["legacy_l0_h0_launches"] == 0
        assert factored_report_stepped["projection_gemms"] == len(prepared_l0["Q"])
        expected_backend = "cublas" if _backend() in {"cuda", "hip"} else "host-kokkos"
        assert factored_report_stepped["l0_projection_backend"] == expected_backend
    view = cursor_factored.state_view()
    if not hip_fallback:
        assert (
            view["fields"]["l0.messages"]["valid"] is False
        ), "factored layer-0 messages are never written and must stay invalid"
    # ---- each route's stepped arm matches the real full-forward control on
    #      its own workspace, bitwise (host and SM120 alike)
    legacy_full_report, legacy_full_state, _ = _full_forward_state(
        walk, legacy["evaluator"], graph, precision=legacy["precision"]
    )
    assert _without_stage_timing(legacy_report) == _without_stage_timing(
        legacy_full_report
    ), "legacy: stepped report differs from the full-forward entry"
    _assert_states_bitwise(cursor_legacy, legacy_full_state, "legacy full vs stepped")
    _assert_states_within(
        cursor_legacy,
        legacy_full_state,
        tolerance,
        "legacy full vs stepped with global override",
    )

    factored_full_report, factored_full_state, _ = _full_forward_state(
        walk,
        factored["evaluator"],
        graph,
        precision=factored["precision"],
        prepared_l0=prepared_l0,
        request_factored=True,
    )
    assert factored_full_report["l0_route"] == (
        "legacy" if hip_fallback else "factored"
    )
    assert _without_stage_timing(factored_report_stepped) == _without_stage_timing(
        factored_full_report
    ), "factored: stepped report differs from the full-forward entry"
    _assert_states_bitwise(
        cursor_factored, factored_full_state, "factored full vs stepped"
    )
    _assert_forward_policy(cursor_factored.state_view())

    # ---- the two routes compute the same physical state within tolerance
    _assert_states_within(
        cursor_factored,
        legacy_state,
        tolerance,
        "factored vs legacy",
        fields=[
            "node_energies",
            "l0.pre_gate",
            "l0.interaction_output",
            "l0.node_program",
            "l1.node_program",
        ],
    )

    # ---- a requested route without prepared tables names the legacy fallback
    fallback, _ = _make_cursor(
        walk,
        factored["evaluator"],
        graph,
        precision=factored["precision"],
        prepared_l0=None,
        request_factored=True,
    )
    fallback_report = fallback.run_all()
    assert fallback_report["l0_route"] == "legacy"
    assert fallback_report["l0_fallback_reason"]
    assert fallback_report["legacy_l0_r0_launches"] == 1
    assert fallback_report["legacy_l0_h0_launches"] == 1
    assert fallback.state_metadata()["l0_route_reason"]


def test_swap_factored_alias_modules_are_consulted_and_launched(
    cursor_walk, route_cases, tmp_path
):
    """A genuinely requested factored route uses swapped forward/reverse aliases."""

    from symmetrix.mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact

    walk = cursor_walk
    factored = route_cases["factored"]
    evaluator = factored["evaluator"]
    precision = factored["precision"]
    graph = _graph("cursor-swap-factored", 1024, 64)
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    cursor, _workspace = _make_cursor(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=True,
    )
    manifest = evaluator.mh1_pipeline_bundle_manifest
    cache_root = tmp_path / "swap-cache"
    cache_root.mkdir(mode=0o700)

    def swap_request(stage):
        admitted = manifest["stages"][stage]
        record = prepare_mh1_pipeline_stage_artifact(
            walk["data"],
            stage,
            variant=admitted["variant"],
            cache_root=cache_root,
            target=admitted["target"],
            evaluator=evaluator,
            precision=precision,
            _stage_fingerprint=admitted["stage_fingerprint"],
        )
        topology = record["topology"]
        if not isinstance(topology, str):
            topology = json.dumps(topology, separators=(",", ":"), sort_keys=True)
        return {
            "stage": stage,
            "path": record["path"],
            "artifact_id": record["artifact_id"],
            "stage_fingerprint": record["stage_fingerprint"],
            "cache_key": record["cache_key"],
            "artifact_sha256": record.get("so_sha256") or record["cubin_sha256"],
            "target": record["target"],
            "variant": record["variant"],
            "topology": topology,
            "access": record["access"],
            "access_sha256": record["access_sha256"],
            "stage_code": int(record["stage_code"]),
            "source_free": bool(record.get("source_free", False)),
        }

    swaps = {
        stage: swap_request(stage)
        for stage in ("r0_forward", "h0_forward", "r0_reverse", "h0_reverse")
    }
    mismatched = dict(swaps["r0_forward"])
    mismatched["target"] = "gfx1151" if _backend_name() != "gfx1151" else "sm_120"
    with pytest.raises(ValueError) as error:
        cursor._swap_stage(mismatched)
    message = str(error.value)
    assert mismatched["target"] in message
    assert _backend_name() in message
    for stage, request in swaps.items():
        cursor._swap_stage(request)
        assert cursor._launched_module_path(stage) == ""
        assert cursor._preflight_module_path(stage) == ""

    cursor.run_until("h0_route")
    metadata = cursor.state_metadata()
    assert metadata["l0_route_requested"] is True
    if _backend() == "hip":
        assert metadata["l0_route"] == "legacy"
        assert metadata["l0_route_reason"].startswith(
            "factored l0 requires a host or CUDA build"
        )
    else:
        assert metadata["l0_route"] == "factored"
    for stage, request in swaps.items():
        assert cursor._preflight_module_path(stage) == request["path"]
        # Consultation is not launch evidence.
        assert cursor._launched_module_path(stage) == ""

    cursor.run_until("r0_forward")
    assert cursor._launched_module_path("r0_forward") == swaps["r0_forward"]["path"]
    cursor.run_until("h0_forward")
    assert cursor._launched_module_path("h0_forward") == swaps["h0_forward"]["path"]
    # The reverse aliases were consulted by the preflight only.
    assert cursor._launched_module_path("r0_reverse") == ""
    assert cursor._launched_module_path("h0_reverse") == ""


def test_forward_cursor_rejects_invalid_run_until_before_work(cursor_walk):
    """Refused targets raise before any launch and mutate nothing."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-run-until", 64, 64)
    cursor, workspace = _make_cursor(walk, evaluator, graph, precision="float32")

    def _snapshot_identity():
        return (
            cursor.position(),
            cursor.report(),
            cursor.allocation_generations(),
            workspace.bytes,
            cursor.field_signatures(),
            cursor.state_view(),
        )

    def _assert_refused(checkpoint, match):
        before = _snapshot_identity()
        state = cursor.capture_state()
        with pytest.raises(ValueError, match=match):
            cursor.run_until(checkpoint)
        assert _snapshot_identity() == before
        # The Task-1 transition contract sees no change at all (identical
        # pre/post descriptors over untouched buffers).
        assert cursor.verify_transition(state, cursor.capture_state(), checkpoint) == []
        _assert_states_bitwise(cursor, state, f"refused run_until {checkpoint}")

    _assert_refused("not_a_checkpoint", "unknown checkpoint")
    _assert_refused("initial", "runnable forward checkpoint")

    assert cursor.step()["checkpoint"] == "begin"
    _assert_refused("begin", "advance only")

    cursor.run_until("forward_complete")
    assert cursor.position() == "forward_complete"
    _assert_refused("forward_complete", "advance only")


def test_walk_keeps_the_host_mirror_lazy(cursor_walk):
    """A walk neither allocates nor fills the equivalent-size host mirror.

    The mirror exists to serve a view or an environment assignment, not the
    walk itself: at 5,000 atoms an eager mirror was 3,901 MiB of host memory
    no walk read. Only the buffers whose contents a host-side assembly step
    actually reads may be materialised, so the mirror stays a small fraction
    of the carrier instead of duplicating it.
    """

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-lazy-mirror", 64, 64)
    cursor, workspace = _make_cursor(walk, evaluator, graph, precision="float32")
    # Session preparation writes model-static tables through their mirrors;
    # those are assembly-side and stay materialised.
    before = workspace.mirror_bytes

    cursor.run_all()

    if _native()._kokkos_default_execution_space() in ("OpenMP", "Serial"):
        # Host builds alias the launch view; there is never a mirror.
        assert workspace.mirror_bytes == 0
        return

    carrier = workspace.bytes
    materialised = workspace.mirror_bytes
    assert materialised - before < carrier // 100, (
        "the walk materialised "
        + str(materialised - before)
        + " bytes of host mirror on top of the "
        + str(before)
        + " the session prepared"
    )
    assert materialised * 10 < carrier, (
        "the walk materialised "
        + str(materialised)
        + " of "
        + str(carrier)
        + " bytes of host mirror; the mirror is not lazy"
    )

    # A view names the walk's own values, and materialising it is counted
    # apart from the launch-side allocation rather than folded into it.
    densities = workspace.payload.layer(1).densities
    assert np.all(np.isfinite(densities))
    assert np.count_nonzero(densities) > 0
    assert workspace.mirror_bytes == materialised + densities.size * densities.itemsize
    assert workspace.bytes == carrier + densities.size * densities.itemsize


def test_forward_cursor_reset_preserves_preparation_and_memos(cursor_walk):
    """Reset returns to initial without reallocation and keeps the memos."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-reset", 64, 64)
    cursor, workspace = _make_cursor(walk, evaluator, graph, precision="float32")
    cold_report = cursor.run_all()
    assert cold_report["linear_parameter_packs"] == 2
    assert cold_report["up_validation_launches"] == 1
    assert cold_report["node_program_launches"] == 3
    allocations = cursor.allocation_generations()
    workspace_bytes = workspace.bytes
    metadata = cursor.state_metadata()

    cursor.reset()
    assert cursor.position() == "initial"
    blank_view = cursor.state_view()
    assert _valid_fields(blank_view) == set()
    blank_report = cursor.report()
    assert blank_report["order"] == []
    assert blank_report["node_program_launches"] == 0
    assert blank_report["linear_parameter_packs"] == 0
    assert blank_report["up_validation_launches"] == 0
    assert cursor.allocation_generations() == allocations
    assert workspace.bytes == workspace_bytes
    reset_metadata = cursor.state_metadata()
    assert reset_metadata["l0_pack_generation"] == metadata["l0_pack_generation"]
    assert reset_metadata["l1_pack_generation"] == metadata["l1_pack_generation"]
    assert reset_metadata["h1_probe_generation"] == metadata["h1_probe_generation"]
    assert reset_metadata["l0_route_evaluated"] is False

    # The preserved memos skip the pack and the probe on the rerun; every other
    # accounting field must match the cold run exactly.
    rerun_report = cursor.run_all()
    assert rerun_report["linear_parameter_packs"] == 0
    assert rerun_report["up_validation_launches"] == 0
    assert rerun_report["node_program_launches"] == 2
    memo_fields = {
        "linear_parameter_packs",
        "up_validation_launches",
        "node_program_launches",
        "stage_timing",
    }
    assert {
        key: value for key, value in rerun_report.items() if key not in memo_fields
    } == {key: value for key, value in cold_report.items() if key not in memo_fields}
    assert cursor.allocation_generations() == allocations
    assert workspace.bytes == workspace_bytes

    # The bitwise reference is an independent warmed cursor on its own
    # workspace: the reset workspace must never be its own reference.
    reference_cursor, _reference_workspace = _make_cursor(
        walk, evaluator, graph, precision="float32"
    )
    reference_cursor.run_all()
    reference_cursor.reset()
    reference_report = reference_cursor.run_all()
    assert reference_report["linear_parameter_packs"] == 0
    assert reference_report["up_validation_launches"] == 0
    _assert_states_bitwise(
        cursor,
        reference_cursor.capture_state(),
        "reset rerun vs independent warm run",
    )


# ---------------------------------------------------------------------------
# Independent full-forward control, evaluator ownership, and the GIL contract
# ---------------------------------------------------------------------------


def _full_forward_state(
    walk,
    evaluator,
    graph,
    *,
    precision,
    request_factored=False,
    prepared_l0=None,
    use_bound=False,
    shared_harmonics=None,
):
    """Run the real full-forward entry and capture its own workspace state.

    The capture is native and uses the report that entry returned, so it is an
    independent control for a stepped cursor: no second cursor `run_all()` as
    the reference and no payload download.
    """

    graph_state, harmonics = _graph_harmonics(evaluator, graph, precision)
    if shared_harmonics is not None:
        harmonics = np.ascontiguousarray(
            shared_harmonics, dtype=_precision_dtype(precision)
        )
    tables = _tables_for(walk, graph_state, precision=precision)
    program = _embedding_program(walk["data"], precision=precision)
    if harmonics.ndim != 2:
        harmonics = harmonics.reshape(graph["num_edges"], -1)
    workspace = _make_workspace(walk, graph, precision=precision)
    report, state = evaluator._mh1_pipeline_forward_with_state_for_testing(
        workspace,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        harmonics,
        program["model_indices"],
        program["instructions"],
        program["path_weights"],
        program["weights"],
        program["output_mask"],
        tables,
        prepared_l0,
        request_factored,
        use_bound,
    )
    return report, state, workspace


def _full_evaluation_state(
    walk,
    evaluator,
    graph,
    *,
    precision,
    request_factored=False,
    prepared_l0=None,
    use_bound=False,
    reverse_tables=None,
    shared_harmonics=None,
):
    """Run the production forward+reverse entries and capture final native state."""

    graph_state = _reverse_graph_state(
        walk, graph, precision=precision, evaluator=evaluator
    )
    dtype = _precision_dtype(precision)
    _, harmonics = _graph_harmonics(evaluator, graph, precision)
    if shared_harmonics is not None:
        harmonics = shared_harmonics
    harmonics = np.ascontiguousarray(harmonics, dtype=dtype)
    if reverse_tables is None:
        reverse_tables = _reverse_tables(walk, graph_state, precision=precision)
    forward_report, _, workspace = _full_forward_state(
        walk,
        evaluator,
        graph,
        precision=precision,
        request_factored=request_factored,
        prepared_l0=prepared_l0,
        use_bound=use_bound,
        shared_harmonics=harmonics,
    )
    instructions, path_weights = _fold_descriptor(
        walk["preparation"], precision=precision
    )
    reverse_report, state = evaluator._mh1_pipeline_reverse_with_state_for_testing(
        workspace,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        np.ascontiguousarray(graph["xyz"], dtype=np.float64),
        harmonics,
        reverse_tables,
        instructions,
        path_weights,
        STRESS_VOLUME,
        request_factored,
    )
    return forward_report, reverse_report, state, workspace


_ROUTE_ONLY_METADATA_FIELDS = frozenset(
    {
        "l0.route_factored",
        "l0.route_evaluated",
        "l0.route_requested",
        "l0.projection_gemms",
        "l0.projection_backend",
    }
)

_REVERSE_TOLERANCE_FIELDS = frozenset(
    {
        "reverse.source_adjoint",
        "reverse.correction",
        "reverse.previous_seed",
        "l0.previous_adjoint",
        "l0.up_adjoint",
        "l0.message_adjoint",
        "l0.density_adjoint",
        "l0.pre_gate_adjoint",
        "factored.dphi0",
        "directed_forces",
        "node_forces",
        "stress",
    }
)


def _assert_final_state_policy(cursor, reference, label):
    """Host is bitwise; SM120 separates deterministic and atomic-dependent fields."""

    fields = [
        name
        for name in reference.valid_fields
        if name not in _ROUTE_ONLY_METADATA_FIELDS
    ]
    if _backend() == "cpu":
        _assert_states_bitwise(cursor, reference, label, fields=fields)
        return
    tolerant = sorted(set(fields) & _REVERSE_TOLERANCE_FIELDS)
    deterministic = sorted(set(fields) - _REVERSE_TOLERANCE_FIELDS)
    if deterministic:
        _assert_states_bitwise(
            cursor, reference, f"{label}: deterministic", fields=deterministic
        )
    if not tolerant:
        return
    policy = {"atol": 1.0e-4, "rtol": 1.0e-3}
    report = cursor.compare(reference, policy, tolerant)
    _assert_no_payload_download(report, label)
    assert report["structural_errors"] == [], (label, report["structural_errors"])
    for name in tolerant:
        field = report["fields"][name]
        assert field["policy_source"] == "override", (label, name, field)
    assert report["failing_fields"] == [], (
        label,
        {name: report["fields"][name] for name in report["failing_fields"]},
    )


def _fresh_float_evaluator(tmp_path_factory, walk, label):
    """A disposable float32 evaluator with this backend's prepared bundle."""

    evaluator = _native().MACENonlinearKokkosFloat(str(walk["model_path"]))
    cache_root = tmp_path_factory.mktemp(f"mh1-cursor-{label}")
    cache_root.chmod(0o700)
    target = _backend_name()
    prepared = prepare_mh1_stage_set(
        walk["data"],
        target=target,
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float32",
    )
    assert evaluator.mh1_pipeline_bundle_ready
    return evaluator, prepared


def test_forward_cursor_keeps_its_evaluator_alive(cursor_walk, tmp_path_factory):
    """Deleting the evaluator name must not free the modules a cursor holds."""

    import gc

    walk = cursor_walk
    graph = _graph("cursor-owner", 64, 64)
    evaluator, _prepared = _fresh_float_evaluator(tmp_path_factory, walk, "owner")
    cursor, _workspace = _make_cursor(walk, evaluator, graph, precision="float32")
    del evaluator
    gc.collect()
    # Every later transition resolves modules into the evaluator this cursor was
    # built from; `py::keep_alive` must have retained it despite `del`.
    report = cursor.run_all()
    assert report["node_program_launches"] == 3
    state = cursor.capture_state()
    assert state.checkpoint == "forward_complete"

    reference, _ = _fresh_float_evaluator(tmp_path_factory, walk, "owner-ref")
    reference_cursor, _ = _make_cursor(walk, reference, graph, precision="float32")
    assert _without_stage_timing(reference_cursor.run_all()) == (
        _without_stage_timing(report)
    )
    del reference
    gc.collect()
    _assert_states_bitwise(
        cursor,
        reference_cursor.capture_state(),
        "deleted-evaluator run vs independent run",
        fields=state.valid_fields,
    )


def test_forward_cursor_refuses_after_bundle_reload(cursor_walk, tmp_path_factory):
    """A replaced bundle makes every transition entry refuse before any work."""

    walk = cursor_walk
    graph = _graph("cursor-reload", 64, 64)
    evaluator, prepared = _fresh_float_evaluator(tmp_path_factory, walk, "reload")
    cursor, workspace = _make_cursor(walk, evaluator, graph, precision="float32")
    assert cursor.step()["checkpoint"] == "begin"

    def _identity():
        return (
            cursor.position(),
            cursor.report(),
            cursor.allocation_generations(),
            workspace.bytes,
            cursor.field_signatures(),
            cursor.state_view(),
        )

    before = _identity()
    evaluator._load_mh1_pipeline_bundle(
        prepared["bundle"], prepared["packet_extents"], prepared["model_extents"]
    )
    for refused in (
        cursor.step,
        lambda: cursor.run_until("embedding"),
        cursor.run_all,
        cursor.reset,
    ):
        with pytest.raises(RuntimeError, match="bundle"):
            refused()
        assert _identity() == before


def test_forward_cursor_releases_the_gil_during_native_transitions(cursor_walk):
    """A waiting Python thread runs while a native transition is in flight."""

    import sys
    import threading

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-gil", 8192, 1024)
    cursor, _workspace = _make_cursor(walk, evaluator, graph, precision="float32")

    def _assert_gil_released(native_call):
        flag = threading.Event()
        go = threading.Event()

        def worker():
            go.wait()
            flag.set()

        thread = threading.Thread(target=worker)
        previous = sys.getswitchinterval()
        # A huge switch interval stops a GIL-waiting thread from requesting a
        # handoff, so the worker can only run if the native region itself
        # releases the GIL. Nothing below asserts on elapsed time.
        sys.setswitchinterval(3600.0)
        thread.start()
        released = False
        result = None
        try:
            go.set()
            result = native_call()
            released = flag.is_set()
        finally:
            sys.setswitchinterval(previous)
            go.set()
            thread.join()
        assert released, "the native transition held the GIL for its whole duration"
        return result

    report = _assert_gil_released(cursor.run_all)
    assert report["node_program_launches"] == 3
    cursor.reset()
    report = _assert_gil_released(lambda: cursor.run_until("forward_complete"))
    assert report["node_program_launches"] == 2


REVERSE_CHECKPOINTS = (
    "reverse_begin",
    "h1_product_seed",
    "h1_reverse",
    "m1_reverse",
    "r1_reverse",
    "fold",
    "h0_product_seed",
    "h0_reverse",
    "m0_reverse",
    "r0_reverse",
    "zbl",
    "node_forces",
    "stress",
    "directed_forces",
    "finished",
)


def _route_inputs(walk, graph, route_cases, route):
    selected = route_cases[route]
    prepared_l0 = _prepared_l0(walk, graph) if route == "factored" else None
    return selected, prepared_l0


@pytest.mark.parametrize("route", ["legacy", "factored"])
def test_reverse_configuration_preserves_forward_execution(
    cursor_walk, route_cases, route
):
    """Preparing reverse inputs cannot change the subsequent forward route."""

    graph = _graph("cursor-configured-forward", 64, 64)
    selected, prepared_l0 = _route_inputs(cursor_walk, graph, route_cases, route)
    evaluator = selected["evaluator"]
    reference_report, reference, _ = _full_forward_state(
        cursor_walk,
        evaluator,
        graph,
        precision=selected["precision"],
        request_factored=route == "factored",
        prepared_l0=prepared_l0,
        use_bound=selected.get("use_bound", False),
    )
    cursor, _ = _make_cursor(
        cursor_walk,
        evaluator,
        graph,
        precision=selected["precision"],
        prepared_l0=prepared_l0,
        request_factored=route == "factored",
        use_bound=selected.get("use_bound", False),
        reverse=True,
    )
    cursor.run_until("forward_complete")
    _assert_states_bitwise(
        cursor, reference, f"{route}: configured forward", reference.valid_fields
    )
    assert _without_stage_timing(cursor.report()) == _without_stage_timing(
        reference_report
    )


@pytest.mark.parametrize("route", ["legacy", "factored"])
def test_full_run_and_python_stepped_evaluation_agree_under_route_policy(
    cursor_walk, route_cases, route
):
    """Production full evaluation, cursor run_all, and stepped state agree."""

    walk = cursor_walk
    graph = _graph("cursor-full-session", 64, 64)
    selected, prepared_l0 = _route_inputs(walk, graph, route_cases, route)
    evaluator = selected["evaluator"]
    precision = selected["precision"]
    request_factored = route == "factored"
    reverse_tables = _reverse_tables(
        walk,
        _reverse_graph_state(walk, graph, precision=precision, evaluator=evaluator),
        precision=precision,
    )
    _, shared_harmonics = _graph_harmonics(evaluator, graph, precision)
    full_forward, full_reverse, full_state, _ = _full_evaluation_state(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=request_factored,
        reverse_tables=reverse_tables,
        shared_harmonics=shared_harmonics,
    )

    running, _ = _make_cursor(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=request_factored,
        reverse=True,
        reverse_tables=reverse_tables,
        shared_harmonics=shared_harmonics,
    )
    running_forward = running.run_all()
    assert running.position() == "finished"
    assert running.finished is True
    running_reverse = running.reverse_report()

    stepped, _ = _make_cursor(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=request_factored,
        reverse=True,
        reverse_tables=reverse_tables,
        shared_harmonics=shared_harmonics,
    )
    stepped_names = []
    while not stepped.finished:
        stepped_names.append(stepped.step()["checkpoint"])
    assert stepped_names == stepped.checkpoints()
    with pytest.raises(StopIteration):
        stepped.step()

    assert _without_stage_timing(running_forward) == _without_stage_timing(full_forward)
    assert _without_stage_timing(running_reverse) == _without_stage_timing(full_reverse)
    assert _without_stage_timing(stepped.report()) == _without_stage_timing(
        full_forward
    )
    assert _without_stage_timing(stepped.reverse_report()) == (
        _without_stage_timing(full_reverse)
    )
    if _backend() == "cpu":
        _assert_states_bitwise(
            running,
            stepped.capture_state(),
            f"{route}: run_all vs stepped",
            running.capture_state().valid_fields,
        )
    _assert_final_state_policy(running, full_state, f"{route}: run_all vs full")
    _assert_final_state_policy(stepped, full_state, f"{route}: stepped vs full")


def test_reverse_cursor_covers_proofs_fold_and_final_reductions(cursor_walk):
    """Every reverse transition is observable and publishes only after its owner."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-reverse-order", 64, 64)
    cursor, workspace = _make_cursor(
        walk, evaluator, graph, precision="float32", reverse=True
    )
    cursor.run_until("forward_complete")
    assert cursor.finished is False
    for name in ("node_forces", "stress", "directed_forces"):
        assert cursor.state_view()["fields"][name]["valid"] is False

    expected = [
        name
        for name in REVERSE_CHECKPOINTS
        if name != "zbl" or "zbl" in cursor.checkpoints()
    ]
    observed = []
    message_steps = {}
    while not cursor.finished:
        info = cursor.step()
        observed.append(info["checkpoint"])
        if info["checkpoint"] in ("m0_reverse", "m1_reverse"):
            message_steps[info["checkpoint"]] = info
        if info["checkpoint"] == "fold":
            assert cursor.state_view()["fields"]["reverse.previous_seed"]["valid"]
        if info["checkpoint"] == "node_forces":
            assert cursor.state_view()["fields"]["node_forces"]["valid"]
            assert cursor.state_view()["fields"]["stress"]["valid"] is False
        if info["checkpoint"] == "stress":
            assert cursor.state_view()["fields"]["stress"]["valid"]
            assert cursor.state_view()["fields"]["directed_forces"]["valid"] is False
        if info["checkpoint"] == "directed_forces":
            assert cursor.state_view()["fields"]["directed_forces"]["valid"]
            assert cursor.finished is False

    assert observed == expected
    # The superseded message reverses are consumed checkpoints that launch
    # nothing; their zero-adjoint proof is CI-only (the dedicated test below).
    assert message_steps == {
        "m1_reverse": {
            "checkpoint": "m1_reverse",
            "executed": False,
            "memoized": False,
        },
        "m0_reverse": {
            "checkpoint": "m0_reverse",
            "executed": False,
            "memoized": False,
        },
    }
    report = cursor.reverse_report()
    assert report["message_proof_launches"] == 0
    assert report["order"] == [
        "h1_reverse",
        "r1_reverse",
        "h0_reverse",
        "r0_reverse",
    ]
    assert report["superseded"] == [
        "m1_reverse",
        "c1_reverse",
        "m0_reverse",
        "c0_reverse",
    ]

    if _backend() == "cpu":
        scratch = workspace.reverse_scratch()
        layer_one = workspace.layer_scratch(1)
        linear_up = walk["preparation"].layers[1]["pack"]["linears"]["linear_up"]
        width = int(linear_up["input_dimension"])
        nodes = graph["num_nodes"]
        expected_seed = np.asarray(
            (
                np.asarray(workspace.payload.layer(0).node_program_adjoint)[
                    : nodes * width
                ]
                + np.asarray(layer_one["previous_adjoint"])[: nodes * width]
            )
            + np.asarray(scratch["correction"])[: nodes * width],
            dtype=np.float32,
        )
        assert np.asarray(scratch["previous_seed"])[: nodes * width].tobytes() == (
            expected_seed.tobytes()
        )

    if "zbl" not in cursor.checkpoints():
        no_zbl, _ = _make_cursor(
            walk, evaluator, graph, precision="float32", reverse=True
        )
        no_zbl.run_until("r0_reverse")
        with pytest.raises(ValueError, match="zbl.*not configured"):
            no_zbl.run_until("zbl")
        assert no_zbl.position() == "r0_reverse"
        assert no_zbl.state_view()["fields"]["node_forces"]["valid"] is False


def test_message_reverse_zero_adjoint_proof_passes_at_full_graph_extent(cursor_walk):
    """Ruling 38 amended, enforced in CI only, at the walk's full graph extent.

    The production walk never launches the superseded `m0_reverse`/`m1_reverse`
    slots. Here the cursor's admitted artifacts are launched by hand with zero
    inputs over the session's whole graph (every node and every edge, never a
    receiver prefix) and must leave the source, weight and harmonics adjoints
    exactly zero. A non-zero adjoint rejects.
    """

    walk = cursor_walk
    graph = _graph("cursor-message-proof", 256, 256)
    cursor, workspace = _make_cursor(
        walk, walk["evaluator"], graph, precision="float32", reverse=True
    )
    reference, reference_workspace = _make_cursor(
        walk, walk["evaluator"], graph, precision="float32", reverse=True
    )
    cursor.run_until("forward_complete")
    # The proof is explicit: it runs where the production launch used to, at
    # the layer's own superseded checkpoint, and nowhere else.
    with pytest.raises(ValueError, match="m1_reverse"):
        cursor.prove_message_zero_adjoint(1)
    with pytest.raises(ValueError, match="outside|unknown"):
        cursor.prove_message_zero_adjoint(2)
    for layer in (1, 0):
        cursor.run_until(f"m{layer}_reverse")
        proof = cursor.prove_message_zero_adjoint(layer)
        assert proof["num_nodes"] == workspace.num_nodes == graph["num_nodes"]
        assert proof["num_edges"] == workspace.num_edges == graph["num_edges"]
        assert proof["num_edges"] > 0
        for name in (
            "source_adjoint_elements",
            "weight_adjoint_elements",
            "harmonics_adjoint_elements",
        ):
            assert proof[name] > 0
    # The proof is not a walk launch: the accounting never counts it, the walk
    # still completes, and its final payload is the unproved walk's, bitwise.
    cursor.run_all()
    reference.run_all()
    assert cursor.reverse_report()["message_proof_launches"] == 0
    assert cursor.finished is True
    _assert_workspace_payload_bitwise(
        workspace, reference_workspace, graph, walk, "message proof"
    )


@pytest.mark.parametrize("route", ["legacy", "factored"])
def test_reverse_sentinel_validity_matches_stage_contracts(
    cursor_walk, route_cases, route
):
    """Unwritten reverse slots stay invalid; factored r0 preserves source adjoint."""

    if route == "factored" and _backend() == "hip":
        pytest.skip(
            "the factored reverse arm is refused by name on HIP builds "
            "(approved disposition)"
        )
    walk = cursor_walk
    graph = _graph("cursor-reverse-sentinel", 64, 64)
    selected, prepared_l0 = _route_inputs(walk, graph, route_cases, route)
    cursor, workspace = _make_cursor(
        walk,
        selected["evaluator"],
        graph,
        precision=selected["precision"],
        prepared_l0=prepared_l0,
        request_factored=route == "factored",
        reverse=True,
    )
    cursor.run_until("h0_reverse")
    view = cursor.state_view()
    for name in ("l0.previous_adjoint", "l0.up_adjoint"):
        assert view["fields"][name]["valid"] is False
        assert view["fields"][name]["partial_validity"] == "sentinel_unwritten"
    if route == "factored":
        assert view["fields"]["l0.message_adjoint"]["valid"] is False
        before = cursor.field_signatures()["reverse.source_adjoint"]
        cursor.run_until("r0_reverse")
        after = cursor.field_signatures()["reverse.source_adjoint"]
        assert after == before
        assert cursor.state_view()["fields"]["factored.dphi0"]["valid"]
    else:
        assert view["fields"]["l0.message_adjoint"]["valid"]

    if _backend() == "cpu":
        scratch = workspace.layer_scratch(0)
        widths = _widths(walk["preparation"])[0]
        nodes = graph["num_nodes"]
        sentinel = np.float64(777.0) if route == "factored" else np.float32(777.0)
        for name in ("previous_adjoint", "up_adjoint"):
            count = nodes * (
                widths["layer_input"] if name == "previous_adjoint" else widths["up"]
            )
            assert np.all(np.asarray(scratch[name])[:count] == sentinel)
        if route == "factored":
            assert np.all(
                np.asarray(scratch["message_adjoint"])[: nodes * widths["messages"]]
                == sentinel
            )

    if route == "legacy":
        nodes = 16
        isolated = {
            "label": "cursor-isolated",
            "num_nodes": nodes,
            "num_edges": 0,
            "node_types": (np.arange(nodes, dtype=np.int32) % 2).astype(np.int32),
            "neigh_types": np.zeros(0, dtype=np.int32),
            "num_neigh": np.zeros(nodes, dtype=np.int32),
            "sources": np.zeros(0, dtype=np.int32),
            "radius": np.zeros(0, dtype=np.float64),
            "xyz": np.zeros(0, dtype=np.float64),
        }
        zero, zero_workspace = _make_cursor(
            walk,
            selected["evaluator"],
            isolated,
            precision=selected["precision"],
            reverse=True,
        )
        zero.run_all()
        buffers = zero_workspace.reduction_buffers()
        assert zero.state_view()["fields"]["directed_forces"]["active_elements"] == 0
        assert np.all(np.asarray(buffers["directed_forces"]) == 0.0)
        assert np.all(np.asarray(buffers["node_forces"]) == 0.0)
        assert np.all(np.asarray(zero_workspace.reverse_scratch()["stress"]) == 0.0)


@pytest.mark.parametrize("route", ["legacy", "factored"])
def test_reset_reinitializes_dynamic_state_without_recompilation(
    cursor_walk, route_cases, route
):
    """Reset retains native owners/memos and produces a warm equivalent session."""

    walk = cursor_walk
    graph = _graph("cursor-reverse-reset", 64, 64)
    selected, prepared_l0 = _route_inputs(walk, graph, route_cases, route)
    evaluator = selected["evaluator"]
    precision = selected["precision"]
    request_factored = route == "factored"
    cursor, workspace = _make_cursor(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=request_factored,
        reverse=True,
    )
    cursor.run_all()
    _, _, reference, _ = _full_evaluation_state(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=request_factored,
    )
    allocations = cursor.allocation_generations()
    workspace_bytes = workspace.bytes
    modules = evaluator.mh1_pipeline_module_count
    tables = evaluator.mh1_pipeline_table_generation

    cursor.reset()
    assert cursor.position() == "initial"
    assert cursor.finished is False
    assert cursor.report()["order"] == []
    assert cursor.reverse_report()["order"] == []
    assert _valid_fields(cursor.state_view()) == set()
    assert cursor.allocation_generations() == allocations
    assert workspace.bytes == workspace_bytes

    cursor.run_all()
    assert cursor.reverse_report()["message_proof_launches"] == 0
    assert cursor.report()["linear_parameter_packs"] == 0
    assert cursor.report()["up_validation_launches"] == 0
    assert evaluator.mh1_pipeline_module_count == modules
    assert evaluator.mh1_pipeline_table_generation == tables
    assert workspace.bytes == workspace_bytes
    _assert_final_state_policy(cursor, reference, f"{route}: reset rerun")


@pytest.mark.parametrize("route", ["legacy", "factored"])
def test_poisoned_reset_rerun_matches_the_reference(cursor_walk, route_cases, route):
    """A reset walk never reads a buffer's previous contents.

    `reset` keeps no zero-fill, so every dynamic buffer is written by the
    producer of the stage that reads it. Poisoning the whole dynamic set with
    NaN after the reset makes any reader that skips its producer show up as a
    changed final state.
    """

    walk = cursor_walk
    graph = _graph("cursor-reverse-poison", 64, 64)
    selected, prepared_l0 = _route_inputs(walk, graph, route_cases, route)
    evaluator = selected["evaluator"]
    precision = selected["precision"]
    request_factored = route == "factored"
    cursor, workspace = _make_cursor(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=request_factored,
        reverse=True,
    )
    cursor.run_all()
    _, _, reference, _ = _full_evaluation_state(
        walk,
        evaluator,
        graph,
        precision=precision,
        prepared_l0=prepared_l0,
        request_factored=request_factored,
    )
    cursor.reset()
    workspace.poison_workspace_for_testing()
    cursor.run_all()
    _assert_final_state_policy(cursor, reference, f"{route}: poisoned reset rerun")


@pytest.mark.parametrize("route", ["legacy", "factored"])
def test_smaller_graph_over_larger_capacity_matches_a_fresh_walk(
    cursor_walk, route_cases, route
):
    """A smaller graph read over larger allocations still matches a fresh walk.

    `ensure_mh1_pipeline_workspace` never shrinks, so the second graph's
    producers write into storage the larger graph filled with other values:
    a producer that skips part of its output, or a reader of a field its
    producer did not rewrite, changes the final state. The reverse module's
    full-capacity poison test pins the same invariant on the host only, so
    this is the leg that also runs on the configured device backend.
    """

    walk = cursor_walk
    large = _graph("cursor-capacity-large", 64, 96)
    small = _graph("cursor-capacity-small", 64, 64)
    selected, _ = _route_inputs(walk, small, route_cases, route)
    evaluator = selected["evaluator"]
    precision = selected["precision"]
    request_factored = route == "factored"
    _, large_l0 = _route_inputs(walk, large, route_cases, route)
    large_cursor, workspace = _make_cursor(
        walk,
        evaluator,
        large,
        precision=precision,
        prepared_l0=large_l0,
        request_factored=request_factored,
        reverse=True,
    )
    large_cursor.run_all()
    large_bytes = workspace.bytes
    _, small_l0 = _route_inputs(walk, small, route_cases, route)
    cursor, reused = _make_cursor(
        walk,
        evaluator,
        small,
        precision=precision,
        prepared_l0=small_l0,
        request_factored=request_factored,
        reverse=True,
        workspace=workspace,
    )
    assert reused is workspace
    assert (
        workspace.bytes == large_bytes
    ), "reusing the workspace for a smaller graph must not shrink it"
    workspace.poison_workspace_for_testing()
    cursor.run_all()
    _, _, reference, _ = _full_evaluation_state(
        walk,
        evaluator,
        small,
        precision=precision,
        prepared_l0=small_l0,
        request_factored=request_factored,
    )
    _assert_final_state_policy(
        cursor, reference, f"{route}: smaller graph over larger capacity"
    )


def test_reverse_exception_names_checkpoint_and_leaves_other_session_valid(cursor_walk):
    """Failed sessions stop at their last checkpoint; reset and peers recover."""

    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-reverse-errors", 64, 64)
    bad_volume, _ = _make_cursor(
        walk,
        evaluator,
        graph,
        precision="float32",
        reverse=True,
        reverse_volume=0.0,
    )
    bad_volume.run_until("forward_complete")
    with pytest.raises(ValueError, match="reverse_begin"):
        bad_volume.step()
    assert bad_volume.position() == "forward_complete"
    assert bad_volume.finished is False
    with pytest.raises(RuntimeError, match="failed"):
        bad_volume.step()
    bad_volume.reset()
    _configure_reverse(walk, evaluator, bad_volume, graph, precision="float32")
    bad_volume.run_all()
    assert bad_volume.finished

    graph_state = _reverse_graph_state(walk, graph)
    invalid_tables = _reverse_tables(walk, graph_state)
    invalid_tables[1]["message_output"] += 1
    invalid, _ = _make_cursor(
        walk,
        evaluator,
        graph,
        precision="float32",
        reverse=True,
        reverse_tables=invalid_tables,
    )
    invalid.run_until("reverse_begin")
    # The top layer's consumer-seed step is a declared no-op here (no publisher),
    # so the table rejection surfaces at the next real transition; advance to it
    # rather than assuming the two are adjacent positions.
    with pytest.raises(ValueError, match="h1_reverse"):
        invalid.run_until("m1_reverse")
    assert invalid.position() == "h1_product_seed"
    assert invalid.finished is False

    peer, _ = _make_cursor(walk, evaluator, graph, precision="float32", reverse=True)
    peer.run_all()
    assert peer.finished
    invalid.reset()
    _configure_reverse(walk, evaluator, invalid, graph, precision="float32")
    invalid.run_all()
    assert invalid.finished
    _assert_final_state_policy(invalid, peer.capture_state(), "reset failure recovery")


def test_native_state_field_is_read_only_and_tracks_access_generation(cursor_walk):
    walk = cursor_walk
    evaluator = walk["evaluator"]
    graph = _graph("cursor-state-field", 64, 64)
    cursor, _workspace = _make_cursor(walk, evaluator, graph, precision="float32")
    with pytest.raises(ValueError, match="node_embeddings.*not valid"):
        cursor._state_field("node_embeddings")
    initial_token = cursor._state_field_token()
    cursor.run_until("embedding")
    stepped_token = cursor._state_field_token()
    assert stepped_token > initial_token
    field = cursor._state_field("node_embeddings")
    assert field.dtype == np.float32
    assert field.shape == tuple(
        cursor.state_view()["fields"]["node_embeddings"]["shape"]
    )
    assert field.flags.writeable is False
    if _backend() == "cpu":
        assert field.base is not None
    else:
        assert field.flags.owndata
    with pytest.raises(ValueError, match="unknown"):
        cursor._state_field("unknown")
    cursor.step()
    assert cursor._state_field_token() > stepped_token
    reset_token = cursor._state_field_token()
    cursor.reset()
    assert cursor._state_field_token() > reset_token


def test_factored_l0_refuses_the_hip_arm_by_name(cursor_walk, route_cases):
    """On a HIP build the factored l0 request falls back with the named reason.

    The factored bodies keep upstream's 32-lane staging, which a wave64
    wavefront cannot express, so the route is refused by name and the legacy
    unfactored r0 entry executes. The CPU/CUDA arms are covered by the
    factored-route tests; this gate runs on the gfx1151 qualification host.
    """

    if _backend() != "hip":
        pytest.skip("requires a HIP build")
    walk = cursor_walk
    graph = _graph("hip-factored-refusal", 1024, 64)
    factored = route_cases["factored"]
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    cursor, _workspace = _make_cursor(
        walk,
        factored["evaluator"],
        graph,
        precision=factored["precision"],
        prepared_l0=prepared_l0,
        request_factored=True,
    )
    report = cursor.run_all()
    assert report["l0_route"] == "legacy"
    assert report["l0_fallback_reason"].startswith(
        "factored l0 requires a host or CUDA build: the HIP arm has no "
        "gfx-qualified factored radial stage"
    )
    assert report["legacy_l0_r0_launches"] == 1
    assert report["factored_r0_launches"] == 0


# ---------------------------------------------------------------------------
# Task 7: the state-view mode gate.
# ---------------------------------------------------------------------------

# The untiled h-stage group: the three `layer_scratch` fields the untiled up
# interlude or h stage owns, per layer. In tiled mode the h stage writes the
# tile scratch set (or a policy-retained full-N seam), so the untiled group is
# not this walk's state and the view must not advertise it.
_UNTILED_H_STAGE_FIELDS = tuple(
    f"l{layer}.{field}"
    for layer in (0, 1)
    for field in ("up", "pre_gate", "interaction_output")
)


def _prepared_cursor(
    walk,
    *,
    tile_mode,
    node_state_policy=None,
    precision="float32",
    reverse=False,
):
    """A cursor over a workspace declared for `tile_mode`.

    The mode and the node-state policy are written before `ensure` sizes the
    buffer set; a tiled walk then chooses its fixed grid exactly as production
    does (`begin_walk`, which freezes the policy). `run_all()` is the full
    production walk: forward-only when no reverse plan is configured, forward
    plus reverse when it is.
    """

    graph = _graph(f"cursor-{tile_mode}-state", 1024, TILED_FIXTURE_NODES)
    workspace = _make_workspace(walk, graph, precision=precision)
    workspace.tile_mode = tile_mode
    if node_state_policy is not None:
        workspace.node_state_policy = node_state_policy
    _ensure_workspace(workspace, walk, graph)
    if tile_mode == "tiled":
        workspace.begin_walk(graph["num_nodes"])
    cursor, workspace = _make_cursor(
        walk,
        walk["evaluator"],
        graph,
        precision=precision,
        workspace=workspace,
        reverse=reverse,
    )
    return cursor, workspace, graph


def test_state_view_in_tiled_mode_omits_untiled_fields(cursor_walk):
    """The untiled layer-scratch group is not a field of the tiled view."""

    cursor, workspace, _graph_case = _prepared_cursor(cursor_walk, tile_mode="tiled")
    # The host default grid splits the fixture into two tiles; a zero grid
    # would make this an untiled walk wearing the tiled setup.
    assert workspace.tile_count == 2
    cursor.run_all()
    fields = cursor.state_view()["fields"]
    for name in _UNTILED_H_STAGE_FIELDS:
        assert name not in fields or fields[name]["valid"] is False, name


def test_state_view_in_untiled_mode_is_unchanged(cursor_walk):
    """The untiled view still registers the h-stage group (R4)."""

    cursor, _workspace, _graph_case = _prepared_cursor(cursor_walk, tile_mode="untiled")
    cursor.run_all()
    fields = cursor.state_view()["fields"]
    for name in (
        "l0.up",
        "l0.pre_gate",
        "l0.interaction_output",
        "l1.up",
        "l1.pre_gate",
        "l1.interaction_output",
    ):
        assert fields[name]["valid"] is True, name


# ---------------------------------------------------------------------------
# Task 3: the tiled route is reachable from the calculator, the factored
# layer-0 refusal is narrowed to the pre-gate residency precondition, and the
# walk report names the selected grid.
# ---------------------------------------------------------------------------


def _tiled_factored_cursor(walk, graph, route_cases, policy):
    """A forward-only tiled cursor over the explicit factored layer-0 route."""

    factored = route_cases["factored"]
    prepared_l0 = _prepared_l0(walk, graph)
    assert prepared_l0["available"], prepared_l0["unavailable_reason"]
    workspace = _make_workspace(walk, graph, precision=factored["precision"])
    workspace.tile_mode = "tiled"
    workspace.node_state_policy = policy
    _ensure_workspace(workspace, walk, graph)
    workspace.begin_walk(graph["num_nodes"])
    cursor, workspace = _make_cursor(
        walk,
        factored["evaluator"],
        graph,
        precision=factored["precision"],
        prepared_l0=prepared_l0,
        request_factored=True,
        workspace=workspace,
    )
    return cursor, workspace


@pytest.mark.parametrize("policy", ["recompute-v1", "full-retention-v1"])
def test_tiled_h_forward_refuses_the_factored_route(cursor_walk, route_cases, policy):
    """The tiled h forward refuses the factored layer-0 route under every
    policy: the reverse replays the forward's tiles and refuses that
    composition, and the walk must not pay for a forward it cannot finish."""

    if _backend() == "hip":
        pytest.skip("the factored arm is refused by name on HIP builds")
    walk = cursor_walk
    graph = _graph("cursor-tiled-factored", 1024, 64)

    cursor, _ = _tiled_factored_cursor(walk, graph, route_cases, policy)
    with pytest.raises(ValueError, match="tiled factored layer-0 route is not"):
        cursor.run_all()


def _build_calculator(model_path, **kwargs):
    """One MH1 staged calculator over a freshly written qualified model."""

    import symmetrix
    from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    atoms = _mh1_partial_node_tile_atoms(700)
    calculator = symmetrix.Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        mh1_pipeline_walk="native",
        neighbor_skin=0.0,
        **kwargs,
    )
    return calculator, atoms


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_host_tiled_h0_reverse_normalizes_nonzero_density(tmp_path, precision):
    """Exercise both the density derivative and the normalized message gradient."""
    if _backend() != "cpu":
        pytest.skip("exercises the host tiled H reverse renderer")
    from symmetrix.pipeline import Pipeline
    from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

    # The generalized fixture defaults to beta=0, making normalization an identity.
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    for interaction, beta in zip(data["interactions"], DENSITY_BETAS, strict=True):
        interaction["beta"] = beta
    model = tmp_path / "density.json"
    model.write_text(json.dumps(data))
    atoms = _mh1_partial_node_tile_atoms(265)

    def prepare(rows):
        return Pipeline(
            model,
            target="host",
            precision=precision,
            cache_root=tmp_path,
            staged={
                "tile_mode": "tiled" if rows else "untiled",
                "tile_rows": rows,
                "l0_route": "legacy",
                "node_state_policy": "full-retention-v1",
            },
        ).prepare(atoms)

    def observe(session):
        session.run_until("h0_reverse")
        fields = {
            name: np.array(session.state_array(name), copy=True)
            for name in ("l0.density_adjoint", "l0.message_adjoint")
        }
        session.run_until("finished")
        for name in ("node_energies", "node_forces", "stress"):
            fields[name] = np.array(session.state_array(name), copy=True)
        return fields

    with prepare(0) as reference:
        expected = observe(reference)
    assert np.any(expected["l0.density_adjoint"])
    for rows, count in ((512, 1), (128, 3)):
        with prepare(rows) as session:
            actual = observe(session)
            forward = session._cursor.report()
            reverse = session._cursor.reverse_report()
            assert list(forward["tile_launches"]) == [count, count]
            assert reverse["retained_pre_gate_launches"] == 2 * count
            assert reverse["recompute_launches"] == 0
            assert reverse["radial_tile_launches"] == 2 * count
            assert reverse["fold_launches"] == count
            size = session._cursor.workspace_bytes
            session.reset()
            repeated = observe(session)
            assert session._cursor.workspace_bytes == size
            for name, values in expected.items():
                np.testing.assert_array_equal(
                    repeated[name], actual[name], err_msg=name
                )
                np.testing.assert_allclose(
                    actual[name], values, rtol=0, atol=PROVISIONAL_BAND, err_msg=name
                )


def test_calculator_tiled_walk_runs_and_matches_untiled(tmp_path, monkeypatch):
    """A calculator can request a tiled walk; the report names the grid and the
    energies/forces match the untiled walk on the same graph."""

    if _backend() == "hip":
        pytest.skip("the MH1 staged calculator is qualified on host and SM120")
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))

    # A tiled walk needs three things this model does not default to:
    # `low_memory=False` (the capacity default rewrites the policy to
    # retain-interaction-v1), a retained policy (tiling keeps no full-N
    # pre-gate slab otherwise), and the legacy layer-0 route (the staged
    # reverse refuses the factored route over a tile grid).
    retained = {
        "execution_mh1_node_state_policy": "full-retention-v1",
        "low_memory": False,
        "execution_mh1_l0_route": "legacy",
    }
    untiled, atoms = _build_calculator(tmp_path / "qualified.json", **retained)
    untiled.calculate(atoms.copy(), properties=["energy", "forces"])

    tiled, atoms = _build_calculator(
        tmp_path / "qualified-tiled.json",
        execution_mh1_tile_mode="tiled",
        **retained,
    )
    tiled.calculate(atoms.copy(), properties=["energy", "forces"])

    native = tiled._mh1_pipeline_native
    diagnostics = native.diagnostics()
    assert diagnostics["tile_mode"] == "tiled"
    rows = int(diagnostics["tile_rows"])
    assert rows > 0
    assert int(diagnostics["tile_count"]) == -(-700 // rows)
    assert str(native.workspace.tile_mode) == "tiled"

    # The tiled walk runs the same h stage over the fixed grid, so the two
    # routes agree within the forward's declared band; the reverse reduces the
    # same node forces.
    np.testing.assert_allclose(
        np.asarray(tiled.results["forces"], dtype=np.float64),
        np.asarray(untiled.results["forces"], dtype=np.float64),
        rtol=0.0,
        atol=1.0e-5,
    )
    # The band is per atom: this total is a 700-atom sum, so it admits the
    # same rounding the per-element comparisons above admit (measured 1.5e-6
    # eV total, 2.2e-9 eV/atom, against this 7e-4 eV bound).
    np.testing.assert_allclose(
        float(tiled.results["energy"]),
        float(untiled.results["energy"]),
        rtol=0.0,
        atol=PROVISIONAL_BAND * len(atoms),
    )


def test_execution_mh1_tile_rows_is_honoured_exactly(tmp_path, monkeypatch):
    """An explicit row count pins the grid; 0 selects from the device window."""

    if _backend() == "hip":
        pytest.skip("the MH1 staged calculator is qualified on host and SM120")
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))

    retained = {
        "execution_mh1_node_state_policy": "full-retention-v1",
        "low_memory": False,
        "execution_mh1_l0_route": "legacy",
    }
    pinned, atoms = _build_calculator(
        tmp_path / "qualified-pin.json",
        execution_mh1_tile_mode="tiled",
        execution_mh1_tile_rows=128,
        **retained,
    )
    pinned.calculate(atoms.copy(), properties=["energy", "forces"])
    workspace = pinned._mh1_pipeline_native.workspace
    assert int(workspace.tile_rows) == 128
    assert int(workspace.tile_count) == (700 + 128 - 1) // 128

    # Auto selection records the walk device's window and picks a fitting grid.
    auto, atoms = _build_calculator(
        tmp_path / "qualified-auto.json",
        execution_mh1_tile_mode="tiled",
        **retained,
    )
    auto.evaluator._set_execution_geometry_device_memory_info_for_testing(
        8 * 1024**3, 16 * 1024**3
    )
    auto.calculate(atoms.copy(), properties=["energy", "forces"])
    workspace = auto._mh1_pipeline_native.workspace
    rows = int(workspace.tile_rows)
    assert rows in (1024, 768, 512, 384, 256)
    assert int(workspace.tile_count) == -(-700 // rows)


def test_calculator_tiled_walk_takes_the_staged_layer_zero_route(tmp_path, monkeypatch):
    """A tiled walk runs the staged layer-0 stage, never the whole-pass
    factored entry, so ``auto`` resolves to the same route ``legacy`` names and
    the two agree. The whole-pass carrier's tiled-factored refusal is
    unreachable from this route: the session drives the staged cursor."""

    if _backend() == "hip":
        pytest.skip("the MH1 staged calculator is qualified on host and SM120")
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))

    retained = {
        "execution_mh1_tile_mode": "tiled",
        "execution_mh1_node_state_policy": "full-retention-v1",
        "low_memory": False,
    }
    automatic, atoms = _build_calculator(tmp_path / "tiled-auto.json", **retained)
    automatic.calculate(atoms.copy(), properties=["energy", "forces"])
    explicit, atoms = _build_calculator(
        tmp_path / "tiled-legacy.json",
        execution_mh1_l0_route="legacy",
        **retained,
    )
    explicit.calculate(atoms.copy(), properties=["energy", "forces"])

    diagnostics = automatic._mh1_pipeline_native.diagnostics()
    assert diagnostics["tile_mode"] == "tiled"
    assert diagnostics["l0_route"] == "legacy"
    assert diagnostics["fallback_reason"] is None
    # Both walks take the same staged layer-0 stage; the band is the one this
    # file already admits for a tiled walk against an untiled one.
    np.testing.assert_allclose(
        float(automatic.results["energy"]),
        float(explicit.results["energy"]),
        rtol=0.0,
        atol=PROVISIONAL_BAND * len(atoms),
    )
    np.testing.assert_allclose(
        np.asarray(automatic.results["forces"], dtype=np.float64),
        np.asarray(explicit.results["forces"], dtype=np.float64),
        rtol=0.0,
        atol=1.0e-5,
    )


def test_execution_mh1_l0_route_is_refused_by_name(tmp_path, monkeypatch):
    """The layer-0 route vocabulary refuses anything but 'auto' or 'legacy'."""

    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))

    with pytest.raises(ValueError, match="execution_mh1_l0_route must be one of"):
        _build_calculator(
            tmp_path / "qualified-route.json",
            execution_mh1_l0_route="factored-only",
        )


def test_calculator_staged_walk_refuses_the_alias_policy(tmp_path, monkeypatch):
    """`reuse-adjoints-v1` is a whole-module alias; the staged carrier has no
    stage that overwrites a dead forward row with its adjoint, so the staged
    route refuses the name instead of charging full retention for it."""

    if _backend() == "hip":
        pytest.skip("the MH1 staged calculator is qualified on host and SM120")
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))

    with pytest.raises(ValueError, match="whole-module route"):
        _build_calculator(
            tmp_path / "qualified-alias.json",
            execution_mh1_node_state_policy="reuse-adjoints-v1",
            low_memory=False,
        )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_public_tiled_request_matches_both_routes(tmp_path, precision):
    from ase.stress import full_3x3_to_voigt_6_stress
    from symmetrix import Symmetrix
    from symmetrix.pipeline import Pipeline
    from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

    if _backend() == "hip":
        pytest.skip("the MH1 staged calculator is qualified on host and CUDA")
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    for interaction, beta in zip(data["interactions"], DENSITY_BETAS, strict=True):
        interaction["beta"] = beta
    model = tmp_path / "density.json"
    model.write_text(json.dumps(data))
    atoms = _mh1_partial_node_tile_atoms(137)

    def evaluate(pipeline, rows=None):
        calc = Symmetrix(
            str(model),
            dtype=precision,
            execution_pipeline=pipeline,
            use_tiled_execution=rows is not None,
            execution_staged={"tile_rows": rows} if rows else None,
        )
        calc.calculate(atoms.copy(), properties=["energy", "forces", "stress"])
        if rows:
            ws = calc._mh1_pipeline_native.workspace
            assert ws.tile_mode == "tiled"
            assert ws.tile_rows == rows
            assert ws.tile_count == (len(atoms) + rows - 1) // rows
            allocated = sum(
                size for key, size in ws.byte_report().items() if ".tile." in key
            )
            assert ws.tile_bytes_for_rows(rows) == allocated > 0
        return {
            key: np.array(calc.results[key])
            for key in ("energy", "energies", "forces", "stress")
        }

    whole = evaluate("whole-module")
    staged = evaluate("staged")
    for rows in (64, 128, 256):
        tiled = evaluate("staged", rows)
        for key, values in tiled.items():
            atol = 1e-10 if precision == "float64" else PROVISIONAL_BAND
            if key == "energy":
                atol *= len(atoms)
            for reference in (whole, staged):
                np.testing.assert_allclose(
                    values,
                    reference[key],
                    rtol=0,
                    atol=atol,
                    err_msg=f"{key}, rows={rows}",
                )

    kwargs = dict(target=_backend_name(), precision=precision, use_tiled_execution=True)
    with Pipeline(model, **kwargs, staged={"tile_rows": 64}).prepare(atoms) as session:
        session.run_until("finished")
        assert list(session._cursor.report()["tile_launches"]) == [3, 3]
        for field, key in (
            ("node_energies", "energies"),
            ("node_forces", "forces"),
            ("stress", "stress"),
        ):
            actual = np.asarray(session.state_array(field))
            if key == "stress":
                actual = full_3x3_to_voigt_6_stress(actual.reshape(3, 3))
            np.testing.assert_allclose(
                actual.reshape(staged[key].shape),
                staged[key],
                rtol=0,
                atol=1e-10 if precision == "float64" else PROVISIONAL_BAND,
            )
    with pytest.raises(ValueError, match="conflicts with tile_mode"):
        Pipeline(model, **kwargs, staged={"tile_mode": "untiled"})
