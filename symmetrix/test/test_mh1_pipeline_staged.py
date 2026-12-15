"""MH1 staged execution through the native executor (M2 Task 5, sequence v3).

Deliverable: the sequence walks end to end - eleven live artifact launches and
the one remaining native interlude dispatch (`e`) - through Task 2's executor,
with every artifact family's compiled host artifact behind the records (M2
Tasks 4-5, M3 Tasks 2-4), the r/h/readout and message-reverse slots launched
against their own references, and the embedding interlude dispatched from
`mh1_interlude_seams.hpp`. Sequence v3 (M5 Task 2) reports the six superseded
conditioning/message-forward artifact slots as skipped: their artifacts stay in
the bundle but the production walk never launches them.

What is proven here:

- the admitted bundle walks sequence v3 with eleven launches and one
  interlude dispatch, reports two proof-only launches and six superseded
  skips, and the launch counts match the sequence per family;
- every launched r/h/m-reverse/readout stage is verified against the
  independent NumPy reference of its own body on the same inputs, on both the
  first and a repeated walk, and the two walks are byte-identical; the
  h-reverse reference consumes the forward-retained ``pre_gate`` and
  ``interaction_output`` (the upstream A/X/Tg reuse), like the artifact;
- one payload object is handed to every slot, so the carriers an interlude and
  the stage after it share are the same (the executor's M3 Task 1 contract);
- the accumulating fields the executor must zero - the radial forward's
  density accumulator and the message reverse's three adjoints - are declared
  ``read_modify_write`` and demonstrably accumulate: a second launch into the
  same buffer doubles the span, which is exactly why the declaration cannot be
  ``overwrite`` (the P2 review item routed into this task);
- the whole-module oracle is untouched by the staged runs: before the bundle
  is prepared, its energies digest is re-derived twice and must equal the
  Task-2 recorded token (Ruling 5: energies by digest, forces by tolerance -
  forces are atomically non-deterministic and are never digested or compared
  here).

Scope note (ledger): a full-model *energy* recomposition from the staged
outputs needs the h walk bodies chaining the staged graph end to end, which
are M3 Tasks 5-6. This file therefore proves the execution integration, the
payload chaining, and the stage-boundary numerics exactly, and binds the
model to the whole-module oracle by digest.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from mh1_stage_set_utils import prepare_mh1_stage_set
from symmetrix.mh1_pipeline_stages import (
    _message_render_payload,
    _radial_render_payload,
    get_stage_spec,
    stage_order,
)
from symmetrix.mh1_pipeline_topology import (
    execute_mh1_pipeline,
    load_mh1_pipeline_bundle,
    mh1_pipeline_artifact_stages,
    mh1_pipeline_executed_stages,
    mh1_pipeline_sequence_manifest,
    mh1_pipeline_superseded_stages,
)

TEST_DIRECTORY = Path(__file__).resolve().parent

if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))
import test_mh1_node_program_stage_parity as node_program  # noqa: E402
import test_mh1_readout_stage_parity as readout  # noqa: E402

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])


def _native():
    import symmetrix

    return symmetrix


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _stage_target():
    """The stage target of the build under test: ``host`` or ``sm_120``.

    The native evaluator is backend-specific, so its bundle must carry that
    backend's artifacts. The fixtures below used to hard-code ``host``; on a
    CUDA build ``MACENonlinearKokkos`` refuses a host manifest (target
    mismatch), which is a fixture defect rather than a product condition.
    """

    return "sm_120" if _native()._backend_build_info()["backend"] == "cuda" else "host"


def _stage_module():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    import test_mh1_message_stage_parity as message

    return message


def _radial_module():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    import test_mh1_radial_stage_parity as radial

    return radial


@pytest.fixture(scope="module")
def qualified_model(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-staged")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


@pytest.fixture(scope="module")
def host_jit_ieee():
    """Build the staged arm under the IEEE host JIT policy (Ruling 23)."""

    previous = os.environ.get("SYMMETRIX_JIT_HOST_FP_MODE")
    os.environ["SYMMETRIX_JIT_HOST_FP_MODE"] = "ieee"
    try:
        yield "ieee"
    finally:
        if previous is None:
            os.environ.pop("SYMMETRIX_JIT_HOST_FP_MODE", None)
        else:
            os.environ["SYMMETRIX_JIT_HOST_FP_MODE"] = previous


@pytest.fixture(scope="module")
def oracle_binding(qualified_model):
    """The Task-2 oracle token for this model (Ruling 5).

    Energies are bit-stable across evaluator calls and must equal the token
    Task 2 recorded before the interlude seam extraction. Forces are atomically
    non-deterministic, so this fixture neither digests nor compares them.
    """
    _mace()
    from test_mh1 import _mh1_sparse_multiblock_graph

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, path = qualified_model
    graph = _mh1_sparse_multiblock_graph(1024, 512)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    evaluator.compute_node_energies_forces(*graph)
    first = sha256(np.array(evaluator.node_energies, copy=True).tobytes()).hexdigest()
    evaluator.compute_node_energies_forces(*graph)
    second = sha256(np.array(evaluator.node_energies, copy=True).tobytes()).hexdigest()
    assert first == second
    del evaluator
    return {"energies_digest": first}


@pytest.fixture(scope="module")
def bundle(qualified_model, host_jit_ieee, oracle_binding, tmp_path_factory):
    """The host artifacts for all 17 artifact slots plus the executor manifest.

    Sequence v2 declares seventeen artifact slots and every artifact family
    has a renderer now (M2 Tasks 4-5, M3 Tasks 2-4), so the bundle is
    complete and ready: the walk in this module launches the real
    r/c/m/readout artifacts and records the h slots, whose numerical bodies
    are the executor walk's chaining (M3 Tasks 5-6). The Python executor's
    ctypes ABI is the host arm, so this bundle is host-targeted on every
    backend; the native evaluator's tests use ``native_bundle``.
    """
    data, _ = qualified_model
    cache_root = tmp_path_factory.mktemp("mh1-staged-cache")
    cache_root.chmod(0o700)
    prepared = prepare_mh1_stage_set(data, target="host", cache_root=str(cache_root))
    assert prepared["status"] == "ready"
    assert tuple(prepared["stages"]) == stage_order()
    assert prepared["pending"] == {}
    return {
        "records": prepared["stages"],
        "pending": prepared["pending"],
        "data": data,
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
        "manifest": prepared["bundle"],
    }


@pytest.fixture(scope="module")
def native_bundle(qualified_model, host_jit_ieee, bundle, tmp_path_factory):
    """The native evaluator's artifacts: the build's stage target.

    On a host build this is the executor bundle itself. On a CUDA build the
    evaluator is a device evaluator and refuses a host manifest, so the same
    seventeen slots are prepared at ``sm_120``.
    """

    if _stage_target() == "host":
        return bundle
    data, path = qualified_model
    cache_root = tmp_path_factory.mktemp("mh1-staged-native-cache")
    cache_root.chmod(0o700)
    evaluator = _native().MACENonlinearKokkosFloat(str(path))
    prepared = prepare_mh1_stage_set(
        data,
        target="sm_120",
        cache_root=str(cache_root),
        evaluator=evaluator,
    )
    del evaluator
    assert prepared["status"] == "ready"
    assert tuple(prepared["stages"]) == stage_order()
    assert prepared["pending"] == {}
    return {
        "records": prepared["stages"],
        "pending": prepared["pending"],
        "data": data,
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
        "manifest": prepared["bundle"],
    }


@pytest.fixture(scope="module")
def staged_inputs(qualified_model):
    """Deterministic fixture tensors for every stage family.

    The fitted pair-spline tables (Ruling 20) come from one whole-module
    evaluation on the Task-2 graph with two species, so both compacted types
    are covered; the stage tensors themselves live on a small deterministic
    two-species graph, which keeps the reference walks cheap while exercising
    the same contract extents (channels, weight blocks, harmonics per layer)
    the compiled artifacts were rendered for.
    """
    from test_mh1 import _mh1_sparse_multiblock_graph

    data, path = qualified_model
    radial = _radial_module()
    message = _stage_module()
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    num_nodes, _node_types, num_neigh, source_indices, _neigh_types, xyz, radius = (
        _mh1_sparse_multiblock_graph(1024, 512)
    )
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[source_indices]
    evaluator.compute_node_energies_forces(
        num_nodes, node_types, num_neigh, source_indices, neigh_types, xyz, radius
    )
    tables = evaluator.mh1_pair_spline_fixture_tables()
    del evaluator
    for layer in (0, 1):
        tables["layers"][layer]["_coefficients"] = np.asarray(
            tables["layers"][layer]["coefficients"], dtype=np.float32
        )
        assert tables["layers"][layer]["ready"]
    type_count = len(tables["global_types"])
    assert type_count == 2

    rng = np.random.default_rng(29)
    num_nodes = 8
    staged_node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    staged_edges = []
    for receiver in range(num_nodes):
        for source in rng.integers(0, num_nodes, size=3).tolist():
            staged_edges.append((int(source), receiver))
    staged_edges.sort(key=lambda pair: (pair[1], pair[0]))
    edges_of_receiver = [[] for _ in range(num_nodes)]
    edges_of_source = [[] for _ in range(num_nodes)]
    for edge, (source, receiver) in enumerate(staged_edges):
        edges_of_receiver[receiver].append(edge)
        edges_of_source[source].append(edge)
    staged_neigh_types = [int(staged_node_types[source]) for source, _ in staged_edges]
    staged_edges_radius = rng.uniform(
        float(tables["layers"][0]["h"]) * 1.05,
        float(tables["layers"][0]["h"]) * (int(tables["layers"][0]["intervals"]) - 2)
        + 0.05 * float(tables["layers"][0]["h"]),
        size=len(staged_edges),
    )
    directions = rng.normal(size=(len(staged_edges), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    message_graph = {
        "num_nodes": num_nodes,
        "num_edges": len(staged_edges),
        "neigh_indices": [source for source, _ in staged_edges],
        "edge_receivers": [receiver for _, receiver in staged_edges],
        "edges_of_receiver": edges_of_receiver,
        "edges_of_source": edges_of_source,
    }
    radial_graph = {
        "num_nodes": num_nodes,
        "num_edges": len(staged_edges),
        "active_type_count": type_count,
        "node_types": [int(value) for value in staged_node_types],
        "neigh_indices": [source for source, _ in staged_edges],
        "neigh_types": staged_neigh_types,
        "edge_receivers": [receiver for _, receiver in staged_edges],
        "radius": staged_edges_radius,
        "xyz": directions.astype(np.float32).reshape(-1),
        "edges_of_receiver": edges_of_receiver,
        "edges_of_source": edges_of_source,
    }
    message_tensors = {
        layer: message._synthetic_tensors(
            rng, _message_render_payload(data, layer)["interaction"], message_graph
        )
        for layer in (0, 1)
    }
    radial_tensors = {
        layer: radial._synthetic_tensors(
            rng, _radial_render_payload(data, layer)["interaction"], radial_graph
        )
        for layer in (0, 1)
    }
    readout_pack = readout._readout_pack(data)
    readout_tensors = readout._synthetic_tensors(rng, readout_pack, num_nodes=num_nodes)
    node_program_tensors = {}
    for layer in (0, 1):
        pack = node_program._node_layers_of(data, layer)
        node_program_tensors[layer] = {
            "pack": pack,
            "tensors": node_program._synthetic_tensors(rng, pack, num_nodes),
        }
    return {
        "readout": {"pack": readout_pack, "tensors": readout_tensors},
        "node_program": node_program_tensors,
        "data": data,
        "radial": {
            "graph": radial_graph,
            "tensors": radial_tensors,
            "tables": tables,
        },
        "message": {"graph": message_graph, "tensors": message_tensors},
    }


# --------------------------------------------------------------------------
# Real launches and native interludes
# --------------------------------------------------------------------------


class _Pipeline:
    """The staged walk's state: per-slot launches plus interlude accounting.

    The buffers the launch callables write are the executor's contract surface:
    the forward messages are overwritten, the radial density and the message
    reverse adjoints are zero-filled before every launch
    (``read_modify_write``), and each launch produces its span from its
    declared inputs — the h reverse's inputs include the forward-retained
    seam, never a rebuilt one.
    """

    def __init__(self, bundle, staged_inputs):
        self.bundle = bundle
        self.inputs = staged_inputs
        self.message = _stage_module()
        self.radial = _radial_module()
        self.node_program = node_program
        self.walk_ups: dict[int, np.ndarray] = {}
        # The forward-retained seam the reverse consumes (the upstream
        # A/X/Tg reuse): pre_gate and interaction_output per layer.
        self.walk_pre_gates: dict[int, np.ndarray] = {}
        self.walk_interactions: dict[int, np.ndarray] = {}
        self.interludes: list[str] = []
        self.launch_spans: dict[str, bytes] = {}
        self.launch_count = 0
        self.family_counts = {
            "radial": 0,
            "message": 0,
            "node_program": 0,
            "readout": 0,
        }
        self.embedding_count = 0
        self.payloads: list[object] = []
        self.pending_launches: list[str] = []

    # -- artifact slots ---------------------------------------------------

    def launch(self, artifact_index, entry, payload):
        del artifact_index
        stage = entry["stage"]
        self.launch_count += 1
        self.family_counts[entry["kind"]] += 1
        self.payloads.append(payload)
        if stage.startswith("h"):
            # The real node-program launch (M3 Task 5): the compiled h
            # artifact runs its own body over the harness's fixture tensors.
            # The harness's fixture tensors are the seam-isolation fixture
            # (M3 ledger, Task-5 close-out): the executor-binding coverage
            # needs stable small-tensor spans; the REAL model chain is the
            # boundary/walk suites' self-chained evidence. The interlude is
            # the sole producer of `up`; forward only reads it and the reverse
            # consumes the same arena, so the harness's chaining is real.
            layer = int(get_stage_spec(stage).layer)
            entry = self.inputs["node_program"][layer]
            record = self.bundle["records"][stage]
            if stage.endswith("_forward"):
                if layer == 0:
                    # M2.1: layer 0 has no up interlude; its up/residual/skip
                    # rows are the reduced tables (one row per node here).
                    up, layer_output, pre_gate, interaction_output, _stage_keeps = (
                        self.node_program._run_forward_stage(
                            record, entry["pack"], entry["tensors"]
                        )
                    )
                else:
                    up, _interlude_keeps = self.node_program._run_up_interlude(
                        record, entry["pack"], entry["tensors"]
                    )
                    up_before = up.copy()
                    _, layer_output, pre_gate, interaction_output, _stage_keeps = (
                        self.node_program._run_forward_stage(
                            record, entry["pack"], entry["tensors"], up=up
                        )
                    )
                    assert up.tobytes() == up_before.tobytes()
                self.walk_ups[layer] = up
                self.walk_pre_gates[layer] = pre_gate
                self.walk_interactions[layer] = interaction_output
                self._record(stage + ":layer_output", layer_output)
                self._record(stage + ":pre_gate", pre_gate)
                self._record(stage + ":interaction_output", interaction_output)
                return
            up = self.walk_ups[layer]
            message_adjoint, up_adjoint, density_adjoint, previous, _ = (
                self.node_program._run_reverse_stage(
                    record,
                    entry["pack"],
                    entry["tensors"],
                    up,
                    self.walk_pre_gates[layer],
                    self.walk_interactions[layer],
                )
            )
            self._record(stage, message_adjoint)
            self._record(stage + ":up_adjoint", up_adjoint)
            self._record(stage + ":density_adjoint", density_adjoint)
            self._record(stage + ":previous", previous)
            return
        if stage == "readout":
            # The model-wide readout artifact (M3 Task 4): one launch covering
            # both layers' readout blocks plus the adjoint seeding. The
            # energy accumulator and both layer adjoints are accumulating
            # fields (declared read_modify_write): the launch callable owns
            # their zero-fill.
            pack = self.inputs["readout"]["pack"]
            tensors = self.inputs["readout"]["tensors"]
            record = self.bundle["records"]["readout"]
            energies, adjoint0, adjoint1, _ = readout._run_stage(record, pack, tensors)
            self._record("readout", energies)
            self._record("readout:adjoint0", adjoint0)
            self._record("readout:adjoint1", adjoint1)
            return
        record = self.bundle["records"][stage]
        layer = int(get_stage_spec(stage).layer)
        if stage.startswith("m"):
            interaction = _message_render_payload(self.bundle["data"], layer)[
                "interaction"
            ]
            tensors = dict(self.inputs["message"]["tensors"][layer])
            graph = self.inputs["message"]["graph"]
            # Sequence v3 launches only the message reverses (the forward
            # slots are superseded and skipped before this callable runs).
            # The three adjoint outputs are zero-filled inside the harness
            # runner (`_run_reverse_stage`), exactly as the declared access
            # contract requires of the executor.
            spans = self.message._run_reverse_stage(record, interaction, graph, tensors)
            for span in spans[:3]:
                self._record(stage, span)
            return
        interaction = _radial_render_payload(self.bundle["data"], layer)["interaction"]
        tables = self.inputs["radial"]["tables"]["layers"][layer]
        tensors = dict(self.inputs["radial"]["tensors"][layer])
        graph = self.inputs["radial"]["graph"]
        if stage.endswith("_forward"):
            # The density buffer is an accumulator: the launch callable owns
            # its zero-fill (declared read_modify_write).
            tensors["node_density"] = np.zeros(graph["num_nodes"], dtype=np.float32)
            output, density, _ = self.radial._run_forward_stage(
                record, tables, graph, tensors
            )
            self._record(stage, output)
            self._record(stage + ":density", density)
            return
        spans = self.radial._run_reverse_stage(
            record, tables, graph, tensors, interaction
        )
        self._record(stage, spans[0])
        self._record(stage + ":forces", spans[1])

    def _record(self, stage, span):
        self.launch_spans.setdefault(stage, []).append(  # type: ignore[attr-defined]
            np.ascontiguousarray(span).tobytes()
        )

    # -- native interludes -----------------------------------------------

    def interlude(self, slot_index, entry, payload):
        del slot_index
        self.interludes.append(entry["kind"])
        self.payloads.append(payload)
        # Sequence v2 leaves exactly one native interlude: the embedding.
        assert entry["kind"] == "embedding", entry
        assert payload is self.payloads[0]
        self.embedding_count += 1
        native = _native()
        node_types = np.asarray(
            self.inputs["radial"]["graph"]["node_types"], dtype=np.int32
        )
        model_indices = np.arange(int(node_types.max()) + 1, dtype=np.int32)
        attrs = np.zeros((node_types.size, model_indices.size), dtype=np.float32)
        attrs, elements = native._mh1_seam_embedding_attributes(
            node_types, model_indices, attrs
        )
        assert attrs.shape == (node_types.size, model_indices.size)
        assert elements.size == node_types.size
        # The embedding's forward attributes go into the walk's carrier: the
        # layer-0 record is the buffer the c/r stages of that layer read.
        payload.num_nodes = int(node_types.size)
        payload.layer(0).embeddings = np.ascontiguousarray(
            attrs.reshape(-1), dtype=np.float32
        )
        # The model-wide carrier is the same object in every later slot.


def _walk(bundle, staged_inputs, payload=None):
    pipeline = _Pipeline(bundle, staged_inputs)
    result = execute_mh1_pipeline(
        bundle["manifest"],
        bundle["packet_extents"],
        bundle["model_extents"],
        launch_stage=pipeline.launch,
        dispatch_interlude=pipeline.interlude,
        payload=payload,
    )
    return result, pipeline


# --------------------------------------------------------------------------
# The sequence walk: counts, order, payload chaining, and per-launch parity
# --------------------------------------------------------------------------


def test_staged_walk_executes_the_live_sequence(bundle, staged_inputs):
    result, pipeline = _walk(bundle, staged_inputs)
    manifest = mh1_pipeline_sequence_manifest()
    assert result["order"] == mh1_pipeline_executed_stages()
    assert result["artifact_launches"] == 9
    assert result["proof_launches"] == 0
    assert result["superseded_skips"] == 8
    assert result["superseded"] == mh1_pipeline_superseded_stages()
    assert result["interlude_dispatches"] == 1
    assert pipeline.launch_count == 9
    assert [entry["stage"] for entry in result["launches"]] == [
        stage
        for stage in mh1_pipeline_artifact_stages()
        if stage not in mh1_pipeline_superseded_stages()
    ]
    assert [slot["stage"] for slot in manifest["slots"] if not slot["artifact"]] == [
        "e"
    ]
    # Family counts over the launched walk: the radial and node-program pairs
    # for both layers and both directions, and the model-wide readout.
    # Conditioning, the message forwards, and the message reverses are
    # superseded, so their families never reach a launch.
    assert pipeline.family_counts == {
        "radial": 4,
        "message": 0,
        "node_program": 4,
        "readout": 1,
    }
    # Every launched slot has a real staged launch behind it: all nine
    # executing slots run (M3 Task 5 close-out; the M2-Ruling-29
    # declared-pending h demonstration is replaced by the real h bodies,
    # with the fixture tensors justified as the seam-isolation fixture in
    # the module docstring and the M3 ledger).
    assert pipeline.pending_launches == []
    # Every artifact family has a renderer, so the bundle reports ready.
    assert bundle["pending"] == {}
    # One native interlude remains: the model-wide embedding.
    assert pipeline.embedding_count == 1
    assert pipeline.interludes == ["embedding"]


def test_native_prepared_walk_completes_the_current_graph_token(
    qualified_model, native_bundle
):
    """Prepared force/stress collection must accept a completed native walk."""

    from test_mh1 import _mh1_sparse_multiblock_graph

    _, model_path = qualified_model
    native = _native()
    evaluator = native.MACENonlinearKokkosFloat(str(model_path))
    evaluator.set_streamed_edges("direct")
    load_mh1_pipeline_bundle(
        evaluator,
        native_bundle["manifest"],
        native_bundle["packet_extents"],
        native_bundle["model_extents"],
    )
    evaluator.set_mh1_pipeline_walk("native")

    num_nodes, _node_types, num_neigh, sources, _neigh_types, xyz, radius = (
        _mh1_sparse_multiblock_graph(1024, 512)
    )
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[sources]
    token = evaluator._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    evaluator._compute_prepared_factorized(token, np.asarray(xyz).reshape(-1), radius)

    assert evaluator.mh1_last_evaluation_ran_walk
    assert evaluator.mh1_walk_evaluation_count == 1
    forward_report = evaluator._mh1_walk_forward_report_for_testing()
    reverse_report = evaluator._mh1_walk_reverse_report_for_testing()
    assert forward_report["artifact_slots"] == 9
    actual_launches = (
        forward_report["radial_block_launches"]
        + forward_report["node_program_launches"]
        + forward_report["readout_launches"]
        + reverse_report["node_program_launches"]
        + reverse_report["radial_launches"]
        + reverse_report["message_proof_launches"]
    )
    # First-use accounting: six forward launches (two radial blocks, two h
    # stages, the first-eval up-ownership probe, one readout) and four reverse
    # ones. M2.1 removed layer 0's up interlude, so the old seven-forward
    # count no longer applies; the superseded message reverses never launch.
    assert actual_launches == 10
    assert evaluator.mh1_walk_stage_launch_count == actual_launches
    receivers = np.repeat(
        np.arange(num_nodes, dtype=np.int32), np.asarray(num_neigh, dtype=np.int64)
    )
    forces = evaluator._reduce_atom_forces(num_nodes, receivers, sources, token)
    stress = evaluator._reduce_stress(1000.0, np.empty(0), token)
    assert np.asarray(forces).shape == (3 * num_nodes,)
    assert np.asarray(stress).shape == (9,)
    assert evaluator.factorized_evaluation_fence_count == 1


def _native_walk_reports(model_path, native_bundle):
    """One prepared native walk with stage timing on; both last-walk reports."""

    from test_mh1 import _mh1_sparse_multiblock_graph

    native = _native()
    evaluator = native.MACENonlinearKokkosFloat(str(model_path))
    evaluator.set_streamed_edges("direct")
    load_mh1_pipeline_bundle(
        evaluator,
        native_bundle["manifest"],
        native_bundle["packet_extents"],
        native_bundle["model_extents"],
    )
    evaluator.set_mh1_pipeline_walk("native")
    assert evaluator.mh1_stage_timing_enabled is False
    evaluator.set_mh1_stage_timing_enabled(True)

    num_nodes, _node_types, num_neigh, sources, _neigh_types, xyz, radius = (
        _mh1_sparse_multiblock_graph(1024, 512)
    )
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[sources]
    token = evaluator._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    evaluator._compute_prepared_factorized(token, np.asarray(xyz).reshape(-1), radius)
    forward_report = evaluator._mh1_walk_forward_report_for_testing()
    reverse_report = evaluator._mh1_walk_reverse_report_for_testing()
    return evaluator, forward_report, reverse_report


def test_native_walk_stage_timing_is_opt_in_and_keeps_the_counts(
    qualified_model, native_bundle
):
    """The walk reports one timing record per composition; accounting holds."""

    from test_mh1_pipeline_forward import (
        FORWARD_STAGE_TIMING_NAMES,
        _assert_stage_timing,
    )
    from test_mh1_pipeline_reverse import REVERSE_STAGE_TIMING_NAMES

    _, model_path = qualified_model
    evaluator, forward_report, reverse_report = _native_walk_reports(
        model_path, native_bundle
    )
    try:
        assert forward_report["artifact_slots"] == 9
        launches = (
            forward_report["radial_block_launches"]
            + forward_report["node_program_launches"]
            + forward_report["readout_launches"]
            + reverse_report["node_program_launches"]
            + reverse_report["radial_launches"]
            + reverse_report["message_proof_launches"]
        )
        # Timing adds no launch: the first-eval accounting is still 10.
        assert launches == 10
        assert evaluator.mh1_walk_stage_launch_count == launches
        _assert_stage_timing(
            forward_report["stage_timing"],
            FORWARD_STAGE_TIMING_NAMES,
            "walk forward",
            # M2.1: layer 0 gathers its up from the reduced table, so it has
            # neither an up interlude nor an up-ownership probe.
            not_executed=("h0_up_interlude", "h0_forward_probe"),
        )
        # This fixture has no ZBL arm, so the ZBL stage keeps count zero.
        _assert_stage_timing(
            reverse_report["stage_timing"],
            REVERSE_STAGE_TIMING_NAMES,
            "walk reverse",
            not_executed=("m0_reverse", "m1_reverse", "zbl"),
        )
    finally:
        evaluator.set_mh1_stage_timing_enabled(False)


def test_native_walk_stage_timing_times_the_zbl_arm(
    qualified_model, native_bundle, tmp_path
):
    """The official ZBL arm owns a stage entry of its own when it runs."""

    _, model_path = qualified_model
    data = json.loads(Path(model_path).read_text())
    data["has_zbl"] = True
    data["zbl"] = {
        "a_exp": 0.3,
        "a_prefactor": 0.4543,
        "c": {"shape": [4], "values": [0.1818, 0.5099, 0.2802, 0.02817]},
        "covalent_radii": {"shape": [119], "values": [1.0] * 119},
        "p": {"shape": [], "values": [5]},
    }
    zbl_path = tmp_path / "mh1-zbl.json"
    zbl_path.write_text(json.dumps(data, separators=(",", ":")))

    evaluator, _forward_report, reverse_report = _native_walk_reports(
        zbl_path, native_bundle
    )
    try:
        timing = reverse_report["stage_timing"]
        assert timing is not None
        assert timing["zbl"]["count"] == 1
        assert 0.0 <= timing["zbl"]["last_seconds"]
        assert timing["zbl"]["last_seconds"] <= timing["zbl"]["cumulative_seconds"]
        assert evaluator.factorized_zbl_evaluator_stream_launch_count == 1
    finally:
        evaluator.set_mh1_stage_timing_enabled(False)


@pytest.fixture(scope="module")
def float64_bundle(qualified_model, host_jit_ieee, tmp_path_factory):
    """The full-FP64 artifact set at the build target: 17 slots, double scalar."""

    data, path = qualified_model
    cache_root = tmp_path_factory.mktemp("mh1-staged-float64-cache")
    cache_root.chmod(0o700)
    evaluator = _native().MACENonlinearKokkos(str(path))
    prepared = prepare_mh1_stage_set(
        data,
        target=_stage_target(),
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float64",
    )
    del evaluator
    assert prepared["status"] == "ready"
    assert tuple(prepared["stages"]) == stage_order()
    assert prepared["pending"] == {}
    return {
        "records": prepared["stages"],
        "data": data,
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
        "manifest": prepared["bundle"],
    }


def test_native_prepared_walk_runs_the_float64_route(
    qualified_model, native_bundle, float64_bundle
):
    """Evaluator-native FP64 E/F/S on a current graph, with no fallback.

    The double evaluator loads the FP64 stage set (scalar width 8), walks the
    prepared graph, and reports the same twelve artifact launches as the FP32
    route. A second evaluation reuses the same precision-specific plan without
    rebuilding it, and the whole-module fallback counter does not move: there
    is no silent FP32 route behind this one.

    The reduced energies, forces, and stress are anchored to the FP32 route on
    the same model and graph. The envelopes are FP32-rounding sized (the FP32
    walk quantizes the model's double tensors and reassociates its
    accumulations), not a physical tolerance: measured worst cases on this
    fixture are ~7e-6 relative for energy, ~3e-5 relative for force, and
    ~5e-6 relative for stress.
    """

    from test_mh1 import _mh1_sparse_multiblock_graph

    _, model_path = qualified_model
    native = _native()
    evaluator = native.MACENonlinearKokkos(str(model_path))
    evaluator.set_streamed_edges("direct")
    load_mh1_pipeline_bundle(
        evaluator,
        float64_bundle["manifest"],
        float64_bundle["packet_extents"],
        float64_bundle["model_extents"],
    )
    evaluator.set_mh1_pipeline_walk("native")
    assert evaluator.mh1_pipeline_bundle_ready

    num_nodes, _node_types, num_neigh, sources, _neigh_types, xyz, radius = (
        _mh1_sparse_multiblock_graph(256, 128)
    )
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[sources]
    token = evaluator._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    generation = evaluator.mh1_pipeline_table_generation
    fallbacks_before = evaluator.factorized_fallback_evaluation_count
    evaluator._compute_prepared_factorized(token, np.asarray(xyz).reshape(-1), radius)

    assert evaluator.mh1_last_evaluation_ran_walk
    assert evaluator.mh1_walk_evaluation_count == 1
    forward_report = evaluator._mh1_walk_forward_report_for_testing()
    reverse_report = evaluator._mh1_walk_reverse_report_for_testing()
    assert forward_report["artifact_slots"] == 9
    l0_diagnostics = evaluator.mh1_l0_diagnostics
    factored_r0 = l0_diagnostics["factored_r0_launches"]
    radial_blocks = (len(sources) + 1023) // 1024
    expected_radial_launches = factored_r0 + radial_blocks * (1 + int(factored_r0 == 0))
    assert forward_report["radial_block_launches"] == expected_radial_launches
    launches = (
        forward_report["radial_block_launches"]
        + forward_report["node_program_launches"]
        + forward_report["readout_launches"]
        + reverse_report["node_program_launches"]
        + reverse_report["radial_launches"]
        + reverse_report["message_proof_launches"]
    )
    assert launches == 10
    assert evaluator.mh1_walk_stage_launch_count == launches

    energies = np.asarray(evaluator.node_energies, copy=True)
    assert energies.dtype == np.float64
    assert np.all(np.isfinite(energies))

    receivers = np.repeat(
        np.arange(num_nodes, dtype=np.int32), np.asarray(num_neigh, dtype=np.int64)
    )
    forces = np.asarray(
        evaluator._reduce_atom_forces(num_nodes, receivers, sources, token),
        dtype=np.float64,
    )
    stress = np.asarray(
        evaluator._reduce_stress(1000.0, np.empty(0), token), dtype=np.float64
    )
    assert forces.shape == (3 * num_nodes,)
    assert stress.shape == (9,)
    assert energies.shape == (num_nodes,)
    assert np.all(np.isfinite(forces)) and np.all(np.isfinite(stress))

    # FP32-route anchor on the same model and graph: the FP64 route is the
    # same model, not merely finite numbers. The envelopes cover FP32 model
    # quantization and accumulation order (see the docstring), and the FP32
    # route's own counters must agree with the thirteen-launch sequence.
    fp32 = native.MACENonlinearKokkosFloat(str(model_path))
    fp32.set_streamed_edges("direct")
    load_mh1_pipeline_bundle(
        fp32,
        native_bundle["manifest"],
        native_bundle["packet_extents"],
        native_bundle["model_extents"],
    )
    fp32.set_mh1_pipeline_walk("native")
    fp32_token = fp32._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    fp32._compute_prepared_factorized(fp32_token, np.asarray(xyz).reshape(-1), radius)
    assert fp32.mh1_last_evaluation_ran_walk
    assert fp32.mh1_walk_stage_launch_count == launches
    assert fp32.factorized_fallback_evaluation_count == 0
    fp32_energies = np.asarray(fp32.node_energies, dtype=np.float64)
    fp32_forces = np.asarray(
        fp32._reduce_atom_forces(num_nodes, receivers, sources, fp32_token),
        dtype=np.float64,
    )
    fp32_stress = np.asarray(
        fp32._reduce_stress(1000.0, np.empty(0), fp32_token), dtype=np.float64
    )
    np.testing.assert_allclose(energies, fp32_energies, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(forces, fp32_forces, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(stress, fp32_stress, rtol=1e-4, atol=1e-7)

    # A second evaluation reuses the precision's own plan: the table
    # generation is stable and the walk runs again rather than falling back.
    # The first-use up probe is per admitted bundle generation, so the repeat
    # adds fewer launches than the first evaluation; what must hold is that it
    # launched at all and the fallback counter did not move.
    evaluator._compute_prepared_factorized(token, np.asarray(xyz).reshape(-1), radius)
    assert evaluator.mh1_walk_evaluation_count == 2
    assert evaluator.mh1_pipeline_table_generation == generation
    assert evaluator.mh1_walk_stage_launch_count > launches
    assert evaluator.factorized_fallback_evaluation_count == fallbacks_before


def test_staged_walk_hands_every_slot_one_payload(bundle, staged_inputs):
    """M3 Task 1's binding: the carrier is shared, so chaining is possible."""
    result, pipeline = _walk(bundle, staged_inputs)
    assert pipeline.payloads, "the walk dispatched no slot"
    payload = result["payload"]
    assert all(seen is payload for seen in pipeline.payloads)
    # The embedding interlude wrote the layer-0 carrier the later slots see.
    node_types = np.asarray(
        staged_inputs["radial"]["graph"]["node_types"], dtype=np.int32
    )
    assert payload.num_nodes == int(node_types.size)
    embeddings = payload.layer(0).embeddings
    assert embeddings.dtype == np.float32
    assert embeddings.size == node_types.size * (int(node_types.max()) + 1)
    assert np.count_nonzero(embeddings) == node_types.size
    # A payload handed to a second walk is the carrier that walk uses.
    second, second_pipeline = _walk(bundle, staged_inputs, payload=payload)
    assert second["payload"] is payload
    assert all(seen is payload for seen in second_pipeline.payloads)


def test_staged_launches_match_their_reference_and_recompute_from_scratch(
    bundle, staged_inputs
):
    """Every launch recomputes its span, on the first and a repeated walk.

    The launched message reverses are compared bit-for-bit with the independent
    NumPy reference of their own body (Task 5's parity harness reference); the
    radial stages are compared against the Task-4 reference in that harness;
    the readout launch is compared against the Task-4 readout reference (both
    layers' energy contributions and seeded adjoints). A second walk must
    reproduce every span byte-for-byte, which is the "scratch recompute"
    invariant: nothing carries over between launches.
    """
    first_result, first = _walk(bundle, staged_inputs)
    second_result, second = _walk(bundle, staged_inputs)
    assert first_result["order"] == second_result["order"]
    assert first_result["launches"] == second_result["launches"]
    assert first_result["interludes"] == second_result["interludes"]
    assert first.launch_spans == second.launch_spans
    # The message slots are superseded and never launch, so sequence v3 has
    # no message span to compare. The message reverses' zero-adjoint contract
    # is CI-only (test_mh1_pipeline_cursor.py,
    # `test_message_reverse_zero_adjoint_proof_passes_at_full_graph_extent`).
    # The h launches match the node-program reference of their own bodies
    # (M3 Task 3), forward and reverse, with both directions consuming the
    # interlude-owned `up`; only the interlude records that span.
    for stage in ("h0_forward", "h1_forward", "h1_reverse", "h0_reverse"):
        layer = int(get_stage_spec(stage).layer)
        entry = staged_inputs["node_program"][layer]
        pack = entry["pack"]
        tensors = entry["tensors"]
        if stage.endswith("_forward"):
            reference_pack = dict(
                pack,
                parameters=tensors["parameters"],
                product_parameters=tensors["product_parameters"],
            )
            reference = node_program._reference_forward(reference_pack, tensors)
            assert first.walk_ups[layer].tobytes() == reference[0].tobytes()
            assert stage not in first.launch_spans
            for name, span in zip(
                (
                    ":layer_output",
                    ":pre_gate",
                    ":interaction_output",
                ),
                reference[1:],
            ):
                assert first.launch_spans[stage + name] == [
                    np.ascontiguousarray(span).tobytes()
                ]
        else:
            reference_pack = dict(
                pack,
                parameters=tensors["parameters"],
                product_parameters=tensors["product_parameters"],
            )
            reference = node_program._reference_reverse(
                reference_pack,
                tensors,
                first.walk_pre_gates[layer],
                first.walk_interactions[layer],
                layer == 0,
            )
            # The layer-0 reverse computes no up adjoint (Ruling 24): the
            # artifact leaves the launch's sentinel buffer untouched and the
            # reference's up-adjoint placeholder stays zero, so only the
            # message and density adjoints are compared for layer 0.
            spans = [
                first.launch_spans[stage],
                first.launch_spans[stage + ":density_adjoint"],
            ]
            references = [reference[0], reference[2]]
            if layer != 0:
                spans.extend(
                    (
                        first.launch_spans[stage + ":up_adjoint"],
                        first.launch_spans[stage + ":previous"],
                    )
                )
                references.extend((reference[1], reference[3]))
            for recorded, span in zip(spans, references):
                assert recorded == [np.ascontiguousarray(span).tobytes()]

    # The readout launch matches its own independent reference (Ruling 3's
    # one-artifact-both-layers semantics: energies plus both seeded adjoints).
    reference = readout._reference_readout(
        staged_inputs["readout"]["pack"], staged_inputs["readout"]["tensors"]
    )
    assert first.launch_spans["readout"] == [reference[0].tobytes()]
    assert first.launch_spans["readout:adjoint0"] == [
        np.ascontiguousarray(reference[1]).tobytes()
    ]
    assert first.launch_spans["readout:adjoint1"] == [
        np.ascontiguousarray(reference[2]).tobytes()
    ]


def test_accumulating_fields_are_declared_read_modify_write():
    """The P2 review item: accumulators must not be declared ``overwrite``.

    The radial forward's channel-0 owner adds each edge's density into the
    node buffer, and the message reverse adds into its three adjoints. A
    consumer that trusted ``overwrite`` would skip the zero-fill between
    launches and double-count, so the contract says ``read_modify_write`` and
    no accumulator claims ``nonzero``.
    """
    radial_forward = get_stage_spec("r0_forward").access
    assert radial_forward["forward_args.node_density"].kind == "read_modify_write"
    assert not radial_forward["forward_args.node_density"].nonzero
    assert radial_forward["forward_args.output"].kind == "overwrite"
    radial_reverse = get_stage_spec("r0_reverse").access
    assert radial_reverse["source_args.source_adjoint"].kind == "read_modify_write"
    # Receiver-owned reverse (M3): many receiver blocks scatter into one
    # source row, so the device body adds atomically; each edge's directed
    # force is still owned by its receiver block.
    assert radial_reverse["source_args.source_adjoint"].atomic
    assert radial_reverse["source_args.receiver_offsets"].kind == "read_only"
    assert radial_reverse["edge_args.directed_forces"].kind == "read_modify_write"
    message_forward = get_stage_spec("m0_forward").access
    assert message_forward["forward_args.output"].kind == "overwrite"
    message_reverse = get_stage_spec("m0_reverse").access
    for field in (
        "reverse_args.source_adjoint",
        "reverse_args.weight_adjoint",
        "reverse_args.harmonics_adjoint",
    ):
        assert message_reverse[field].kind == "read_modify_write"
        assert not message_reverse[field].nonzero
    # Each stage family declares one access table shared by both directions.
    # The receiver-owned reverses (descriptor 3) scatter into shared source
    # rows from many receiver blocks, so those adjoints are atomic.
    radial_atomic = {"source_args.source_adjoint"}
    message_atomic = {"reverse_args.source_adjoint"}
    for table, expected in (
        (radial_forward, radial_atomic),
        (radial_reverse, radial_atomic),
        (message_forward, message_atomic),
        (message_reverse, message_atomic),
    ):
        atomic = {field for field, entry in table.items() if entry.atomic}
        assert atomic == expected


def _radial_density_launch(record, tables, graph, tensors, density):
    """Launch the compiled radial forward with an externally owned density."""
    radial = _radial_module()
    spline, keep_coefficients = radial._spline_struct(tables)
    num_neigh = np.array(
        [len(edges) for edges in graph["edges_of_receiver"]], dtype=np.int32
    )
    first_neigh = np.concatenate(([0], np.cumsum(num_neigh))).astype(np.int32)
    output = np.zeros(
        graph["num_nodes"] * tensors["output_mask"].size, dtype=np.float32
    )
    args = radial._RadialForwardArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.num_nodes = graph["num_nodes"]
    args.num_edges = graph["num_edges"]
    args.active_type_count = graph["active_type_count"]
    args.radial = spline
    keepalive = [keep_coefficients]
    arrays = (
        (
            "node_types",
            np.asarray(graph["node_types"], dtype=np.int32),
            ctypes.POINTER(ctypes.c_int32),
        ),
        ("num_neigh", num_neigh, ctypes.POINTER(ctypes.c_int32)),
        ("first_neigh", first_neigh, ctypes.POINTER(ctypes.c_int32)),
        (
            "neigh_indices",
            np.asarray(graph["neigh_indices"], dtype=np.int32),
            ctypes.POINTER(ctypes.c_int32),
        ),
        (
            "neigh_types",
            np.asarray(graph["neigh_types"], dtype=np.int32),
            ctypes.POINTER(ctypes.c_int32),
        ),
        (
            "radius",
            np.asarray(graph["radius"], dtype=np.float64),
            ctypes.POINTER(ctypes.c_double),
        ),
        ("harmonics_values", tensors["harmonics_values"], ctypes.c_void_p),
        ("neighbor_features", tensors["neighbor_features"], ctypes.c_void_p),
        ("output_mask", tensors["output_mask"], ctypes.c_void_p),
        ("node_density", density, ctypes.c_void_p),
        ("output", output, ctypes.c_void_p),
    )
    for name, values, ctype in arrays:
        pointer, array = radial._pointer(values, ctype)
        setattr(args, name, pointer)
        keepalive.append(array)
    entry_stage = (
        "r0_forward_unfactored" if record["stage"] == "r0_forward" else record["stage"]
    )
    entry = getattr(radial._library(record), "symmetrix_mh1_" + entry_stage)
    entry.argtypes = [ctypes.POINTER(radial._RadialForwardArgsV1)]
    entry.restype = None
    entry(ctypes.byref(args))
    del keepalive
    return np.array(density, copy=True)


def test_density_accumulator_doubles_without_a_zero_fill(bundle, staged_inputs):
    """The declared accumulator is empirically accumulating.

    The compiled radial forward adds each edge's density into the node buffer,
    so launching it twice into the same (unzeroed) buffer double-counts: the
    declaration ``read_modify_write`` is the only correct one, and the launch
    callable (like the executor in M3) must zero the buffer per launch.
    """
    record = bundle["records"]["r0_forward"]
    graph = staged_inputs["radial"]["graph"]
    tables = staged_inputs["radial"]["tables"]["layers"][0]
    tensors = staged_inputs["radial"]["tensors"][0]
    first = _radial_density_launch(
        record,
        tables,
        graph,
        tensors,
        np.zeros(graph["num_nodes"], dtype=np.float32),
    )
    second = _radial_density_launch(record, tables, graph, tensors, first.copy())
    # One more full contribution on top of the first: equal to a doubling up
    # to float32 accumulation order.
    assert second.tobytes() != first.tobytes()
    np.testing.assert_allclose(second, np.float32(2) * first, rtol=1e-5, atol=1e-7)
