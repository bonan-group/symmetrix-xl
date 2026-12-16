"""MH1 pipeline fixture-intermediates accessor (M3 Task 5, Ruling 39).

The accessor (`MACENonlinearKokkosFloat.mh1_pipeline_fixture_intermediates`)
is the qualification-only, read-only read of the forward intermediates the
whole-module oracle already retains: the per-edge harmonic glue, the
conditioning/workspace scalars, and the per-layer chaining state (`up`,
`messages`, `densities`). It is the staged chain's boundary-verification
surface — the staged-vs-oracle end-to-end harness compares each stage
artifact's real chained output against the oracle's retained tensor — and
it carries no mutation surface (condition 39a), is named and documented as
fixture-only (39b, the `mh1_pair_spline_fixture_tables` precedent), and
projects only views the evaluation itself sized (39c: no recompute paths).

What this module pins today:

- the projection contract: every documented key, its shape discipline, and
  the evaluation-derived extents (graph nodes/edges, harmonics per edge,
  the per-layer widths) on the qualified two-layer model;
- the empirical execution-path facts the staged chain is built on
  (Ruling 38's "the staged walk uses the oracle's choice"): the qualified
  model runs the pair-spline execution — `radial` and `cutoffs` are
  unsized (the envelope is embedded), the conditioning graph embedding is
  unsized, and no generated host plugin launches — so the live message
  producer and the glue provenance are the monolith's generic pair-spline
  streamed path, not the bessel/conditioner alternative;
- bit-stability: a second evaluation on the same graph reproduces every
  projected tensor byte-for-byte (the Ruling 5 energies-digest class).

The end-to-end staged-vs-oracle parity harness (Task 5's deliverable) is
NOT landed here yet: the r/m stage outputs launched on the accessor's real
retained inputs do not yet reproduce the oracle's retained `messages` — the
monolith's generic pair-spline streamed path composes them with layout
transforms and glue (per-edge spline weights, density seams, harmonic
gradients) whose exact statement order is the continuation's first
reading assignment (see the M3 ledger, Task 5 rulings). This module keeps
the surface those facts will be checked against green and pinned.
"""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent

if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))


def _mace():
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


@pytest.fixture(scope="module")
def projections(tmp_path_factory):
    """Three projections of one qualified-model evaluation, self-checked.

    Created and released inside the fixture (the parity suites' evaluator
    lifetime pattern): one evaluation projected twice (read-only, fresh
    lists), then a second evaluation's projection — the bit-stability and
    no-aliasing evidence is collected while the evaluator is alive and the
    assertions run on plain data afterwards.
    """
    _mace()
    import symmetrix
    from test_mh1 import _make_generalized_mh1, _mh1_sparse_multiblock_graph

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    path = tmp_path_factory.mktemp("mh1-intermediates") / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    graph = _mh1_sparse_multiblock_graph(1024, 512)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    evaluator.set_streamed_edges("direct")
    evaluator.compute_node_energies_forces(*graph)
    first = evaluator.mh1_pipeline_fixture_intermediates()
    first_digest = sha256(
        json.dumps(first, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    second = evaluator.mh1_pipeline_fixture_intermediates()
    # Corrupt the first projection: the next call must return fresh lists.
    first["edge_harmonics"][0] = -1.0
    third = evaluator.mh1_pipeline_fixture_intermediates()
    evaluator.compute_node_energies_forces(*graph)
    fourth = evaluator.mh1_pipeline_fixture_intermediates()
    fourth_digest = sha256(
        json.dumps(fourth, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    counters = (
        evaluator.execution_mh1_generated_forward_launch_count,
        evaluator.execution_mh1_generated_conditioning_forward_launch_count,
    )
    del evaluator
    return {
        "graph": graph,
        "apply_cutoff": bool(data.get("apply_cutoff", False)),
        "first": first,
        "second": second,
        "third": third,
        "fourth": fourth,
        "first_digest": first_digest,
        "fourth_digest": fourth_digest,
        "generated_launch_counters": counters,
    }


def test_accessor_projection_contract(projections):
    """Every documented key is present with the evaluation's extents."""
    intermediates = projections["first"]
    num_nodes, _types, _neigh, sources, _source_types, _xyz, _radius = projections[
        "graph"
    ]
    num_edges = len(sources)
    assert intermediates["nodes"] == num_nodes
    assert intermediates["edges"] == num_edges
    assert intermediates["num_lm"] == 9
    assert intermediates["num_bessel"] == 8
    assert intermediates["pair_spline_ready"] is True
    # The per-edge harmonic glue: one Y row of (l_max+1)^2 entries per edge.
    harmonics = np.asarray(intermediates["edge_harmonics"], dtype=np.float32)
    extent = intermediates["edge_harmonics_extent"]
    assert list(extent) == [num_edges, 9]
    assert harmonics.size == num_edges * 9
    assert intermediates["apply_cutoff"] is projections["apply_cutoff"]
    # The bessel vocabulary is sized even when the pair-spline path leaves
    # the bessel radial basis and the envelope unsized (Ruling 38 evidence).
    assert len(intermediates["bessel_weights"]) == 8
    assert intermediates["radial_extent"] == [0, 0]
    assert intermediates["cutoffs"] == []
    assert len(intermediates["layers"]) == 2
    widths = {0: (4, 36), 1: (16, 84)}
    for layer, (up_width, message_width) in widths.items():
        entry = intermediates["layers"][layer]
        assert entry["up_extent"] == [num_nodes, up_width]
        assert entry["messages_extent"] == [num_nodes, message_width]
        assert len(entry["densities"]) == num_nodes
        assert len(entry["up"]) == num_nodes * up_width
        assert len(entry["messages"]) == num_nodes * message_width


def test_qualified_model_executes_the_pair_spline_path(projections):
    """Ruling 38's oracle-choice evidence, pinned as a test.

    The qualified model's generic streamed execution keeps the bessel
    radial basis, the edge cutoff envelope, the conditioning graph
    embedding, and the spline ir_mul adapters unsized, and launches no
    generated host plugin: the live composition is the pair-spline path.
    Any staged-chain producer mapping must be checked against the oracle's
    retained tensors, not assumed from the alternative UVU/bessel path's
    shape vocabulary.
    """
    intermediates = projections["first"]
    assert intermediates["radial_extent"] == [0, 0]
    assert intermediates["cutoffs"] == []
    assert intermediates["pair_spline_ready"] is True
    assert projections["generated_launch_counters"] == (0, 0)
    for entry in intermediates["layers"]:
        assert entry["execution_graph_embedding_extent"] == [0, 0]
        # The spline execution's ir_mul adapters are not retained on this
        # path either: the accessor reports them unsized (39c — nothing is
        # projected that the evaluation did not itself keep).
        assert entry["execution_input_ir_mul"] == []
        assert entry["execution_output_ir_mul"] == []


def test_accessor_is_read_only_and_bit_stable(projections):
    """39a: no mutation surface; Ruling 5: the projections are bit-stable."""
    # Same evaluation, two calls: identical bytes (one corrupted call in
    # between proves the projection is a fresh copy, not aliased state).
    first = projections["first"]
    first["edge_harmonics"][0] = -1.0
    assert projections["third"]["edge_harmonics"][0] != -1.0
    assert (
        projections["second"]["edge_harmonics"]
        == projections["third"]["edge_harmonics"]
    )
    assert projections["first_digest"] == projections["fourth_digest"]


def test_native_stage_projection_follows_the_qualified_fixture_shape():
    """The native stage projection sees the same model shape the fixture pins.

    The fixture-intermediate accessor pins the qualified model's executed
    extents (per-edge harmonic extent 9, ``num_bessel`` 8, node widths 8 then
    32, edge channels 4); the native MH1 resolver must derive the same packet
    axes from the same immutable model before any stage artifact is compiled.
    This is the setup-shape half of the Task 3 projection parity, asserted
    without an evaluator. The packet carries each layer's own node width and
    states the declared maximum at the top level, so a qualified model whose
    two interactions differ is admitted at both widths rather than at the
    larger one.
    """
    _mace()
    import symmetrix
    from test_mh1 import _make_generalized_mh1
    from test_mh1_pipeline_stages import _mh1_policy

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    resolution = symmetrix._resolve_mh1_stage_set(
        data, _mh1_policy(data, target="host")
    )
    extents = resolution["packet_extents"]
    assert extents["layers"] == 2
    assert extents["types"] == 2
    assert extents["layer_0"]["channels"] == 8
    assert extents["layer_1"]["channels"] == 32
    assert extents["channels"] == max(
        extents["layer_0"]["channels"], extents["layer_1"]["channels"]
    )
    assert extents["l_max"] == 2
    assert extents["radial"] == 8
    assert extents["edge_channels"] == 4
    assert len(resolution["stages"]) == 17
    assert resolution["stages"][0]["topology"]["l_max"] == 2
