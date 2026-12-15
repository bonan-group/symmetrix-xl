"""MH1 reverse composition: bit-identical to the Python walk (M5 Task 5).

The Python walk (`mh1_pipeline_walk.walk_reverse`) is the reference the
composition must reproduce. The native chain runs the same loaded host
artifacts through the T1 launch bindings over the T3 workspace, after the T4
forward composition on that same workspace:

- the receiver CSR (`receiver_offsets`, descriptor 3) is the only schedule:
  there is no source CSR anywhere in the composition,
- per descending layer: the h reverse (readout-seeded), the bundle-validated
  message reverse zero-adjoint proof, and the live spline r reverse (source
  adjoint + directed forces),
- the layer-1 adjoint fold through ONE `linear_up` transpose, then
  `readout_layer0 + h_previous + correction`,
- the native per-atom force and stress reductions, the forces through the
  receiver-owned merge (atomic source adds on a device).

The reverse reference is rebased on the native forward: the layer messages,
densities, `up`, retained h intermediates, and the readout's layer-output
adjoints are copied from the native forward's buffers before the reverse runs
and fed to `walk_reverse`. The one-block layer-1 schedule reassociates every
receiver that straddles a 1024-edge walk block, so a walk-forward state would
make the bitwise gate measure the forward schedule instead. With the rebase
both reverse arms start from identical inputs and the reverse stage is
isolated.

This module asserts BYTE FOR BYTE:

- the directed per-edge forces (float64) and their per-fixture digest,
- the 3x3 stress reduction's FP32 force/displacement products with FP64
  accumulation. The unchanged Python and whole-module references retain FP64
  products, so stress is compared to them inside an explicit FP32 rounding
  envelope rather than asserted to be association- or product-identical.

The per-atom forces use the descriptor-3 receiver traversal instead of the
source-CSR merge: CUDA scatters the shared source rows atomically, so they are
compared with the official force tolerance and a repeat-spread bound. The
exact NumPy receiver traversal is the host arm's reference.

It also proves the reverse is the gradient of the native forward: central
finite differences of the native forward's energy sum in the edge radius must
equal the negative radial projection of the native directed force (the
`test_mh1_pipeline_walk.py` Ruling-60 pattern, re-pointed at the native pair).

The host qualification cases skip on a device backend. The device
factored-reverse cases are the exception: they build their own qualified
model and execute on the matching CUDA or HIP build.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from ase.stress import full_3x3_to_voigt_6_stress

from symmetrix.mh1_pipeline_native import linear_up_fold_descriptor
from symmetrix.mh1_pipeline_walk import (
    node_species_index,
    reduce_directed_forces,
    reduce_stress,
    walk_forward,
    walk_reverse,
)

from mh1_pipeline_fd_utils import assert_radial_fd, energy_sum
from mh1_stage_set_utils import DENSITY_BETAS

from test_mh1_pipeline_forward import (
    FORWARD_STAGE_TIMING_NAMES,
    PROVISIONAL_BAND,
    QUALIFIED_SHAPE,
    _assert_stage_timing,
    _backend,
    _build_walk_case,
    _embedding_program,
    _ensure_workspace,
    _graph,
    _load_walk_bundle,
    _make_workspace,
    _native,
    _prepare_graph_state_precision,
    _run_native,
    _tables_for,
    _widths,
    _without_stage_timing,
)


def _layer0_reverse_prerequisites(**overrides):
    """The minimum a layer-0 reverse launch needs to reach its own guard.

    Dimensions only: the guard runs before any artifact is loaded, so these
    cases assert the fail-closed path without a compiled stage.
    """

    pack = {
        "linears": {
            "skip": {"input_dimension": 4},
            "linear_1": {"input_dimension": 6},
            "linear_up": {"output_dimension": 4},
            "linear_res": {"output_dimension": 8},
            "linear_2": {"output_dimension": 8},
        },
        "gate": {"output_dimension": 8},
        "product": {"output_dimension": 8},
    }
    tensors = {"num_nodes": 2, "messages": None, "node_density": None}
    arguments = {
        "node_species": np.array([0, 3], dtype=np.int32),
        "h0_residual": np.zeros(16, dtype=np.float32),
        "h0_residual_width": 2,
    }
    arguments.update(overrides)
    return pack, tensors, arguments


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"node_species": None}, "needs node_species"),
        ({"h0_residual": None}, "needs node_species"),
        ({"h0_residual_width": 8}, "residual table is too small"),
        ({"h0_residual_width": -1}, "residual table is too small"),
    ],
    ids=["no-species", "no-residual", "short-table", "negative-width"],
)
def test_layer0_reverse_launch_fails_closed_without_its_rebuild_inputs(
    overrides, message
):
    """Layer 0 rebuilds its retained row in registers, so it owns a hard
    prerequisite: without species and a wide-enough residual table the device
    would read under-specified rows. The launcher must raise, never launch.
    """

    from symmetrix.mh1_pipeline_walk import launch_node_program_reverse

    pack, tensors, arguments = _layer0_reverse_prerequisites(**overrides)
    with pytest.raises(ValueError, match=message):
        launch_node_program_reverse(
            {"stage": "h0_reverse"},
            pack,
            tensors,
            np.zeros(4, dtype=np.float32),
            np.zeros(16, dtype=np.float32),
            np.zeros(16, dtype=np.float32),
            **arguments,
        )


# This module owns its fixtures instead of importing the forward module's
# fixtures: shared builders, local ownership. The evaluator lifetimes are the
# module's own business rather than a fixture definition registered against a
# module this session may never collect.
@pytest.fixture(scope="module")
def walk_case(tmp_path_factory):
    """The reverse module's own walk case, released before the session scope."""

    holder = _build_walk_case(tmp_path_factory)
    evaluator = holder["evaluator"]
    yield holder
    holder.clear()
    del evaluator


# The reduction denominator of the stress gate. Model-static here: the
# reduction is a pure function of the directed forces, the displacement
# vectors, and this volume, so the test and both paths share one value.
STRESS_VOLUME = 1234.567


# The reverse gate's qualified fixtures. The forward suite also runs the
# below-qualification counts (`nodes-8` .. `nodes-192`) for its probe and
# path-agreement checks, but those graphs are deliberately unpinned there and
# have no reverse pin: the reverse gate stays on the fixtures whose digests
# are recorded above (the M5 Task 10 re-pin inventory).
QUALIFIED_FIXTURES = (
    ("small", 64, 256),
    ("multiblock", 1024, 256),
    ("scale-512", 1024, 512),
)


def _fold_descriptor(preparation, *, precision="float32"):
    """The production layer-1 fold descriptor (`mh1_pipeline_native`)."""

    return linear_up_fold_descriptor(preparation, precision=precision)


def _reverse_tables(walk_case, graph_state, *, precision="float32"):
    """The forward layer tables plus the reverse-side interaction extents."""

    from symmetrix.mh1_pipeline_walk import reverse_panel_parameters

    dtype = np.float64 if precision == "float64" else np.float32
    preparation = walk_case["preparation"]
    tables = _tables_for(walk_case, graph_state, precision=precision)
    for layer in (0, 1):
        prepared = preparation.layers[layer]
        dimensions = prepared["interaction_r"]["dimensions"]
        tables[layer]["message_edge_harmonics"] = int(prepared["extents_m"]["input_2"])
        tables[layer]["message_output"] = int(prepared["extents_m"]["output"])
        tables[layer]["radial_source_width"] = int(dimensions["input_1"])
        # The device reverse's prepared panel arena; the host path ignores it.
        tables[layer]["prepared_reverse_weights"] = np.ascontiguousarray(
            reverse_panel_parameters(
                prepared["pack"], prepared["parameters"], dtype=dtype
            ),
            dtype=dtype,
        )
    return tables


def _edge_receivers(graph):
    return np.repeat(
        np.arange(graph["num_nodes"], dtype=np.int32),
        np.asarray(graph["num_neigh"], dtype=np.int64),
    ).astype(np.int32)


def _reduce_forces_by_receiver(directed, graph):
    """The receiver-owned final-force merge, independently in NumPy.

    Per receiver, in receiver-major edge order: add each directed edge force
    to its source atom, accumulate the receiver's local sum, then subtract
    that sum from the receiver atom. This is the descriptor-3 replacement for
    the monolith's per-atom dual-CSR merge; it needs no source CSR.
    """

    nodes = graph["num_nodes"]
    forces = np.zeros(3 * nodes, dtype=np.float64)
    sources = np.asarray(graph["sources"], dtype=np.int64)
    counts = np.asarray(graph["num_neigh"], dtype=np.int64)
    edge = 0
    for receiver in range(nodes):
        local = np.zeros(3, dtype=np.float64)
        for index in range(edge, edge + int(counts[receiver])):
            force = directed[3 * index : 3 * index + 3]
            forces[3 * sources[index] : 3 * sources[index] + 3] += force
            local += force
        forces[3 * receiver : 3 * receiver + 3] -= local
        edge += int(counts[receiver])
    return forces.reshape(nodes, 3)


def _reverse_graph_state(walk_case, graph, *, precision="float32", evaluator=None):
    """The forward test's graph state plus the raw displacement vectors.

    The pair-spline coefficients are the pipeline's radial table, so they are
    built at the pipeline's own precision: an FP64 route must not be handed a
    coefficient array the fixture rounded to float32 (that rounding is larger
    than the FP64 gate and would make the two routes disagree in their radial
    values). `walk_reverse` consumes `graph_state["xyz"]` for the radial edge
    arm's unit directions; the forward reference never reads it, so the shared
    preparation leaves it out.
    """

    if evaluator is None:
        evaluator = walk_case["evaluator"]
    graph_state, _ = _prepare_graph_state_precision(evaluator, graph, precision)
    graph_state["xyz"] = np.asarray(graph["xyz"], dtype=np.float64)
    return graph_state


# The forward buffers `walk_reverse` consumes. The one-block layer-1 schedule
# reassociates every receiver that straddles a 1024-edge walk block, so the
# walk's own forward state is no longer the state the native reverse reads.
# Snapshotting the native buffers before the reverse runs and feeding them to
# the walk reference isolates the reverse stage: both arms then start from
# identical inputs, and the bitwise gate measures the reverse, not the forward
# schedule.
_REVERSE_FORWARD_FIELDS = (
    "messages",
    "densities",
    "up",
    "pre_gate",
    "interaction_output",
)


def _snapshot_forward_state(workspace, *, precision="float32"):
    """The native forward's reverse inputs, copied before the reverse runs."""

    assert precision == "float32", "the FP64 carrier has no payload snapshot"
    payload = workspace.payload
    layers = []
    for layer in (0, 1):
        record = payload.layer(layer)
        scratch = workspace.layer_scratch(layer)
        entry = {
            name: np.array(scratch[name], copy=True)
            for name in _REVERSE_FORWARD_FIELDS
            if name not in ("messages", "densities")
        }
        for name in ("messages", "densities"):
            entry[name] = np.array(getattr(record, name), copy=True)
        entry["node_program_adjoint"] = np.array(record.node_program_adjoint, copy=True)
        layers.append(entry)
    return layers


def _adopt_native_forward_state(reference, native_layers):
    """Drive `walk_reverse` from the native forward's own buffers.

    Only the fields the reverse consumes are replaced (the walk's
    `layer_outputs` and energies are not read by `walk_reverse`, so they stay
    the independent walk values). Buffers are growth-only capacity-sized; the
    active prefix the walk reference names is the span both arms compare.
    """

    adjoints = []
    for layer in (0, 1):
        state = reference["states"][layer]
        native = native_layers[layer]
        for name in _REVERSE_FORWARD_FIELDS:
            expected = np.asarray(state[name])
            values = np.asarray(native[name])
            assert values.size >= expected.size, (
                f"layer {layer} {name}: the native forward exposes "
                f"{values.size} values; the walk reference needs "
                f"{expected.size}"
            )
            state[name] = values.reshape(-1)[: expected.size].reshape(expected.shape)
        expected = np.asarray(reference["readout"]["adjoints"][layer])
        values = np.asarray(native["node_program_adjoint"])
        assert values.size >= expected.size, (
            f"layer {layer} node_program_adjoint: the native forward exposes "
            f"{values.size} values; the walk reference needs {expected.size}"
        )
        adjoints.append(values.reshape(-1)[: expected.size].reshape(expected.shape))
    reference["readout"]["adjoints"] = tuple(adjoints)


def _run_pair(
    walk_case,
    graph,
    workspace=None,
    *,
    precision="float32",
    capture_forward=False,
    tile_mode="untiled",
    node_state_policy=None,
    change_grid_between_compositions=False,
):
    """One forward + reverse composition on the same workspace.

    `tile_mode` selects Task 1's buffer set; tiled mode chooses the walk's
    fixed grid before the forward (the policy must be installed before that,
    because `begin_walk` freezes it). `change_grid_between_compositions`
    re-chooses the grid after the forward so the reverse's grid guard is
    reachable.
    """

    evaluator = walk_case["evaluator"]
    graph_state = _reverse_graph_state(walk_case, graph, precision=precision)
    if workspace is None:
        workspace = _make_workspace(walk_case, graph, precision=precision)
    workspace.tile_mode = tile_mode
    if node_state_policy is not None:
        workspace.node_state_policy = node_state_policy
    _ensure_workspace(workspace, walk_case, graph)
    if tile_mode == "tiled":
        workspace.begin_walk(graph["num_nodes"])
    tables = _tables_for(walk_case, graph_state, precision=precision)
    program = _embedding_program(walk_case["data"], precision=precision)
    # The evaluator's harmonics are already an (edges, extent) array; a
    # zero-edge graph must not be reshaped through `-1`. FP64 stages read a
    # double harmonic table, so the conversion follows the pipeline scalar.
    dtype = np.float64 if precision == "float64" else np.float32
    harmonics = np.ascontiguousarray(graph_state["harmonics"], dtype=dtype)
    assert harmonics.ndim == 2
    forward_report = evaluator._execute_mh1_pipeline_forward(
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
    )
    forward_state = (
        _snapshot_forward_state(workspace, precision=precision)
        if capture_forward
        else None
    )
    if change_grid_between_compositions:
        # Re-choice after the forward: the reverse must refuse rather than
        # replay a different partition than the one the forward ran.
        workspace.begin_walk(graph["num_nodes"] + workspace.tile_rows)
    instructions, path_weights = _fold_descriptor(
        walk_case["preparation"], precision=precision
    )
    reverse_report = evaluator._execute_mh1_pipeline_reverse(
        workspace,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        np.ascontiguousarray(graph["xyz"], dtype=np.float64),
        harmonics,
        _reverse_tables(walk_case, graph_state, precision=precision),
        instructions,
        path_weights,
        STRESS_VOLUME,
    )

    nodes = graph["num_nodes"]
    edges = graph["num_edges"]
    # The carrier's buffers are capacity-sized (growth-only), so an
    # observation is the prefix this graph's extents name — not the whole
    # allocation a previous, larger graph left behind. The FP64 workspace
    # deliberately has no FP32 qualification payload; its reduction buffers
    # are the same slot, observed through `reduction_buffers()`.
    if precision == "float64":
        buffers = workspace.reduction_buffers()
        directed_all = buffers["directed_forces"]
        forces_all = buffers["node_forces"]
        energies_all = buffers["node_energies"]
    else:
        payload = workspace.payload
        directed_all = payload.directed_forces
        forces_all = payload.node_forces
        energies_all = payload.node_energies
    scratch = workspace.reverse_scratch()
    layer_one = workspace.layer_scratch(1)
    linear_up = walk_case["preparation"].layers[1]["pack"]["linears"]["linear_up"]
    input_width = int(linear_up["input_dimension"])
    observed = {
        "directed": np.array(directed_all, copy=True)[: 3 * edges],
        "forces": np.array(forces_all, copy=True)[: 3 * nodes].reshape(nodes, 3),
        "stress": np.array(scratch["stress"], copy=True).reshape(3, 3),
        "energies": np.array(energies_all, copy=True)[:nodes],
        "receiver_offsets": np.array(scratch["receiver_offsets"], copy=True)[
            : nodes + 1
        ],
    }
    if precision == "float32":
        observed.update(
            correction=np.array(scratch["correction"], copy=True)[
                : nodes * input_width
            ],
            previous_seed=np.array(scratch["previous_seed"], copy=True)[
                : nodes * input_width
            ],
            readout_seed=np.array(payload.layer(0).node_program_adjoint, copy=True)[
                : nodes * input_width
            ],
            previous_adjoint=np.array(layer_one["previous_adjoint"], copy=True)[
                : nodes * input_width
            ],
        )
    if forward_state is not None:
        return observed, reverse_report, forward_report, forward_state
    return observed, reverse_report, forward_report


@pytest.fixture(
    scope="module",
    params=QUALIFIED_FIXTURES,
    ids=[item[0] for item in QUALIFIED_FIXTURES],
)
def reverse_case(request, walk_case):
    graph = _graph(*request.param)
    graph_state = _reverse_graph_state(walk_case, graph)
    reference_forward = walk_forward(
        graph_state,
        walk_case["data"],
        walk_case["records"],
        walk_case["layouts"],
        preparation=walk_case["preparation"],
    )
    observed, report, forward_report, native_forward = _run_pair(
        walk_case, graph, capture_forward=True
    )
    _adopt_native_forward_state(reference_forward, native_forward)
    reference = walk_reverse(
        graph_state,
        walk_case["data"],
        walk_case["records"],
        reference_forward,
        preparation=walk_case["preparation"],
    )
    return {
        "label": request.param[0],
        "graph": graph,
        "graph_state": graph_state,
        "reference": reference,
        "observed": observed,
        "report": report,
        "forward_report": forward_report,
    }


def test_reverse_directed_forces_are_bit_identical(reverse_case):
    """The load-bearing gate: the per-edge forces, byte for byte.

    Both arms consume the native forward's own messages/densities/adjoints, so
    the comparison measures the reverse stage. The forward schedule's layer-1
    reassociation is deliberately outside this gate.
    """

    reference = np.asarray(reverse_case["reference"]["directed"], dtype=np.float64)
    observed = np.asarray(reverse_case["observed"]["directed"], dtype=np.float64)
    assert observed.shape == reference.shape
    assert np.array_equal(
        observed.view(np.uint64), reference.view(np.uint64)
    ), f"{reverse_case['label']}: directed forces differ bitwise"


def test_fold_seed_association_matches_numpy(reverse_case):
    """The separate combine is exactly (readout + previous) + correction."""

    observed = reverse_case["observed"]
    expected_seed = np.asarray(
        (observed["readout_seed"] + observed["previous_adjoint"])
        + observed["correction"],
        dtype=np.float32,
    )
    assert observed["previous_seed"].tobytes() == expected_seed.tobytes()


def test_reverse_atom_forces_match_the_monolith_within_official_tolerances(
    reverse_case,
):
    """The receiver-owned force merge: +f on the source, -f on the receiver.

    Descriptor 3 keeps the monolith's mathematical ownership but changes the
    association: each receiver adds its edges' directed forces to the source
    atoms and subtracts its locally reduced sum. CUDA makes the shared source
    rows atomic, so the contract is the official force tolerance, not a
    bitwise pin. The independent NumPy receiver traversal is the exact
    reference on the serial host arm.
    """

    graph = reverse_case["graph"]
    directed = np.asarray(reverse_case["reference"]["directed"], dtype=np.float64)
    observed = np.asarray(reverse_case["observed"]["forces"], dtype=np.float64)
    receiver_reference = _reduce_forces_by_receiver(directed, graph)
    assert np.array_equal(
        observed.view(np.uint64), receiver_reference.view(np.uint64)
    ), f"{reverse_case['label']}: forces differ from the receiver traversal"
    monolith_reference = reduce_directed_forces(
        directed,
        graph["num_nodes"],
        graph["sources"],
        _edge_receivers(graph),
    ).reshape(graph["num_nodes"], 3)
    scale = max(1.0, float(np.abs(monolith_reference).max()))
    tolerance = 5.0e-4 * scale
    np.testing.assert_allclose(observed, monolith_reference, rtol=0.0, atol=tolerance)


def test_reverse_stress_uses_fp32_products_with_fp64_accumulation(reverse_case):
    """The staged virial uses FP32 products and deterministic FP64 reduction."""

    graph = reverse_case["graph"]
    directed = np.asarray(reverse_case["reference"]["directed"], dtype=np.float64)
    xyz = np.asarray(graph["xyz"], dtype=np.float64)
    observed = np.asarray(reverse_case["observed"]["stress"], dtype=np.float64)

    # Host Kokkos executes this as an ascending FP64 accumulation. Rounding
    # the outer product first must be visible in the exact result bits.
    forces = directed.reshape(-1, 3).astype(np.float32)
    vectors = xyz.reshape(-1, 3).astype(np.float32)
    products = forces[:, :, None] * vectors[:, None, :]
    accumulated = np.zeros((3, 3), dtype=np.float64)
    for edge in range(products.shape[0]):
        accumulated += products[edge]
    expected = (-1.0 / STRESS_VOLUME) * accumulated
    assert np.array_equal(
        observed.view(np.uint64), expected.view(np.uint64)
    ), f"{reverse_case['label']}: stress is not FP32-product/FP64-accumulate"

    # The unchanged reference uses FP64 products. Permit FP32 input/product
    # rounding and FP64 reduction association, without requiring bit parity.
    walk_stress = np.asarray(
        reduce_stress(directed, xyz, STRESS_VOLUME), dtype=np.float64
    )
    scale = max(1.0, float(np.abs(walk_stress).max()))
    tolerance = 128.0 * np.finfo(np.float32).eps * scale
    np.testing.assert_allclose(observed, walk_stress, rtol=0.0, atol=tolerance)
    np.testing.assert_allclose(
        full_3x3_to_voigt_6_stress(observed),
        full_3x3_to_voigt_6_stress(walk_stress),
        rtol=0.0,
        atol=tolerance,
    )


@pytest.fixture(scope="module")
def float64_reverse_case(walk_case, tmp_path_factory):
    """The small graph through the double evaluator and the FP64 stage set.

    The reference tables are the model-static ones (they are model data, not
    a precision); the pipeline scalar is the artifact/workspace precision.
    """

    from mh1_stage_set_utils import prepare_mh1_stage_set

    data = walk_case["data"]
    directory = tmp_path_factory.mktemp("mh1-reverse-float64")
    model_path = directory / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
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
    assert prepared["packet_extents"] == walk_case["packet_extents"]
    double_case = {**walk_case, "evaluator": evaluator}
    graph = _graph("small", 64, 256)
    graph_state = _reverse_graph_state(double_case, graph)
    observed, report, forward_report = _run_pair(
        double_case, graph, precision="float64"
    )
    again, _, _ = _run_pair(double_case, graph, precision="float64")
    fp32_observed, _, _ = _run_pair(walk_case, graph)
    return {
        "label": "small",
        "graph": graph,
        "graph_state": graph_state,
        "observed": observed,
        "repeated": again,
        "float32_observed": fp32_observed,
        "report": report,
        "forward_report": forward_report,
    }


def test_reverse_float64_route_uses_double_products(float64_reverse_case):
    """Full FP64: both compositions execute, deterministically, in double.

    The FP64 route's stress reduction is the double-product virial: it agrees
    with the reference `reduce_stress` at FP64 reduction tolerance, an
    envelope the FP32-product route cannot meet. A repeated run reproduces
    every span bit for bit, and the directed/atom forces stay inside the FP32
    route's rounding envelope, so this is the same model, not another one.
    """

    case = float64_reverse_case
    graph = case["graph"]
    observed = case["observed"]
    repeated = case["repeated"]
    fp32 = case["float32_observed"]

    assert case["forward_report"]["artifact_slots"] == 9
    # The reverse composition's own report covers the reverse slots only.
    assert case["report"]["artifact_slots"] == len(case["report"]["order"])
    assert case["report"]["artifact_slots"] == 4
    for key in ("directed", "forces", "stress", "energies"):
        assert np.all(np.isfinite(observed[key])), key
    assert observed["directed"].dtype == np.float64
    assert observed["forces"].dtype == np.float64
    assert observed["energies"].dtype == np.float64
    assert observed["stress"].dtype == np.float64

    # Determinism: the FP64 composition recomputes from scratch, bit for bit.
    for key in ("directed", "forces", "stress", "energies"):
        assert np.array_equal(observed[key], repeated[key]), key

    # The virial is the FP64-product reduction (the FP64 spelling of the
    # reference): no FP32 outer-product quantization.
    xyz = np.asarray(graph["xyz"], dtype=np.float64)
    expected = np.asarray(
        reduce_stress(observed["directed"], xyz, STRESS_VOLUME), dtype=np.float64
    )
    scale = max(1.0, float(np.abs(expected).max()))
    np.testing.assert_allclose(
        observed["stress"],
        expected,
        rtol=0.0,
        atol=64.0 * np.finfo(np.float64).eps * scale,
    )

    # Parity with the FP32 route: same graph, same model, FP32 rounding only.
    assert not np.array_equal(observed["directed"], fp32["directed"])
    np.testing.assert_allclose(
        observed["directed"], fp32["directed"], rtol=1e-3, atol=1e-6
    )
    np.testing.assert_allclose(
        observed["energies"], fp32["energies"], rtol=1e-4, atol=1e-6
    )


def test_reverse_reports_the_sequence_v3_reverse_order(reverse_case):
    """The composition is reporting-compatible with the executor harness."""

    manifest = json.loads(_native()._mh1_pipeline_sequence())
    reverse_names = [
        name for name in manifest["artifact_stages"] if name.endswith("_reverse")
    ]
    executed = [
        name for name in reverse_names if name not in set(manifest["superseded_stages"])
    ]
    superseded = [name for name in reverse_names if name not in set(executed)]
    report = reverse_case["report"]
    assert list(report["order"]) == executed
    assert list(report["superseded"]) == superseded
    assert report["artifact_slots"] == len(executed) == 4
    assert report["proof_launches"] == 0
    assert report["superseded_skips"] == len(superseded) == 4
    assert report["node_program_launches"] == 2
    assert report["message_proof_launches"] == 0
    assert report["radial_launches"] == 2
    assert report["fold_transposes"] == 1


def test_reverse_consumes_the_receiver_graph_without_a_source_csr(reverse_case):
    """Descriptor 3: the composition owns no source schedule at all.

    The reverse walks the receiver CSR (`receiver_offsets`, the prefix sum of
    `num_neigh`) and scatters into source rows; the workspace exposes no
    source offsets/edges buffer, and the observed schedule is exactly the
    graph's receiver CSR.
    """

    graph = reverse_case["graph"]
    nodes = graph["num_nodes"]
    expected_offsets = np.zeros(nodes + 1, dtype=np.int32)
    expected_offsets[1:] = np.cumsum(
        np.asarray(graph["num_neigh"], dtype=np.int64)
    ).astype(np.int32)
    observed = reverse_case["observed"]
    assert np.array_equal(
        np.asarray(observed["receiver_offsets"][: nodes + 1], dtype=np.int32),
        expected_offsets,
    )
    assert "source_offsets" not in observed
    assert "source_edges" not in observed


def test_native_reverse_matches_numpy_with_receiver_schedule(walk_case):
    """High fan-in: the native reverse agrees with independent NumPy arms.

    One receiver owns the bulk of the edges and one source feeds nearly all of
    them, so both the atomic source scatter and the receiver-local reduction
    are non-vacuous. The native pair is compared against the NumPy reference
    walk (directed forces), the independent NumPy receiver traversal (atom
    forces), and the NumPy virial, under the official E/F/S tolerances.
    """

    nodes = 24
    from test_mh1 import _mh1_sparse_multiblock_graph

    (count, _types, _counts, _sources, _neigh, xyz, radius) = (
        _mh1_sparse_multiblock_graph(64, nodes)
    )
    num_edges = int(np.asarray(_sources).size)
    num_neigh = np.ones(count, dtype=np.int32)
    num_neigh[0] = num_edges - (count - 1)
    sources = np.full(num_edges, 3, dtype=np.int32)
    node_types = (np.arange(count, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[sources]
    graph = {
        "label": "fan-in",
        "num_nodes": count,
        "num_edges": num_edges,
        "node_types": node_types,
        "neigh_types": neigh_types,
        "num_neigh": num_neigh,
        "sources": sources,
        "radius": np.asarray(radius, dtype=np.float64),
        "xyz": np.asarray(xyz, dtype=np.float64),
    }
    graph_state = _reverse_graph_state(walk_case, graph)
    reference_forward = walk_forward(
        graph_state,
        walk_case["data"],
        walk_case["records"],
        walk_case["layouts"],
        preparation=walk_case["preparation"],
    )
    observed, report, _, native_forward = _run_pair(
        walk_case, graph, capture_forward=True
    )
    _adopt_native_forward_state(reference_forward, native_forward)
    reference = walk_reverse(
        graph_state,
        walk_case["data"],
        walk_case["records"],
        reference_forward,
        preparation=walk_case["preparation"],
    )

    directed = np.asarray(reference["directed"], dtype=np.float64)
    assert np.array_equal(
        np.asarray(observed["directed"]).view(np.uint64), directed.view(np.uint64)
    ), "fan-in directed forces differ bitwise from the NumPy walk"

    expected_forces = _reduce_forces_by_receiver(directed, graph)
    np.testing.assert_allclose(
        observed["forces"],
        expected_forces,
        rtol=0.0,
        atol=5.0e-4 * max(1.0, float(np.abs(expected_forces).max())),
    )

    stress = np.asarray(
        reduce_stress(directed, graph["xyz"], STRESS_VOLUME), dtype=np.float64
    )
    np.testing.assert_allclose(
        observed["stress"],
        stress,
        rtol=0.0,
        atol=128.0 * np.finfo(np.float32).eps * max(1.0, float(np.abs(stress).max())),
    )
    np.testing.assert_allclose(
        observed["energies"],
        np.asarray(reference_forward["energies"], dtype=np.float64).reshape(-1),
        rtol=2e-5,
        atol=2e-5,
    )
    assert report["radial_launches"] == 2
    assert report["message_proof_launches"] == 0


def test_reverse_reuses_one_workspace_without_stale_state(walk_case):
    """Two forward+reverse pairs on one workspace equal fresh-workspace runs.

    The same graph first, then a smaller graph inside the same capacities: the
    forward zeroes its accumulators, the reverse zero-fills its accumulations,
    and every graph view is rebuilt, so a reused workspace must reproduce the
    fresh runs bit for bit (the T4 forward-reuse discipline, extended over the
    reverse chain).
    """

    large = _graph("multiblock", 1024, 256)
    small = _graph("small", 64, 256)
    reused_workspace = _make_workspace(walk_case, large)
    reused_large, reused_large_report, _ = _run_pair(
        walk_case, large, workspace=reused_workspace
    )
    reused_small, reused_small_report, _ = _run_pair(
        walk_case, small, workspace=reused_workspace
    )
    fresh_large, fresh_large_report, _ = _run_pair(walk_case, large)
    fresh_small, fresh_small_report, _ = _run_pair(walk_case, small)

    # The message reverses are superseded: no walk, fresh or reused, launches
    # their zero-adjoint proof (it is CI-only).
    assert reused_large_report["message_proof_launches"] == 0
    assert reused_small_report["message_proof_launches"] == 0
    assert fresh_large_report["message_proof_launches"] == 0
    assert fresh_small_report["message_proof_launches"] == 0
    for report in (reused_large_report, reused_small_report):
        assert report["node_program_launches"] == 2
        assert report["radial_launches"] == 2

    for name, reused, fresh in (
        ("same graph", reused_large, fresh_large),
        ("smaller graph", reused_small, fresh_small),
    ):
        # Directed forces, energies, and the virial are per-edge/per-node
        # owned and repeat bit for bit. The atom forces merge, on a device, an
        # atomic source scatter; the contract there is the official repeat
        # spread, not bitwise identity.
        for key in ("energies", "directed", "stress"):
            assert np.array_equal(
                np.ascontiguousarray(reused[key]).view(np.uint8),
                np.ascontiguousarray(fresh[key]).view(np.uint8),
            ), f"{name}: reused-workspace {key} differs bitwise"
        spread = float(
            np.max(np.abs(np.asarray(reused["forces"]) - np.asarray(fresh["forces"])))
        )
        np.testing.assert_allclose(
            reused["forces"],
            fresh["forces"],
            rtol=0.0,
            atol=1.0e-4,
            err_msg=f"{name}: atom-force repeat spread {spread}",
        )


def test_workspace_does_not_retain_one_time_walk_scratch(walk_case):
    """The walk releases its per-generation validation storage after it runs.

    The forward's `up` ownership probe and the reverse's zero-adjoint proof are
    per-(bundle, artifact) generation checks, not per-evaluation state: their
    buffers are sized to the graph only when the check actually runs, and
    released once it has passed. A repeated walk on the same generation then
    allocates none, and the retained total is the persistent composition
    scratch the reverse keeps between evaluations.
    """

    graph = _graph("memory", 64, 256)
    workspace = _make_workspace(walk_case, graph)
    base = workspace.carrier_bytes
    assert workspace.bytes == base, "bytes() must equal the carrier before a walk"
    pre_gate_bytes = sum(
        int(np.asarray(workspace.layer_scratch(layer)["pre_gate_adjoint"]).nbytes)
        for layer in (0, 1)
    )
    _run_pair(walk_case, graph, workspace=workspace)
    walk_case["evaluator"]._release_mh1_pipeline_walk_buffers(workspace)
    retained = workspace.bytes

    # The carrier storage the walk gives back: the retained pre-gate adjoint,
    # which is not part of `state_view()`'s read set.
    assert workspace.carrier_bytes == base - pre_gate_bytes
    for layer in (0, 1):
        assert workspace.layer_scratch(layer)["pre_gate_adjoint"].size == 0
    assert retained > workspace.carrier_bytes

    # The one-time `up` probe and message proof buffers are released, not
    # retained.
    assert workspace.layer_scratch(1)["up_probe"].size == 0
    assert workspace.layer_scratch(0)["up_probe"].size == 0
    reverse = workspace.reverse_scratch()
    persistent = sum(
        int(np.asarray(reverse[name]).nbytes)
        for name in ("source_adjoint", "correction", "previous_seed", "stress")
    )
    assert persistent > 0
    assert reverse["bytes"] == persistent, (
        f"the reverse retained {reverse['bytes'] - persistent} bytes of "
        "one-time proof scratch"
    )
    # `bytes()` counts forward + reverse; reverse has no proof left, so the
    # remainder is the forward scratch.
    assert retained - workspace.carrier_bytes - reverse["bytes"] > 0

    # The payload's adjoint duplicates of the layer scratch are never sized:
    # the reverse consumes `layer_scratch`, and nothing reads these three.
    for layer in (0, 1):
        record = workspace.payload.layer(layer)
        assert record.embeddings_adjoint.size == 0
        assert record.messages_adjoint.size == 0
        assert record.densities_adjoint.size == 0


def test_reverse_runs_from_a_poisoned_dynamic_state(walk_case):
    """No dynamic buffer is read before its producer writes it.

    `reset` keeps no zero-fill: every forward and reverse accumulator is owned
    by the stage that writes it, at the extent that stage covers. Filling each
    dynamic buffer with NaN over its full capacity - past the active extent -
    must therefore reproduce a fresh workspace's result, on the same graph and
    on a smaller graph inside the same capacities.
    """

    large = _graph("multiblock", 1024, 256)
    small = _graph("small", 64, 256)
    fresh_large, _, _ = _run_pair(walk_case, large)
    fresh_small, _, _ = _run_pair(walk_case, small)
    poisoned = _make_workspace(walk_case, large)
    for name, graph, fresh in (
        ("same graph", large, fresh_large),
        ("smaller graph", small, fresh_small),
    ):
        poisoned.poison_workspace_for_testing()
        reused, _, _ = _run_pair(walk_case, graph, workspace=poisoned)
        for key in ("energies", "directed", "stress"):
            assert np.array_equal(
                np.ascontiguousarray(reused[key]).view(np.uint8),
                np.ascontiguousarray(fresh[key]).view(np.uint8),
            ), f"{name}: {key} depends on the previous buffer contents"
        np.testing.assert_allclose(
            reused["forces"],
            fresh["forces"],
            rtol=0.0,
            atol=1.0e-4,
            err_msg=f"{name}: atom forces depend on the previous buffer contents",
        )


def test_reverse_handles_a_graph_without_edges(walk_case):
    """Zero edges: no directed forces, no stress, energies from the readout.

    A graph whose atoms are all isolated still launches the h/m/r reverse
    stages (the schedule and every stage storage must be addressable); the
    directed buffer is empty, the per-atom forces are exactly zero, and the
    stress reduction contributes nothing because the directed forces do.
    """

    nodes = 256
    graph = {
        "label": "isolated",
        "num_nodes": nodes,
        "num_edges": 0,
        "node_types": (np.arange(nodes, dtype=np.int32) % 2).astype(np.int32),
        "neigh_types": np.zeros(0, dtype=np.int32),
        "num_neigh": np.zeros(nodes, dtype=np.int32),
        "sources": np.zeros(0, dtype=np.int32),
        "radius": np.zeros(0, dtype=np.float64),
        "xyz": np.zeros(0, dtype=np.float64),
    }
    graph_state = _reverse_graph_state(walk_case, graph)
    reference_forward = walk_forward(
        graph_state,
        walk_case["data"],
        walk_case["records"],
        walk_case["layouts"],
        preparation=walk_case["preparation"],
    )
    observed, report, _, native_forward = _run_pair(
        walk_case, graph, capture_forward=True
    )
    _adopt_native_forward_state(reference_forward, native_forward)
    reference = walk_reverse(
        graph_state,
        walk_case["data"],
        walk_case["records"],
        reference_forward,
        preparation=walk_case["preparation"],
    )

    assert np.asarray(observed["directed"]).size == 0
    assert np.asarray(observed["forces"]).size == 3 * nodes
    assert np.array_equal(
        np.ascontiguousarray(observed["forces"]).view(np.uint64),
        np.zeros((nodes, 3), dtype=np.float64).view(np.uint64),
    )
    # The reduction's own signed zero (`-1/volume * 0` is -0.0): compare the
    # bits against the walk's reduction of the empty force buffer, and the
    # magnitude against zero.
    walk_stress = np.asarray(
        reduce_stress(reference["directed"], graph["xyz"], STRESS_VOLUME),
        dtype=np.float64,
    )
    assert np.array_equal(
        np.ascontiguousarray(observed["stress"]).view(np.uint64),
        walk_stress.view(np.uint64),
    )
    assert np.all(observed["stress"] == 0.0)
    assert np.array_equal(
        np.ascontiguousarray(observed["energies"]).view(np.uint64),
        np.ascontiguousarray(reference_forward["energies"], dtype=np.float64)
        .reshape(nodes)
        .view(np.uint64),
    ), "zero-edge energies differ from the readout-only walk"
    assert report["radial_launches"] == 2
    assert report["message_proof_launches"] == 0
    assert report["fold_transposes"] == 1
    assert np.asarray(reference["directed"]).size == 0


@pytest.fixture(scope="module")
def fd_case(walk_case):
    """The multiblock fixture's native pair, for the self-gradient probe."""

    graph = _graph("multiblock", 1024, 256)
    observed, _, _ = _run_pair(walk_case, graph)
    return {"walk_case": walk_case, "graph": graph, "observed": observed}


@pytest.mark.parametrize("edge_fraction", (0.0, 0.5, 0.9))
def test_native_reverse_is_the_gradient_of_the_native_forward(fd_case, edge_fraction):
    """Ruling 60 re-pointed at the native pair: FD before any tolerance.

    Per edge: d(sum of native forward energies)/d(radius_e), by central finite
    differences of the NATIVE forward, must equal -(directed_e . unit_e). The
    angular force pieces are perpendicular to the unit direction, so the
    projection isolates the radial piece (the spline-derivative chain the
    reverse's radial arm adjoints).
    """

    graph = fd_case["graph"]
    walk_case = fd_case["walk_case"]
    directed = np.asarray(fd_case["observed"]["directed"], dtype=np.float64)
    num_edges = graph["num_edges"]
    radius = np.asarray(graph["radius"], dtype=np.float64)
    xyz = np.asarray(graph["xyz"], dtype=np.float64).reshape(num_edges, 3)
    edge = int(edge_fraction * (num_edges - 1))

    def native_energy(step):
        perturbed = dict(graph)
        perturbed_radius = radius.copy()
        perturbed_radius[edge] = float(radius[edge]) + step
        perturbed["radius"] = perturbed_radius
        observed, _ = _run_native(walk_case, perturbed)
        return energy_sum(observed["energies"])

    assert_radial_fd("native", directed, xyz, edge, native_energy)


# The reverse composition's fixed timing record (`mh1_pipeline_reverse.hpp`):
# one name per reverse stage seam, in the evaluator's own reverse order
# (begin, layer 1, the fold, layer 0, ZBL, the native reductions).
REVERSE_STAGE_TIMING_NAMES = (
    "begin",
    "h1_reverse",
    "m1_reverse",
    "r1_reverse",
    "fold",
    "h0_reverse",
    "m0_reverse",
    "r0_reverse",
    "zbl",
    "node_forces",
    "stress",
)


def _assert_same_reverse(left, right, label):
    """Every reverse buffer of two runs is byte-identical (forces: tolerance)."""

    for name in (
        "directed",
        "stress",
        "energies",
        "receiver_offsets",
    ):
        expected = np.ascontiguousarray(left[name])
        actual = np.ascontiguousarray(right[name])
        assert (
            actual.shape == expected.shape
        ), f"{label}: {name} {actual.shape} != {expected.shape}"
        assert (
            actual.tobytes() == expected.tobytes()
        ), f"{label}: {name} differs bitwise"
    # The atom-force merge scatters source rows atomically on a device; the
    # official repeat spread is the contract there.
    spread = float(
        np.max(np.abs(np.asarray(left["forces"]) - np.asarray(right["forces"])))
    )
    np.testing.assert_allclose(
        np.asarray(left["forces"]),
        np.asarray(right["forces"]),
        rtol=0.0,
        atol=1.0e-4,
        err_msg=f"{label}: atom-force repeat spread {spread}",
    )


def test_reverse_stage_timing_is_opt_in_and_bit_identical(walk_case):
    """The reverse timer is opt-in and changes nothing in the fast path."""

    evaluator = walk_case["evaluator"]
    assert evaluator.mh1_stage_timing_enabled is False
    graph = _graph("multiblock", 1024, 256)
    plain, plain_report, plain_forward = _run_pair(walk_case, graph)
    assert plain_report["stage_timing"] is None
    assert plain_forward["stage_timing"] is None
    evaluator.set_mh1_stage_timing_enabled(True)
    try:
        timed, timed_report, timed_forward = _run_pair(walk_case, graph)
    finally:
        evaluator.set_mh1_stage_timing_enabled(False)
    _assert_same_reverse(plain, timed, "stage timing")
    for plain_dict, timed_dict in (
        (plain_report, timed_report),
        (plain_forward, timed_forward),
    ):
        assert _without_stage_timing(plain_dict) == _without_stage_timing(timed_dict)
    _assert_stage_timing(
        timed_report["stage_timing"],
        REVERSE_STAGE_TIMING_NAMES,
        "reverse",
        not_executed=("m0_reverse", "m1_reverse", "zbl"),
    )
    _assert_stage_timing(
        timed_forward["stage_timing"],
        FORWARD_STAGE_TIMING_NAMES,
        "forward before reverse",
        not_executed=("h0_up_interlude", "h0_forward_probe"),
    )


def test_reverse_stage_timing_reports_no_message_proof_on_any_evaluation(walk_case):
    """The superseded message reverses are untimed: no proof launch, cold or warm."""

    evaluator = walk_case["evaluator"]
    graph = _graph("multiblock", 1024, 256)
    workspace = _make_workspace(walk_case, graph)
    evaluator.set_mh1_stage_timing_enabled(True)
    try:
        _, first_report, _ = _run_pair(walk_case, graph, workspace)
        _, second_report, second_forward = _run_pair(walk_case, graph, workspace)
    finally:
        evaluator.set_mh1_stage_timing_enabled(False)
    _assert_stage_timing(
        first_report["stage_timing"],
        REVERSE_STAGE_TIMING_NAMES,
        "reverse first evaluation",
        not_executed=("m0_reverse", "m1_reverse", "zbl"),
    )
    _assert_stage_timing(
        second_report["stage_timing"],
        REVERSE_STAGE_TIMING_NAMES,
        "reverse warm evaluation",
        not_executed=("m0_reverse", "m1_reverse", "zbl"),
    )
    _assert_stage_timing(
        second_forward["stage_timing"],
        FORWARD_STAGE_TIMING_NAMES,
        "forward warm evaluation",
        not_executed=(
            "h0_up_interlude",
            "h0_forward_probe",
            "h1_forward_probe",
        ),
    )
    # The superseded message reverses never launch, cold or warm.
    assert first_report["message_proof_launches"] == 0
    assert second_report["message_proof_launches"] == 0


# --------------------------------------------------------------------------
# Device compaction (Task 2): the reverse binds the compact receiver stream
# --------------------------------------------------------------------------


def test_reverse_consumes_the_compact_stream(tmp_path_factory):
    """Receiver-owned reverse traversal runs over compact edges only.

    The candidate graph carries inactive rows interleaved with active ones. The
    reverse publishes candidate-indexed directed forces (the caller's contract)
    but its traversal and reductions consume the compact stream: inactive
    candidate rows stay exactly zero, the compact harmonic/unit rows name the
    surviving edges, and the descriptor-3 atom-force merge reproduces the
    published buffer.

    The case is built and released inside the test on purpose: pytest keeps the
    last collected item's fixture values in ``item.funcargs`` until the session
    object is dropped, which is after the session-scoped Kokkos finalizer. A
    fixture-held evaluator on the last item therefore outlived that check (one
    live object). No evaluator fixture is requested here.
    """

    if _backend() != "cpu":
        pytest.skip("the compact-walk stream is qualified on the host backend")
    holder = _build_walk_case(tmp_path_factory)
    evaluator = _load_walk_bundle(holder)
    cutoff = float(holder["data"]["r_cut"])
    counts = (3, 0, 2, 1, 0, 2, 0, 1)
    sources = np.asarray((1, 2, 3, 4, 5, 6, 7, 0, 1), dtype=np.int32)
    fractions = np.asarray((0.45, 1.0, 0.8, 1.6, 0.5, 2.0, 0.7, 0.9, 1.0))
    node_types = (np.arange(len(counts), dtype=np.int32) % 2).astype(np.int32)
    radii = fractions * cutoff
    unit = np.array(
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
    unit = unit / np.linalg.norm(unit, axis=1)[:, None]
    xyz = (unit * radii[:, None]).ravel()
    num_nodes = len(counts)
    graph = (
        num_nodes,
        node_types,
        np.asarray(counts, dtype=np.int32),
        sources,
        node_types[sources],
        xyz,
        radii,
    )

    token = evaluator._prepare_factorized_graph(*graph[:5])
    evaluator._compute_prepared_factorized(token, xyz, radii)
    assert evaluator.mh1_last_evaluation_ran_walk
    report = evaluator._mh1_walk_reverse_report_for_testing()
    # Both live radial reverse launches ran; the compact stream did not add a
    # source schedule or an edge-flat kernel.
    assert report["radial_launches"] == 2
    compact = evaluator.mh1_pipeline_fixture_intermediates()
    active = int(compact["compact_active_edges"])
    capacity = int(compact["compact_capacity"])
    assert capacity == sources.size
    assert active == 5
    assert int(np.sum(compact["compact_active_counts"])) == active
    # The published directed forces are candidate-indexed: the caller reads
    # one triple per candidate and the inactive candidates contribute none.
    directed = np.asarray(evaluator.node_forces, dtype=np.float64).reshape(-1, 3)
    assert directed.shape == (capacity, 3)
    active_candidates = np.asarray(compact["compact_candidate_of_edge"])[:active]
    inactive_candidates = sorted(set(range(capacity)) - set(active_candidates))
    assert inactive_candidates == [1, 3, 5, 8]
    if inactive_candidates:
        assert np.array_equal(
            directed[inactive_candidates],
            np.zeros((len(inactive_candidates), 3)),
        )
    assert np.all(np.isfinite(directed[active_candidates]))
    assert np.abs(directed[active_candidates]).max() > 0.0
    # The descriptor-3 merge over the published buffer reproduces the walk's
    # per-atom forces, so no directed force was dropped by compaction.
    receivers = np.repeat(
        np.arange(num_nodes, dtype=np.int32),
        np.asarray(counts, dtype=np.int64),
    ).astype(np.int32)
    merged = _reduce_forces_by_receiver(
        directed.ravel(),
        {
            "num_nodes": num_nodes,
            "sources": sources,
            "num_neigh": np.asarray(counts, dtype=np.int64),
        },
    )
    prepared = np.asarray(
        evaluator._reduce_atom_forces(num_nodes, receivers, sources, token),
        dtype=np.float64,
    ).reshape(num_nodes, 3)
    np.testing.assert_allclose(merged, prepared, rtol=0.0, atol=1e-8)
    # Compact geometry is the surviving stream, not the candidate tail.
    radius = np.asarray(compact["compact_radius"])[:active]
    np.testing.assert_allclose(
        radius,
        np.asarray((0.45, 0.8, 0.5, 0.7, 0.9)) * cutoff,
        rtol=0.0,
        atol=1e-12,
    )
    del evaluator
    holder.clear()


# ---------------------------------------------------------------------------
# M4.4 Task 5B: the explicit native factored layer-0 reverse
# ---------------------------------------------------------------------------
#
# The forward's actual layer-0 route is recorded in the workspace and consumed
# by the reverse: a factored forward pairs with the factored h0/r0 reverse
# (Q^T projection of the retained pre-gate adjoint, then the factored r0
# reverse owning the directed forces), and a named forward fallback runs the
# whole legacy reverse with the same reason. The Host/FP64 numerical evidence
# is this seat's gate; the SM120/FP32 cases are written for the controller's
# device execution and skip when the CUDA backend is absent.


def _require_factored_host():
    if _backend() != "cpu":
        pytest.skip("the explicit factored reverse is qualified on host/FP64")
    native = _native()
    if not hasattr(native, "MACENonlinearKokkos"):
        pytest.skip("the FP64 evaluator is unavailable in this extension")
    if not hasattr(native, "_mh1_prepare_l0_tables"):
        pytest.skip("the Task-1 layer-0 preparation is unavailable")


@pytest.fixture(scope="module")
def factored_reverse_case(walk_case, tmp_path_factory):
    """One FP64 evaluator + FP64 host bundle for the factored reverse."""

    _require_factored_host()
    from mh1_stage_set_utils import prepare_mh1_stage_set
    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation

    data = walk_case["data"]
    directory = tmp_path_factory.mktemp("mh1-factored-reverse-64")
    model_path = directory / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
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
    holder = {
        "data": data,
        "walk": walk_case,
        "evaluator": evaluator,
        "model_path": model_path,
        "records": {
            stage: dict(record) for stage, record in prepared["stages"].items()
        },
        "preparation": Mh1WalkPreparation(data, precision="float64"),
        "bundle": prepared["bundle"],
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
        "layouts": walk_case["layouts"],
        "contract": walk_case["contract"],
    }
    yield holder
    holder.clear()
    del evaluator


@pytest.fixture(scope="module")
def factored_density_reverse_case(walk_case, tmp_path_factory):
    """One ungated FP64 model (nonzero beta) and its host bundle.

    The qualified model is gated: `beta == 0` on both layers, so the h reverse
    writes an exactly zero density adjoint and cannot discriminate an
    implementation. This fixture follows the repository's established
    nonzero-density pattern (`mh1_stage_set_utils.DENSITY_BETAS`, the official
    checkpoint values also patched by `test_mh1_density_adjoint_fd`): a
    test-local deep copy of the qualified model with both interaction betas
    replaced, then its own FP64 host bundle and the float32 Python-walk
    records. No global fixture or production model semantics change.
    """

    _require_factored_host()
    from mh1_stage_set_utils import prepare_mh1_stage_set
    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation

    data = copy.deepcopy(walk_case["data"])
    for layer, beta in enumerate(DENSITY_BETAS):
        data["interactions"][layer]["beta"] = beta
    directory = tmp_path_factory.mktemp("mh1-factored-density-reverse-64")
    model_path = directory / "ungated.json"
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
    walk_cache = directory / "walk-cache"
    walk_cache.mkdir()
    walk_cache.chmod(0o700)
    walk_prepared = prepare_mh1_stage_set(
        data, target="host", cache_root=str(walk_cache), precision="float32"
    )
    holder = {
        "data": data,
        "evaluator": evaluator,
        "preparation": Mh1WalkPreparation(data, precision="float64"),
        "packet_extents": prepared["packet_extents"],
        "walk_preparation": Mh1WalkPreparation(data),
        "walk_records": {
            stage: dict(record) for stage, record in walk_prepared["stages"].items()
        },
        "layouts": walk_case["layouts"],
    }
    yield holder
    holder.clear()
    del evaluator


def _factored_l0(holder, graph, active=None):
    """Prepare the model elements exported by the graph's local type rows."""

    if active is None:
        model_indices = np.asarray(holder["data"]["model_indices"], dtype=np.int32)
        types = np.concatenate(
            [np.asarray(graph["node_types"]), np.asarray(graph["neigh_types"])]
        )
        active = sorted({int(model_indices[value]) for value in types})
    return _native()._mh1_prepare_l0_tables(
        json.dumps(holder["data"], separators=(",", ":")), list(active)
    )


def _factored_pair(
    holder,
    graph,
    *,
    workspace=None,
    prepared=None,
    forward_factored=True,
    request_factored=True,
    reverse=True,
    harmonics=None,
):
    """One explicit factored forward (or pair) on a caller-owned workspace."""

    evaluator = holder["evaluator"]
    precision = holder["preparation"].precision
    dtype = np.float64 if precision == "float64" else np.float32
    graph_state = _reverse_graph_state(holder, graph, precision=precision)
    if workspace is None:
        workspace = _make_workspace(holder, graph, precision=precision)
    else:
        _ensure_workspace(workspace, holder, graph)
    tables = _tables_for(holder, graph_state, precision=precision)
    program = _embedding_program(holder["data"], precision=precision)
    if harmonics is None:
        harmonics = np.ascontiguousarray(graph_state["harmonics"], dtype=dtype)
    else:
        harmonics = np.ascontiguousarray(harmonics, dtype=dtype)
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
    if forward_factored:
        if prepared is None:
            prepared = _factored_l0(holder, graph)
        forward_report = evaluator._execute_mh1_pipeline_forward_factored(
            *common, prepared
        )
    else:
        forward_report = evaluator._execute_mh1_pipeline_forward(*common)
    nodes = int(graph["num_nodes"])
    edges = int(graph["num_edges"])
    pre_gate_width = int(_widths(holder["preparation"])[0]["pre_gate"])
    observed = {
        "pre_gate": np.array(
            workspace.layer_scratch(0)["pre_gate"][: nodes * pre_gate_width],
            copy=True,
        ),
        "densities": np.array(
            workspace.layer_scratch(0)["densities"][:nodes], copy=True
        ),
    }
    if not reverse:
        observed["energies"] = np.array(
            workspace.reduction_buffers()["node_energies"][:nodes], copy=True
        )
        return observed, forward_report, None, workspace
    instructions, path_weights = _fold_descriptor(
        holder["preparation"], precision=precision
    )
    reverse_report = evaluator._execute_mh1_pipeline_reverse(
        workspace,
        graph["node_types"],
        graph["num_neigh"],
        graph["neigh_types"],
        graph["sources"],
        graph["radius"],
        np.ascontiguousarray(graph["xyz"], dtype=np.float64),
        harmonics,
        _reverse_tables(holder, graph_state, precision=precision),
        instructions,
        path_weights,
        STRESS_VOLUME,
        request_factored=request_factored,
    )
    # The reduction buffers are observed only after the composition. A device
    # build's `buffer_view` syncs the host mirror when it is taken; a view
    # taken before the reverse would alias the forward's zeros for
    # `directed_forces`/`node_forces`, which the reverse writes.
    if precision == "float64":
        buffers = workspace.reduction_buffers()
        directed_all = buffers["directed_forces"]
        forces_all = buffers["node_forces"]
        energies_all = buffers["node_energies"]
    else:
        payload = workspace.payload
        directed_all = payload.directed_forces
        forces_all = payload.node_forces
        energies_all = payload.node_energies
    reverse_scratch = workspace.reverse_scratch()
    layer_zero = workspace.layer_scratch(0)
    observed.update(
        energies=np.array(energies_all[:nodes], copy=True),
        directed=np.array(directed_all, copy=True)[: 3 * edges],
        forces=np.array(forces_all, copy=True)[: 3 * nodes].reshape(nodes, 3),
        stress=np.array(reverse_scratch["stress"], copy=True).reshape(3, 3),
        pre_gate_adjoint=np.array(layer_zero["pre_gate_adjoint"], copy=True)[
            : nodes * pre_gate_width
        ],
        density_adjoint=np.array(layer_zero["density_adjoint"], copy=True)[:nodes],
    )
    scratch = workspace.factored_scratch()
    observed.update(
        phi0=np.array(scratch["phi0"], copy=True),
        dphi0=np.array(scratch["dphi0"], copy=True),
        phi0_stride=int(scratch["phi0_stride"]),
        pre_gate_stride=int(scratch["pre_gate_stride"]),
    )
    return observed, forward_report, reverse_report, workspace


def _level_widths(prepared):
    """The per-level Q widths (the native preparation does not echo them)."""

    return [int(np.asarray(q).shape[1]) for q in prepared["Q"]]


def _level_prefixes(prepared):
    """Per-level element prefixes for Phi0 and the retained pre-gate slab."""

    k0 = int(prepared["K0"])
    phi0_prefix, pre_gate_prefix = [0], [0]
    for level, width in enumerate(_level_widths(prepared)):
        rows = 2 * level + 1
        phi0_prefix.append(phi0_prefix[-1] + rows * k0)
        pre_gate_prefix.append(pre_gate_prefix[-1] + rows * int(width))
    return phi0_prefix, pre_gate_prefix


def _assert_factored_matches_legacy(actual, reference, label, *, precision="float64"):
    """The factored reverse equals the explicit native legacy pair.

    The E/directed/F/S gate is the precision-specific comparison the forward
    qualification uses: `1e-8` on Host/FP64 and `2e-5` on SM120/FP32. The
    FP32 route carries the factored forward's own ULP-scale energy difference
    (and every reverse output that consumes it), so the FP64 value is not a
    valid bound there; the tolerance is applied to every compared field, not
    only the added layer-0 density adjoint.
    """

    tolerance = 1e-8 if precision == "float64" else 2e-5
    for key in ("energies", "directed", "forces", "stress"):
        np.testing.assert_allclose(
            np.asarray(actual[key], dtype=np.float64),
            np.asarray(reference[key], dtype=np.float64),
            rtol=tolerance,
            atol=tolerance,
            err_msg=f"{label}: {key}",
        )
    np.testing.assert_allclose(
        np.asarray(actual["density_adjoint"], dtype=np.float64),
        np.asarray(reference["density_adjoint"], dtype=np.float64),
        rtol=tolerance,
        atol=tolerance,
        err_msg=f"{label}: density_adjoint",
    )


def test_factored_native_reverse_matches_legacy_projection_and_oracles(
    factored_reverse_case,
):
    """Factored pair vs native legacy, NumPy Q^T, and the Python walk."""

    holder = factored_reverse_case
    graph = _graph("small", 64, 256)
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    legacy, _, _, _ = _factored_pair(
        holder,
        graph,
        forward_factored=False,
        request_factored=False,
    )
    observed, forward_report, report, _ = _factored_pair(
        holder, graph, prepared=prepared
    )
    assert forward_report["l0_route"] == "factored", forward_report[
        "l0_fallback_reason"
    ]
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["l0_fallback_reason"] == ""
    assert report["factored_h0_reverse_launches"] == 1
    assert report["factored_r0_reverse_launches"] == 1
    assert report["legacy_l0_h0_reverse_launches"] == 0
    assert report["legacy_l0_r0_reverse_launches"] == 0
    assert report["projection_transposes"] == len(prepared["Q"])
    assert report["l0_projection_backend"] == "host-kokkos"
    assert report["radial_launches"] == 2
    assert report["node_program_launches"] == 2

    # The whole factored pair matches the explicit native legacy route at the
    # established FP64 tolerance (E, directed forces, atom forces, virial).
    _assert_factored_matches_legacy(observed, legacy, "small")

    # Phi0 per level: the retained pre-gate slab is exactly the NumPy
    # contraction Phi0 @ Q. Layer 0 stores the bare product and rebuilds the
    # seam's scaled row in the gate, so no seam scale or residual appears here.
    # This is an independent NumPy contraction of the observed Phi0 and the
    # prepared Q, not a re-run of the production projection.
    nodes = int(graph["num_nodes"])
    phi0_prefix, pre_gate_prefix = _level_prefixes(prepared)
    phi0 = np.asarray(observed["phi0"], dtype=np.float64)[
        : nodes * observed["phi0_stride"]
    ]
    pre_gate = np.asarray(observed["pre_gate"], dtype=np.float64)
    k0 = int(prepared["K0"])
    for level, width in enumerate(_level_widths(prepared)):
        row_count = 2 * level + 1
        width = int(width)
        phi0_level = phi0[
            nodes * phi0_prefix[level] : nodes * phi0_prefix[level + 1]
        ].reshape(nodes, row_count, k0)
        expected = np.einsum(
            "nrk,kw->nrw", phi0_level, np.asarray(prepared["Q"][level])
        )
        actual = pre_gate[
            nodes * pre_gate_prefix[level] : nodes * pre_gate_prefix[level + 1]
        ].reshape(nodes, row_count, width)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-8,
            atol=1e-8,
            err_msg=f"level {level} Phi0 @ Q",
        )

    # dPhi0 per level: the NumPy contraction of the retained pre-gate adjoint
    # with the prepared Q^T. The observed pre-gate adjoint is the projection's
    # input, so this does not derive the expected value from the production
    # Q^T loop being tested.
    adjoint = np.asarray(observed["pre_gate_adjoint"], dtype=np.float64)
    dphi0 = np.asarray(observed["dphi0"], dtype=np.float64)[
        : nodes * observed["phi0_stride"]
    ]
    for level, width in enumerate(_level_widths(prepared)):
        row_count = 2 * level + 1
        width = int(width)
        expected = np.einsum(
            "nrw,wk->nrk",
            adjoint[
                nodes * pre_gate_prefix[level] : nodes * pre_gate_prefix[level + 1]
            ].reshape(nodes, row_count, width),
            np.asarray(prepared["Q_transpose"][level]),
        )
        actual = dphi0[
            nodes * phi0_prefix[level] : nodes * phi0_prefix[level + 1]
        ].reshape(nodes, row_count, k0)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"level {level} pre-gate adjoint @ Q^T",
        )
    assert np.any(dphi0 != 0.0)

    # The Python walk's reverse (FP32 route) is the behavioral oracle on the
    # same graph; the FP64 native pair differs only by its own precision.
    walk = holder["walk"]
    graph_state = _reverse_graph_state(walk, graph)
    reference_forward = walk_forward(
        graph_state,
        walk["data"],
        walk["records"],
        walk["layouts"],
        preparation=walk["preparation"],
    )
    reference = walk_reverse(
        graph_state,
        walk["data"],
        walk["records"],
        reference_forward,
        preparation=walk["preparation"],
    )
    # The retained layer-0 density adjoint is an independently qualified
    # output: it is compared to the Python walk's own layer-0 h-reverse
    # output (`states` is appended layer 1 then layer 0), never read back
    # from the native h0 reverse. This fixture model is gated (`scale_shift`
    # is the identity), so the node-program normalization's density scale
    # (the `beta/alpha` value at `normalization_offset + 1`) is exactly 0 for
    # both layers; the rendered h reverse guards its density dot on
    # `density_scale != 0`, so the expected adjoint is exactly zero, which
    # the walk reproduces independently.
    density_adjoint = np.asarray(observed["density_adjoint"], dtype=np.float64)
    assert density_adjoint.shape == (nodes,)
    walk_layer_zero = reference["states"][1]
    assert walk_layer_zero["layer"] == 0
    walk_density_adjoint = np.asarray(
        walk_layer_zero["density_adjoint"], dtype=np.float64
    )[:nodes]
    assert walk_density_adjoint.shape == (nodes,)
    for layer in (0, 1):
        parameters = np.asarray(
            holder["preparation"].layers[layer]["parameters"], dtype=np.float64
        )
        offset = int(
            holder["preparation"].layers[layer]["pack"]["normalization_offset"]
        )
        assert parameters[offset + 1] == 0.0
    np.testing.assert_array_equal(density_adjoint, np.zeros(nodes))
    np.testing.assert_array_equal(walk_density_adjoint, np.zeros(nodes))
    directed_walk = np.asarray(reference["directed"], dtype=np.float64)
    scale = max(1.0, float(np.abs(directed_walk).max()))
    np.testing.assert_allclose(
        observed["directed"], directed_walk, rtol=2e-5, atol=2e-5 * scale
    )
    np.testing.assert_allclose(
        observed["energies"],
        np.asarray(reference_forward["energies"], dtype=np.float64).reshape(nodes),
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        observed["forces"],
        _reduce_forces_by_receiver(directed_walk, graph),
        rtol=0.0,
        atol=5.0e-4 * max(1.0, float(np.abs(observed["forces"]).max())),
    )
    np.testing.assert_allclose(
        observed["stress"],
        np.asarray(reduce_stress(directed_walk, graph["xyz"], STRESS_VOLUME)),
        rtol=0.0,
        atol=128.0
        * np.finfo(np.float32).eps
        * max(1.0, float(np.abs(observed["stress"]).max())),
    )


def test_factored_native_reverse_nonzero_density_adjoint(
    factored_density_reverse_case,
):
    """The ungated model's layer-0 density adjoint is nonzero and independent.

    The qualified fixture is gated, so its density adjoint is exactly zero and
    cannot discriminate an implementation. This case patches both layer betas
    to the official checkpoint values (the repository's nonzero-density
    pattern), renders its own bundle, and checks the retained layer-0
    `density_adjoint` against three independent references: the Python walk's
    h-reverse output, the explicit native legacy pair, and the analytic
    density dot over the retained pre-gate/Q^T path. The walk's directed
    forces then prove the nonzero adjoint reached the r0 consumer.
    """

    holder = factored_density_reverse_case
    graph = _graph("small", 64, 256)
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    legacy, _, _, _ = _factored_pair(
        holder,
        graph,
        forward_factored=False,
        request_factored=False,
    )
    observed, forward_report, report, _ = _factored_pair(
        holder, graph, prepared=prepared
    )
    assert forward_report["l0_route"] == "factored", forward_report[
        "l0_fallback_reason"
    ]
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["factored_h0_reverse_launches"] == 1
    assert report["factored_r0_reverse_launches"] == 1
    assert report["legacy_l0_h0_reverse_launches"] == 0
    assert report["legacy_l0_r0_reverse_launches"] == 0
    assert report["projection_transposes"] == len(prepared["Q"])
    _assert_factored_matches_legacy(observed, legacy, "small density")

    nodes = int(graph["num_nodes"])
    for layer in (0, 1):
        parameters = np.asarray(
            holder["preparation"].layers[layer]["parameters"], dtype=np.float64
        )
        offset = int(
            holder["preparation"].layers[layer]["pack"]["normalization_offset"]
        )
        assert parameters[offset + 1] != 0.0

    # The Python walk on the same ungated model is the behavioral oracle. Its
    # layer-0 h reverse output is the expected density adjoint; both its
    # magnitude and its support must be nontrivial, or the comparison cannot
    # discriminate the implementation.
    walk_graph_state = _reverse_graph_state(holder, graph, precision="float32")
    walk_forward_report = walk_forward(
        walk_graph_state,
        holder["data"],
        holder["walk_records"],
        holder["layouts"],
        preparation=holder["walk_preparation"],
    )
    walk_reference = walk_reverse(
        walk_graph_state,
        holder["data"],
        holder["walk_records"],
        walk_forward_report,
        preparation=holder["walk_preparation"],
    )
    walk_layer_zero = walk_reference["states"][1]
    assert walk_layer_zero["layer"] == 0
    walk_density_adjoint = np.asarray(
        walk_layer_zero["density_adjoint"], dtype=np.float64
    )[:nodes]
    assert walk_density_adjoint.shape == (nodes,)
    assert float(np.abs(walk_density_adjoint).max()) > 1.0e-6
    assert np.count_nonzero(walk_density_adjoint) >= nodes // 2

    density_adjoint = np.asarray(observed["density_adjoint"], dtype=np.float64)
    assert density_adjoint.shape == (nodes,)
    assert float(np.abs(density_adjoint).max()) > 1.0e-6
    np.testing.assert_allclose(
        density_adjoint,
        walk_density_adjoint,
        rtol=1e-8,
        atol=1e-8,
        err_msg="native factored layer-0 density adjoint vs walk oracle",
    )

    # The downstream pre-gate/Q^T path, on the same h0 reverse launch: the
    # retained pre-gate adjoint is nonzero and its per-level NumPy Q^T
    # contraction is the emitted dPhi0 (the existing independent oracle).
    phi0_prefix, pre_gate_prefix = _level_prefixes(prepared)
    pre_gate_adjoint = np.asarray(observed["pre_gate_adjoint"], dtype=np.float64)
    assert np.count_nonzero(pre_gate_adjoint) > 0
    dphi0 = np.asarray(observed["dphi0"], dtype=np.float64)[
        : nodes * observed["phi0_stride"]
    ]
    k0 = int(prepared["K0"])
    levels = _level_widths(prepared)
    for level, width in enumerate(levels):
        row_count = 2 * level + 1
        width = int(width)
        lo = nodes * pre_gate_prefix[level]
        hi = nodes * pre_gate_prefix[level + 1]
        expected = np.einsum(
            "nrw,wk->nrk",
            pre_gate_adjoint[lo:hi].reshape(nodes, row_count, width),
            np.asarray(prepared["Q_transpose"][level]),
        )
        actual = dphi0[
            nodes * phi0_prefix[level] : nodes * phi0_prefix[level + 1]
        ].reshape(nodes, row_count, k0)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"level {level} pre-gate adjoint @ Q^T",
        )
    assert np.any(dphi0 != 0.0)

    # The density adjoint is the density dot that the same h0 reverse forms
    # from the pre-gate row it rebuilds in registers and its (final, divided)
    # adjoint: `-density_scale * (sum_levels adjoint*row - residual dot)`,
    # where `row = scale * raw` with the reduced residual added on the level-0
    # slab. Layer 0 stores only `raw`, so this reconstructs the register value
    # from the observed forward row and density, not from the native density
    # output being checked.
    parameters = np.asarray(
        holder["preparation"].layers[0]["parameters"], dtype=np.float64
    )
    offset = int(holder["preparation"].layers[0]["pack"]["normalization_offset"])
    density_scale = float(parameters[offset + 1])
    density = np.asarray(observed["densities"], dtype=np.float64)
    scale = 1.0 / (1.0 + density_scale * density)
    pre_gate = np.asarray(observed["pre_gate"], dtype=np.float64)
    reduced = holder["preparation"].reduced_arrays
    rows = len(holder["data"]["model_indices"])
    residual = np.asarray(reduced["h0_residual"], dtype=np.float64).reshape(rows, -1)
    species = node_species_index(holder["data"], graph["node_types"])
    dot_sum = np.zeros(nodes, dtype=np.float64)
    for level, width in enumerate(levels):
        row_count = 2 * level + 1
        width = int(width)
        lo = nodes * pre_gate_prefix[level]
        hi = nodes * pre_gate_prefix[level + 1]
        register = (
            pre_gate[lo:hi].reshape(nodes, row_count, width) * scale[:, None, None]
        )
        if level == 0:
            residual_width = min(width, int(residual.shape[1]))
            register[:, 0, :residual_width] += residual[species, :residual_width]
        dot_sum += np.einsum(
            "nrw,nrw->n",
            pre_gate_adjoint[lo:hi].reshape(nodes, row_count, width),
            register,
        )
    level_zero_width = int(levels[0])
    residual_width = min(level_zero_width, int(residual.shape[1]))
    level_zero = pre_gate_adjoint[: nodes * level_zero_width].reshape(
        nodes, level_zero_width
    )
    dot_sum -= np.einsum(
        "nr,nr->n",
        level_zero[:, :residual_width],
        residual[species, :residual_width],
    )
    reconstructed = -density_scale * dot_sum
    assert float(np.abs(reconstructed).max()) > 1.0e-6
    np.testing.assert_allclose(
        reconstructed,
        density_adjoint,
        rtol=1e-10,
        atol=1e-12,
        err_msg="density adjoint vs pre-gate/Q^T dot",
    )

    # The nonzero density adjoint drives the directed forces through the r0
    # reverse: the independent walk's forces include the density term.
    directed_walk = np.asarray(walk_reference["directed"], dtype=np.float64)
    scale = max(1.0, float(np.abs(directed_walk).max()))
    np.testing.assert_allclose(
        observed["directed"],
        directed_walk,
        rtol=2e-5,
        atol=2e-5 * scale,
    )


@pytest.mark.parametrize("label", ["t1", "isolated"])
def test_factored_native_reverse_t1_and_isolated_receivers(
    factored_reverse_case, label
):
    """T=1 and an isolated receiver compute the factored reverse, not a skip."""

    holder = factored_reverse_case
    graph = _graph(f"factored-reverse-{label}", 1024, 64)
    if label == "t1":
        graph = dict(graph)
        graph["node_types"] = np.zeros_like(graph["node_types"])
        graph["neigh_types"] = np.zeros_like(graph["neigh_types"])
    else:
        from test_mh1_pipeline_forward import _isolate_receiver

        receiver = int(np.argmax(np.asarray(graph["num_neigh"])))
        graph = _isolate_receiver(graph, receiver)
        assert int(graph["num_neigh"][receiver]) == 0
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    if label == "t1":
        assert int(prepared["T"]) == 1
    legacy, _, _, _ = _factored_pair(
        holder, graph, forward_factored=False, request_factored=False
    )
    observed, _, report, _ = _factored_pair(holder, graph, prepared=prepared)
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["factored_h0_reverse_launches"] == 1
    assert report["factored_r0_reverse_launches"] == 1
    assert report["projection_transposes"] == len(prepared["Q"])
    _assert_factored_matches_legacy(observed, legacy, label)
    assert np.all(np.isfinite(observed["dphi0"]))


def test_factored_native_reverse_gapped_active_set_and_nonidentity_mapping(
    factored_reverse_case, tmp_path
):
    """A gapped active set with a permuted export still selects model rows."""

    holder = factored_reverse_case
    data = holder["data"]
    indices = np.asarray(data["model_indices"], dtype=np.int32)
    assert indices.size >= 2
    permutation = (
        np.ascontiguousarray(indices[::-1].copy(), dtype=np.int32)
        if indices.tolist() == list(range(int(indices.size)))
        else np.ascontiguousarray(indices.copy(), dtype=np.int32)
    )
    element = next(
        value
        for value in range(int(permutation.size))
        if int(permutation[value]) != value
    )
    model_element = int(permutation[element])

    from mh1_stage_set_utils import prepare_mh1_stage_set
    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation

    permuted_model = dict(data)
    permuted_model["model_indices"] = permutation.tolist()
    old_numbers = np.asarray(data["model_atomic_numbers"], dtype=np.int32)
    new_numbers = np.empty_like(old_numbers)
    new_numbers[permutation] = old_numbers[indices]
    permuted_model["model_atomic_numbers"] = new_numbers.tolist()
    from test_mh1_pipeline_forward import _permute_native_tree_species_rows

    permuted_model = _permute_native_tree_species_rows(
        permuted_model, indices, permutation
    )
    model_path = tmp_path / "permuted.json"
    model_path.write_text(json.dumps(permuted_model, separators=(",", ":")))
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    permuted_evaluator = _native().MACENonlinearKokkos(str(model_path))
    resolved = prepare_mh1_stage_set(
        permuted_model,
        target="host",
        cache_root=str(cache_root),
        evaluator=permuted_evaluator,
        precision="float64",
    )
    assert permuted_evaluator.mh1_pipeline_bundle_ready
    permuted_holder = dict(holder)
    permuted_holder.update(
        data=permuted_model,
        model_path=model_path,
        evaluator=permuted_evaluator,
        preparation=Mh1WalkPreparation(permuted_model, precision="float64"),
        records={stage: dict(record) for stage, record in resolved["stages"].items()},
        bundle=resolved["bundle"],
        packet_extents=resolved["packet_extents"],
        model_extents=resolved["model_extents"],
    )

    graph = dict(_graph("factored-reverse-gapped", 64, 256))
    graph["node_types"] = np.full(int(graph["num_nodes"]), element, dtype=np.int32)
    graph["neigh_types"] = np.full(int(graph["num_edges"]), element, dtype=np.int32)
    prepared = _factored_l0(permuted_holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    assert list(prepared["sorted_active_model_indices"]) == [model_element]
    assert int(prepared["T"]) == 1

    workspace = _make_workspace(permuted_holder, graph, precision="float64")
    rows = int(indices.size)
    reduced = permuted_holder["preparation"].reduced_arrays

    def rows_of(name):
        values = np.ascontiguousarray(reduced[name], dtype=np.float64)
        return values.reshape(rows, values.size // rows)

    workspace.set_h0_tables(
        rows_of("h0_up"),
        rows_of("h0_skip"),
        rows_of("h0_residual"),
        np.ascontiguousarray(permutation, dtype=np.int32),
    )
    legacy, _, _, _ = _factored_pair(
        permuted_holder,
        graph,
        workspace=workspace,
        forward_factored=False,
        request_factored=False,
    )
    observed, _, report, workspace = _factored_pair(
        permuted_holder, graph, prepared=prepared, workspace=workspace
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["factored_h0_reverse_launches"] == 1
    assert report["factored_r0_reverse_launches"] == 1
    _assert_factored_matches_legacy(observed, legacy, "gapped")
    scratch = workspace.factored_scratch()
    nodes = int(graph["num_nodes"])
    assert set(np.asarray(scratch["node_compact_types"])[:nodes].tolist()) == {0}
    active = int(np.sum(np.asarray(graph["num_neigh"])))
    assert set(np.asarray(scratch["neigh_compact_types"])[:active].tolist()) == {0}


def _legacy_only_artifact(holder, stage, tmp_path_factory):
    """An FP64 artifact whose optional factored secondary entry is absent."""

    from symmetrix.mh1_pipeline_artifact import (
        mh1_stage_fingerprint,
        prepare_mh1_pipeline_stage_artifact,
    )
    from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage

    data = holder["data"]
    cache_root = tmp_path_factory.mktemp(f"mh1-legacy-only-{stage}")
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
    assert source.count(declaration) == 1
    source = source.replace(declaration, f'extern "C" void {entry}_disabled(')
    return prepare_mh1_pipeline_stage_artifact(
        data,
        stage,
        target="host",
        precision="float64",
        cache_root=str(cache_root),
        source_override=source,
    )


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        (
            "r0_reverse",
            "factored l0 requires the radial reverse artifact's factored entry",
        ),
        (
            "h0_reverse",
            "factored l0 requires the node-program reverse artifact's factored entry",
        ),
    ],
)
def test_factored_native_reverse_missing_entry_preflights_whole_legacy_pair(
    factored_reverse_case, tmp_path_factory, stage, expected
):
    """A legacy-only reverse artifact cannot strand a factored forward."""

    from test_mh1_pipeline_forward import _bundle_evaluator

    holder = factored_reverse_case
    graph = dict(_graph(f"factored-reverse-preflight-{stage}", 64, 256))
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    record = _legacy_only_artifact(holder, stage, tmp_path_factory)
    evaluator = _bundle_evaluator(
        holder, {stage: record}, model_path=str(holder["model_path"])
    )
    evaluator_holder = dict(holder, evaluator=evaluator)
    try:
        legacy, _, _, _ = _factored_pair(
            evaluator_holder,
            graph,
            forward_factored=False,
            request_factored=False,
        )
        fallback, forward_report, reverse_report, _ = _factored_pair(
            evaluator_holder, graph, prepared=prepared
        )
    finally:
        del evaluator
    assert forward_report["l0_route"] == "legacy"
    assert forward_report["l0_fallback_reason"] == expected
    assert forward_report["factored_r0_launches"] == 0
    assert forward_report["factored_h0_launches"] == 0
    assert reverse_report["l0_route"] == "legacy"
    assert reverse_report["l0_fallback_reason"] == expected
    assert reverse_report["factored_r0_reverse_launches"] == 0
    assert reverse_report["factored_h0_reverse_launches"] == 0
    for key in ("energies", "directed", "forces", "stress"):
        assert np.all(np.isfinite(fallback[key]))
        np.testing.assert_array_equal(
            fallback[key], legacy[key], err_msg=f"preflight fallback {key}"
        )


@pytest.mark.parametrize("case", ["missing-secondary", "source-mismatch"])
def test_factored_native_reverse_forward_fallback_runs_whole_legacy(
    factored_reverse_case, tmp_path_factory, case
):
    """A named forward fallback runs the whole legacy reverse, same reason."""

    from test_mh1_pipeline_forward import _bundle_evaluator

    holder = factored_reverse_case
    graph = dict(_graph(f"factored-reverse-fallback-{case}", 64, 256))
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    evaluator_holder = holder
    if case == "missing-secondary":
        record = _legacy_only_artifact(holder, "r0_forward", tmp_path_factory)
        evaluator_holder = dict(holder)
        merged = {stage: dict(entry) for stage, entry in holder["records"].items()}
        merged["r0_forward"] = dict(record)
        evaluator_holder["records"] = merged
        evaluator = _bundle_evaluator(
            evaluator_holder,
            {"r0_forward": record},
            model_path=str(holder["model_path"]),
        )
        evaluator_holder["evaluator"] = evaluator
        expected = "factored l0 requires the radial forward artifact's factored entry"
    else:
        nodes = np.asarray(graph["node_types"], dtype=np.int32)
        sources = np.asarray(graph["sources"], dtype=np.int32)
        neigh = np.asarray(graph["neigh_types"], dtype=np.int32).copy()
        source_element = int(nodes[int(sources[0])])
        assert int(neigh[0]) == source_element
        declared = (source_element + 1) % 2
        neigh[0] = declared
        graph["neigh_types"] = neigh
        prepared = _factored_l0(holder, graph)
        expected = (
            f"factored l0 edge 0 declares model element {declared} but its "
            f"source node {int(sources[0])} names {source_element}"
        )
        evaluator = None
    try:
        legacy, _, _, _ = _factored_pair(
            evaluator_holder,
            graph,
            forward_factored=False,
            request_factored=False,
        )
        fallback, forward_report, report, _ = _factored_pair(
            evaluator_holder, graph, prepared=prepared
        )
    finally:
        if evaluator is not None:
            del evaluator
    assert forward_report["l0_route"] == "legacy"
    assert forward_report["l0_fallback_reason"] == expected
    assert report["l0_route"] == "legacy"
    assert report["l0_fallback_reason"] == expected
    assert report["factored_h0_reverse_launches"] == 0
    assert report["factored_r0_reverse_launches"] == 0
    assert report["legacy_l0_h0_reverse_launches"] == 1
    assert report["legacy_l0_r0_reverse_launches"] == 1
    assert report["projection_transposes"] == 0
    assert report["l0_projection_backend"] == ""
    for key in ("energies", "directed", "forces", "stress"):
        np.testing.assert_array_equal(
            fallback[key], legacy[key], err_msg=f"fallback {key}"
        )


def test_factored_native_reverse_reuses_grow_only_workspace(
    factored_reverse_case,
):
    """Larger -> smaller reuse keeps active-size outputs and allocates nothing."""

    holder = factored_reverse_case
    large = _graph("multiblock", 1024, 256)
    small = _graph("small", 64, 256)
    large_prepared = _factored_l0(holder, large)
    small_prepared = _factored_l0(holder, small)
    assert large_prepared["available"] and small_prepared["available"]
    _, _, large_report, workspace = _factored_pair(
        holder, large, prepared=large_prepared
    )
    assert large_report["l0_route"] == "factored"
    large_scratch = workspace.factored_scratch()
    large_storage = {
        name: (
            int(large_scratch[f"{name}_generation"]),
            int(large_scratch[f"{name}_address"]),
        )
        for name in (
            "phi0",
            "dphi0",
            "node_compact_types",
            "neigh_compact_types",
        )
    }
    large_capacity = int(large_scratch["phi0_capacity_nodes"])

    reused, _, report, workspace = _factored_pair(
        holder, small, prepared=small_prepared, workspace=workspace
    )
    fresh, _, _, _ = _factored_pair(holder, small, prepared=small_prepared)
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    small_scratch = workspace.factored_scratch()
    assert int(small_scratch["phi0_capacity_nodes"]) == large_capacity
    small_storage = {
        name: (
            int(small_scratch[f"{name}_generation"]),
            int(small_scratch[f"{name}_address"]),
        )
        for name in (
            "phi0",
            "dphi0",
            "node_compact_types",
            "neigh_compact_types",
        )
    }
    assert small_storage == large_storage
    nodes = int(small["num_nodes"])
    edges = int(small["num_edges"])
    assert reused["energies"].shape == (nodes,)
    assert reused["directed"].shape == (3 * edges,)
    # The reuse observations are the active-size prefixes: the capacity tail
    # of the larger graph's buffers is never part of the comparison.
    assert reused["density_adjoint"].shape == (nodes,)
    assert reused["pre_gate_adjoint"].shape[0] == nodes * int(
        _widths(holder["preparation"])[0]["pre_gate"]
    )
    for key in (
        "energies",
        "directed",
        "stress",
        "pre_gate",
        "pre_gate_adjoint",
        "density_adjoint",
    ):
        np.testing.assert_array_equal(reused[key], fresh[key], err_msg=key)


def test_factored_native_reverse_is_the_gradient_of_the_factored_forward(
    factored_reverse_case,
):
    """The radial FD probe re-pointed at the explicit factored pair."""

    holder = factored_reverse_case
    graph = _graph("small", 64, 256)
    observed, _, report, _ = _factored_pair(holder, graph)
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    num_edges = int(graph["num_edges"])
    radius = np.asarray(graph["radius"], dtype=np.float64)
    xyz = np.asarray(graph["xyz"], dtype=np.float64).reshape(num_edges, 3)
    edge = int(0.5 * (num_edges - 1))

    def factored_energy(step):
        perturbed = dict(graph)
        perturbed_radius = radius.copy()
        perturbed_radius[edge] = float(radius[edge]) + step
        perturbed["radius"] = perturbed_radius
        forward, _, _, _ = _factored_pair(
            holder,
            perturbed,
            prepared=_factored_l0(holder, perturbed),
            reverse=False,
        )
        return energy_sum(forward["energies"])

    assert_radial_fd(
        "factored-native", observed["directed"], xyz, edge, factored_energy
    )


# ---------------------------------------------------------------------------
# Device/FP32: written for the controller's device execution (skip on host)
# ---------------------------------------------------------------------------


def _require_device_reverse():
    if _backend() not in {"cuda", "hip"}:
        pytest.skip("the device/FP32 factored reverse requires CUDA or HIP")


def _device_reverse_target():
    from mh1_stage_set_utils import device_stage_target

    return device_stage_target()


def _device_reverse_case(tmp_path_factory, *, precision, evaluator_class):
    """One directly-built qualified model plus its prepared device bundle.

    The device arm owns its synthetic model. It must not reach for the
    Host-only `walk_case`: that builder skips on this backend before
    `_require_device_reverse` is ever consulted. `_make_generalized_mh1` is the
    same deterministic qualified-model builder the host case uses, and the
    evaluator returned here is the module-scoped native owner the caller
    finalizes.
    """

    _require_device_reverse()
    from mh1_stage_set_utils import prepare_mh1_stage_set
    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation
    from test_mh1 import _make_generalized_mh1

    native = _native()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp(f"mh1-factored-reverse-device-{precision}")
    model_path = directory / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = evaluator_class(str(model_path))
    prepared = prepare_mh1_stage_set(
        data,
        target=_device_reverse_target(),
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision=precision,
    )
    evaluator.set_mh1_pipeline_walk("native")
    assert evaluator.mh1_pipeline_bundle_ready
    return {
        "data": data,
        "evaluator": evaluator,
        "model_path": model_path,
        "records": {
            stage: dict(record) for stage, record in prepared["stages"].items()
        },
        "preparation": Mh1WalkPreparation(data, precision=precision),
        "bundle": prepared["bundle"],
        "packet_extents": prepared["packet_extents"],
        "model_extents": prepared["model_extents"],
    }


@pytest.fixture(scope="module")
def device_factored_reverse_case(tmp_path_factory):
    holder = _device_reverse_case(
        tmp_path_factory,
        precision="float32",
        evaluator_class=_native().MACENonlinearKokkosFloat,
    )
    yield holder
    evaluator = holder["evaluator"]
    holder.clear()
    del evaluator


@pytest.fixture(scope="module")
def device_fp64_reverse_case(tmp_path_factory):
    holder = _device_reverse_case(
        tmp_path_factory,
        precision="float64",
        evaluator_class=_native().MACENonlinearKokkos,
    )
    yield holder
    evaluator = holder["evaluator"]
    holder.clear()
    del evaluator


def _device_harmonics_reverse(graph, *, seed=5052, extent=9):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((int(graph["num_edges"]), extent)).astype(np.float32)


def test_factored_native_reverse_device_fp32_runs_device_route(
    device_factored_reverse_case,
):
    """Device/FP32 selects the factored reverse and the BLAS transpose."""

    if _backend() == "hip":
        pytest.skip(
            "the factored l0 arm is refused by name on HIP builds "
            "(approved disposition)"
        )

    holder = device_factored_reverse_case
    graph = _graph("device-factored-reverse", 1024, 64)
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    harmonics = _device_harmonics_reverse(graph)
    legacy, _, _, _ = _factored_pair(
        holder,
        graph,
        forward_factored=False,
        request_factored=False,
        harmonics=harmonics,
    )
    observed, forward_report, report, _ = _factored_pair(
        holder, graph, prepared=prepared, harmonics=harmonics
    )
    assert forward_report["l0_route"] == "factored"
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["factored_h0_reverse_launches"] == 1
    assert report["factored_r0_reverse_launches"] == 1
    assert report["legacy_l0_h0_reverse_launches"] == 0
    assert report["legacy_l0_r0_reverse_launches"] == 0
    assert report["projection_transposes"] == len(prepared["Q"])
    assert report["l0_projection_backend"] == "cublas"
    _assert_factored_matches_legacy(observed, legacy, "sm120", precision="float32")
    assert np.all(np.isfinite(observed["dphi0"]))


@pytest.mark.parametrize("label", ["t1", "isolated"])
def test_factored_native_reverse_device_t1_and_isolated(
    device_factored_reverse_case, label
):
    if _backend() == "hip":
        pytest.skip(
            "the factored l0 arm is refused by name on HIP builds "
            "(approved disposition)"
        )
    holder = device_factored_reverse_case
    graph = _graph(f"device-factored-reverse-{label}", 1024, 64)
    if label == "t1":
        graph = dict(graph)
        graph["node_types"] = np.zeros_like(graph["node_types"])
        graph["neigh_types"] = np.zeros_like(graph["neigh_types"])
    else:
        from test_mh1_pipeline_forward import _isolate_receiver

        receiver = int(np.argmax(np.asarray(graph["num_neigh"])))
        graph = _isolate_receiver(graph, receiver)
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    harmonics = _device_harmonics_reverse(graph)
    legacy, _, _, _ = _factored_pair(
        holder,
        graph,
        forward_factored=False,
        request_factored=False,
        harmonics=harmonics,
    )
    observed, _, report, _ = _factored_pair(
        holder, graph, prepared=prepared, harmonics=harmonics
    )
    assert report["l0_route"] == "factored", report["l0_fallback_reason"]
    assert report["l0_projection_backend"] == "cublas"
    assert report["projection_transposes"] == len(prepared["Q"])
    _assert_factored_matches_legacy(
        observed, legacy, f"sm120-{label}", precision="float32"
    )


def test_factored_native_reverse_device_fp64_selects_named_legacy(
    device_fp64_reverse_case,
):
    """Device/FP64 is not a factored precision: legacy reverse, same reason."""

    holder = device_fp64_reverse_case
    graph = _graph("device-fp64-factored-reverse", 1024, 64)
    prepared = _factored_l0(holder, graph)
    assert prepared["available"], prepared["unavailable_reason"]
    harmonics = _device_harmonics_reverse(graph)
    legacy, _, _, _ = _factored_pair(
        holder,
        graph,
        forward_factored=False,
        request_factored=False,
        harmonics=harmonics,
    )
    fallback, forward_report, report, _ = _factored_pair(
        holder, graph, prepared=prepared, harmonics=harmonics
    )
    backend_name = "HIP" if _backend() == "hip" else "CUDA"
    expected = (
        "factored l0 requires the FP32 pipeline scalar on a " f"{backend_name} build"
    )
    assert forward_report["l0_route"] == "legacy"
    assert forward_report["l0_fallback_reason"] == expected
    assert report["l0_route"] == "legacy"
    assert report["l0_fallback_reason"] == expected
    assert report["factored_h0_reverse_launches"] == 0
    assert report["factored_r0_reverse_launches"] == 0
    assert report["projection_transposes"] == 0
    assert report["l0_projection_backend"] == ""
    assert report["legacy_l0_h0_reverse_launches"] == 1
    assert report["legacy_l0_r0_reverse_launches"] == 1
    # Both calls run the identical legacy route; the only difference is the
    # device reductions' atomic order (the h/m/r adjoint scatters, the
    # atom-force merge, and the 3x3 stress accumulation). The FP64 contract
    # there is the last-bit-inclusive repeat spread, not byte equality: a
    # second execution of one route is the same oracle the route's own FP64
    # stress comparison uses (`64 eps` of the magnitude).
    for key in ("energies", "directed", "forces", "stress"):
        expected = np.asarray(legacy[key], dtype=np.float64)
        scale = max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(
            np.asarray(fallback[key], dtype=np.float64),
            expected,
            rtol=0.0,
            atol=64.0 * np.finfo(np.float64).eps * scale,
            err_msg=f"sm120-fp64 repeat spread: {key}",
        )


@pytest.mark.parametrize(
    "array, value, expected",
    [
        (np.zeros(1000, np.float32), 0.0, True),
        (np.concatenate([np.zeros(999, np.float32), [1.0]]), 0.0, False),
        (np.zeros(0, np.float32), 0.0, True),
        (np.full(7, np.float32("nan")), np.float32("nan"), False),
        (np.zeros(1000, np.float64), 0.0, True),
        (np.linspace(-1.0, 1.0, 1000), 0.0, False),
    ],
)
def test_all_equal_on_device_counts_mismatches(array, value, expected):
    """The device reduction the reverse sentinel and proof checks now use.

    NaN is not equal to itself, so a NaN-filled buffer must report a mismatch
    instead of silently passing the sentinel check.
    """

    assert (
        _native()._mh1_all_equal_on_device(array, array.dtype.type(value)) is expected
    )


@pytest.mark.parametrize(
    "array",
    [
        np.zeros(8, np.int32),
        np.zeros(8, np.int64),
        np.zeros(8, np.uint32),
        np.zeros((2, 4), np.float32),
    ],
    ids=["int32", "int64", "uint32", "two-dimensional"],
)
def test_all_equal_on_device_rejects_non_pipeline_buffers(array):
    """The probe reads pipeline scalars only.

    A same-width integer buffer must not be reinterpreted as float bits, so the
    dtype decides the arm and anything else is a `ValueError`.
    """

    with pytest.raises(ValueError):
        _native()._mh1_all_equal_on_device(array, array.dtype.type(0))


# --------------------------------------------------------------------------
# Task 4: the tiled h reverse with seam recomputation.
# --------------------------------------------------------------------------

# The forward suite's 700-row tiled fixture: the host's 512-row default grid
# splits it into two tiles, which is enough to exercise cross-tile gathering.
TILED_REVERSE_NODES = 700

# The per-policy residency table (design "Decision: a policy dimension"). The
# band test asserts the observed bits rather than restating the policy name.
TILED_POLICY_RESIDENCY = {
    "recompute-v1": (False, False),
    "retain-interaction-v1": (False, True),
    "full-retention-v1": (True, True),
}


def _run_tiled_pair(
    walk_case,
    *,
    tile_mode="tiled",
    node_state_policy=None,
    change_grid_between_compositions=False,
):
    """One forward + reverse pair on the shared tiled fixture graph.

    `tile_count` is the composition-wide h tile launch count: both layers run
    the same fixed grid, so it is twice the workspace's per-layer count.
    """

    graph = _graph("tiled-reverse", 1024, TILED_REVERSE_NODES)
    workspace = _make_workspace(walk_case, graph)
    observed, reverse_report, forward_report = _run_pair(
        walk_case,
        graph,
        workspace,
        tile_mode=tile_mode,
        node_state_policy=node_state_policy,
        change_grid_between_compositions=change_grid_between_compositions,
    )
    return {
        "energies": observed["energies"],
        "stress": observed["stress"],
        "retained_pre_gate_launches": reverse_report["retained_pre_gate_launches"],
        "recompute_launches": reverse_report["recompute_launches"],
        "tile_count": workspace.tile_count * 2,
        "workspace": workspace,
        "forward_report": forward_report,
    }


def test_tiled_reverse_recomputes_the_seam(walk_case):
    result = _run_tiled_pair(walk_case, node_state_policy="recompute-v1")
    assert result["tile_count"] == 4
    # Neither seam tensor is resident, so every tile launch replays `pre_gate`
    # and `interaction_output`.
    assert result["retained_pre_gate_launches"] == 0
    assert result["recompute_launches"] == result["tile_count"] * 2


def test_retained_policy_runs_no_recompute_phase(walk_case):
    result = _run_tiled_pair(walk_case, node_state_policy="full-retention-v1")
    # Both seams are resident full-N: the tile body reads them in place, so no
    # replay phase runs.
    assert result["recompute_launches"] == 0
    assert result["retained_pre_gate_launches"] > 0


def test_tiled_reverse_matches_untiled_within_band(walk_case):
    untiled = _run_tiled_pair(walk_case, tile_mode="untiled")
    # One run per resident-seam combination so both branches of the tile body
    # (and the both-bits case that is the device default) execute.
    for policy in ("recompute-v1", "retain-interaction-v1", "full-retention-v1"):
        tiled = _run_tiled_pair(walk_case, node_state_policy=policy)
        workspace = tiled["workspace"]
        assert (
            workspace.field_is_resident(1, "pre_gate"),
            workspace.field_is_resident(1, "interaction_output"),
        ) == TILED_POLICY_RESIDENCY[policy], policy
        np.testing.assert_allclose(
            tiled["energies"],
            untiled["energies"],
            rtol=0,
            atol=PROVISIONAL_BAND,
            err_msg=policy,
        )
        np.testing.assert_allclose(
            tiled["stress"],
            untiled["stress"],
            rtol=0,
            atol=PROVISIONAL_BAND,
            err_msg=policy,
        )


def test_reverse_refuses_a_grid_change_mid_walk(walk_case):
    with pytest.raises(RuntimeError, match="tile grid"):
        _run_tiled_pair(walk_case, change_grid_between_compositions=True)


# --------------------------------------------------------------------------
# Task 5: the tiled fold.
# --------------------------------------------------------------------------


def _run_tiled_fold_pair(walk_case, *, tile_mode="tiled", node_state_policy=None):
    """One forward + reverse pair whose report carries the fold's tile count.

    The fold is one stage over the walk's fixed grid, so its per-layer tile
    count is the workspace's `tile_count` (not the two-layer h reverse count).
    """

    graph = _graph("tiled-reverse", 1024, TILED_REVERSE_NODES)
    workspace = _make_workspace(walk_case, graph)
    observed, reverse_report, _ = _run_pair(
        walk_case,
        graph,
        workspace,
        tile_mode=tile_mode,
        node_state_policy=node_state_policy,
    )
    return {
        "energies": observed["energies"],
        "stress": observed["stress"],
        "fold_launches": reverse_report["fold_launches"],
        "tile_count": workspace.tile_count,
        "workspace": workspace,
    }


def test_tiled_fold_matches_untiled_within_band(walk_case):
    untiled = _run_tiled_fold_pair(walk_case, tile_mode="untiled")
    # One run per resident-seam combination so both tile-body branches of the
    # surrounding h reverse execute with the tiled fold. The fold feeds layer
    # 0's seed, so the stress (unlike the forward-only energies) also proves
    # the join landed in the right rows.
    for policy in ("recompute-v1", "retain-interaction-v1", "full-retention-v1"):
        tiled = _run_tiled_fold_pair(walk_case, node_state_policy=policy)
        np.testing.assert_allclose(
            tiled["energies"],
            untiled["energies"],
            rtol=0,
            atol=PROVISIONAL_BAND,
            err_msg=policy,
        )
        np.testing.assert_allclose(
            tiled["stress"],
            untiled["stress"],
            rtol=0,
            atol=PROVISIONAL_BAND,
            err_msg=policy,
        )
        assert tiled["fold_launches"] == tiled["tile_count"]


# --------------------------------------------------------------------------
# Task 6: the receiver-sliced r reverse.
# --------------------------------------------------------------------------


def _run_receiver_sliced_pair(walk_case, *, tile_mode="tiled", node_state_policy=None):
    """One forward + reverse pair over the 700-row tiled fixture.

    Both radial layers launch per receiver tile on the same fixed grid the
    forward chose, so `radial_tile_launches` is twice the workspace's
    per-layer `tile_count`.
    """

    graph = _graph("tiled-reverse", 1024, TILED_REVERSE_NODES)
    workspace = _make_workspace(walk_case, graph)
    observed, reverse_report, _ = _run_pair(
        walk_case,
        graph,
        workspace,
        tile_mode=tile_mode,
        node_state_policy=node_state_policy,
    )
    return {
        "forces": observed["forces"],
        "energies": observed["energies"],
        "stress": observed["stress"],
        "radial_tile_launches": reverse_report["radial_tile_launches"],
        "radial_neighbor_features_offset": reverse_report[
            "radial_neighbor_features_offset"
        ],
        "tile_count": workspace.tile_count,
        "workspace": workspace,
    }


@pytest.mark.parametrize(
    "policy",
    ["recompute-v1", "retain-interaction-v1", "full-retention-v1"],
)
def test_receiver_sliced_r_reverse_matches_untiled(walk_case, policy):
    """The r reverse over receiver tiles is the whole-receiver reverse.

    The tile split preserves the global receiver order, so every source-row
    adjoint accumulates in the same sequence and the forces are expected
    inside the module band (the h reverse and fold also run tiled here).
    """

    untiled = _run_receiver_sliced_pair(walk_case, tile_mode="untiled")
    tiled = _run_receiver_sliced_pair(walk_case, node_state_policy=policy)
    np.testing.assert_allclose(
        tiled["forces"],
        untiled["forces"],
        rtol=0,
        atol=PROVISIONAL_BAND,
        err_msg=policy,
    )
    np.testing.assert_allclose(
        tiled["stress"],
        untiled["stress"],
        rtol=0,
        atol=PROVISIONAL_BAND,
        err_msg=policy,
    )
    assert tiled["radial_tile_launches"] == tiled["tile_count"] * 2


def test_r_reverse_keeps_neighbor_features_full_n(walk_case):
    """R10: the r reverse's `up` input stays a full-N, source-indexed base.

    A tile addresses the resident l-major tensors through
    `tile_first`/`tile_node_stride`, but `neighbor_features` is never offset:
    its source rows are shared across receiver tiles.
    """

    result = _run_receiver_sliced_pair(walk_case)
    assert result["radial_neighbor_features_offset"] == 0
    assert result["radial_tile_launches"] == result["tile_count"] * 2
