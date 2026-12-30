"""Staged MH-0 parameter gradients: every whole-module group, with parity."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix import Symmetrix


_DEFAULT_MAX_BYTES = 256 * 1024 * 1024


def _water_atoms():
    return Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _displaced_supercell(repeats=3, seed=7, scale=0.05):
    atoms = _water_atoms().repeat((repeats, repeats, repeats))
    atoms.positions = atoms.positions + np.random.default_rng(seed).normal(
        0.0, scale, size=atoms.positions.shape
    )
    return atoms


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    directory = tmp_path_factory.mktemp("staged-gradients-two-layer")
    path = directory / "model.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import (
        _executable_single_layer_model,
    )

    directory = tmp_path_factory.mktemp("staged-gradients-single-layer")
    path = directory / "model.json"
    path.write_text(json.dumps(_executable_single_layer_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def compact_density_path(tmp_path_factory):
    """The two-layer base carrying the compact density networks.

    The same model as ``two_layer_path`` plus the ``A0_scaled``/
    ``A1_scaled`` compact networks (the precedents:
    test_graph_cardinality, test_dual_layer_fixed_workspace), so both
    density-network gradient families exist on the model the staged
    route's refusal is pinned on.
    """

    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model()
    embedding = len(model["compact_radial"]["basis"]["weights"])
    for network in ("A0", "A1"):
        model[f"{network}_scaled"] = True
        model["compact_radial"]["networks"][network] = {
            "shape": [embedding, 1],
            "weights": [[0.01 * (1 + entry % 3) for entry in range(embedding)]],
            "activation": "silu",
            "activation_scale": 1.0,
            "postprocess": "tanh-square",
        }
    directory = tmp_path_factory.mktemp("staged-gradients-compact-density")
    path = directory / "model.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


# The staged route replays in the walk's FP32 precision and chains through
# the table fold; whole-module replays in FP64 over its own geometry. The
# recorded tolerance bounds the FP32 staged replay against the FP64
# reference: measured maxima on the two-layer fixture (water) across every
# served group are max |diff| 7.5e-15 and max rel 1.9e-4 (the H0 and A0
# groups alone measured 1.0e-16 and 5.2e-5), with gradient magnitudes from
# 1e-11 to 1e-3, so the absolute floor stays above the measured maximum
# and the relative bound five times the measured relative drift. It is
# fixed here, not widened per test.
GRADIENT_TOLERANCE = {"rtol": 1e-3, "atol": 1e-14}


def _gradient_values(
    path,
    atoms,
    *,
    dtype,
    execution_pipeline=None,
    replay="host",
    max_bytes=_DEFAULT_MAX_BYTES,
):
    kwargs = {"execution_pipeline": execution_pipeline} if execution_pipeline else {}
    calculator = Symmetrix(str(path), dtype=dtype, neighbor_skin=0.0, **kwargs)
    try:
        _enable_gradient_replay(calculator, replay, max_bytes)
        return _gradient_publication(calculator, atoms)
    finally:
        calculator.evaluator = None


def _enable_gradient_replay(calculator, replay="host", max_bytes=_DEFAULT_MAX_BYTES):
    calculator.evaluator.set_execution_parameter_gradient_replay(replay)
    calculator.evaluator.set_execution_parameter_gradients(True, max_bytes)


def _gradient_publication(calculator, atoms):
    calculator.calculate(atoms, properties=["energy", "forces"])
    result = calculator.evaluator.execution_parameter_gradients()
    assert result["ready"]
    return {group["name"]: np.asarray(group["values"]) for group in result["groups"]}


def _staged_gradients(path, atoms, replay="host"):
    return _gradient_values(
        path, atoms, dtype="float32", execution_pipeline="staged", replay=replay
    )


def _weighted_staged_gradients(path, atoms, replay="host"):
    """Staged gradients under non-uniform alchemical weights.

    The weights are bound the way ``test_staged_alchemical_native.py``
    binds them — directly on the evaluator the calculator built, through
    ``_set_alchemical_weights`` against the prepared graph generation —
    and the cursor runs the walk. The gradient request is enabled
    mid-walk, after the weighted walk has begun: the evaluator's
    alchemical validation refuses binding weights while parameter
    gradients are enabled and refuses beginning a weighted walk with
    them enabled, so the binding precedes the walk's ``active_stream``
    begin and the enable follows it (the same mid-walk seam the
    distributed refusal test below uses). (The calculator's own
    ``alchemical=`` route additionally refuses the synthetic capture
    model's R0 operator class, so the evaluator-level seam is the one
    that can hold ``alchemical_weights_active`` on this model.)
    """

    from foundation_stage_test_utils import _calculator
    from symmetrix import symmetrix as native
    from symmetrix.neighbor_graph import build_host_neighbor_graph

    calculator = _calculator(path)
    try:
        evaluator = calculator.evaluator
        evaluator.set_execution_parameter_gradient_replay(replay)
        # The candidate graph at r_cut + skin, prepared the way the
        # native file prepares it, so the weights bind to the graph
        # generation the walk consumes.
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut + 0.4)
        species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
        node_types = np.asarray(
            [species[int(z)] for z in atoms.numbers], dtype=np.int32
        )
        evaluator._prepare_factorized_graph(
            len(atoms),
            node_types,
            graph.num_neigh,
            graph.sources.astype(np.int32),
            graph.neighbor_types(node_types),
        )
        # Distinct weights per node and per candidate edge expose any
        # misalignment, the way the native file's alignment test does.
        node_weights = 0.5 + 0.25 * np.arange(len(atoms))
        edge_weights = 0.05 + 0.01 * np.arange(len(graph.sources))
        evaluator._set_alchemical_weights(
            evaluator.factorized_graph_generation,
            np.ascontiguousarray(node_weights, dtype=np.float64),
            np.ascontiguousarray(edge_weights, dtype=np.float64),
        )
        xyz = (
            atoms.positions[graph.sources]
            - atoms.positions[graph.receivers]
            + graph.shifts @ atoms.cell
        )
        cursor = native._make_foundation_pipeline_cursor(
            evaluator,
            np.ascontiguousarray(xyz.reshape(-1), dtype=np.float64),
            np.ascontiguousarray(np.linalg.norm(xyz, axis=1), dtype=np.float64),
            None,
        )
        # Begin the weighted walk (this gathers the edge weights into
        # the compact stream), then enable the gradients for its
        # finalize transition.
        cursor.run_until("active_stream")
        evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        cursor.run_all()
        assert evaluator.alchemical_weights_active
        result = evaluator.execution_parameter_gradients()
        assert result["ready"]
        return {
            group["name"]: np.asarray(group["values"]) for group in result["groups"]
        }
    finally:
        calculator.evaluator = None


def _whole_module_gradients(path, atoms):
    return _gradient_values(path, atoms, dtype="float64")


@pytest.fixture(scope="module")
def model_spec(two_layer_path):
    model = json.loads(Path(two_layer_path).read_text())
    return {
        "species": model["num_elements"],
        "channels": model["num_channels"],
        "edge_l_max": model["l_max"],
        "networks": model["compact_radial"]["networks"],
        "a1_weights": model["A1_weights"],
    }


@pytest.fixture(scope="module")
def compact_density_spec(compact_density_path):
    model = json.loads(Path(compact_density_path).read_text())
    return {
        "species": model["num_elements"],
        "channels": model["num_channels"],
        "edge_l_max": model["l_max"],
        "networks": model["compact_radial"]["networks"],
        "a1_weights": model["A1_weights"],
    }


@pytest.fixture(scope="module")
def maceles_path(tmp_path_factory):
    from test_staged_les_d3 import _mace_les_model

    directory = tmp_path_factory.mktemp("staged-gradients-les")
    path = directory / "model.json"
    path.write_text(json.dumps(_mace_les_model(), separators=(",", ":")))
    return path


def _staged_calculator(path):
    return Symmetrix(
        str(path),
        dtype="float32",
        neighbor_skin=0.0,
        execution_pipeline="staged",
    )


def _network_group_names(model_spec, network):
    layers = model_spec["networks"].get(network, {}).get("weights", [])
    return {f"compact_radial.{network}.weights.{layer}" for layer in range(len(layers))}


def _served_group_names(model_spec):
    """Whole-module's group list for this model, names and nothing else.

    The compact radial R0 and R1 network weights join the H0, A0 and A1
    matrices. The compact density-network families never join on the
    staged route: the replay does not chain them, so
    ``mace_kokkos_runtime.cpp`` leaves both unregistered there even on a
    model that carries them, and whole-module serves them from the
    density adjoints.
    """

    names = {"H0_weights"}
    names.update(f"A0_weights.l{l}" for l in range(model_spec["edge_l_max"] + 1))
    names.update(f"A1_weights.l{l}" for l in range(model_spec["edge_l_max"] + 1))
    names.update(_network_group_names(model_spec, "R0"))
    names.update(_network_group_names(model_spec, "R1"))
    return names


def _result_groups(evaluator):
    result = evaluator.execution_parameter_gradients()
    return {group["name"]: group for group in result["groups"]}


def _request(evaluator, name):
    return evaluator.execution_parameter_gradient_group(name)


def test_staged_gradient_setter_serves_every_whole_module_group(
    two_layer_path, model_spec
):
    calculator = _staged_calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        assert not evaluator.execution_parameter_gradients_enabled
        assert evaluator.execution_parameter_gradients()["groups"] == []

        evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        assert evaluator.execution_parameter_gradients_enabled
        assert not evaluator.execution_parameter_gradients_ready

        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        result = evaluator.execution_parameter_gradients()
        assert result["schema"] == "symmetrix.execution.parameter-gradients"
        assert result["version"] == 1
        assert result["enabled"]
        assert result["ready"]
        assert result["dtype"] == "float64"
        assert result["result_bytes"] > 0
        assert result["workspace_bytes"] >= result["result_bytes"]
        # The staged-specific result strings the three documents state;
        # reverting the staged branch to the whole-module strings fails
        # here.
        assert result["parameterization"] == "staged-table-fold-v1"
        assert result["coverage"] == "staged-reverse-pass-replay"
        assert result["source_checkpoint_mapping"] == (
            "R0-A0-H0-A1-R1-staged-table-fold"
        )

        groups = _result_groups(evaluator)
        assert set(groups) == _served_group_names(model_spec)
        assert tuple(groups["H0_weights"]["shape"]) == (
            model_spec["species"],
            model_spec["channels"],
        )
        assert groups["H0_weights"]["layout"] == "source_type,channel"
        for l in range(model_spec["edge_l_max"] + 1):
            group = groups[f"A0_weights.l{l}"]
            assert tuple(group["shape"]) == (
                model_spec["species"],
                model_spec["channels"],
                model_spec["channels"],
            )
            assert group["layout"] == "receiver_type,input_channel,output_channel"
            a1 = groups[f"A1_weights.l{l}"]
            assert tuple(a1["shape"]) == (
                len(model_spec["a1_weights"][l]) // model_spec["channels"],
                model_spec["channels"],
            )
            assert a1["layout"] == "path_input_channel,output_channel"
        for network in ("R0", "R1"):
            shape = model_spec["networks"][network]["shape"]
            for layer in range(len(shape) - 1):
                group = groups[f"compact_radial.{network}.weights.{layer}"]
                assert tuple(group["shape"]) == (
                    shape[layer + 1],
                    shape[layer],
                )
                assert group["layout"] == "output,input"

        # Every published group is requestable by name; a layer the model
        # does not carry is refused by name, never silently empty.
        for name in sorted(groups):
            assert _request(evaluator, name)["name"] == name
        with pytest.raises(ValueError, match="staged") as refused:
            _request(evaluator, "compact_radial.R0.weights.l99")
        assert "compact_radial.R0.weights.l99" in str(refused.value)
    finally:
        calculator.evaluator = None


def test_gradient_replay_mode_is_named_and_defaulted(two_layer_path):
    """The gradient replay mode is named, defaults to host, and refuses others."""

    calculator = _staged_calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        assert evaluator.execution_parameter_gradient_replay == "host"
        evaluator.set_execution_parameter_gradient_replay("kokkos")
        assert evaluator.execution_parameter_gradient_replay == "kokkos"
        # An unknown mode is refused by name and leaves the mode set
        # earlier in place.
        with pytest.raises(
            ValueError, match="must be 'host' or 'kokkos'; got 'gpu'"
        ) as refused:
            evaluator.set_execution_parameter_gradient_replay("gpu")
        assert str(refused.value) == (
            "execution parameter gradient replay must be 'host' or "
            "'kokkos'; got 'gpu'"
        )
        assert evaluator.execution_parameter_gradient_replay == "kokkos"
    finally:
        calculator.evaluator = None


def test_staged_gradient_group_set_equals_whole_module(two_layer_path):
    """No whole-module parameter-gradient group remains refused on staged."""

    atoms = _water_atoms()
    whole = _whole_module_gradients(two_layer_path, atoms)
    calculator = _staged_calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(atoms, properties=["energy", "forces"])
        assert set(_result_groups(evaluator)) == set(whole)
    finally:
        calculator.evaluator = None


def test_staged_gradient_groups_carry_nonzero_values(two_layer_path, model_spec):
    calculator = _staged_calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        for name, group in _result_groups(evaluator).items():
            values = np.asarray(group["values"])
            assert np.all(np.isfinite(values)), name
            assert np.any(values != 0.0), name
    finally:
        calculator.evaluator = None


def test_staged_refuses_compact_density_network_gradients_by_name(
    compact_density_path, compact_density_spec
):
    """The compact density-network gradient families are refused by name.

    The staged replay chains only the thirteen whole-module groups and
    does not chain the compact ``A0``/``A1`` density networks, while
    whole-module computes both families from the density adjoints
    (``compute_execution_density_parameter_gradients``). Serving them on
    the staged route would publish registration-time zeros under a served
    name, so the route refuses both families by name on a model that
    carries them, the thirteen groups still publish, and whole-module
    serves both families with non-zero values.
    """

    atoms = _water_atoms()
    calculator = _staged_calculator(compact_density_path)
    try:
        evaluator = calculator.evaluator
        evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(atoms, properties=["energy", "forces"])
        result = evaluator.execution_parameter_gradients()
        assert result["ready"]
        groups = _result_groups(evaluator)
        assert set(groups) == _served_group_names(compact_density_spec)
        for name, group in groups.items():
            values = np.asarray(group["values"])
            assert np.all(np.isfinite(values)), name
            assert np.any(values != 0.0), name
        for network in ("A0", "A1"):
            name = f"compact_radial.{network}.weights.0"
            with pytest.raises(ValueError, match="staged") as refused:
                _request(evaluator, name)
            assert name in str(refused.value)
    finally:
        calculator.evaluator = None

    whole = _whole_module_gradients(compact_density_path, atoms)
    for network in ("A0", "A1"):
        values = np.asarray(whole[f"compact_radial.{network}.weights.0"])
        assert np.all(np.isfinite(values)), network
        assert np.any(values != 0.0), network


def test_staged_maceles_refuses_gradients_by_name(maceles_path):
    """The staged MACELES route keeps its parameter-gradient refusal.

    ``MACELES`` under ``execution_pipeline="staged"`` serves the foundation
    bundle from the evaluator, not the cursor whose retained slabs the
    gradient replay reads; accepting the setter there would leave gradients
    enabled and inert, so the staged arm refuses by name.
    """

    calculator = _staged_calculator(maceles_path)
    try:
        assert calculator.staged_mechanism == "foundation-in-evaluator"
        with pytest.raises(ValueError) as refused:
            calculator.evaluator.set_execution_parameter_gradients(
                True, _DEFAULT_MAX_BYTES
            )
        assert str(refused.value) == (
            "Foundation pipeline evaluation does not support parameter "
            "gradients on the MACELES route."
        )
        assert not calculator.evaluator.execution_parameter_gradients_enabled
        # The per-group getter surfaces the same route-level refusal
        # instead of rendering an empty served set with no group in it.
        with pytest.raises(ValueError) as refused_getter:
            calculator.evaluator.execution_parameter_gradient_group("H0_weights")
        assert str(refused_getter.value) == (
            "Foundation pipeline evaluation does not support parameter "
            "gradients on the MACELES route."
        )
    finally:
        calculator.evaluator = None


_DISTRIBUTED_GRADIENT_REFUSAL = (
    "Foundation pipeline parameter gradients are not gathered across "
    "ranks on a distributed staged walk."
)


def test_staged_distributed_walk_refuses_gradients_by_name(two_layer_path, model_spec):
    """A distributed staged walk refuses parameter gradients at admission.

    The gradient replay runs at the finalize transition over one rank's
    local receiver-owned slabs, and cross-rank adjoint contributions are
    never gathered, so a gradient published from a distributed walk would
    be silently incomplete. The arm fails by name instead: every rank's
    ``begin`` refuses the evaluation before the walk starts, and the
    refusal leaves the evaluator usable for the single-rank route.
    """

    from test_staged_distributed_native import (
        _complement,
        _lattice_atoms,
        _node_types,
        _odd_parity_sites,
        _rank,
        _run_staged,
    )
    from symmetrix.neighbor_graph import build_host_neighbor_graph

    atoms = _lattice_atoms()
    sites = _odd_parity_sites()
    parts = (sites, _complement(sites, len(atoms)))
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(two_layer_path, atoms, part)) for part in parts
        ]
        for half in halves:
            half.evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
            with pytest.raises(ValueError) as refused:
                half.begin()
            assert str(refused.value) == _DISTRIBUTED_GRADIENT_REFUSAL
            assert not half.evaluator.execution_parameter_gradients_ready

        # The refusal leaves the evaluator usable: an ordinary single-rank
        # walk over the full graph on the same evaluator still publishes
        # the complete group set.
        evaluator = halves[0].evaluator
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        _run_staged(evaluator, atoms, graph, node_types, None)
        result = evaluator.execution_parameter_gradients()
        assert result["ready"]
        names = {group["name"] for group in result["groups"]}
        assert names == _served_group_names(model_spec)


def test_staged_distributed_walk_refuses_gradients_enabled_mid_walk(
    two_layer_path,
    model_spec,
):
    """Gradients enabled mid-walk are refused before any group is published.

    The setter admits the request with a distributed walk already in
    flight, so the replay itself refuses too: ``finish`` drives the
    finalize transition, the refusal fires before one rank's local
    adjoints reach a group, and the throwing finish abandons the walk
    with no gradient ready.
    """

    from test_staged_distributed_native import (
        _complement,
        _exchange_forward,
        _exchange_reverse,
        _lattice_atoms,
        _node_types,
        _odd_parity_sites,
        _rank,
        _run_staged,
    )
    from symmetrix.neighbor_graph import build_host_neighbor_graph

    atoms = _lattice_atoms()
    sites = _odd_parity_sites()
    parts = (sites, _complement(sites, len(atoms)))
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(two_layer_path, atoms, part)) for part in parts
        ]
        for half in halves:
            half.begin()
            half.evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        _exchange_forward(halves)
        _exchange_reverse(halves)
        for half in halves:
            with pytest.raises(ValueError) as refused:
                half.finish()
            assert str(refused.value) == _DISTRIBUTED_GRADIENT_REFUSAL
            assert not half.evaluator.execution_parameter_gradients_ready

        # The throwing finish abandons the walk and leaves the evaluator
        # usable: an ordinary single-rank walk over the full graph on one
        # half's evaluator still publishes the complete group set.
        evaluator = halves[0].evaluator
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        _run_staged(evaluator, atoms, graph, node_types, None)
        result = evaluator.execution_parameter_gradients()
        assert result["ready"]
        names = {group["name"] for group in result["groups"]}
        assert names == _served_group_names(model_spec)


@pytest.mark.parametrize("layer", ["single_layer", "two_layer"])
@pytest.mark.usefixtures("unpacked_r1")
def test_staged_gradients_match_whole_module(layer, request):
    path = request.getfixturevalue(f"{layer}_path")
    atoms = _water_atoms()
    staged = _staged_gradients(path, atoms)
    if layer == "single_layer":
        # Whole-module's gradient setter refuses models without an R1
        # compact network, so no single-layer whole-module reference
        # exists (pre-existing, whole-module surface). The single-layer
        # staged chain is pinned by the finite difference below, and the
        # refusal itself is pinned here.
        with pytest.raises(ValueError, match="R0, R1, A0, or A1"):
            _whole_module_gradients(path, atoms)
        for name, values in staged.items():
            assert np.all(np.isfinite(values)), name
            assert np.any(values != 0.0), name
        return
    whole = _whole_module_gradients(path, atoms)
    assert set(staged) <= set(whole)
    for name, reference in staged.items():
        np.testing.assert_allclose(
            staged[name],
            whole[name],
            **GRADIENT_TOLERANCE,
            err_msg=f"{layer}/{name}",
        )


@pytest.mark.parametrize(
    "graph",
    [
        pytest.param(_water_atoms, id="cell"),
        pytest.param(_displaced_supercell, id="displaced-supercell"),
    ],
)
@pytest.mark.parametrize("layer", ["single_layer", "two_layer"])
def test_kokkos_replay_matches_the_host_replay(layer, graph, request):
    """The kokkos replay matches the host replay on every served group.

    The host replay is the reference; the kokkos replay folds each
    coefficient cell in fixed-order chunks: a phase writes one partial per
    (chunk, function) and a combine writes the cell's adjoint once, so the
    compact_radial network groups — the ones the folds write — agree with
    the host fold's floating-point order only within contract A (a
    relative 1e-10 and a group-relative absolute floor). The GEMM groups
    are unchanged.
    """

    path = request.getfixturevalue(f"{layer}_path")
    atoms = graph()
    host = _staged_gradients(path, atoms, replay="host")
    kokkos = _staged_gradients(path, atoms, replay="kokkos")
    assert set(kokkos) == set(host)
    for name, reference in host.items():
        np.testing.assert_allclose(
            kokkos[name], reference, **GRADIENT_TOLERANCE, err_msg=f"{layer}/{name}"
        )
    for name in (n for n in host if n.startswith("compact_radial.")):
        np.testing.assert_allclose(
            kokkos[name],
            host[name],
            rtol=1e-10,
            atol=1e-12 * float(np.max(np.abs(host[name]))),
            err_msg=name,
        )
    # The GEMM groups: in kokkos mode dQ (feeding the H0/A0 chain) and the
    # A1 group come from GEMMs in double over double slab copies, so only
    # the summation order differs from the host replay's loops.
    for name in (
        "H0_weights",
        *(n for n in host if n.startswith("A0_weights.")),
        *(n for n in host if n.startswith("A1_weights.")),
    ):
        np.testing.assert_allclose(
            kokkos[name], host[name], rtol=1e-8, atol=1e-14, err_msg=name
        )


def test_kokkos_replay_is_bitwise_repeatable(two_layer_path):
    """Two kokkos replays of one graph publish bitwise-equal groups.

    The chunk fold writes every partial and every coefficient cell in a
    fixed order, so two replays of the same graph differ in no group, bit
    for bit, including the GEMM groups.
    """

    atoms = _displaced_supercell()
    first = _staged_gradients(two_layer_path, atoms, replay="kokkos")
    second = _staged_gradients(two_layer_path, atoms, replay="kokkos")
    assert set(second) == set(first)
    for name, values in first.items():
        np.testing.assert_array_equal(second[name], values, err_msg=name)


def test_kokkos_replay_chunk_lists_follow_a_growing_graph(two_layer_path):
    """A second, larger replay on one evaluator grows the chunk views.

    The chunk lists keep capacity across replays and grow with the compact
    edge stream; a stale extent must never truncate a chunk list. The
    grown replay publishes exactly what a fresh evaluator publishes on the
    larger graph, and its compact_radial groups satisfy contract A against
    the host replay. A third, smaller replay on the same evaluator reads
    only its own extents: it publishes exactly what a fresh evaluator
    publishes on the smaller graph, so retained capacity never leaks into
    a cell that does not fill it.
    """

    calculator = _staged_calculator(two_layer_path)
    try:
        _enable_gradient_replay(calculator, replay="kokkos")
        _gradient_publication(calculator, _water_atoms())
        grown = _gradient_publication(calculator, _displaced_supercell())
        shrunk = _gradient_publication(calculator, _water_atoms())
    finally:
        calculator.evaluator = None
    fresh = _staged_gradients(two_layer_path, _displaced_supercell(), replay="kokkos")
    assert set(grown) == set(fresh)
    for name, values in fresh.items():
        np.testing.assert_array_equal(grown[name], values, err_msg=name)
    fresh_small = _staged_gradients(two_layer_path, _water_atoms(), replay="kokkos")
    assert set(shrunk) == set(fresh_small)
    for name, values in fresh_small.items():
        np.testing.assert_array_equal(shrunk[name], values, err_msg=name)
    host = _staged_gradients(two_layer_path, _displaced_supercell(), replay="host")
    for name in (n for n in host if n.startswith("compact_radial.")):
        np.testing.assert_allclose(
            grown[name],
            host[name],
            rtol=1e-10,
            atol=1e-12 * float(np.max(np.abs(host[name]))),
            err_msg=name,
        )


@pytest.mark.host
def test_kokkos_replay_matches_the_host_replay_in_float64(two_layer_path):
    """The kokkos replay matches the host replay on a float64 walk.

    The staged walk in double removes the FP32 rounding the parity
    tolerance absorbs, so the GEMM groups carry the tight double bound:
    the GEMMs in double and the host replay's loops contract the same
    double operands, and only the summation order differs.
    """

    atoms = _water_atoms()
    host = _gradient_values(
        two_layer_path,
        atoms,
        dtype="float64",
        execution_pipeline="staged",
        replay="host",
    )
    kokkos = _gradient_values(
        two_layer_path,
        atoms,
        dtype="float64",
        execution_pipeline="staged",
        replay="kokkos",
    )
    assert set(kokkos) == set(host)
    for name, reference in host.items():
        np.testing.assert_allclose(
            kokkos[name], reference, **GRADIENT_TOLERANCE, err_msg=name
        )
    for name in (n for n in host if n.startswith("compact_radial.")):
        np.testing.assert_allclose(
            kokkos[name], host[name], rtol=1e-10, atol=0.0, err_msg=name
        )
    for name in (
        "H0_weights",
        *(n for n in host if n.startswith("A0_weights.")),
        *(n for n in host if n.startswith("A1_weights.")),
    ):
        np.testing.assert_allclose(
            kokkos[name], host[name], rtol=1e-8, atol=1e-14, err_msg=name
        )


def test_kokkos_replay_serves_a_cell_the_host_replay_refuses_on_budget(
    two_layer_path,
):
    """The kokkos replay serves a cell the host replay refuses on scratch.

    The host replay mirrors every per-node and per-edge slab to the host,
    so the 11 by 11 by 11 supercell of the 3-atom cell (3,993 atoms)
    exceeds the 256 MiB scratch budget at the admission; the kokkos
    replay keeps the slabs on the execution space and allocates only the
    replay's host workspace, so it publishes every group finite and
    non-zero on the same cell.
    """

    atoms = _water_atoms().repeat((11, 11, 11))
    budget = 256 * 1024 * 1024
    with pytest.raises(ValueError, match="exceeding the configured limit") as refused:
        _gradient_values(
            two_layer_path,
            atoms,
            dtype="float32",
            execution_pipeline="staged",
            replay="host",
            max_bytes=budget,
        )
    # The refusal names the mode whose admission bounds host bytes.
    assert 'set_execution_parameter_gradient_replay("kokkos")' in str(refused.value)
    kokkos = _gradient_values(
        two_layer_path,
        atoms,
        dtype="float32",
        execution_pipeline="staged",
        replay="kokkos",
        max_bytes=budget,
    )
    for name, values in kokkos.items():
        assert np.all(np.isfinite(values)), name
        assert np.any(values != 0.0), name


@pytest.mark.parametrize("layer", ["single_layer", "two_layer"])
def test_kokkos_r0_fold_serves_a_one_cell_graph(layer, request):
    """A graph whose every edge falls in one coefficient cell is folded.

    Two atoms of one species at one distance: every compact edge carries
    the same pair type and R0 interval, so the whole graph is one
    coefficient cell and the per-cell sum is serial over its edges. The
    kernel's adjoints match the host fold's to a relative 1e-10 on every
    group.
    """

    path = request.getfixturevalue(f"{layer}_path")
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]],
        cell=np.eye(3) * 12.0,
        pbc=True,
    )
    host = _staged_gradients(path, atoms, replay="host")
    kokkos = _staged_gradients(path, atoms, replay="kokkos")
    assert set(kokkos) == set(host)
    for name, reference in host.items():
        np.testing.assert_allclose(
            kokkos[name], reference, rtol=1e-10, atol=0.0, err_msg=f"{layer}/{name}"
        )


def test_kokkos_replay_matches_the_host_replay_with_weights(two_layer_path):
    """The kokkos replay matches the host replay under alchemical weights.

    Non-uniform weights are active on the staged route, so both network
    folds multiply by the edge weight: every group carries the parity
    tolerance and the compact_radial groups match to a relative 1e-10.
    """

    atoms = _water_atoms()
    host = _weighted_staged_gradients(two_layer_path, atoms, replay="host")
    kokkos = _weighted_staged_gradients(two_layer_path, atoms, replay="kokkos")
    assert set(kokkos) == set(host)
    for name, reference in host.items():
        np.testing.assert_allclose(
            kokkos[name], reference, **GRADIENT_TOLERANCE, err_msg=name
        )
    for name in (n for n in host if n.startswith("compact_radial.")):
        np.testing.assert_allclose(
            kokkos[name], host[name], rtol=1e-10, atol=0.0, err_msg=name
        )


def _weight_location(model, group_name, flat):
    """The model-JSON path of one published gradient entry.

    Every published group is a flat row-major array in the model JSON:
    the same flat index addresses the gradient entry and the model weight
    it differentiates.
    """

    channels = model["num_channels"]
    if group_name == "H0_weights":
        return ["H0_weights", flat]
    if group_name.startswith("A0_weights."):
        l_value = int(group_name.split(".l")[1])
        species, rest = divmod(flat, channels * channels)
        return ["A0_weights", species, l_value, rest]
    if group_name.startswith("A1_weights."):
        l_value = int(group_name.split(".l")[1])
        return ["A1_weights", l_value, flat]
    # compact_radial.<network>.weights.<layer>: the network weight list is
    # the same row-major (output, input) array the gradient group is.
    _, network, _, layer = group_name.split(".")
    return ["compact_radial", "networks", network, "weights", int(layer), flat]


def _fd_step(group_name, published):
    """The central-difference step for one published gradient entry.

    The H0, A0 and A1 weights are linear factors of the folded tables, so
    their perturbation leaves the spline table upload bit-identical and a
    fixed large step resolves even the smallest entries. The compact
    radial network weights change the tables themselves and the models
    are strongly nonlinear in the hidden layers (measured: up to 2
    percent truncation on the single-layer R0 group at step 5.0, and 20
    percent on a two-layer hidden-layer entry at any step that clears
    the walk's rounding), so those entries step to a fixed energy
    difference and assert at one percent: the walk's FP32 rounding and
    the nonlinearity both sit at that edge, and the parity test carries
    the per-mille claim.
    """

    if group_name.startswith("compact_radial."):
        return min(max(2e-10 / abs(published), 1e-4), 5.0)
    return 5.0


def _fd_resolvable_floor(group_name, values):
    """The smallest entry a weight-space difference can resolve."""

    if group_name.startswith("compact_radial."):
        maximum = float(np.max(values)) if values.size else 0.0
        return max(1e-1 * maximum, 1e-11)
    return 1e-11


def _fd_tolerance(group_name):
    """The finite-difference agreement bound for one group family."""

    if group_name.startswith("compact_radial."):
        return {"rel": 1e-2, "abs": 1e-14}
    return {"rel": 1e-3, "abs": 1e-14}


@pytest.mark.parametrize("layer", ["single_layer", "two_layer"])
def test_staged_gradients_match_a_finite_difference_in_weight_space(
    layer, request, tmp_path
):
    """The staged gradient chains through the table fold, independently.

    A central difference of the staged energy under a perturbed model
    weight checks each group's fold transpose directly: whole-module's
    replay is not involved, so a chain applied in the fold direction
    (instead of its transpose) cannot pass. The H0, A0 and A1 weights
    enter the folded tables linearly, so one large step resolves even
    their smallest published entries. The compact radial network weights
    reshape the pair spline tables the stages evaluate, and the
    single-layer model's energy is strongly nonlinear in them (a step of
    5.0 carries up to 2 percent truncation there, measured), so those
    groups step proportionally to each entry's own gradient and sample
    only entries the difference can resolve; the parity test covers
    every two-layer entry exactly.
    """

    path = request.getfixturevalue(f"{layer}_path")
    model = json.loads(Path(path).read_text())
    atoms = _water_atoms()
    gradients = _staged_gradients(path, atoms)
    # The central difference of a double-accumulated energy resolves the
    # chain only where the published gradient is large enough that the
    # walk's FP32 rounding stays below the family's assertion bound; entries
    # below the resolvable threshold are skipped. Every sample costs two
    # staged walks, so a bounded stride over the magnitude-sorted
    # resolvable entries spreads the samples across each group's
    # magnitude range instead of clustering them on the two largest. The
    # assertion tolerance itself stays fixed.
    per_group_samples = 12
    samples = []
    for group_name in sorted(gradients):
        values = np.abs(gradients[group_name])
        resolvable_entries = np.flatnonzero(
            values >= _fd_resolvable_floor(group_name, values)
        )
        if resolvable_entries.size == 0:
            continue
        order = resolvable_entries[np.argsort(values[resolvable_entries])][::-1]
        stride = -(-order.size // per_group_samples)
        for flat in order[::stride]:
            samples.append((group_name, int(flat)))
    assert len(samples) >= 3, samples
    for group_name, flat in samples:
        location = _weight_location(model, group_name, flat)
        published = gradients[group_name][flat]
        step = _fd_step(group_name, published)
        energies = []
        for direction in (-1.0, 1.0):
            candidate = json.loads(json.dumps(model))
            node = candidate
            for key in location[:-1]:
                node = node[key]
            node[location[-1]] += direction * step
            candidate_path = (
                tmp_path / f"fd-{layer}-{group_name}-{flat}-{direction}.json"
            )
            candidate_path.write_text(json.dumps(candidate))
            energies.append(_staged_energy(candidate_path, atoms))
        finite_difference = (energies[1] - energies[0]) / (2.0 * step)
        assert finite_difference == pytest.approx(
            published,
            **_fd_tolerance(group_name),
        ), f"{layer}/{group_name} flat index {flat}"


def _staged_energy(path, atoms):
    calculator = _staged_calculator(path)
    try:
        calculator.calculate(atoms, properties=["energy"])
        return float(calculator.results["energy"])
    finally:
        calculator.evaluator = None


@pytest.mark.parametrize(
    "replay",
    [
        pytest.param("host", id="replay-host"),
        pytest.param("kokkos", id="replay-kokkos"),
    ],
)
def test_gradient_results_survive_a_later_evaluation(two_layer_path, replay):
    """The published groups are evaluator-owned, not views into the slabs.

    A later evaluation overwrites the walk's adjoint slabs; the captured
    arrays must survive it, the published result must reflect the newest
    evaluation, and re-evaluating the original atoms must reproduce the
    original gradient exactly.
    """

    calculator = _staged_calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        evaluator.set_execution_parameter_gradient_replay(replay)
        evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        first = _result_groups(evaluator)
        captured = {
            name: np.asarray(group["values"]).copy() for name, group in first.items()
        }

        moved = _water_atoms()
        moved.positions[0] += [0.05, 0.0, 0.0]
        calculator.calculate(moved, properties=["energy", "forces"])
        second = {
            name: np.asarray(group["values"])
            for name, group in _result_groups(evaluator).items()
        }
        assert any(
            not np.array_equal(captured[name], second[name]) for name in captured
        ), "different atoms must move the gradients"
        # The published values reflect the newest evaluation; the earlier
        # capture survives untouched beside them.

        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        reproduced = {
            name: np.asarray(group["values"])
            for name, group in _result_groups(evaluator).items()
        }
        for name, values in captured.items():
            np.testing.assert_array_equal(reproduced[name], values, err_msg=name)
    finally:
        calculator.evaluator = None


def test_gradients_refuse_reuse_by_name(two_layer_path):
    """Gradients pin full retention; a pinned reuse request is refused."""

    calculator = _staged_calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        assert evaluator.execution_parameter_gradients_enabled
        with pytest.raises(ValueError, match="parameter gradients"):
            evaluator._set_mh0_state_policy("reuse-adjoints-v1")
        assert evaluator.mh0_state_policy == "full-retention-v1"
    finally:
        calculator.evaluator = None

    pinned = _staged_calculator(two_layer_path)
    try:
        evaluator = pinned.evaluator
        evaluator._set_mh0_state_policy("reuse-adjoints-v1")
        assert evaluator.mh0_state_policy == "reuse-adjoints-v1"
        with pytest.raises(ValueError, match="full-retention-v1"):
            evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        assert not evaluator.execution_parameter_gradients_enabled
    finally:
        pinned.evaluator = None
