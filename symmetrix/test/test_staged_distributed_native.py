"""Single-rank native bookkeeping for the staged distributed graph shape.

Receivers are a subset of the feature nodes: the LAMMPS half-neighbor
distributed shape, evaluated on one rank. Nothing in the stage modules
changes. The tests pin the Python graph binding, the feature-sized force
output, and the ghost-aware row maps of the single-layer staged route.

A partial-receiver run owns only the edges whose receiver is in the set. It
returns the receivers' energies and one force row per feature node, where each
row carries just the terms of the owned edges. Two runs with complementary
receiver sets therefore compose to the full-graph forces, which is how LAMMPS
reverse communication assembles them across ranks.
"""

from __future__ import annotations

import contextlib
import gc
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from foundation_stage_test_utils import _calculator
from symmetrix import symmetrix as native
from symmetrix.neighbor_graph import build_host_neighbor_graph

# 2x2x2 periodic lattice at 4 A spacing in an 8 A cube. Inside the capture
# model's cutoff only the six axial edges of a node are edges, so the even and
# odd parity sublattices are independent sets of the neighbor graph.
_SPACING = 4.0
_RTOL = 1.0e-6
_ATOL = 1.0e-8


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    directory = tmp_path_factory.mktemp("staged-distributed-native")
    return _write_model(directory, "single", _executable_single_layer_model())


# The capture model's readout weights are scaled so the two-layer graph carries
# signal: measured on the eight-atom lattice, max|E| 1.121e-3 eV and max|F|
# 1.408e-2 eV/A, with min|E| 1.986e-5 eV. Both stand well above the absolute
# term of _PARITY, so a wrong H1 exchange cannot hide under it.
_SIGNAL_READOUT_SCALE = 400.0
_SIGNAL_ENERGY = 1.0e-4
_SIGNAL_FORCE = 1.0e-2


def _two_layer_signal_model():
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model()
    model["readout_1_weights"] = [
        _SIGNAL_READOUT_SCALE * (0.5 + 0.5 * ((index * 7) % 5) / 4.0)
        for index in range(128)
    ]
    return model


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp("staged-distributed-two-layer")
    return _write_model(directory, "two", _two_layer_signal_model())


# The capture model's second interaction carries only about 1e-6 of the node
# energy, so a finite ghost-row perturbation moves the owned energies by about
# 1e-12: far below the parity tolerance. Scaling the second-layer path by
# _LIVE_SECOND_LAYER_SCALE -- the R1 radial network (phi1 -> a1 -> m1) and the
# scalar readout weights -- makes it the dominant term. Measured on the
# eight-atom lattice at this constant: max|E| 3373.0 eV, max|F| 4.216e4 eV/A,
# the per-atom energy tolerance max(atol + rtol*|E|) 3.373e-3 eV, the
# owner-exchanged partitions reproduce the full graph exactly, zeroed ghost
# rows move an owned energy by 49.18 eV (1.46e4 x the tolerance) and doubled
# ghost rows by 326.7 eV (9.69e4 x the tolerance).
_LIVE_SECOND_LAYER_SCALE = 3.0e6


def _scaled(value, scale):
    if isinstance(value, list):
        return [_scaled(item, scale) for item in value]
    if isinstance(value, (int, float)):
        return value * scale
    return value


def _live_second_layer_model():
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model()
    model["compact_radial"]["networks"]["R1"]["weights"] = _scaled(
        model["compact_radial"]["networks"]["R1"]["weights"],
        _LIVE_SECOND_LAYER_SCALE,
    )
    model["readout_1_weights"] = [
        _SIGNAL_READOUT_SCALE
        * _LIVE_SECOND_LAYER_SCALE
        * (0.5 + 0.5 * ((index * 7) % 5) / 4.0)
        for index in range(128)
    ]
    return model


@pytest.fixture(scope="module")
def live_two_layer_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp("staged-distributed-live")
    return _write_model(directory, "live", _live_second_layer_model())


def _lattice_sites():
    return list(itertools.product((0, 1), repeat=3))


def _lattice_atoms():
    # A deterministic sub-0.1 A jitter breaks the lattice symmetry, so a row
    # map that swaps two same-species nodes changes the numbers.
    rng = np.random.default_rng(20261208)
    symbols = []
    positions = []
    for a, b, c in _lattice_sites():
        symbols.append("H" if b == 0 else "O")
        positions.append(
            _SPACING * np.array([a, b, c], dtype=float) + rng.uniform(-0.1, 0.1, 3)
        )
    return Atoms(symbols, positions=positions, cell=[2 * _SPACING] * 3, pbc=True)


def _odd_parity_sites():
    return np.asarray(
        [index for index, (a, b, c) in enumerate(_lattice_sites()) if (a ^ b ^ c) == 1],
        dtype=np.int32,
    )


def _complement(receiver_feature_indices, num_atoms):
    chosen = set(np.asarray(receiver_feature_indices).tolist())
    return np.asarray(
        [index for index in range(num_atoms) if index not in chosen], dtype=np.int32
    )


def _node_types(evaluator, atoms):
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    return np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)


def _partial_rows(graph, node_types, receiver_feature_indices):
    """Receiver-major rows of ``graph`` for the given receiver feature order."""

    rows = [
        np.flatnonzero(graph.receivers == feature)
        for feature in np.asarray(receiver_feature_indices, dtype=np.int64)
    ]
    edges = np.concatenate(rows).astype(np.int64)
    return (
        edges,
        np.asarray([len(row) for row in rows], dtype=np.int32),
        graph.sources[edges].astype(np.int32),
        node_types[graph.sources[edges]].astype(np.int32),
    )


def _edge_geometry(atoms, graph, edges):
    vectors = (
        atoms.positions[graph.sources[edges]]
        - atoms.positions[graph.receivers[edges]]
        + graph.shifts[edges] @ atoms.cell
    )
    return vectors.reshape(-1), np.linalg.norm(vectors, axis=1)


def _run_cursor(evaluator, atoms, graph, edges):
    xyz, radii = _edge_geometry(atoms, graph, edges)
    cursor = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
    while not cursor.finished:
        try:
            cursor.step()
        except StopIteration:
            break
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    return cursor.reduce_results(volume)


@contextlib.contextmanager
def _staged_evaluator(model_path):
    calculator = _calculator(model_path)
    try:
        yield calculator.evaluator
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


@contextlib.contextmanager
def _whole_module_evaluator(model_path):
    from symmetrix import Symmetrix

    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )
    try:
        yield calculator.evaluator
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


def _run_staged(evaluator, atoms, graph, node_types, receiver_feature_indices):
    """One staged cursor evaluation over the given receiver set.

    ``None`` selects the full graph. Returns the receivers' node energies in
    receiver order and the forces reshaped to ``(-1, 3)``.
    """

    keyword_arguments = {}
    receiver_types = node_types
    if receiver_feature_indices is None:
        receiver_feature_indices = np.arange(len(atoms), dtype=np.int32)
        edges = np.arange(len(graph.sources), dtype=np.int64)
        num_neigh = graph.num_neigh
        neigh_indices = graph.sources.astype(np.int32)
        neigh_types = graph.neighbor_types(node_types)
    else:
        receiver_feature_indices = np.asarray(receiver_feature_indices, dtype=np.int32)
        edges, num_neigh, neigh_indices, neigh_types = _partial_rows(
            graph, node_types, receiver_feature_indices
        )
        receiver_types = node_types[receiver_feature_indices]
        keyword_arguments = {
            "num_receivers": len(receiver_feature_indices),
            "receiver_feature_indices": receiver_feature_indices,
            "feature_types": node_types,
        }
    evaluator._prepare_factorized_graph(
        len(atoms),
        receiver_types,
        num_neigh,
        neigh_indices,
        neigh_types,
        **keyword_arguments,
    )
    result = _run_cursor(evaluator, atoms, graph, edges)
    return {
        "node_energies": np.asarray(result["node_energies"], dtype=np.float64),
        "forces": np.asarray(result["atom_forces"], dtype=np.float64).reshape(-1, 3),
        "stress": np.asarray(result["stress"], dtype=np.float64),
    }


def _assert_compose_to_full(full, *partials):
    total = np.zeros_like(full["forces"])
    for partial in partials:
        assert partial["forces"].shape == full["forces"].shape
        total += partial["forces"]
    np.testing.assert_allclose(total, full["forces"], rtol=_RTOL, atol=_ATOL)


def test_prepare_factorized_graph_binding_selects_the_partial_overload(
    single_layer_path,
):
    """The keyword form reaches the native partial-receiver graph overload.

    The five positional arguments alone keep the full-graph behaviour. The
    keyword form mirrors ``prepare_factorized_graph(num_receivers,
    num_feature_nodes, receiver_feature_indices, node_types, feature_types,
    num_neigh, neigh_indices, neigh_types)`` with ``num_feature_nodes =
    num_nodes``: an identity partial form is the same native graph as the
    positional call, a true subset is accepted, and a receiver count that
    disagrees with the index array is refused by the argument's name.
    """

    atoms = _lattice_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        sources = graph.sources.astype(np.int32)
        neighbor_types = graph.neighbor_types(node_types)

        positional = evaluator._prepare_factorized_graph(
            len(atoms), node_types, graph.num_neigh, sources, neighbor_types
        )
        same_graph = evaluator._prepare_factorized_graph(
            len(atoms),
            node_types,
            graph.num_neigh,
            sources,
            neighbor_types,
            num_receivers=len(atoms),
            receiver_feature_indices=np.arange(len(atoms), dtype=np.int32),
            feature_types=node_types,
        )
        assert same_graph == positional

        receivers = _odd_parity_sites()
        _, num_neigh, neigh_indices, neigh_types = _partial_rows(
            graph, node_types, receivers
        )
        subset = evaluator._prepare_factorized_graph(
            len(atoms),
            node_types[receivers],
            num_neigh,
            neigh_indices,
            neigh_types,
            num_receivers=len(receivers),
            receiver_feature_indices=receivers,
            feature_types=node_types,
        )
        assert subset > positional

        with pytest.raises(ValueError, match="receiver_feature_indices"):
            evaluator._prepare_factorized_graph(
                len(atoms),
                node_types[receivers],
                num_neigh,
                neigh_indices,
                neigh_types,
                num_receivers=len(receivers),
                receiver_feature_indices=receivers[:-1],
                feature_types=node_types,
            )


def test_staged_forces_extent_is_three_times_feature_count(single_layer_path):
    """A partial-receiver staged run publishes one force row per feature node.

    Run A is the full graph. Run B keeps the odd-parity nodes as receivers;
    the even-parity nodes are ghost sources. B returns the receivers' energies
    and ``3 * N`` force values with a zero net force. B plus its complement C
    reproduces every full-graph force.
    """

    atoms = _lattice_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        assert graph.num_neigh.tolist() == [6] * len(atoms)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
        assert full["forces"].shape == (len(atoms), 3)

        receivers = _odd_parity_sites()
        partial = _run_staged(evaluator, atoms, graph, node_types, receivers)
        assert partial["forces"].shape == (len(atoms), 3)
        assert partial["node_energies"].shape == (len(receivers),)
        np.testing.assert_allclose(
            partial["node_energies"],
            full["node_energies"][receivers],
            rtol=_RTOL,
            atol=_ATOL,
        )
        assert np.abs(partial["forces"].sum(axis=0)).max() < 1.0e-6

        complement = _run_staged(
            evaluator,
            atoms,
            graph,
            node_types,
            _complement(receivers, len(atoms)),
        )
        _assert_compose_to_full(full, partial, complement)


def test_single_layer_staged_ghost_source_counted_once(single_layer_path):
    """A ghost listed by three receivers lands in the force sum exactly once.

    Sites 0 and 7 are the ghosts: each is a source in three receiver rows,
    twice per row, and the two share no edge. Their rows carry only those
    source terms; the complementary run (the two corners as receivers) adds
    the own-row terms. A dropped or doubled edge would miss by that edge's
    force, far above the tolerance.
    """

    atoms = _lattice_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
        ghosts = np.asarray([0, 7], dtype=np.int32)
        receivers = _complement(ghosts, len(atoms))
        rows_per_ghost = [
            len(set(graph.receivers[graph.sources == ghost].tolist()))
            for ghost in ghosts
        ]
        assert rows_per_ghost == [3, 3]

        partial = _run_staged(evaluator, atoms, graph, node_types, receivers)
        assert partial["forces"].shape == (len(atoms), 3)
        np.testing.assert_allclose(
            partial["node_energies"],
            full["node_energies"][receivers],
            rtol=_RTOL,
            atol=_ATOL,
        )
        assert np.abs(partial["forces"].sum(axis=0)).max() < 1.0e-6
        complement = _run_staged(evaluator, atoms, graph, node_types, ghosts)
        _assert_compose_to_full(full, partial, complement)


def test_single_layer_staged_receiver_permutation_with_ghosts(single_layer_path):
    """Row maps follow ``receiver_feature_indices``, not atom order."""

    atoms = _lattice_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
        # Unsorted receiver order whose type sequence (O, H, H, O) differs
        # from the feature order (H, H, O, O, H, H, O, O).
        receivers = np.asarray([7, 1, 4, 2], dtype=np.int32)
        assert node_types.tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
        complement = np.asarray([5, 0, 6, 3], dtype=np.int32)

        partial = _run_staged(evaluator, atoms, graph, node_types, receivers)
        np.testing.assert_allclose(
            partial["node_energies"],
            full["node_energies"][receivers],
            rtol=_RTOL,
            atol=_ATOL,
        )
        _assert_compose_to_full(
            full,
            partial,
            _run_staged(evaluator, atoms, graph, node_types, complement),
        )


def test_staged_workspace_bytes_grow_only_by_the_inverse_row_map(single_layer_path):
    """The staged estimates and the receivers' results ignore ghosts.

    Four bonded receivers are evaluated alone and with 4 and 16 isolated ghost
    atoms under pinned full retention, the policy a ghost-feature graph
    resolves to. Ghosts own no edge and no slab, so every receiver keeps its
    full-graph energy and force, the logical estimates are keyed on the
    receivers, and each estimate grows only by the feature-indexed inverse row
    map: four bytes per ghost.
    """

    with _staged_evaluator(single_layer_path) as evaluator:
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        energies = []
        forces = []
        reports = []
        for ghost_count in (0, 4, 16):
            atoms = _isolated_cluster_atoms(ghost_count)
            graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
            node_types = _node_types(evaluator, atoms)
            assert graph.num_neigh[4:].tolist() == [0] * ghost_count
            result = _run_staged(
                evaluator, atoms, graph, node_types, np.arange(4, dtype=np.int32)
            )
            energies.append(result["node_energies"])
            forces.append(result["forces"][:4])
            reports.append(dict(evaluator.foundation_pipeline_report))
        assert {report["logical_nodes"] for report in reports} == {"4"}
        for other, ghosts in ((1, 4), (2, 16)):
            for key in ("workspace_bytes", "logical_workspace_bytes"):
                assert int(reports[other][key]) - int(reports[0][key]) == 4 * ghosts
            np.testing.assert_allclose(
                energies[other], energies[0], rtol=_RTOL, atol=_ATOL
            )
            np.testing.assert_allclose(forces[other], forces[0], rtol=_RTOL, atol=_ATOL)
        assert np.abs(forces[0]).max() > 1.0e-3


def _isolated_cluster_atoms(ghost_count):
    """Four bonded receivers and ``ghost_count`` isolated far ghost atoms."""

    symbols = ["O", "H", "H", "H"]
    positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.05, 0.0],
        [-0.35, 0.94, 0.0],
        [0.1, 0.05, 0.97],
    ]
    for ghost in range(ghost_count):
        symbols.append("H" if ghost % 2 else "O")
        positions.append([24.0 + 6.0 * (ghost % 4), 24.0 + 6.0 * (ghost // 4), 24.0])
    return Atoms(symbols, positions=positions, cell=[60.0] * 3, pbc=True)


def _half_graph(graph, node_types, sites):
    """One rank's arrays in the staged distributed local numbering.

    ``sites`` are the owned receivers in order and every other atom follows as
    a ghost feature. The prepared graph expands both to receiver rows, so the
    owned features carry the identity receiver map and a ghost is addressed by
    its pipeline row, exactly like an owned row.
    """

    sites = np.asarray(sites, dtype=np.int32)
    ghosts = _complement(sites, len(node_types))
    local = np.concatenate([sites, ghosts])
    local_id = np.empty(len(local), dtype=np.int32)
    local_id[local] = np.arange(len(local), dtype=np.int32)
    edges, num_neigh, sources, neigh_types = _partial_rows(graph, node_types, sites)
    return {
        "sites": sites,
        "ghosts": ghosts,
        "local": local,
        "local_id": local_id,
        "edges": edges,
        "node_types": node_types[sites],
        "num_neigh": num_neigh,
        "neigh_indices": local_id[sources].astype(np.int32),
        "neigh_types": neigh_types,
        "feature_types": node_types[local],
    }


def _prepare_half(evaluator, half):
    evaluator._prepare_factorized_graph(
        len(half["local"]),
        half["node_types"],
        half["num_neigh"],
        half["neigh_indices"],
        half["neigh_types"],
        num_receivers=len(half["sites"]),
        receiver_feature_indices=np.arange(len(half["sites"]), dtype=np.int32),
        feature_types=half["feature_types"],
    )
    return half


def _run_cursor_on(evaluator, atoms, graph, half):
    """The ordinary single cursor over one rank's graph."""

    xyz, radii = _edge_geometry(atoms, graph, half["edges"])
    cursor = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
    while not cursor.finished:
        cursor.step()


def test_two_layer_ghost_graph_refuses_the_single_cursor_walk(two_layer_path):
    """The ordinary cursor names the distributed entries instead of evaluating."""

    atoms = _lattice_atoms()
    with _staged_evaluator(two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        half = _prepare_half(
            evaluator, _half_graph(graph, node_types, _odd_parity_sites())
        )
        with pytest.raises(ValueError, match="requires the distributed entries"):
            _run_cursor_on(evaluator, atoms, graph, half)


def test_two_layer_ghost_graph_refuses_a_non_identity_receiver_map_by_name(
    two_layer_path,
):
    """Receivers must be the first feature ids; any other map is refused."""

    atoms = _lattice_atoms()
    with _staged_evaluator(two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        with pytest.raises(
            ValueError, match="requires identity receiver feature indices"
        ):
            _run_staged(evaluator, atoms, graph, node_types, _odd_parity_sites())


def test_two_layer_ghost_graph_refuses_adjoint_reuse_by_name(two_layer_path):
    """A pinned ``reuse-adjoints-v1`` has no alias for a feature-sized adjoint."""

    atoms = _lattice_atoms()
    with _staged_evaluator(two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        evaluator._set_mh0_state_policy("reuse-adjoints-v1", pin=True)
        with pytest.raises(ValueError, match="reuse-adjoints-v1"):
            _prepare_half(
                evaluator, _half_graph(graph, node_types, _odd_parity_sites())
            )
        assert evaluator.foundation_pipeline_report["distributed_shape"] == "none"


def test_staged_refuses_feature_count_below_receivers_by_name(single_layer_path):
    """Fewer feature nodes than receivers is refused naming num_receivers."""

    atoms = _lattice_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        receivers = _odd_parity_sites()
        _, num_neigh, neigh_indices, neigh_types = _partial_rows(
            graph, node_types, receivers
        )
        with pytest.raises(ValueError, match="num_receivers"):
            evaluator._prepare_factorized_graph(
                len(receivers) - 1,
                node_types[receivers],
                num_neigh,
                neigh_indices,
                neigh_types,
                num_receivers=len(receivers),
                receiver_feature_indices=receivers,
                feature_types=node_types[: len(receivers) - 1],
            )


def test_staged_report_publishes_the_distributed_shape(single_layer_path):
    """The report names a ghost-feature graph and says ``none`` otherwise."""

    atoms = _lattice_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        _run_staged(evaluator, atoms, graph, node_types, None)
        assert evaluator.foundation_pipeline_report["distributed_shape"] == "none"
        _run_staged(evaluator, atoms, graph, node_types, _odd_parity_sites())
        report = evaluator.foundation_pipeline_report
        assert report["distributed_shape"] == "single_layer_ghost_features"


def test_single_rank_default_path_is_unchanged(single_layer_path):
    """A full-graph calculator run is no distributed shape and stays a peer."""

    from symmetrix import Symmetrix
    from test_execution_pipeline_switch import _assert_staged_results_match

    atoms = _isolated_cluster_atoms(0)
    properties = ["energy", "energies", "forces", "stress"]
    native_calculator = Symmetrix(str(single_layer_path), dtype="float32")
    staged = Symmetrix(
        str(single_layer_path), dtype="float32", execution_pipeline="staged"
    )
    try:
        native_calculator.calculate(atoms, properties=properties)
        staged.calculate(atoms, properties=properties)
        _assert_staged_results_match(native_calculator, staged, properties)
        report = staged.evaluator.foundation_pipeline_report
        assert report["distributed_shape"] == "none"
    finally:
        native_calculator.evaluator = None
        staged.evaluator = None


def _zbl_dimer_atoms():
    """Two H-O dimers bonded at 0.98 A, inside the model's 2.0 A ZBL cutoff."""

    return Atoms(
        symbols=["H", "O", "H", "O"],
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.98],
            [7.0, 0.0, 0.0],
            [7.0, 0.0, 0.98],
        ],
        cell=[60.0] * 3,
        pbc=True,
    )


def test_single_layer_staged_zbl_types_a_ghost_by_its_feature_index(single_layer_path):
    """The ZBL stage types a ghost source by its feature index.

    The lone receiver keeps one edge whose source is an O ghost closer than
    the ZBL pair cutoff. The partial graph is the first graph its evaluator
    prepares, so no earlier full-graph prepare can leave the ghost's type
    behind the receiver-sized type view for the kernel to read by accident.
    """

    atoms = _zbl_dimer_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        # Species 0 is H: a zero read past the receiver view would type the
        # O ghost as H.
        assert node_types.tolist() == [0, 1, 0, 1]
        assert graph.num_neigh.tolist() == [1, 1, 1, 1]
        full = _run_staged(evaluator, atoms, graph, node_types, None)
    with _staged_evaluator(single_layer_path) as evaluator:
        partial = _run_staged(
            evaluator, atoms, graph, node_types, np.array([0], dtype=np.int32)
        )
    np.testing.assert_allclose(
        partial["node_energies"], full["node_energies"][:1], rtol=_RTOL, atol=_ATOL
    )
    with _staged_evaluator(single_layer_path) as evaluator:
        complement = _run_staged(
            evaluator, atoms, graph, node_types, np.array([1, 2, 3], dtype=np.int32)
        )
    _assert_compose_to_full(full, partial, complement)


def test_staged_ghost_feature_graph_refuses_adjoint_reuse_by_name(single_layer_path):
    """A pinned ``reuse-adjoints-v1`` is refused by name on a ghost-feature graph.

    The refusal holds whether the pin precedes the prepared graph or follows
    it, while the full-graph route keeps both policies with equal results.
    """

    atoms = _lattice_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        evaluator._set_mh0_state_policy("reuse-adjoints-v1", pin=True)
        with pytest.raises(ValueError, match="reuse-adjoints-v1"):
            _run_staged(evaluator, atoms, graph, node_types, _odd_parity_sites())
        # The refused graph leaves the prepared full graph in place.
        assert evaluator.foundation_pipeline_report["distributed_shape"] == "none"
        reuse = _run_staged(evaluator, atoms, graph, node_types, None)
        assert (
            evaluator.foundation_pipeline_report["state_policy"] == "reuse-adjoints-v1"
        )
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        retained = _run_staged(evaluator, atoms, graph, node_types, None)
        assert (
            evaluator.foundation_pipeline_report["state_policy"] == "full-retention-v1"
        )
        np.testing.assert_allclose(
            retained["node_energies"], reuse["node_energies"], rtol=_RTOL, atol=_ATOL
        )
        np.testing.assert_allclose(
            retained["forces"], reuse["forces"], rtol=_RTOL, atol=_ATOL
        )
    with _staged_evaluator(single_layer_path) as evaluator:
        _run_staged(evaluator, atoms, graph, node_types, _odd_parity_sites())
        with pytest.raises(ValueError, match="reuse-adjoints-v1"):
            evaluator._set_mh0_state_policy("reuse-adjoints-v1", pin=True)
        assert (
            evaluator.foundation_pipeline_report["state_policy"] == "full-retention-v1"
        )


def test_staged_ghost_feature_graph_defaults_to_full_retention(single_layer_path):
    """The unpinned staged default resolves to full retention with ghost features."""

    atoms = _lattice_atoms()
    receivers = _odd_parity_sites()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
        assert (
            evaluator.foundation_pipeline_report["state_policy"] == "reuse-adjoints-v1"
        )
        partial = _run_staged(evaluator, atoms, graph, node_types, receivers)
        assert (
            evaluator.foundation_pipeline_report["state_policy"] == "full-retention-v1"
        )
        np.testing.assert_allclose(
            partial["node_energies"],
            full["node_energies"][receivers],
            rtol=_RTOL,
            atol=_ATOL,
        )
        _run_staged(evaluator, atoms, graph, node_types, None)
        assert (
            evaluator.foundation_pipeline_report["state_policy"] == "reuse-adjoints-v1"
        )


def test_weighted_staged_zbl_has_no_ghost_feature_source_to_type(
    single_layer_path, two_layer_path
):
    """Weights and ghost feature nodes cannot meet on the staged route.

    The weighted ZBL sibling types its source through the receiver-sized node
    view, which is sound only where every source is a receiver. That is the
    whole admitted domain: the single-layer family (the only staged family
    with owned ghost features) refuses alchemical weights by name, and a
    two-layer ghost-feature graph expands its features into receiver rows, so
    the alchemical coefficients refuse it by name too. Both refusals are
    pinned here, so lifting either one without typing the weighted sibling by
    feature index fails this test first.
    """

    atoms = _zbl_dimer_atoms()
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        receivers = np.array([0], dtype=np.int32)
        edges, num_neigh, neigh_indices, neigh_types = _partial_rows(
            graph, node_types, receivers
        )
        evaluator._prepare_factorized_graph(
            len(atoms),
            node_types[receivers],
            num_neigh,
            neigh_indices,
            neigh_types,
            num_receivers=len(receivers),
            receiver_feature_indices=receivers,
            feature_types=node_types,
        )
        with pytest.raises(
            ValueError,
            match="standard compact two-interaction MACE or MACEField model",
        ):
            evaluator._set_alchemical_weights(
                evaluator.factorized_graph_generation,
                np.ones(len(receivers)),
                np.ones(len(edges)),
            )

    with _staged_evaluator(two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        receivers = np.array([0], dtype=np.int32)
        edges, num_neigh, neigh_indices, neigh_types = _partial_rows(
            graph, node_types, receivers
        )
        evaluator._prepare_factorized_graph(
            len(atoms),
            node_types[receivers],
            num_neigh,
            neigh_indices,
            neigh_types,
            num_receivers=len(receivers),
            receiver_feature_indices=receivers,
            feature_types=node_types,
        )
        with pytest.raises(ValueError, match="distributed prepared graphs"):
            evaluator._set_alchemical_weights(
                evaluator.factorized_graph_generation,
                np.ones(len(receivers)),
                np.ones(len(edges)),
            )


class _Rank:
    """One rank's evaluator over the native distributed entries."""

    def __init__(self, evaluator, atoms, graph, node_types, half):
        self.evaluator = evaluator
        self.graph = graph
        self.node_types = node_types
        self.sites = half["sites"]
        self.half = half
        # Local id -> atom index: receivers first, then the ghosts.
        self.atoms = half["local"]
        self.edge_count = len(half["edges"])
        self.xyz, self.radii = _edge_geometry(atoms, graph, half["edges"])

    def local_id(self, atom):
        """The local feature id of an atom: its index in ``atoms``."""

        return int(np.flatnonzero(self.atoms == atom)[0])

    def rows(self):
        """The pipeline row of every local feature."""

        rows = native.foundation_pipeline_node_to_row_for_testing(self.evaluator)
        return np.asarray(rows)

    def h1(self):
        return native.foundation_pipeline_h1_view_for_testing(self.evaluator)

    def h1_adj(self):
        return native.foundation_pipeline_h1_adj_view_for_testing(self.evaluator)

    def begin(self, execution_graph_generation=0, xyz=None, radii=None):
        native.begin_foundation_distributed_evaluation_for_testing(
            self.evaluator,
            self.xyz if xyz is None else xyz,
            self.radii if radii is None else radii,
            execution_graph_generation,
        )

    def continue_(self, communicated):
        native.continue_foundation_distributed_evaluation_for_testing(
            self.evaluator, communicated
        )

    def finish(self, volume=0.0):
        return native.finish_foundation_distributed_evaluation_for_testing(
            self.evaluator, volume
        )

    def begin_tiled(self, tile_rows, volume):
        native.begin_tiled_foundation_pipeline_evaluation_for_testing(
            self.evaluator, self.xyz, self.radii, tile_rows, volume
        )

    def continue_tiled(self, communicated):
        native.continue_tiled_foundation_pipeline_evaluation_for_testing(
            self.evaluator, communicated
        )

    def finish_tiled(self):
        return native.finish_tiled_foundation_pipeline_evaluation_for_testing(
            self.evaluator
        )


@contextlib.contextmanager
def _rank(model_path, atoms, sites, *, stage_variants=None):
    """One rank on its own evaluator: ``sites`` are its owned receivers."""

    calculator = _calculator(model_path, stage_variants=stage_variants)
    try:
        evaluator = calculator.evaluator
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        half = _prepare_half(evaluator, _half_graph(graph, node_types, sites))
        yield _Rank(evaluator, atoms, graph, node_types, half)
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


def test_staged_distributed_phase_guards_refuse_by_name(two_layer_path):
    """Each phase demands the previous one; nothing runs twice or on a new graph."""

    atoms = _lattice_atoms()
    with _rank(two_layer_path, atoms, _odd_parity_sites()) as rank:
        evaluator = rank.evaluator
        assert (
            evaluator.foundation_pipeline_report["state_policy"] == "full-retention-v1"
        )
        wrong_shape = np.zeros((1, 1, 1), dtype=np.float32)
        # State errors are RuntimeError and argument errors ValueError, as in
        # the whole-module protocol.
        with pytest.raises(
            RuntimeError,
            match="Staged distributed middle phase requires a completed prefix",
        ):
            rank.continue_(wrong_shape)
        with pytest.raises(
            RuntimeError,
            match="Staged distributed suffix phase requires a completed middle",
        ):
            rank.finish()
        with pytest.raises(ValueError, match="received a stale graph token"):
            rank.begin(
                execution_graph_generation=(evaluator.factorized_graph_generation + 1)
            )

        rank.begin()
        h1 = rank.h1()
        assert h1.shape[0] == len(rank.atoms)
        assert rank.h1_adj().shape == h1.shape
        # Every local feature, owned or ghost, owns exactly one row.
        rows = rank.rows()
        assert sorted(rows.tolist()) == list(range(len(rank.atoms)))
        with pytest.raises(
            RuntimeError, match="A staged distributed evaluation is already active"
        ):
            rank.begin()
        with pytest.raises(
            RuntimeError, match="A staged distributed evaluation is already active"
        ):
            _prepare_half(
                evaluator, _half_graph(rank.graph, rank.node_types, rank.sites)
            )
        with pytest.raises(
            RuntimeError, match="suffix phase requires a completed middle"
        ):
            rank.finish()
        with pytest.raises(
            ValueError,
            match="Communicated H1 does not match the staged distributed graph",
        ):
            rank.continue_(wrong_shape)
        zeros = np.zeros(h1.shape, dtype=np.float32)
        rank.continue_(zeros)
        with pytest.raises(
            RuntimeError, match="middle phase requires a completed prefix"
        ):
            rank.continue_(zeros)
        rank.finish()
        # Idle again: the same prepared graph runs a second evaluation.
        rank.begin()
        rank.continue_(zeros)
        rank.finish()


def test_failed_begin_keeps_the_single_cursor_refusal_armed(two_layer_path):
    """A throwing begin leaves the single-cursor refusal armed.

    ``begin`` arms the guard that lets it build its own cursor over a
    two-layer ghost-feature graph. The guard is cleared on the success path
    only, so a begin that throws inside the cursor construction must clear it
    through the reset too; otherwise the ordinary single-cursor walk evaluates
    the ghost graph without the exchange and silently returns wrong energies
    and forces. A coordinate buffer one element too long reaches the cursor's
    extent check, after the guard is armed, and throws.
    """

    atoms = _lattice_atoms()
    with _rank(two_layer_path, atoms, _odd_parity_sites()) as rank:
        bad_xyz = np.append(np.asarray(rank.xyz, dtype=np.float64), 0.0)
        with pytest.raises(
            ValueError, match="coordinate extents do not match its graph"
        ):
            rank.begin(xyz=bad_xyz)
        with pytest.raises(ValueError, match="requires the distributed entries"):
            _run_cursor_on(rank.evaluator, atoms, rank.graph, rank.half)


def test_two_layer_distributed_refuses_alchemical_weights_by_name(two_layer_path):
    """Alchemical coefficients refuse an expanded distributed prepared graph.

    The distributed entries expand every local feature into a receiver row, so
    the feature count no longer records the ghost split; the owned-receiver
    count does. The dedicated alchemical refusal must fire on that shape
    instead of passing as a full graph.
    """

    atoms = _lattice_atoms()
    with _rank(two_layer_path, atoms, _odd_parity_sites()) as rank:
        evaluator = rank.evaluator
        nodes = np.ones(len(rank.atoms))
        edges = np.ones(rank.edge_count)
        with pytest.raises(ValueError, match="distributed prepared graphs"):
            evaluator._set_alchemical_weights(
                evaluator.factorized_graph_generation, nodes, edges
            )


def test_two_layer_distributed_begin_refuses_the_deterministic_variants_by_name(
    two_layer_path,
):
    """The deterministic reverse variants refuse a multi-rank staged walk.

    The begin is the multi-rank walk's entry: the pair style routes one
    rank to the single-cursor path, so a begin whose loaded bundle carries
    a deterministic reverse variant (the ``execution_deterministic``
    switch's selection) is a walk with more than one rank. The decision
    is the same artifact-id expression the finalize transition and the
    ordered stress fold read, so the refusal fires before any cursor is
    built and names the switch.
    """

    atoms = _lattice_atoms()
    with _rank(
        two_layer_path,
        atoms,
        _odd_parity_sites(),
        stage_variants={"r0_reverse": "deterministic", "r1_reverse": "deterministic"},
    ) as rank:
        with pytest.raises(ValueError, match="execution_deterministic"):
            rank.begin()


def test_execution_plan_candidate_is_feature_keyed_on_a_distributed_graph(
    two_layer_path,
):
    """The staged plan row quotes the workspace the distributed graph allocates.

    A ghost-feature graph plans four owned receivers over eight feature nodes.
    The prepared graph expands every feature to a receiver row, so the
    per-node slabs grow by the ghost fraction and the staged
    ``foundation-pipeline-v2-active-csr`` candidate must quote the same
    workspace the evaluator allocates.
    """

    atoms = _lattice_atoms()
    calculator = _calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        half = _prepare_half(
            evaluator, _half_graph(graph, node_types, _odd_parity_sites())
        )
        rank = _Rank(evaluator, atoms, graph, node_types, half)
        rank.begin()
        report = dict(evaluator.foundation_pipeline_report)
        assert report["distributed_shape"] == "two_layer_ghost_features"
        staged = [
            candidate
            for candidate in evaluator.execution_plan_report["candidates"]
            if candidate["id"] == "foundation-pipeline-v2-active-csr"
        ]
        assert len(staged) == 1
        assert int(staged[0]["estimated_bytes"]) == (
            int(report["workspace_bytes"]) + int(report["fixed_table_bytes"])
        )
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


def test_execution_plan_candidate_quotes_walk_bytes_with_memory_query(
    two_layer_path,
):
    """The staged candidate quotes the walk's allocation on the queried path.

    A device backend answers the memory query and the legacy route then
    admits repeated-run high-water headroom into its planned counts. The
    staged pipeline stages the active graph exactly, so its candidate must
    quote the workspace the evaluator allocates on that path too, not the
    headroom counts. The testing override answers the query on any backend,
    so the device-only arm of the contract runs on the host as well.
    """

    atoms = _lattice_atoms()
    calculator = _calculator(two_layer_path)
    try:
        evaluator = calculator.evaluator
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        device_bytes = 32 * 1024**3
        evaluator._set_low_memory_device_memory_info_for_testing(
            device_bytes, device_bytes
        )
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        half = _prepare_half(
            evaluator, _half_graph(graph, node_types, _odd_parity_sites())
        )
        rank = _Rank(evaluator, atoms, graph, node_types, half)
        rank.begin()
        report = dict(evaluator.foundation_pipeline_report)
        assert report["distributed_shape"] == "two_layer_ghost_features"
        staged = [
            candidate
            for candidate in evaluator.execution_plan_report["candidates"]
            if candidate["id"] == "foundation-pipeline-v2-active-csr"
        ]
        assert len(staged) == 1
        assert int(staged[0]["estimated_bytes"]) == (
            int(report["workspace_bytes"]) + int(report["fixed_table_bytes"])
        )
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


# The parity tolerance of the two-layer exchange is the one the single-layer
# tests use.
_PARITY = {"rtol": _RTOL, "atol": _ATOL}


def _owner(halves, atom):
    """The rank that receives ``atom``."""

    for half in halves:
        if atom in half.sites:
            return half
    raise AssertionError(f"no rank receives atom {atom}")


def _forward_buffers(halves):
    """Each rank's communicated ``h1``: every feature row from its owner.

    The owned rows of each buffer are NaN: a rank's own rows must come from its
    own prefix, so a middle phase that overwrote them from the buffer would
    turn every result into NaN.
    """

    buffers = []
    for half in halves:
        communicated = np.full(half.h1().shape, np.nan, dtype=np.float32)
        for owner in halves:
            if owner is half:
                continue
            owner_h1, owner_rows = owner.h1(), owner.rows()
            for atom in owner.sites:
                local = owner.local_id(atom)
                communicated[half.local_id(atom)] = owner_h1[owner_rows[local]]
        buffers.append(communicated)
    return buffers


def _exchange_forward(halves):
    for half, communicated in zip(halves, _forward_buffers(halves)):
        half.continue_(communicated)


def _exchange_reverse(halves):
    """Every ghost row of ``h1_adj`` is added into its owner's row."""

    for half in halves:
        rows = half.rows()
        for atom in half.atoms[len(half.sites) :]:
            owner = _owner(halves, atom)
            values = native.pack_foundation_h1_adj_for_testing(
                half.evaluator, rows[half.local_id(atom)]
            )
            native.add_foundation_h1_adj_for_testing(
                owner.evaluator, owner.rows()[owner.local_id(atom)], values
            )


def _assert_distributed(halves, results, full):
    """Receivers' energies equal the full graph and the forces compose."""

    total = np.zeros_like(full["forces"])
    for half, result in zip(halves, results):
        # The prepared graph makes every local feature a receiver row; a
        # ghost's energy is computed and discarded, so only the owned rows
        # (the leading local ids) are compared.
        owned = result["node_energies"][: len(half.sites)]
        np.testing.assert_allclose(owned, full["node_energies"][half.sites], **_PARITY)
        forces = result["atom_forces"].reshape(-1, 3)
        assert forces.shape == (len(half.atoms), 3)
        # Each edge leaves its force on the receiver row and its opposite on
        # the source row, so one rank's rows sum to zero.
        assert np.abs(forces.sum(axis=0)).max() < 1.0e-6
        total[half.atoms] += forces
    np.testing.assert_allclose(total, full["forces"], **_PARITY)


def test_two_layer_distributed_ghost_rows_reach_the_owned_result(two_layer_path):
    """The exchanged ghost rows are the rows the R1 stages read.

    With the owner-exchanged buffers both partitions reproduce the full graph.
    A single NaN in one rank's communicated ghost row then nulls some of that
    rank's owned energies: the R1 stages read the slab row the exchange wrote.
    That is the property the inert exchange lacked -- before the angular-layout
    row addressing the communicated rows landed in slab memory no stage read,
    so all three buffers (owner-exchanged, zeroed, doubled) produced the same
    finite numbers.

    The capture model's R1->M1 leg carries only about 1e-6 of the node energy,
    so a *finite* ghost-row perturbation moves the owned energies by about
    1e-12, below the parity tolerance; the NaN probe is the sharp version of
    the same dependence.
    """

    atoms = _lattice_atoms()
    with _staged_evaluator(two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
    assert np.abs(full["node_energies"]).max() >= _SIGNAL_ENERGY
    assert np.abs(full["forces"]).max() >= _SIGNAL_FORCE
    sites = _odd_parity_sites()
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(two_layer_path, atoms, part))
            for part in (sites, _complement(sites, len(atoms)))
        ]
        for half in halves:
            half.begin()
        _exchange_forward(halves)
        _exchange_reverse(halves)
        results = [half.finish() for half in halves]
    _assert_distributed(halves, results, full)
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(two_layer_path, atoms, part))
            for part in (sites, _complement(sites, len(atoms)))
        ]
        for half in halves:
            half.begin()
        buffers = _forward_buffers(halves)
        first_ghost = halves[0].local_id(halves[0].atoms[len(halves[0].sites)])
        buffers[0][first_ghost] = np.nan
        for half, communicated in zip(halves, buffers):
            half.continue_(communicated)
        poisoned, other = (half.finish() for half in halves)
    owned_energies = poisoned["node_energies"][: len(halves[0].sites)]
    # A ghost is a source of three owned receivers, so some owned energies
    # turn NaN while the unaffected ones stay finite.
    assert not np.isfinite(owned_energies).all()
    assert np.isfinite(owned_energies).any()
    assert np.isfinite(other["node_energies"]).all()


def _distributed_energies(model_path, atoms, sites, mode):
    """Owned node energies of both partitions in one communicated-H1 mode."""

    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(model_path, atoms, part))
            for part in (sites, _complement(sites, len(atoms)))
        ]
        for half in halves:
            half.begin()
        buffers = _forward_buffers(halves)
        if mode == "zero":
            buffers = [np.zeros_like(buffer) for buffer in buffers]
        elif mode == "double":
            buffers = [2.0 * buffer for buffer in buffers]
        elif mode != "exchange":  # pragma: no cover - a typo in a test constant
            raise AssertionError(f"unknown mode {mode}")
        for half, communicated in zip(halves, buffers):
            half.continue_(communicated)
        _exchange_reverse(halves)
        results = [half.finish() for half in halves]
    return [
        np.asarray(result["node_energies"][: len(half.sites)], dtype=np.float64)
        for half, result in zip(halves, results)
    ]


def test_two_layer_distributed_exchange_changes_owned_results_by_a_live_second_layer(
    live_two_layer_path,
):
    """The ghost exchange changes an owned energy on a live second layer.

    The capture model's second interaction is numerically dead (about 1e-6 of
    the node energy), so the ghost rows cannot move a result above the
    tolerance there. The ``live_two_layer_path`` fixture scales the R1 radial
    network and the scalar readout by ``_LIVE_SECOND_LAYER_SCALE``: the
    owner-exchanged partitions still reproduce the full graph, while zeroed
    ghost rows move an owned energy by 49.18 eV (1.46e4 x the tolerance) and
    doubled ghost rows by 326.7 eV (9.69e4 x the tolerance). Disabling the
    exchange (feeding each rank the slab's own pre-exchange ghost rows) moves
    an owned energy by 48.00 eV (1.42e4 x the tolerance), so the assertion is
    RED without it. This is the magnitude evidence the inert exchange lacked.
    """

    atoms = _lattice_atoms()
    sites = _odd_parity_sites()
    complement = _complement(sites, len(atoms))
    with _staged_evaluator(live_two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
    assert np.abs(full["node_energies"]).max() >= _SIGNAL_ENERGY
    assert np.abs(full["forces"]).max() >= _SIGNAL_FORCE
    expected = [full["node_energies"][sites], full["node_energies"][complement]]
    tolerance = max(
        float(np.max(_ATOL + _RTOL * np.abs(energies))) for energies in expected
    )
    for got, want in zip(
        _distributed_energies(live_two_layer_path, atoms, sites, "exchange"),
        expected,
    ):
        np.testing.assert_allclose(got, want, **_PARITY)
    for mode in ("zero", "double"):
        gaps = [
            float(np.abs(got - want).max())
            for got, want in zip(
                _distributed_energies(live_two_layer_path, atoms, sites, mode),
                expected,
            )
        ]
        assert max(gaps) > 1.0e3 * tolerance, (mode, gaps, tolerance)


def test_two_layer_distributed_reproduces_the_full_graph(two_layer_path):
    """Two ranks that exchange H1 reproduce the full graph.

    Each rank receives one parity sublattice and holds the other as ghost
    features. Between the prefix and the middle phase every feature row of
    ``h1`` is taken from its owner; between the middle and the suffix phase
    every ghost row of ``h1_adj`` is added into its owner's row. The
    receivers' energies equal the full-graph ones and the two force sets sum
    to the full-graph forces.
    """

    atoms = _lattice_atoms()
    with _staged_evaluator(two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
        # The composition law is vacuous unless the forces stand well above
        # the absolute term of the tolerance.
        assert np.abs(full["forces"]).max() > 1.0e3 * _ATOL
    sites = _odd_parity_sites()
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(two_layer_path, atoms, part))
            for part in (sites, _complement(sites, len(atoms)))
        ]
        for half in halves:
            half.begin()
        _exchange_forward(halves)
        _exchange_reverse(halves)
        results = [half.finish() for half in halves]
    _assert_distributed(halves, results, full)


def test_two_layer_distributed_finish_composes_the_stress(two_layer_path):
    """A positive-volume finish reduces each partition's virial.

    The two owned rows of ``h1_adj`` cover disjoint edges, so the partitions'
    stress tensors sum to the full walk's stress. Once the middle phase is
    complete, the volume guard refuses a negative or non-finite volume by
    name before any suffix work runs.
    """

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    with _staged_evaluator(two_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        full = _run_staged(evaluator, atoms, graph, node_types, None)
    full_stress = full["stress"]
    assert full_stress.shape == (9,)
    assert np.abs(full_stress).max() > 1.0e3 * _ATOL
    sites = _odd_parity_sites()
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(two_layer_path, atoms, part))
            for part in (sites, _complement(sites, len(atoms)))
        ]
        for half in halves:
            half.begin()
        _exchange_forward(halves)
        _exchange_reverse(halves)
        results = [half.finish(volume) for half in halves]
    total = np.zeros(9, dtype=np.float64)
    for half, result in zip(halves, results):
        stress = np.asarray(result["stress"], dtype=np.float64)
        assert stress.shape == (9,)
        total += stress
    np.testing.assert_allclose(total, full_stress, **_PARITY)

    with _rank(two_layer_path, atoms, sites) as rank:
        rank.begin()
        rank.continue_(np.zeros(rank.h1().shape, dtype=np.float32))
        for bad_volume in (-1.0, float("nan")):
            with pytest.raises(ValueError, match="positive finite volume"):
                rank.finish(bad_volume)


def test_two_layer_distributed_zero_volume_finish_publishes_no_stress(
    two_layer_path,
):
    """A zero-volume finish leaves ``stress`` absent, not stale or empty.

    The native suffix reduces the stress only for a positive volume and
    never clears ``stress_tensor``: a binding that publishes the tensor
    unconditionally hands a later reader a stale value or an empty array
    where a loud absence is wanted. The positive-volume publish is pinned
    by ``test_two_layer_distributed_finish_composes_the_stress``.
    """

    atoms = _lattice_atoms()
    sites = _odd_parity_sites()
    with _rank(two_layer_path, atoms, sites) as rank:
        rank.begin()
        rank.continue_(np.zeros(rank.h1().shape, dtype=np.float32))
        result = rank.finish(0.0)
    assert "node_energies" in result
    assert "atom_forces" in result
    assert "stress" not in result


def test_two_layer_distributed_fields_equal_the_full_walk_at_each_pause(
    two_layer_path,
):
    """At each pause the slabs hold the full walk's fields, split by owner."""

    atoms = _lattice_atoms()
    sites = _odd_parity_sites()
    with _staged_evaluator(two_layer_path) as reference:
        graph = build_host_neighbor_graph(atoms, reference.r_cut)
        node_types = _node_types(reference, atoms)
        full = _run_staged(reference, atoms, graph, node_types, None)
        reference._prepare_factorized_graph(
            len(atoms),
            node_types,
            graph.num_neigh,
            graph.sources.astype(np.int32),
            graph.neighbor_types(node_types),
        )
        xyz, radii = _edge_geometry(atoms, graph, np.arange(len(graph.sources)))
        walked = native._make_foundation_pipeline_cursor(reference, xyz, radii, None)
        walked.run_until("r1_reverse")
        walked_rows = np.asarray(
            native.foundation_pipeline_node_to_row_for_testing(reference)
        )
        expected_h1 = native.foundation_pipeline_h1_view_for_testing(reference).reshape(
            len(atoms), -1
        )
        expected_adj = native.foundation_pipeline_h1_adj_view_for_testing(
            reference
        ).reshape(len(atoms), -1)
        # A failing comparison keeps this frame alive through its traceback,
        # so the cursor is dropped here to release its evaluator at teardown.
        del walked
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_rank(two_layer_path, atoms, part))
            for part in (sites, _complement(sites, len(atoms)))
        ]
        for half in halves:
            half.begin()
        # Pause one: a rank's receivers hold their own rows of the full walk.
        for half in halves:
            h1, rows = half.h1(), half.rows()
            for atom in half.sites:
                local = half.local_id(atom)
                np.testing.assert_allclose(
                    h1[rows[local]].reshape(-1),
                    expected_h1[walked_rows[atom]],
                    **_PARITY,
                )
        _exchange_forward(halves)
        # After the exchange every feature row equals the full walk's.
        for half in halves:
            h1, rows = half.h1(), half.rows()
            for atom in half.atoms:
                local = half.local_id(atom)
                np.testing.assert_allclose(
                    h1[rows[local]].reshape(-1),
                    expected_h1[walked_rows[atom]],
                    **_PARITY,
                )
        _exchange_reverse(halves)
        # The reverse exchange joins each owner's row with the ghost rows.
        for half in halves:
            adj, rows = half.h1_adj(), half.rows()
            for atom in half.sites:
                local = half.local_id(atom)
                np.testing.assert_allclose(
                    adj[rows[local]].reshape(-1),
                    expected_adj[walked_rows[atom]],
                    **_PARITY,
                )
        results = [half.finish() for half in halves]
    _assert_distributed(halves, results, full)


def test_single_layer_tiled_walk_serves_the_ghost_feature_shape(
    single_layer_path,
):
    """The tiled walk runs the partial-receiver (ghost-feature) graph.

    The even-parity sites are ghost feature nodes: the prepared graph has
    four receiver rows over eight feature nodes, so the row slabs are the
    tile's rows while the inverse row map carries the expanded graph. The
    walk's tile bounds are the tile's, the graph-indexed views are the
    feature graph's, and the result is the untiled partial run's within the
    staged tiled gate's tolerance.
    """

    atoms = _lattice_atoms()
    receivers = _odd_parity_sites()
    tiles = 2
    # The tiled walk on its own evaluator: its first allocation is the tile,
    # so both high-water extents are the walk's bounds.
    with _staged_evaluator(single_layer_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        edges, num_neigh, neigh_indices, neigh_types = _partial_rows(
            graph, node_types, receivers
        )
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tiles)
        evaluator._set_use_tiled_execution(True)
        evaluator._prepare_factorized_graph(
            len(atoms),
            node_types[receivers],
            num_neigh,
            neigh_indices,
            neigh_types,
            num_receivers=len(receivers),
            receiver_feature_indices=receivers,
            feature_types=node_types,
        )
        xyz, radii = _edge_geometry(atoms, graph, edges)
        volume = float(abs(np.linalg.det(atoms.cell.array)))
        result = native.compute_tiled_foundation_pipeline_evaluation(
            evaluator, xyz, radii, tiles, volume
        )
        report = dict(evaluator.foundation_pipeline_report)
    tiled = {
        "node_energies": np.asarray(result["node_energies"], dtype=np.float64),
        "forces": np.asarray(result["atom_forces"], dtype=np.float64).reshape(-1, 3),
        "stress": np.asarray(result["stress"], dtype=np.float64),
    }
    assert int(report["logical_nodes"]) == len(receivers)
    assert int(report["workspace_rows_high_water"]) == min(tiles, len(receivers))
    assert int(report["workspace_edges_high_water"]) == int(report["workspace_edges"])
    # The untiled partial route on a fresh evaluator.
    with _staged_evaluator(single_layer_path) as evaluator:
        reference = _run_staged(
            evaluator,
            atoms,
            build_host_neighbor_graph(atoms, evaluator.r_cut),
            _node_types(evaluator, atoms),
            receivers,
        )
    np.testing.assert_allclose(
        tiled["node_energies"], reference["node_energies"], rtol=2.0e-4, atol=5.0e-4
    )
    np.testing.assert_allclose(
        tiled["forces"], reference["forces"], rtol=2.0e-4, atol=5.0e-4
    )
    np.testing.assert_allclose(
        tiled["stress"], reference["stress"], rtol=2.0e-4, atol=5.0e-4
    )


# The three-phase tiled protocol runs the same two-layer walk as the one-call
# tiled entry, split around the H1 exchange. Every rank's evaluator is on the
# tiled plan (the walk's tile is the evaluator's receiver limit), and the
# reference is the full graph's one-call tiled walk at the same tile size.
_TILE_ROWS = 2


def _tiled_half(graph, node_types, sites):
    """One tiled rank's arrays: ``sites`` owned, every other atom a ghost.

    ``_half_graph`` needs at least one owned receiver (its edge rows are
    concatenated); a rank that owns nothing is the same shape with an empty
    receiver list, every atom following as a ghost feature.
    """

    sites = np.asarray(sites, dtype=np.int32)
    if len(sites) != 0:
        return _half_graph(graph, node_types, sites)
    ghosts = np.arange(len(node_types), dtype=np.int32)
    local_id = np.empty(len(ghosts), dtype=np.int32)
    local_id[ghosts] = np.arange(len(ghosts), dtype=np.int32)
    empty_i32 = np.asarray([], dtype=np.int32)
    return {
        "sites": sites,
        "ghosts": ghosts,
        "local": ghosts,
        "local_id": local_id,
        "edges": np.asarray([], dtype=np.int64),
        "node_types": empty_i32,
        "num_neigh": empty_i32,
        "neigh_indices": empty_i32,
        "neigh_types": empty_i32,
        "feature_types": node_types,
    }


@contextlib.contextmanager
def _tiled_rank(model_path, atoms, sites, *, tile_rows=_TILE_ROWS):
    """One rank on the tiled plan: ``sites`` are its owned receivers."""

    calculator = _calculator(model_path)
    try:
        evaluator = calculator.evaluator
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        # The limit is the walk's tile size, so it is pinned before the
        # graph is prepared (both setters invalidate the prepared graph).
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        half = _prepare_half(evaluator, _tiled_half(graph, node_types, sites))
        yield _Rank(evaluator, atoms, graph, node_types, half)
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


@contextlib.contextmanager
def _tiled_empty_evaluator(model_path):
    """An evaluator on the tiled plan whose prepared graph has no rows.

    A rank that holds no atom at all prepares a zero-node, zero-edge graph:
    the protocol's empty path is exactly this shape, and it must advance
    through the three phases without launching a kernel.
    """

    calculator = _calculator(model_path)
    try:
        evaluator = calculator.evaluator
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(_TILE_ROWS)
        evaluator._set_use_tiled_execution(True)
        empty = np.asarray([], dtype=np.int32)
        evaluator._prepare_factorized_graph(
            0,
            empty,
            empty,
            empty,
            empty,
            num_receivers=0,
            receiver_feature_indices=empty,
            feature_types=empty,
        )
        yield evaluator
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


def _tiled_reference(model_path, atoms, tile_rows=_TILE_ROWS):
    """The full graph's one-call tiled walk: the distributed reference."""

    with _staged_evaluator(model_path) as evaluator:
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        evaluator._prepare_factorized_graph(
            len(atoms),
            node_types,
            graph.num_neigh,
            graph.sources.astype(np.int32),
            graph.neighbor_types(node_types),
        )
        xyz, radii = _edge_geometry(atoms, graph, np.arange(len(graph.sources)))
        volume = float(abs(np.linalg.det(atoms.cell.array)))
        result = native.compute_tiled_foundation_pipeline_evaluation(
            evaluator, xyz, radii, tile_rows, volume
        )
    return {
        "node_energies": np.asarray(result["node_energies"], dtype=np.float64),
        "forces": np.asarray(result["atom_forces"], dtype=np.float64).reshape(-1, 3),
        "stress": np.asarray(result["stress"], dtype=np.float64),
    }


def _exchange_forward_tiled(halves):
    for half, communicated in zip(halves, _forward_buffers(halves)):
        half.continue_tiled(communicated)


def test_two_layer_tiled_distributed_reproduces_the_full_walk(two_layer_path):
    """The tiled three phases around the exchange reproduce the full walk.

    Each rank runs the same three phases the one-call tiled entry runs, one
    tile at a time, and the exchange sits between them: every feature row of
    ``h1`` from its owner after begin, every ghost row of ``h1_adj`` added
    into its owner's row after the middle phase. The owned energies and
    forces match the full graph's one-call tiled walk, and the per-rank
    stress tensors compose to its stress.
    """

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    full = _tiled_reference(two_layer_path, atoms)
    # The comparison is vacuous unless the forces stand well above the
    # absolute term of the tolerance.
    assert np.abs(full["forces"]).max() > 1.0e3 * _ATOL
    sites = _odd_parity_sites()
    with contextlib.ExitStack() as stack:
        halves = [
            stack.enter_context(_tiled_rank(two_layer_path, atoms, part))
            for part in (sites, _complement(sites, len(atoms)))
        ]
        for half in halves:
            half.begin_tiled(_TILE_ROWS, volume)
        # The graph slabs are the graph's while the protocol holds the tile.
        for half in halves:
            assert half.h1().shape[0] == len(half.atoms)
        _exchange_forward_tiled(halves)
        _exchange_reverse(halves)
        results = [half.finish_tiled() for half in halves]
        _assert_distributed(halves, results, full)
        total = np.zeros(9, dtype=np.float64)
        for result in results:
            stress = np.asarray(result["stress"], dtype=np.float64)
            assert stress.shape == (9,)
            total += stress
    np.testing.assert_allclose(total, full["stress"], **_PARITY)


def test_two_layer_tiled_distributed_survives_an_empty_rank(two_layer_path):
    """A rank that owns no site still walks the protocol.

    Its prepared graph expands every atom into a ghost feature row with no
    edges of its own, so all of its rows come from the exchange; the one
    rank that owns every atom has no ghost row at all and must reproduce
    the reference on its own. A graph with no rows whatsoever (a rank that
    holds no atom) advances through the same three phases without work and
    leaves the empty results and a zeroed stress tensor.
    """

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    full = _tiled_reference(two_layer_path, atoms)
    everyone = np.arange(len(atoms), dtype=np.int32)
    with contextlib.ExitStack() as stack:
        owner = stack.enter_context(_tiled_rank(two_layer_path, atoms, everyone))
        empty = stack.enter_context(_tiled_rank(two_layer_path, atoms, []))
        assert len(empty.sites) == 0
        for half in (owner, empty):
            half.begin_tiled(_TILE_ROWS, volume)
        h1_shape = owner.h1().shape
        _exchange_forward_tiled((owner, empty))
        _exchange_reverse((owner, empty))
        owner_result = owner.finish_tiled()
        empty_result = empty.finish_tiled()
        # A graph with no rows at all: the phases advance without kernels,
        # twice (the protocol returns to idle after each suffix).
        with _tiled_empty_evaluator(two_layer_path) as evaluator:
            for _ in range(2):
                native.begin_tiled_foundation_pipeline_evaluation_for_testing(
                    evaluator,
                    np.empty(0, dtype=np.float64),
                    np.empty(0, dtype=np.float64),
                    _TILE_ROWS,
                    volume,
                )
                native.continue_tiled_foundation_pipeline_evaluation_for_testing(
                    evaluator, np.zeros((0,) + h1_shape[1:], dtype=np.float32)
                )
                empty_graph = (
                    native.finish_tiled_foundation_pipeline_evaluation_for_testing(
                        evaluator
                    )
                )
                assert np.asarray(empty_graph["node_energies"]).size == 0
                assert np.asarray(empty_graph["atom_forces"]).size == 0
                stress = np.asarray(empty_graph["stress"], dtype=np.float64)
                assert stress.shape == (9,)
                assert not stress.any()
    np.testing.assert_allclose(
        owner_result["node_energies"], full["node_energies"], **_PARITY
    )
    np.testing.assert_allclose(
        np.asarray(owner_result["atom_forces"], dtype=np.float64).reshape(-1, 3),
        full["forces"],
        **_PARITY,
    )
    np.testing.assert_allclose(owner_result["stress"], full["stress"], **_PARITY)
    # The empty rank's results are its own rows' (all ghosts, all
    # discarded); the walk completed and left well-formed views.
    assert np.asarray(empty_result["node_energies"]).shape == (len(atoms),)
    assert np.asarray(empty_result["atom_forces"], dtype=np.float64).reshape(
        -1, 3
    ).shape == (len(atoms), 3)
    assert np.asarray(empty_result["stress"]).shape == (9,)
    assert np.isfinite(empty_result["node_energies"]).all()


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ("continue_before_begin", "middle phase requires a completed prefix phase"),
        ("finish_before_continue", "suffix phase requires a completed middle phase"),
        ("begin_twice", "A staged distributed evaluation is already active"),
        ("continue_after_finish", "middle phase requires a completed prefix phase"),
        ("finish_after_finish", "suffix phase requires a completed middle phase"),
    ],
)
def test_two_layer_tiled_distributed_refuses_out_of_order_phases_by_name(
    two_layer_path, stage, message
):
    """Each entry demands the previous phase; nothing runs twice or after the end."""

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    wrong_shape = np.zeros((1, 1, 1), dtype=np.float32)
    with _tiled_rank(two_layer_path, atoms, _odd_parity_sites()) as rank:
        if stage == "continue_before_begin":
            with pytest.raises(RuntimeError, match=message):
                rank.continue_tiled(wrong_shape)
            return
        rank.begin_tiled(_TILE_ROWS, volume)
        zeros = np.zeros(rank.h1().shape, dtype=np.float32)
        if stage == "finish_before_continue":
            with pytest.raises(RuntimeError, match=message):
                rank.finish_tiled()
            return
        if stage == "begin_twice":
            with pytest.raises(RuntimeError, match=message):
                rank.begin_tiled(_TILE_ROWS, volume)
            return
        rank.continue_tiled(zeros)
        rank.finish_tiled()
        if stage == "continue_after_finish":
            with pytest.raises(RuntimeError, match=message):
                rank.continue_tiled(zeros)
        else:
            with pytest.raises(RuntimeError, match=message):
                rank.finish_tiled()


def test_two_layer_tiled_distributed_refuses_a_stale_graph_by_name(two_layer_path):
    """A graph prepared while the protocol is paused is refused by name.

    The protocol holds the graph it carved; a new prepared graph changes
    the generation, so the middle and suffix phases refuse the token they
    no longer have instead of running the carved tiles over memory that now
    describes another graph.
    """

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    sites = _odd_parity_sites()
    with _tiled_rank(two_layer_path, atoms, sites) as rank:
        rank.begin_tiled(_TILE_ROWS, volume)
        zeros = np.zeros(rank.h1().shape, dtype=np.float32)
        # The other partition is a different prepared graph, not a repeat
        # of the same one (an identical prepare keeps its generation).
        _prepare_half(
            rank.evaluator,
            _tiled_half(rank.graph, rank.node_types, _complement(sites, len(atoms))),
        )
        with pytest.raises(RuntimeError, match="received a stale graph token"):
            rank.continue_tiled(zeros)
        # The refused middle phase abandoned the protocol, so the suffix
        # refuses the order it no longer has.
        with pytest.raises(
            RuntimeError, match="suffix phase requires a completed middle phase"
        ):
            rank.finish_tiled()
        # The refused protocol abandoned its state: the single-cursor
        # refusal is armed again for the ordinary walk.
        with pytest.raises(ValueError, match="requires the distributed entries"):
            _run_cursor_on(rank.evaluator, atoms, rank.graph, rank.half)


def test_two_layer_tiled_distributed_refuses_a_single_layer_model_by_name(
    single_layer_path,
):
    """The three-phase tiled protocol is the two-layer walk only."""

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    with _tiled_rank(single_layer_path, atoms, _odd_parity_sites()) as rank:
        with pytest.raises(ValueError, match="requires a two-layer model"):
            rank.begin_tiled(_TILE_ROWS, volume)


def test_one_call_tiled_walk_still_refuses_a_two_layer_ghost_graph(two_layer_path):
    """The one-call tiled entry keeps the single-cursor refusal.

    Only the three-phase entries may run a two-layer graph whose receivers
    are a subset of its features; the one-call tiled walk has no exchange
    and must refuse the shape by the single-cursor guard's own name.
    """

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    with _tiled_rank(two_layer_path, atoms, _odd_parity_sites()) as rank:
        with pytest.raises(ValueError, match="requires the distributed entries"):
            native.compute_tiled_foundation_pipeline_evaluation(
                rank.evaluator, rank.xyz, rank.radii, _TILE_ROWS, volume
            )


def test_h1_helpers_use_the_graph_slab_while_the_tiled_protocol_is_active(
    two_layer_path,
):
    """The H1 helpers address the graph slab, not the walk's row tile.

    The protocol's row slabs are the tile while h1 and h1_adj stay
    whole-graph, so a row at or beyond the tile size is still a valid row
    of the slab: packing it must return exactly what the gathered view
    holds there.
    """

    atoms = _lattice_atoms()
    volume = float(abs(np.linalg.det(atoms.cell.array)))
    with _tiled_rank(two_layer_path, atoms, _odd_parity_sites()) as rank:
        rank.begin_tiled(_TILE_ROWS, volume)
        h1 = rank.h1()
        rows = len(rank.atoms)
        assert h1.shape[0] == rows
        assert rows > _TILE_ROWS
        row = rows - 1
        packed = np.asarray(
            native.pack_foundation_h1_for_testing(rank.evaluator, row),
            dtype=np.float32,
        ).reshape(h1.shape[1:])
        np.testing.assert_array_equal(packed, h1[row])
