"""Focused coverage for the one host neighbor-graph builder every frontend shares.

The builder is the single source of the host graph a calculator hands to a
native evaluator, so this module pins the two properties that make the
promotion safe:

* **Byte identity.**  For identical inputs the shared builder returns exactly
  the arrays the frontend built before the extraction: the matscipy/ASE edge
  list, the 32-bit cast, the receiver-major order, the node degrees, the
  neighbor types, and the edge vectors and distances measured from that order.

No native backend and no compiler are needed: the graph is pure Python.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
import numpy as np
import pytest
import symmetrix.neighbor_graph as neighbor_graph_module
from ase.atoms import Atoms

try:
    from matscipy.neighbours import neighbour_list as provider_neighbor_list
except ImportError:  # pragma: no cover - exercised by the ASE fallback
    from ase.neighborlist import neighbor_list as provider_neighbor_list

PROJECT_METADATA = Path(__file__).parents[1] / "pyproject.toml"


@pytest.mark.parametrize("periodic_x", [False, True])
def test_nonperiodic_images_outside_cell_have_no_shift(periodic_x):
    atoms = Atoms(
        "HH",
        positions=[[0.1, 0, 31], [1.9, 0, 32]],
        cell=[2, 11, 10],
        pbc=[periodic_x, False, False],
    )
    graph = neighbor_graph_module.build_host_neighbor_graph(atoms, 2.1)
    assert graph.num_edges > 0
    assert not graph.shifts[:, 1:].any()
    assert bool(graph.shifts[:, 0].any()) == periodic_x
    xyz = (
        atoms.positions[graph.sources]
        - atoms.positions[graph.receivers]
        + graph.shifts @ atoms.cell
    )
    assert np.all(np.linalg.norm(xyz, axis=1) < 2.1)


def _periodic_atoms():
    """A periodic mixed-species cluster with edges inside and across the cell."""

    return Atoms(
        "HOHC",
        positions=[
            [0.0, 0.0, 0.0],
            [0.98, 0.0, 0.0],
            [0.4, 1.6, 0.2],
            [3.6, 3.4, 3.5],
        ],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )


def _molecule_atoms():
    """A non-periodic molecule: ASE leaves the cell at zero, so it is singular."""

    return Atoms(
        "HOH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.98, 0.0, 0.0],
            [0.4, 1.6, 0.2],
        ],
    )


def test_fast_neighbor_provider_is_an_explicit_optional_dependency():
    """Users can request the accelerator without making it a core dependency."""

    metadata = tomllib.loads(PROJECT_METADATA.read_text(encoding="utf-8"))
    requirements = metadata["project"]["optional-dependencies"]["neighbors"]

    assert requirements == ["matscipy>=1.3.1"]


def _legacy_host_graph(atoms, cutoff, node_types, provider=None):
    """Rebuild the graph exactly as the pre-extraction frontend did."""

    provider = provider_neighbor_list if provider is None else provider
    receivers, sources, shifts = provider("ijS", atoms, cutoff)
    receivers = np.asarray(receivers, dtype=np.int32)
    sources = np.asarray(sources, dtype=np.int32)
    shifts = np.asarray(shifts, dtype=np.int32).reshape((-1, 3))
    if len(receivers):
        order = np.argsort(receivers, kind="stable")
        receivers, sources, shifts = receivers[order], sources[order], shifts[order]
    cell = np.asarray(atoms.cell.array, dtype=float).reshape((3, 3))
    positions = np.asarray(atoms.get_positions(), dtype=float)
    xyz = positions[sources] - positions[receivers] + shifts @ cell
    distances = np.linalg.norm(xyz, axis=1)
    num_neigh = np.asarray(np.bincount(receivers, minlength=len(atoms)), dtype=np.int32)
    neigh_types = np.ascontiguousarray(node_types[sources])
    return {
        "receivers": receivers,
        "sources": sources,
        "shifts": shifts,
        "num_neigh": num_neigh,
        "neigh_types": neigh_types,
        "xyz": xyz,
        "distances": distances,
    }


def _edge_set(graph):
    return {
        (int(receiver), int(source), tuple(int(value) for value in shift))
        for receiver, source, shift in zip(graph.receivers, graph.sources, graph.shifts)
    }


def test_shared_builder_is_byte_identical_to_the_promoted_frontend_sequence():
    atoms = _periodic_atoms()
    node_types = np.asarray([0, 1, 2, 3], dtype=np.int32)
    cutoff = 2.6

    graph = neighbor_graph_module.build_host_neighbor_graph(atoms, cutoff)
    expected = _legacy_host_graph(atoms, cutoff, node_types)

    assert graph.num_edges == len(expected["receivers"])
    assert graph.num_edges > 0
    for name, actual in (
        ("receivers", graph.receivers),
        ("sources", graph.sources),
        ("shifts", graph.shifts),
        ("num_neigh", graph.num_neigh),
        ("neigh_types", graph.neighbor_types(node_types)),
        ("xyz", graph.edge_vectors(atoms.positions, atoms.cell)),
        ("distances", graph.edge_distances(atoms.positions, atoms.cell)),
    ):
        assert actual.dtype == expected[name].dtype, name
        assert actual.tobytes() == expected[name].tobytes(), name


def test_shared_builder_is_deterministic_receiver_major_and_contiguous():
    atoms = _periodic_atoms()
    first = neighbor_graph_module.build_host_neighbor_graph(atoms, 2.6)
    second = neighbor_graph_module.build_host_neighbor_graph(atoms, 2.6)

    for name in ("receivers", "sources", "shifts", "num_neigh"):
        actual = getattr(first, name)
        assert actual.tobytes() == getattr(second, name).tobytes(), name
        assert actual.flags.c_contiguous, name
    assert first.receivers.dtype == first.sources.dtype == np.int32
    assert first.shifts.dtype == np.int32
    assert first.num_neigh.dtype == np.int32
    assert np.all(first.receivers[1:] >= first.receivers[:-1])
    assert int(first.num_neigh.sum()) == first.num_edges


def test_shared_builder_canonical_debug_order_keeps_the_edge_set(monkeypatch):
    atoms = _periodic_atoms()
    default = neighbor_graph_module.build_host_neighbor_graph(atoms, 2.6)
    monkeypatch.setenv("SYMMETRIX_DEBUG_NEIGHBOR_EDGE_ORDER", "canonical")
    canonical = neighbor_graph_module.build_host_neighbor_graph(atoms, 2.6)

    assert _edge_set(default) == _edge_set(canonical)
    assert canonical.num_edges == default.num_edges


def test_shared_builder_validates_cardinality_before_it_narrows(monkeypatch):
    class OverflowingEdges:
        def __len__(self):
            return 2**31 + 1

    monkeypatch.setattr(
        neighbor_graph_module,
        "neighbor_list",
        lambda *_args: (OverflowingEdges(), [], []),
    )
    with pytest.raises(ValueError, match="directed-edge count.*32-bit topology"):
        neighbor_graph_module.build_host_neighbor_graph(_periodic_atoms(), 2.6)


def test_shared_builder_builds_a_non_periodic_molecule_without_the_fast_path(
    monkeypatch,
):
    """A molecule must never reach the fast path, which inverts the cell.

    ASE leaves a non-periodic ``Atoms`` with a zero cell, and matscipy's
    ``neighbour_list`` inverts that cell unconditionally, so it raises
    ``LinAlgError`` where ASE's implementation builds the graph directly.  The
    builder routes such a cell to ASE before it consults a provider, so
    substituting the preferred provider with a failure proves the routing, and
    every array must still match the ASE sequence byte for byte.
    """

    try:
        from matscipy.neighbours import neighbour_list as fast_neighbor_list
    except ImportError:
        pytest.skip("matscipy is not installed, so ASE is already the provider")
    from ase.neighborlist import neighbor_list as ase_neighbor_list

    assert (
        neighbor_graph_module.neighbor_list is fast_neighbor_list
    ), "the matscipy fast path is expected to be the preferred provider here"

    def _fast_path_must_not_run(*_args):
        raise AssertionError("the fast path was asked for a non-periodic cell")

    monkeypatch.setattr(neighbor_graph_module, "neighbor_list", _fast_path_must_not_run)

    atoms = _molecule_atoms()
    assert not np.any(atoms.pbc)
    node_types = np.asarray([0, 1, 2], dtype=np.int32)
    cutoff = 2.6

    graph = neighbor_graph_module.build_host_neighbor_graph(atoms, cutoff)
    expected = _legacy_host_graph(atoms, cutoff, node_types, provider=ase_neighbor_list)

    assert graph.num_edges > 0
    assert graph.num_edges == len(expected["receivers"])
    for name, actual in (
        ("receivers", graph.receivers),
        ("sources", graph.sources),
        ("shifts", graph.shifts),
        ("num_neigh", graph.num_neigh),
        ("neigh_types", graph.neighbor_types(node_types)),
        ("xyz", graph.edge_vectors(atoms.positions, atoms.cell)),
        ("distances", graph.edge_distances(atoms.positions, atoms.cell)),
    ):
        assert actual.dtype == expected[name].dtype, name
        assert actual.tobytes() == expected[name].tobytes(), name


def test_shared_builder_falls_back_when_the_fast_path_rejects_a_periodic_cell(
    monkeypatch,
):
    """A periodic cell the fast path cannot invert still builds through ASE."""

    from ase.neighborlist import neighbor_list as ase_neighbor_list

    def _reject_the_cell(*_args):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(neighbor_graph_module, "neighbor_list", _reject_the_cell)

    atoms = _periodic_atoms()
    node_types = np.asarray([0, 1, 2, 3], dtype=np.int32)
    cutoff = 2.6

    graph = neighbor_graph_module.build_host_neighbor_graph(atoms, cutoff)
    expected = _legacy_host_graph(atoms, cutoff, node_types, provider=ase_neighbor_list)

    assert graph.num_edges > 0
    assert graph.num_edges == len(expected["receivers"])
    for name, actual in (
        ("receivers", graph.receivers),
        ("sources", graph.sources),
        ("shifts", graph.shifts),
        ("num_neigh", graph.num_neigh),
        ("neigh_types", graph.neighbor_types(node_types)),
    ):
        assert actual.tobytes() == expected[name].tobytes(), name


def test_shared_builder_uses_the_fast_path_for_a_vacuum_padded_slab(monkeypatch):
    """A slab keeps the fast path: one missing axis is not a singular cell.

    matscipy inverts the cell and honours ``pbc`` axis by axis, so a
    vacuum-padded slab is invertible and its edge set is the one ASE builds.
    Requiring every axis to be periodic instead routed a 7,618-atom slab's
    17 Angstrom graph through ``ase.neighborlist`` — 43.8 s for the 5,505,780
    edges the fast path builds in 0.34 s — so the routing predicate tests cell
    invertibility, not ``pbc``.
    """

    try:
        from matscipy.neighbours import neighbour_list as fast_neighbor_list
    except ImportError:
        pytest.skip("matscipy is not installed, so ASE is already the provider")
    from ase.neighborlist import neighbor_list as ase_neighbor_list

    calls = []

    def _spy(*args):
        calls.append(args)
        return fast_neighbor_list(*args)

    monkeypatch.setattr(neighbor_graph_module, "neighbor_list", _spy)

    atoms = Atoms(
        "HOHC",
        positions=[
            [0.0, 0.0, 12.0],
            [0.98, 0.0, 12.2],
            [0.4, 1.6, 11.6],
            [1.9, 1.9, 12.4],
        ],
        cell=[4.0, 4.0, 24.0],
        pbc=(True, True, False),
    )
    assert not bool(atoms.pbc[2])
    assert np.linalg.det(atoms.cell.array) > 0.0
    node_types = np.asarray([0, 1, 2, 3], dtype=np.int32)
    cutoff = 2.6

    graph = neighbor_graph_module.build_host_neighbor_graph(atoms, cutoff)
    assert calls, "an invertible, partially periodic cell must keep the fast path"

    expected = _legacy_host_graph(
        atoms, cutoff, node_types, provider=fast_neighbor_list
    )
    assert graph.num_edges > 0
    for name, actual in (
        ("receivers", graph.receivers),
        ("sources", graph.sources),
        ("shifts", graph.shifts),
        ("num_neigh", graph.num_neigh),
        ("neigh_types", graph.neighbor_types(node_types)),
        ("xyz", graph.edge_vectors(atoms.positions, atoms.cell)),
        ("distances", graph.edge_distances(atoms.positions, atoms.cell)),
    ):
        assert actual.tobytes() == expected[name].tobytes(), name

    # The fast path must agree with ASE on which edges exist, which is the
    # property that lets it replace the fallback without changing any result.
    ase_edges = _legacy_host_graph(
        atoms, cutoff, node_types, provider=ase_neighbor_list
    )

    def _canonical(receivers, sources, shifts):
        receivers = np.asarray(receivers, dtype=np.int64).reshape(-1)
        sources = np.asarray(sources, dtype=np.int64).reshape(-1)
        shifts = np.asarray(shifts, dtype=np.int64).reshape(-1, 3)
        order = np.lexsort(
            (shifts[:, 2], shifts[:, 1], shifts[:, 0], sources, receivers)
        )
        return receivers[order], sources[order], shifts[order]

    fast = _canonical(graph.receivers, graph.sources, graph.shifts)
    slow = _canonical(ase_edges["receivers"], ase_edges["sources"], ase_edges["shifts"])
    for name, fast_part, slow_part in zip(
        ("receivers", "sources", "shifts"), fast, slow
    ):
        assert np.array_equal(fast_part, slow_part), name


@pytest.mark.parametrize(
    "pbc",
    [tuple(bool(mask & (1 << axis)) for axis in range(3)) for mask in range(8)],
)
def test_fast_path_admission_depends_on_cell_not_periodicity(pbc):
    """Every periodicity mask is admissible when the finite cell is invertible."""

    atoms = Atoms("H", positions=[[1.0, 1.0, 1.0]], cell=[4.0, 5.0, 6.0], pbc=pbc)

    assert neighbor_graph_module._fast_path_admits(atoms)


@pytest.mark.parametrize(
    "cell",
    (
        np.zeros((3, 3)),
        np.diag([4.0, 5.0, 0.0]),
        np.diag([4.0, 5.0, np.inf]),
        np.diag([4.0, 5.0, np.nan]),
    ),
    ids=("zero", "rank-deficient", "infinite", "nan"),
)
def test_fast_path_rejects_cells_that_cannot_be_inverted_finitely(cell):
    """Invalid cells stay on ASE instead of reaching matscipy's matrix inverse."""

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=False)

    assert not neighbor_graph_module._fast_path_admits(atoms)


@pytest.mark.parametrize(
    ("displacement", "skin", "expected"),
    (
        (0.0, 0.5, True),
        (0.25, 0.5, True),
        (0.250001, 0.5, False),
        (0.0, 0.0, False),
        (1.0, 0.0, False),
    ),
)
def test_skin_reuse_holds_tracks_the_half_skin_rule(displacement, skin, expected):
    assert neighbor_graph_module.skin_reuse_holds(displacement, skin) is expected


def _topology_reference(atoms):
    cell = np.asarray(atoms.cell, dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if np.all(pbc) and not np.isclose(np.linalg.det(cell), 0.0):
        fractional_positions = positions @ np.linalg.inv(cell)
    else:
        fractional_positions = np.empty((0, 3), dtype=float)
    return neighbor_graph_module.NeighborTopologyReference(
        atomic_numbers=np.asarray(atoms.numbers, dtype=int).copy(),
        pbc=pbc.copy(),
        topology_cell=cell.copy(),
        topology_reference_positions=positions.copy(),
        topology_fractional_positions=fractional_positions,
        cell=cell.copy(),
        reference_positions=positions.copy(),
    )


@pytest.mark.parametrize(
    ("displacement", "expected_reusable"),
    ((0.0, True), (0.49, True), (0.5, True), (0.5001, False)),
)
def test_topology_reuse_applies_the_inclusive_half_skin_limit(
    displacement, expected_reusable
):
    atoms = Atoms("H", positions=[[1.0, 1.0, 1.0]], cell=[10.0] * 3, pbc=True)
    reference = _topology_reference(atoms)
    atoms.positions[0, 0] += displacement

    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    assert decision.reusable is expected_reusable
    assert decision.cell_changed is False
    assert decision.maximum_displacement == pytest.approx(displacement)


def test_topology_reuse_rejects_changed_species_or_periodicity():
    atoms = Atoms(
        "H2",
        positions=[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]],
        cell=[10.0] * 3,
        pbc=True,
    )
    reference = _topology_reference(atoms)

    for numbers, pbc in (
        (np.array([1, 2]), np.array([True, True, True])),
        (np.array([1, 1]), np.array([True, False, True])),
    ):
        decision = neighbor_graph_module.neighbor_topology_reuse(
            reference=reference,
            atomic_numbers=numbers,
            positions=atoms.positions,
            cell=np.asarray(atoms.cell),
            pbc=pbc,
            cutoff=8.0,
            skin=1.0,
        )

        assert not decision.reusable
        assert decision.maximum_displacement is None


def test_topology_reuse_wraps_displacements_for_partial_periodicity():
    atoms = Atoms(
        "H",
        positions=[[0.1, 1.0, 1.0]],
        cell=[10.0] * 3,
        pbc=[True, False, False],
    )
    reference = _topology_reference(atoms)
    atoms.positions[0, 0] = 9.9

    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    assert decision.reusable
    assert decision.maximum_displacement == pytest.approx(0.2)


def test_topology_reuse_rejects_a_singular_periodic_cell():
    atoms = Atoms(
        "H",
        positions=[[0.1, 0.0, 0.0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        pbc=[True, False, False],
    )
    reference = _topology_reference(atoms)

    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    assert not decision.reusable
    assert decision.maximum_displacement is None


@pytest.mark.parametrize(
    ("new_length", "expected_reusable"), ((9.9, True), (7.0, False))
)
def test_topology_reuse_validates_affine_contraction_from_topology_cell(
    new_length, expected_reusable
):
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[10.0] * 3,
        pbc=True,
    )
    reference = _topology_reference(atoms)
    atoms.set_cell([new_length, 10.0, 10.0], scale_atoms=True)

    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    assert decision.reusable is expected_reusable
    assert decision.cell_changed
    assert decision.maximum_displacement == pytest.approx(0.0)
    if expected_reusable:
        np.testing.assert_allclose(
            decision.geometry_reference_positions, atoms.positions
        )
        np.testing.assert_allclose(decision.inverse_cell, np.linalg.inv(atoms.cell))
    else:
        assert decision.geometry_reference_positions is None
        assert decision.inverse_cell is None


def test_topology_reuse_returns_the_displacement_it_decided_on():
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[10.0] * 3,
        pbc=True,
    )
    reference = _topology_reference(atoms)
    atoms.positions += np.array([0.3, -0.2, 0.1])

    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    expected = neighbor_graph_module.minimum_image_displacements(
        atoms.positions,
        reference.reference_positions,
        np.asarray(atoms.cell),
        np.asarray(atoms.pbc),
    )
    assert decision.reusable
    np.testing.assert_array_equal(decision.displacements, expected)


def test_topology_reuse_wraps_the_only_displacement_it_computes(monkeypatch):
    atoms = Atoms(
        "H",
        positions=[[0.1, 1.0, 1.0]],
        cell=[10.0] * 3,
        pbc=[True, False, False],
    )
    reference = _topology_reference(atoms)
    atoms.positions[0, 0] = 9.9

    calls = []
    original = neighbor_graph_module.minimum_image_displacements

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(neighbor_graph_module, "minimum_image_displacements", counting)
    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    assert decision.reusable
    assert len(calls) == 1
    assert decision.displacements is not None
    np.testing.assert_allclose(decision.displacements[0, 0], -0.2)


def test_topology_reuse_decides_a_periodic_cell_from_one_displacement(monkeypatch):
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[10.0] * 3,
        pbc=True,
    )
    reference = _topology_reference(atoms)
    atoms.positions += 0.2

    produced = []
    original = neighbor_graph_module.minimum_image_displacements

    def counting(*args, **kwargs):
        produced.append(original(*args, **kwargs))
        return produced[-1]

    monkeypatch.setattr(neighbor_graph_module, "minimum_image_displacements", counting)

    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    # Comparing a periodic geometry against its own cell used to displace it
    # twice: once against the fractional topology reference and once against
    # the cached reference.  One array now answers both the decision and the
    # geometry update.
    assert decision.reusable
    assert len(produced) == 1
    assert decision.displacements is produced[0]
    np.testing.assert_allclose(np.abs(decision.displacements), 0.2, atol=1e-12)


def test_topology_reuse_reports_no_displacement_when_it_rebuilds():
    atoms = Atoms("H", positions=[[1.0, 1.0, 1.0]], cell=[10.0] * 3, pbc=True)
    reference = _topology_reference(atoms)
    atoms.positions[0, 0] += 0.6

    decision = neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=8.0,
        skin=1.0,
    )

    assert not decision.reusable
    assert decision.displacements is None


def _general_reuse(reference, atoms, cutoff, skin):
    return neighbor_graph_module.neighbor_topology_reuse(
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=cutoff,
        skin=skin,
    )


def _fixed_cell_hit(limit, reference, atoms, cutoff=None, skin=None):
    # By default at the cutoff and skin the limit was computed for.
    if limit is not None:
        cutoff = limit.cutoff if cutoff is None else cutoff
        skin = limit.skin if skin is None else skin
    return neighbor_graph_module.fixed_cell_reuse_holds(
        limit,
        reference=reference,
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        cell=np.asarray(atoms.cell),
        pbc=np.asarray(atoms.pbc),
        cutoff=cutoff,
        skin=skin,
    )


def test_fixed_cell_reuse_certifies_unchanged_and_small_moves_only():
    atoms = Atoms(
        "H3",
        positions=[[1.0, 1.0, 1.0], [3.0, 1.5, 1.0], [5.0, 5.0, 5.0]],
        cell=[10.0] * 3,
        pbc=True,
    )
    reference = _topology_reference(atoms)
    limit = neighbor_graph_module.fixed_cell_reuse_limit(
        reference, cutoff=8.0, skin=1.0
    )
    assert limit is not None
    # The skin bound 1 / (2 sqrt 3) binds; the image bound of a 10 A cube is 5.
    assert limit.maximum_displacement == pytest.approx(
        1.0 / (2.0 * np.sqrt(3.0)), rel=1e-5
    )
    assert _fixed_cell_hit(limit, reference, atoms)

    atoms.positions[1] += [0.2, -0.2, 0.1]
    assert _fixed_cell_hit(limit, reference, atoms)
    assert _general_reuse(reference, atoms, 8.0, 1.0).reusable

    # Beyond the component bound the certificate declines; the general check
    # still admits a 0.3 A move, so the decision is unchanged.
    atoms.positions[1] = [3.3, 1.5, 1.0]
    assert not _fixed_cell_hit(limit, reference, atoms)
    assert _general_reuse(reference, atoms, 8.0, 1.0).reusable


def test_fixed_cell_reuse_holds_only_at_its_own_cutoff_and_skin():
    atoms = Atoms(
        "H2",
        positions=[[1.0, 1.0, 1.0], [4.0, 1.0, 1.0]],
        cell=[12.0] * 3,
        pbc=True,
    )
    reference = _topology_reference(atoms)
    limit = neighbor_graph_module.fixed_cell_reuse_limit(
        reference, cutoff=6.0, skin=0.5
    )
    atoms.positions[0, 0] += 0.1
    assert _fixed_cell_hit(limit, reference, atoms)

    # A limit computed for skin 0.5 says nothing at skin 0.1, where the
    # general check rejects the same 0.1 A move.
    assert not _fixed_cell_hit(limit, reference, atoms, skin=0.1)
    assert not _general_reuse(reference, atoms, 6.0, 0.1).reusable
    assert not _fixed_cell_hit(limit, reference, atoms, skin=0.6)
    assert not _fixed_cell_hit(limit, reference, atoms, cutoff=5.0)


def test_fixed_cell_reuse_declines_a_thin_skew_cell_image_change():
    # A small Cartesian move that crosses half a cell in fractional
    # coordinates: minimum-image rounding then selects another image of the
    # source, so the general check rejects the cached topology.  The skin
    # bound alone (2 sqrt(3) 0.13 < 0.5) would admit it.
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.5, 0.02, 0.4]],
        cell=[[8.0, 0.0, 0.0], [3.0, 0.2, 0.0], [0.0, 0.0, 8.0]],
        pbc=True,
    )
    cutoff, skin = 6.0, 0.5
    reference = _topology_reference(atoms)
    limit = neighbor_graph_module.fixed_cell_reuse_limit(
        reference, cutoff=cutoff, skin=skin
    )
    atoms.positions[1] += [0.0, 0.13, 0.0]

    assert 2.0 * np.sqrt(3.0) * 0.13 < skin
    assert limit is not None and limit.maximum_displacement < 0.1
    assert not _fixed_cell_hit(limit, reference, atoms)
    assert not _general_reuse(reference, atoms, cutoff, skin).reusable


def test_fixed_cell_reuse_leaves_wraps_cell_and_species_changes_to_the_check():
    atoms = Atoms(
        "H2",
        positions=[[0.1, 1.0, 1.0], [4.0, 1.0, 1.0]],
        cell=[10.0] * 3,
        pbc=True,
    )
    reference = _topology_reference(atoms)
    limit = neighbor_graph_module.fixed_cell_reuse_limit(
        reference, cutoff=4.0, skin=0.5
    )

    wrapped = atoms.copy()
    wrapped.positions[0, 0] += 10.0
    assert not _fixed_cell_hit(limit, reference, wrapped)
    assert _general_reuse(reference, wrapped, 4.0, 0.5).reusable

    strained = atoms.copy()
    strained.set_cell([10.01, 10.0, 10.0], scale_atoms=True)
    assert not _fixed_cell_hit(limit, reference, strained)
    assert _general_reuse(reference, strained, 4.0, 0.5).cell_changed

    species = atoms.copy()
    species.numbers[1] = 8
    assert not _fixed_cell_hit(limit, reference, species)
    assert not _general_reuse(reference, species, 4.0, 0.5).reusable

    nonfinite = atoms.copy()
    nonfinite.positions[1, 2] = np.nan
    assert not _fixed_cell_hit(limit, reference, nonfinite)

    partial = atoms.copy()
    partial.pbc = [True, True, False]
    assert not _fixed_cell_hit(limit, reference, partial)
    assert (
        neighbor_graph_module.fixed_cell_reuse_limit(
            _topology_reference(partial), cutoff=4.0, skin=0.5
        )
        is None
    )

    # A geometry reference already moved to another cell (a rebased cache).
    rebased = neighbor_graph_module.NeighborTopologyReference(
        **{**reference.__dict__, "cell": np.diag([10.01, 10.0, 10.0])}
    )
    assert (
        neighbor_graph_module.fixed_cell_reuse_limit(rebased, cutoff=4.0, skin=0.5)
        is None
    )
    assert not _fixed_cell_hit(limit, rebased, atoms)


def _random_cell(rng, kind):
    lengths = rng.uniform(4.0, 16.0, size=3)
    if kind == "cubic":
        return np.diag(lengths)
    cell = np.diag(lengths)
    if kind == "skew":
        cell[1, 0] = rng.uniform(-0.5, 0.5) * lengths[0]
        cell[2, :2] = rng.uniform(-0.5, 0.5, size=2) * lengths[:2]
        return cell
    # thin: one lattice vector nearly parallel to another
    cell[1] = [rng.uniform(1.0, 4.0), rng.uniform(0.1, 1.0), 0.0]
    cell[2, :2] = rng.uniform(-0.3, 0.3, size=2) * lengths[:2]
    return cell


def test_fixed_cell_reuse_never_admits_what_the_general_check_rejects():
    rng = np.random.default_rng(20261121)
    hits = declined_admits = 0
    trials = 4000
    for trial in range(trials):
        kind = ("cubic", "skew", "thin")[trial % 3]
        cell = _random_cell(rng, kind)
        count = int(rng.integers(1, 9))
        numbers = rng.choice((1, 8, 22)[: int(rng.integers(1, 4))], size=count)
        atoms = Atoms(
            numbers=numbers,
            scaled_positions=rng.uniform(0.0, 1.0, size=(count, 3)),
            cell=cell,
            pbc=True,
        )
        cutoff = float(rng.uniform(1.5, 6.0))
        skin = float(rng.uniform(0.05, 1.0))
        reference = _topology_reference(atoms)
        limit = neighbor_graph_module.fixed_cell_reuse_limit(
            reference, cutoff=cutoff, skin=skin
        )
        bound = 1.0 if limit is None else limit.maximum_displacement
        moved = atoms.copy()
        # Every move kind meets every cell kind.
        move = (trial // 3) % 6
        if move == 1:
            moved.positions += rng.uniform(-1.0, 1.0, size=(count, 3)) * bound * 0.5
        elif move == 2:
            # Worst cases at the certificate's edge: every component at the
            # limit, signed along one row of the inverse cell (the image
            # bound) or uniformly (the skin bound).
            inverse = np.linalg.inv(cell)
            axis = int(np.argmax(np.abs(inverse).sum(axis=0)))
            signs = (
                np.sign(inverse[:, axis])
                if rng.uniform() < 0.5
                else rng.choice((-1.0, 1.0), size=3)
            )
            moved.positions[int(rng.integers(count))] += signs * bound * (1.0 - 1e-12)
        elif move == 3:
            moved.positions += rng.uniform(-1.0, 1.0, size=(count, 3)) * bound * 4.0
        elif move == 4:
            moved.positions[int(rng.integers(count))] += cell[
                int(rng.integers(3))
            ] * rng.choice((-1.0, 1.0))
        elif move == 5:
            moved.set_cell(cell * (1.0 + rng.uniform(-0.01, 0.01)), scale_atoms=True)

        hit = _fixed_cell_hit(limit, reference, moved, cutoff, skin)
        decision = _general_reuse(reference, moved, cutoff, skin)
        if hit:
            hits += 1
            assert (
                decision.reusable and not decision.cell_changed
            ), f"trial {trial}: certified a geometry the general check rejects"
        elif decision.reusable and not decision.cell_changed:
            declined_admits += 1
    # Both outcomes occur, so the battery exercises the certificate's edges.
    assert hits > trials // 4
    assert declined_admits > trials // 20
