"""Neutral construction of the host neighbor graph every frontend shares.

One builder produces the graph a calculator hands to a native evaluator: the
matscipy fast path with an ASE fallback, the 32-bit CSR cardinality guard, the
receiver-major edge order, the edge vectors and distances measured from that
order, and the skin predicate that decides whether a cached graph still covers
the current geometry.  Families differ in what they do *with* the graph (which
evaluator consumes it, which device tier builds it), never in how the host
graph is built, so this module names no family and holds no family value.

The module also owns the neighbor-backend request rules every frontend
shares: the ``SYMMETRIX_NEIGHBOR_BACKEND`` request, the conditions under which
the native Kokkos periodic builder may own a graph, and the size-and-space
rule that decides between that builder and the host builder.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from functools import cached_property

import numpy as np

try:
    from matscipy.neighbours import neighbour_list as _fast_neighbor_list
except ImportError:  # pragma: no cover - exercised by the ASE fallback
    logging.warning("Symmetrix using slow ase.neighborlist.neighbor_list")
    _fast_neighbor_list = None
from ase.neighborlist import neighbor_list as _ase_neighbor_list

neighbor_list = (
    _ase_neighbor_list if _fast_neighbor_list is None else _fast_neighbor_list
)

__all__ = [
    "AUTOMATIC_KOKKOS_NEIGHBOR_EXECUTION_SPACES",
    "AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS",
    "FixedCellReuseLimit",
    "HostNeighborGraph",
    "INT32_MAX",
    "NEIGHBOR_BACKENDS",
    "NEIGHBOR_EDGE_ORDERS",
    "NEIGHBOR_EDGE_ORDER_ENVIRONMENT_VARIABLE",
    "NeighborReuseDecision",
    "NeighborTopologyReference",
    "build_host_neighbor_graph",
    "device_graph_eligible",
    "host_neighbor_list",
    "edge_vectors",
    "fixed_cell_reuse_holds",
    "fixed_cell_reuse_limit",
    "minimum_image_displacements",
    "neighbor_backend_request",
    "neighbor_list",
    "neighbor_topology_reuse",
    "receiver_major_neighbor_arrays",
    "skin_reuse_holds",
    "validate_graph_cardinality",
    "use_device_neighbor_graph",
]

#: Largest value a 32-bit CSR index can hold.
INT32_MAX = int(np.iinfo(np.int32).max)

#: Environment variable selecting the edge-order policy of the host builder.
NEIGHBOR_EDGE_ORDER_ENVIRONMENT_VARIABLE = "SYMMETRIX_DEBUG_NEIGHBOR_EDGE_ORDER"
NEIGHBOR_EDGE_ORDERS = frozenset(("receiver-major", "canonical"))

#: Fraction of the skin a cached graph may be displaced before it is rebuilt.
SKIN_REUSE_FRACTION = 0.5

#: Accepted values of ``SYMMETRIX_NEIGHBOR_BACKEND``.
NEIGHBOR_BACKENDS = frozenset(("automatic", "host", "kokkos"))

#: Under ``automatic``, the native builder owns a graph from this many atoms
#: and only on these Kokkos execution spaces.
AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS = 512
AUTOMATIC_KOKKOS_NEIGHBOR_EXECUTION_SPACES = frozenset(("Cuda", "HIP"))

#: The MH0 staged route builds every geometry from the graph it prepared, so
#: the native builder owns its graph at any cell size.  The whole-module
#: route keeps :data:`AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS`.
STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS = 1


@dataclass(frozen=True)
class NeighborTopologyReference:
    """Geometry snapshots needed to decide whether a topology is reusable."""

    atomic_numbers: np.ndarray
    pbc: np.ndarray
    topology_cell: np.ndarray
    topology_reference_positions: np.ndarray
    topology_fractional_positions: np.ndarray
    cell: np.ndarray
    reference_positions: np.ndarray


@dataclass(frozen=True)
class NeighborReuseDecision:
    """Outcome and geometry updates from a topology-reuse check.

    ``maximum_displacement`` bounds the largest displacement from the list
    build in the selected images, after affine deformation of the cell.
    It is ``None`` when the check rejected the geometry before measuring or a
    :class:`FixedCellReuseLimit` certified the reuse without the check.
    On reuse, ``geometry_reference_positions`` contains the current positions
    in the images selected by the coverage check. Use them with the original
    edge shifts, without wrapping a second time. ``displacements`` is the
    corresponding update from the previous geometry reference at a fixed cell.
    A bound-only caller can retain cell_limit until the cell or list changes.
    """

    reusable: bool
    cell_changed: bool
    maximum_displacement: float | None
    geometry_reference_positions: np.ndarray | None
    inverse_cell: np.ndarray | None
    displacements: np.ndarray | None = None
    cell_limit: FixedCellReuseLimit | None = None


def minimum_image_displacements(
    positions, reference_positions, cell, pbc, *, aligned_out=None, inverse_cell=None
) -> np.ndarray | None:
    """Return displacement vectors, wrapping axes declared periodic.

    If supplied, fill ``aligned_out`` with positions in the selected images.
    Preserve the input coordinates for zero shifts. Fully periodic batches
    may supply (N, 1, 3) positions with (N, 3, 3) cells and inverses.
    Pass inverse_cell only when it is the inverse of this cell.
    A periodic cell must be invertible even when only some axes are periodic.
    ``None`` reports that no well-defined minimum-image displacement exists.
    """

    displacements = np.asarray(positions) - np.asarray(reference_positions)
    pbc = np.asarray(pbc, dtype=bool)
    if pbc.any():
        if inverse_cell is None:
            try:
                inverse_cell = np.linalg.inv(np.asarray(cell))
            except np.linalg.LinAlgError:
                return None
        images = displacements @ inverse_cell
        np.rint(images, out=images)
        if not pbc.all():
            images[:, ~pbc] = 0.0
        if images.any():
            aligned = np.subtract(positions, images @ cell, out=aligned_out)
            return aligned - reference_positions
    if aligned_out is not None:
        np.copyto(aligned_out, positions)
    return displacements


def _maximum_norm(vectors):
    vectors = np.asarray(vectors)
    if len(vectors) == 0:
        return 0.0
    return float(np.sqrt(np.einsum("ij,ij->i", vectors, vectors).max()))


def neighbor_topology_reuse(
    *,
    reference: NeighborTopologyReference,
    atomic_numbers,
    positions,
    cell,
    pbc,
    cutoff,
    skin,
    bound_only: bool = False,
    limit: FixedCellReuseLimit | None = None,
) -> NeighborReuseDecision:
    """Decide whether a cached neighbor topology still covers a geometry.

    The list build fixes the reference image for each atom. A geometry
    refresh never resets its displacement allowance. ``bound_only`` omits
    incremental displacements for callers using the aligned positions.
    A previous decision's limit is valid only for that list and cell.
    """

    atomic_numbers = np.asarray(atomic_numbers, dtype=int)
    positions = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    pbc = np.asarray(pbc, dtype=bool)
    cell_changed = not np.array_equal(cell, reference.cell)
    incompatible = (
        not np.array_equal(atomic_numbers, reference.atomic_numbers)
        or not np.array_equal(pbc, reference.pbc)
        or positions.shape != reference.reference_positions.shape
    )
    if incompatible:
        return NeighborReuseDecision(False, cell_changed, None, None, None)

    fractional = reference.topology_fractional_positions
    bulk = pbc.all() and fractional.shape == positions.shape
    origin = reference.topology_reference_positions
    contraction = 1.0
    if bulk and limit is not None and limit.matches(reference, cell, cutoff, skin):
        origin = limit.origin
        contraction = limit.contraction
        inverse = limit.inverse_cell
    else:
        limit = None
        deformed = not np.array_equal(cell, reference.topology_cell)
        if not bulk and (cell_changed or deformed):
            return NeighborReuseDecision(False, cell_changed, None, None, None)
        try:
            inverse = np.linalg.inv(cell) if cell_changed else None
            if deformed:
                origin = fractional @ cell
                deformation = np.linalg.solve(cell, reference.topology_cell)
                contraction = float(np.linalg.norm(deformation, ord=2))
        except np.linalg.LinAlgError:
            return NeighborReuseDecision(False, cell_changed, None, None, None)

    if bulk and bound_only and (not cell_changed or limit is not None):
        component = float(np.abs(positions - origin).max(initial=0.0))
        bound = component * math.sqrt(3.0)
        if (limit is not None and component < limit.maximum_displacement) or (
            origin is reference.topology_reference_positions
            and cutoff + 2.0 * bound <= cutoff + skin
        ):
            return NeighborReuseDecision(
                True,
                cell_changed,
                bound,
                positions,
                inverse if cell_changed else None,
                cell_limit=limit,
            )

    aligned = np.empty_like(positions)
    motion = minimum_image_displacements(
        positions, origin, cell, pbc, aligned_out=aligned, inverse_cell=inverse
    )
    if motion is None:
        return NeighborReuseDecision(False, cell_changed, None, None, None)
    maximum = _maximum_norm(motion)
    if bulk:
        covered = contraction * (float(cutoff) + 2.0 * maximum) <= float(
            cutoff
        ) + float(skin)
    else:
        covered = skin_reuse_holds(maximum, skin)
    if not covered:
        return NeighborReuseDecision(False, cell_changed, maximum, None, None)

    if cell_changed and limit is None and bound_only:
        limit = FixedCellReuseLimit(
            cell.copy(),
            reference.topology_reference_positions,
            float(cutoff),
            float(skin),
            origin,
            inverse,
            contraction,
        )
    delta = None
    if not cell_changed and not bound_only:
        delta = (
            motion
            if np.array_equal(origin, reference.reference_positions)
            else aligned - reference.reference_positions
        )
    return NeighborReuseDecision(
        True,
        cell_changed,
        maximum,
        aligned,
        inverse if cell_changed else None,
        delta,
        limit,
    )


@dataclass(frozen=True)
class FixedCellReuseLimit:
    """Component bound for zero-image motion at one cell of a retained list.

    The original position array identifies the list. The origin is the
    affine image of the build positions, never the last accepted geometry.
    """

    cell: np.ndarray
    reference_positions: np.ndarray
    cutoff: float
    skin: float
    origin: np.ndarray
    inverse_cell: np.ndarray
    contraction: float

    @classmethod
    def at_build(cls, cell, positions, inverse_cell, cutoff, skin):
        """Use the list's own positions as the origin at unit contraction."""
        return cls(
            cell, positions, float(cutoff), float(skin), positions, inverse_cell, 1.0
        )

    @cached_property
    def maximum_displacement(self) -> float:
        """Compute the component bound only once the cell is held."""
        return float(
            _component_bounds(
                self.cell, self.inverse_cell, self.cutoff, self.skin, self.contraction
            )
        )

    def matches(self, reference, cell, cutoff, skin):
        """Check list identity, geometry and radius before using this limit."""
        return (
            self.reference_positions is reference.topology_reference_positions
            and float(cutoff) == self.cutoff
            and float(skin) == self.skin
            and np.array_equal(cell, self.cell)
        )


#: Relative margin by which the fixed-cell limit stays inside both bounds.
FIXED_CELL_REUSE_MARGIN = 1.0e-6

#: Largest cell condition number for which a fixed-cell limit is issued.
FIXED_CELL_REUSE_MAXIMUM_CONDITION = 1.0e6


def _component_bounds(cell, inverse, cutoff, skin, contraction):
    """Return the safe component limit for one cell or a stack of cells."""
    # A component bound m gives motion <= sqrt(3) m from the affine build.
    # Active vectors map back to lengths <= contraction * (cutoff + 2 * motion).
    # Inverse column sums keep each fractional move below half a cell.
    allowance = (cutoff + skin) / contraction - cutoff
    image_bound = 0.5 / np.abs(inverse).sum(axis=-2).max(axis=-1)
    bound = np.minimum(allowance / (2 * math.sqrt(3.0)), image_bound)
    bound *= 1.0 - FIXED_CELL_REUSE_MARGIN
    covered = contraction * (cutoff + 2 * math.sqrt(3.0) * bound) <= cutoff + skin
    conditioned = np.linalg.cond(cell) <= FIXED_CELL_REUSE_MAXIMUM_CONDITION
    return np.where(covered & conditioned & (bound > 0), bound, 0.0)


def fixed_cell_reuse_limit(
    reference: NeighborTopologyReference, *, cutoff, skin
) -> FixedCellReuseLimit | None:
    """Return the fixed-cell reuse limit of a fully periodic topology.

    ``None`` means the reference has no such limit (partial periodicity, a
    cell already moved away from the topology cell, a singular or
    ill-conditioned cell, or no skin left), and every geometry takes
    :func:`neighbor_topology_reuse`.
    """

    pbc = np.asarray(reference.pbc, dtype=bool)
    cell = np.asarray(reference.topology_cell, dtype=float)
    positions = np.asarray(reference.topology_reference_positions, dtype=float)
    fractional = np.asarray(reference.topology_fractional_positions, dtype=float)
    if (
        pbc.shape != (3,)
        or not np.all(pbc)
        or cell.shape != (3, 3)
        or fractional.shape != positions.shape
        or not np.array_equal(np.asarray(reference.cell, dtype=float), cell)
        or not np.all(np.isfinite(cell))
    ):
        return None
    try:
        inverse_cell = np.linalg.inv(cell)
    except np.linalg.LinAlgError:
        return None
    limit = FixedCellReuseLimit.at_build(
        cell.copy(), reference.topology_reference_positions, inverse_cell, cutoff, skin
    )
    return limit if limit.maximum_displacement > 0.0 else None


def fixed_cell_reuse_holds(
    limit: FixedCellReuseLimit | None,
    *,
    reference,
    atomic_numbers,
    positions,
    cell,
    pbc,
    cutoff,
    skin,
) -> bool:
    """Report whether ``limit`` certifies reuse of ``reference`` for a geometry.

    The reference can be a topology snapshot or the calculator cache
    that owns it. ``True`` implies that :func:`neighbor_topology_reuse` with the same
    ``cutoff`` and ``skin`` reuses the topology without a cell change.
    ``False`` decides nothing; the caller then runs the general check.  The
    limit applies only to the reference and the cutoff and skin it was
    computed for, and only while the reference and current cells both equal
    its cell.
    """

    if limit is None or not limit.matches(reference, cell, cutoff, skin):
        return False
    positions = np.asarray(positions, dtype=float)
    if positions.shape != limit.reference_positions.shape:
        return False
    difference = positions - limit.origin
    np.abs(difference, out=difference)
    return (
        bool(difference.max(initial=0.0) < limit.maximum_displacement)
        and (reference.cell is limit.cell or np.array_equal(reference.cell, limit.cell))
        and np.array_equal(np.asarray(pbc, dtype=bool), reference.pbc)
        and np.array_equal(
            np.asarray(atomic_numbers, dtype=int), reference.atomic_numbers
        )
    )


def validate_graph_cardinality(num_atoms, num_edges):
    """Reject a graph whose node or directed-edge count cannot be a 32-bit CSR.

    The native topology, node, and edge arrays are 32-bit, so a larger graph
    would narrow silently.  Every graph entry point validates before it
    allocates or narrows, and the message names the limit that was exceeded.
    """

    num_atoms = int(num_atoms)
    num_edges = int(num_edges)
    if num_atoms < 0 or num_edges < 0:
        raise ValueError(
            "Neighbor graph atom and directed-edge counts must be non-negative."
        )
    if num_atoms >= INT32_MAX:
        raise ValueError(
            f"Neighbor graph atom count {num_atoms} exceeds the 32-bit CSR "
            f"limit {INT32_MAX - 1}."
        )
    if num_edges > INT32_MAX:
        raise ValueError(
            f"Neighbor graph directed-edge count {num_edges} exceeds the 32-bit "
            f"topology limit {INT32_MAX}."
        )


def receiver_major_neighbor_arrays(receivers, sources, shifts):
    """Return aligned, contiguous edges grouped by receiver.

    Matscipy and ASE already emit ascending receiver indices.  Preserve their
    within-receiver order because direct execution has no source/shift sorting
    requirement.  The canonical mode exists only for numerical A/B diagnosis.
    """

    receivers = np.asarray(receivers, dtype=np.int32).reshape(-1)
    sources = np.asarray(sources, dtype=np.int32).reshape(-1)
    shifts = np.asarray(shifts, dtype=np.int32).reshape((-1, 3))
    if len(receivers) != len(sources) or len(receivers) != len(shifts):
        raise ValueError("Neighbor receiver, source, and shift extents must match.")

    order_policy = os.environ.get(
        NEIGHBOR_EDGE_ORDER_ENVIRONMENT_VARIABLE, "receiver-major"
    )
    if order_policy not in NEIGHBOR_EDGE_ORDERS:
        choices = ", ".join(sorted(NEIGHBOR_EDGE_ORDERS))
        raise ValueError(
            f"{NEIGHBOR_EDGE_ORDER_ENVIRONMENT_VARIABLE} must be one of "
            f"{choices}; got {order_policy!r}."
        )
    if order_policy == "canonical":
        order = np.lexsort(
            (
                shifts[:, 2],
                shifts[:, 1],
                shifts[:, 0],
                sources,
                receivers,
            )
        )
    elif len(receivers) > 1 and np.any(receivers[1:] < receivers[:-1]):
        order = np.argsort(receivers, kind="stable")
    else:
        order = None

    if order is not None:
        receivers = receivers[order]
        sources = sources[order]
        shifts = shifts[order]
    return (
        np.ascontiguousarray(receivers),
        np.ascontiguousarray(sources),
        np.ascontiguousarray(shifts),
    )


def skin_reuse_holds(maximum_displacement, neighbor_skin):
    """Report whether a cached graph still covers a displacement.

    A graph is built at ``cutoff + neighbor_skin``, so it stays valid while no
    atom has moved more than half the skin.  A zero skin means every geometry
    change rebuilds the graph.
    """

    neighbor_skin = float(neighbor_skin)
    if neighbor_skin <= 0.0:
        return False
    return float(maximum_displacement) <= SKIN_REUSE_FRACTION * neighbor_skin


def edge_vectors(positions, cell, receivers, sources, shifts):
    """Return the source-to-receiver vector of every edge.

    The sign convention is fixed here: an edge points from the receiver to the
    source, offset by its periodic shift, exactly as the prepared native
    geometry expects it.
    """

    positions = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float).reshape((3, 3))
    return np.ascontiguousarray(
        positions[sources] - positions[receivers] + shifts @ cell,
        dtype=float,
    )


@dataclass(frozen=True)
class HostNeighborGraph:
    """The host neighbor graph: receiver-major edges and node degrees.

    ``receivers``, ``sources``, and ``shifts`` are the aligned edge arrays, and
    ``num_neigh`` is the receiver degree each node reports.  The arrays are
    contiguous 32-bit tensors, so a native evaluator can consume them without
    narrowing or copying.
    """

    receivers: np.ndarray
    sources: np.ndarray
    shifts: np.ndarray
    num_neigh: np.ndarray

    @property
    def num_edges(self) -> int:
        return int(len(self.receivers))

    def edge_vectors(self, positions, cell):
        """Return the source-to-receiver vector of every edge."""

        return edge_vectors(positions, cell, self.receivers, self.sources, self.shifts)

    def edge_distances(self, positions, cell):
        """Return the length of every edge vector."""

        return np.linalg.norm(self.edge_vectors(positions, cell), axis=1)

    def neighbor_types(self, node_types):
        """Return the source node type of every edge, aligned with the edges."""

        return np.ascontiguousarray(
            np.asarray(node_types, dtype=np.int32)[self.sources],
            dtype=np.int32,
        )


def _fast_path_admits(atoms) -> bool:
    """True when the matscipy fast path can build this cell.

    matscipy's ``neighbour_list`` inverts the cell unconditionally and honours
    ``pbc`` axis by axis, so every invertible cell qualifies — a vacuum-padded
    slab and a molecule in a finite box included, both of which it reproduces
    edge for edge against ASE's implementation.  A cell ASE leaves as zeros, or
    whose vectors do not span space, is singular and stays with ASE, whose
    implementation builds a zero-cell molecule as readily as a crystal.
    """

    cell = getattr(atoms, "cell", None)
    if cell is None:
        return False
    cell = np.asarray(getattr(cell, "array", cell), dtype=float)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        return False
    sign, log_abs_determinant = np.linalg.slogdet(cell)
    return bool(sign) and bool(np.isfinite(log_abs_determinant))


def host_neighbor_list(atoms, cutoff, request="ijS"):
    """Return the host provider's arrays for ``atoms`` at ``cutoff``.

    ``request`` is the neighbor-list format string the caller needs: the graph
    builder asks for ``"ijS"`` and the legacy host geometry path for ``"ijdD"``.

    The fast path serves every finite, invertible cell and honours ``pbc`` axis
    by axis.  The module-level ``neighbor_list`` stays the provider this calls,
    so a caller that substitutes the provider keeps working.  Singular or
    non-finite cells go to ASE, whose implementation builds a zero-cell molecule
    as readily as a crystal; a ``LinAlgError`` from the fast path takes the same
    fallback, so a cell that turns out to be singular never reaches the caller.
    """

    if not _fast_path_admits(atoms):
        return _ase_neighbor_list(request, atoms, float(cutoff))
    try:
        result = neighbor_list(request, atoms, float(cutoff))
    except np.linalg.LinAlgError:
        logging.warning(
            "Symmetrix falling back to ase.neighborlist.neighbor_list: the "
            "matscipy fast path rejected a singular cell"
        )
        return _ase_neighbor_list(request, atoms, float(cutoff))
    if "S" in request and not np.all(atoms.pbc):
        # matscipy can return bin offsets as image shifts for atoms outside
        # nonperiodic cell faces. Only periodic axes can translate an edge.
        shifts = result if request == "S" else result[request.index("S")]
        shifts[:, ~np.asarray(atoms.pbc, dtype=bool)] = 0
    return result


def build_host_neighbor_graph(atoms, cutoff):
    """Build the host neighbor graph of ``atoms`` at ``cutoff``.

    The matscipy fast path is preferred and ASE is the fallback, the 32-bit
    cardinality guard runs before any narrowing, and the edges are returned in
    receiver-major order.  Callers pass the full search radius, which includes
    any skin they intend to cache.
    """

    num_atoms = len(atoms)
    receivers, sources, shifts = host_neighbor_list(atoms, cutoff)
    validate_graph_cardinality(num_atoms, len(receivers))
    receivers, sources, shifts = receiver_major_neighbor_arrays(
        receivers, sources, shifts
    )
    num_neigh = np.asarray(
        np.bincount(receivers, minlength=num_atoms),
        dtype=np.int32,
    )
    return HostNeighborGraph(
        receivers=receivers,
        sources=sources,
        shifts=shifts,
        num_neigh=num_neigh,
    )


def neighbor_backend_request():
    """Return the validated ``SYMMETRIX_NEIGHBOR_BACKEND`` request."""

    request = os.environ.get("SYMMETRIX_NEIGHBOR_BACKEND", "automatic").strip().lower()
    if request not in NEIGHBOR_BACKENDS:
        choices = ", ".join(sorted(NEIGHBOR_BACKENDS))
        raise ValueError(
            f"SYMMETRIX_NEIGHBOR_BACKEND must be one of {choices}; got {request!r}."
        )
    return request


def use_device_neighbor_graph(
    request,
    eligible,
    num_atoms,
    execution_space,
    *,
    minimum_atoms=AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS,
):
    """Decide whether the native builder owns a graph under ``request``.

    ``host`` never does, and an explicit ``kokkos`` request always does when
    ``eligible``; ``automatic`` takes the native builder only on an accelerator
    execution space from ``minimum_atoms`` atoms.  The default is the
    whole-module band :data:`AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS`; the staged
    route passes :data:`STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS`, because
    the native graph serves every size there.
    """

    if not eligible or request == "host":
        return False
    if request == "kokkos":
        return True
    return (
        execution_space in AUTOMATIC_KOKKOS_NEIGHBOR_EXECUTION_SPACES
        and num_atoms >= minimum_atoms
    )


def device_graph_eligible(
    *,
    allow_device_neighbor_graph,
    native_geometry,
    fully_periodic,
    streamed_edges_mode,
    builder_callable,
    device_profile_supported,
) -> bool:
    """Report whether every condition for the native periodic graph holds.

    The builder serves a caller that allows it, a native-geometry evaluation,
    a fully periodic cell, the ``direct`` streamed-edge mode, an evaluator
    that exposes ``_prepare_periodic_factorized_graph``, and an execution
    profile whose schedule the native builder prepares.
    """

    return bool(
        allow_device_neighbor_graph
        and native_geometry
        and fully_periodic
        and streamed_edges_mode == "direct"
        and builder_callable
        and device_profile_supported
    )
