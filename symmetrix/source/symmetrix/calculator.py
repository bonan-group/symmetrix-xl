"""ASE Calculator for symmetrix implementation of equivariant graph neural
network library

This file was written and publicly released by Dr. Noam Bernstein as part of his
work for the U. S. Government, and is not subject to copyright.
"""

import hashlib
import json
import logging
import math
import operator
import os
import sys
import threading
import time
import warnings
import weakref
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
    compare_atoms,
    equal,
)
from ase.data import chemical_symbols
from ase.stress import full_3x3_to_voigt_6_stress

from . import family_registry, neighbor_graph, symmetrix
from .backend_loader import selected_backend as _selected_backend_descriptor
from .corrections import CorrectionPipeline, D3Correction
from .policy import PolicyAdmissionError
from .policy import explicit_stage_recipe as _explicit_stage_recipe
from .policy import concrete_stage_variants as _concrete_stage_variants
from .policy import resolve_policy as _resolve_selection_policy
from .policy import resolve_size_regime as _resolve_size_regime_policy
from .policy import resolved_policy_path as _resolved_policy_path
from .staged_options import (
    radial_schedule_variants,
    read_autotune_report,
    read_r1_schedule_report,
    resolve_staged_options,
)
from .staged_session import StagedSession
from .mace_alchemical import (
    build_alchemical_tile_descriptors,
    expand_alchemical_topology,
    normalize_alchemical,
    resolve_alchemical_config,
    validate_alchemical_model,
)
from .neighbor_graph import (
    FixedCellReuseLimit,
    NeighborReuseDecision,
    NeighborTopologyReference,
    build_host_neighbor_graph,
    fixed_cell_reuse_holds,
    fixed_cell_reuse_limit,
    minimum_image_displacements,
    neighbor_topology_reuse,
    validate_graph_cardinality,
)

_LOGGER = logging.getLogger(__name__)
_FIELD_ADDITIVE_PROPERTIES = ["energy", "free_energy", "energies", "forces", "stress"]
_FIELD_RESPONSE_PROPERTIES = ["polarization", "becs", "polarizability"]
_FIELD_NOT_SET = object()
_LOW_MEMORY_UNSET = object()
_POLAR_OPTION_UNSET = object()
_LES_OPTION_UNSET = object()
_LES_ELECTROSTATICS_OPTIONS = frozenset(("auto", "explicit_sum", "pme"))
_LES_AUTO_PME_ATOM_MODE_THRESHOLD = 2_000_000
_LES_PME_MIN_ORDER = 2
_LES_PME_MAX_ORDER = 6
# The deprecated staged keywords share one sentinel so their default can never
# be read as an explicit request: only a value the caller actually passed
# reaches the family's option table, and an unpassed keyword takes the
# declared default of the option it aliases.
_STAGED_OPTION_UNSET = object()

# Field step of the staged ``polarizability`` and ``becs`` differences, in the
# model's field units, shared so that one set of six perturbed fields serves
# both. Chosen from measured tables on the three MACEField oracle cases
# (water at zero field and under a field, SrTiO3 under a field): stage noise
# enters a difference as ``1 / step`` and the truncation as ``step**2``. The
# water forces reach 291 eV/A, so below 8e-3 the rounding of the force
# reduction moves ``becs`` by more than its halving gate (1e-2), and from
# 5e-2 its truncation does; this step keeps both properties far inside
# their gates and the oracle tolerances (0.005 and 0.05).
_STAGED_RESPONSE_FIELD_STEP = 1.6e-2


def _positive_runtime_integer(value, option):
    """Normalize an integer-valued runtime policy without lossy coercion."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{option} must be a positive integer")
    try:
        normalized = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{option} must be a positive integer") from error
    if normalized <= 0:
        raise ValueError(f"{option} must be a positive integer")
    return normalized


def _validate_les_electrostatics(value):
    if not isinstance(value, str) or value not in _LES_ELECTROSTATICS_OPTIONS:
        raise ValueError(
            "les_electrostatics must be one of 'auto', 'explicit_sum', or 'pme'."
        )
    return value


def _validate_les_pme_mesh(value):
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError("les_pme_mesh must be None or three positive integers")
    try:
        mesh = tuple(
            _positive_runtime_integer(extent, "les_pme_mesh extent") for extent in value
        )
    except TypeError as error:
        raise ValueError(
            "les_pme_mesh must be None or three positive integers"
        ) from error
    if len(mesh) != 3:
        raise ValueError("les_pme_mesh must be None or three positive integers")
    return mesh


def _validate_les_pme_order(value):
    order = _positive_runtime_integer(value, "les_pme_order")
    if order < _LES_PME_MIN_ORDER or order > _LES_PME_MAX_ORDER:
        raise ValueError(
            f"les_pme_order must be between {_LES_PME_MIN_ORDER} and "
            f"{_LES_PME_MAX_ORDER}"
        )
    return order


def _next_fft_smooth_extent(minimum: int) -> int:
    """Return the smallest 7-smooth multiple of 8 at least ``max(16, minimum)``."""

    candidate = max(16, int(minimum))
    candidate = ((candidate + 7) // 8) * 8
    while True:
        reduced = candidate
        for prime in (2, 3, 5, 7):
            while reduced % prime == 0:
                reduced //= prime
        if reduced == 1:
            return candidate
        candidate += 8


def _auto_les_pme_mesh(cell: np.ndarray, dl: float, order: int) -> tuple[int, int, int]:
    """Compute an O(1) Nyquist-safe, FFT-friendly LES PME mesh for ``cell``.

    For every lattice vector ``a_axis`` (including skewed triclinic cells),
    Cauchy-Schwarz bounds every active Miller index ``|n_a| <= floor(||a_a|| / dl)``.
    Sizing each axis to at least ``max(16, order, ceil(4 * ||a_a|| / dl), 2 * count + 2)``
    rounded to a 7-smooth multiple of 8 guarantees smooth B-spline accuracy
    (<= dl / 4 spacing) and unconditionally satisfies the O(1) adequacy fast path.
    """

    if not (math.isfinite(dl) and dl > 0.0):
        raise ValueError("LES reciprocal spacing dl must be finite and positive.")
    extents = []
    for axis in range(3):
        norm = float(np.linalg.norm(cell[axis]))
        if not (math.isfinite(norm) and norm > 0.0):
            raise ValueError(
                "LES particle-mesh requires finite positive lattice vector norms."
            )
        ratio = norm / dl
        scaled = 4.0 * ratio
        if not (math.isfinite(ratio) and math.isfinite(scaled)):
            raise ValueError(
                f"LES reciprocal spacing ratio is non-finite on axis {axis}."
            )
        count = max(1, int(math.floor(ratio)))
        raw = max(16, int(order), int(math.ceil(scaled)), 2 * count + 2)
        extents.append(_next_fft_smooth_extent(raw))
    return (extents[0], extents[1], extents[2])


def _estimate_les_reciprocal_mode_count(cell: np.ndarray, dl: float) -> float:
    """Estimate active half-space reciprocal vectors in O(1): (2*pi/3) * V / dl^3."""

    if not (math.isfinite(dl) and dl > 0.0):
        return 0.0
    volume = abs(float(np.linalg.det(cell)))
    if not (math.isfinite(volume) and volume > 0.0):
        return 0.0
    try:
        estimate = (2.0 * math.pi / 3.0) * (volume / dl) / (dl * dl)
    except OverflowError:
        return float("inf")
    return estimate if math.isfinite(estimate) else float("inf")


# ``streamed_edges`` distinguishes an unset default from an explicit request:
# both select the one direct routing, and only ``"auto"`` records a resolution
# reason.  Every removed execution algorithm is refused by name.
_STREAMED_EDGES_UNSET = object()
_EDGE_GEOMETRY_POLICIES = frozenset(("cartesian-f64-v1", "unit-f32-radius-f64-v1"))
_KERNEL_LAUNCH_POLICIES = frozenset(("automatic", "static"))
_M1_POLYNOMIAL_POLICIES = frozenset(("automatic", "recompute", "retained"))
_EXECUTION_PROFILES = frozenset(("capacity", "speed"))
# The plan ids the MH-0 family declares as its native candidate space.  The
# native debug-plan pin validates a requested id against that same declaration
# and the report lists the declared space, so this Python set is the frontend
# half of one cross-language contract (see
# ``test_declared_plan_space_is_the_cross_language_plan_id_contract``).
_DEBUG_EXECUTION_PLANS = frozenset(
    (
        "mh0-direct-speed",
        "mh0-direct-capacity-retained",
        "mh0-direct-capacity-y-only",
        "mh0-single-layer-tiled-v1",
        "mh0-dual-layer-tiled-v1",
    )
)
_JIT_HOST_EXECUTION_SPACES = frozenset(("Serial", "OpenMP"))
# Every documented streamed-edge spelling this frontend accepts resolves through
# the execution-mode vocabulary the family registry declares.  All of them name
# the one direct routing; that declaration is the single acceptance source, so a
# spelling is added or retired there and nowhere else, and the frontend refuses
# anything outside it by pointing at mace-torch for the reference implementation.
_MODE_VOCABULARY = family_registry.COMPACT_MODE_VOCABULARY
_PREPARED_EXECUTION_MODES = frozenset(("direct",))
_FIXED_WORKSPACE_TILED_PLANS = frozenset(
    ("mh0-single-layer-tiled-v1", "mh0-dual-layer-tiled-v1")
)
_MH1_DENSE_POLICIES = frozenset(("auto", "generated", "vendor_fp32", "vendor_tf32"))
_ATOMBATCH_SOURCE_KEY = "atombatch_source"

# Evaluation ownership. One switch selects the evaluation mode for every
# family: the native whole-module generated evaluation (the default) or the
# staged pipeline. The staged bundle walk is an explicit opt-in in this
# release; the whole-module owner stays the default until the staged route has
# a measured promotion.
_EXECUTION_PIPELINE_ENVIRONMENT_VARIABLE = "SYMMETRIX_EXECUTION_PIPELINE"
_EXECUTION_PIPELINE_STAGED = "staged"
_EXECUTION_PIPELINE_WHOLE_MODULE = "whole-module"
_EXECUTION_PIPELINE_CHOICES = (
    _EXECUTION_PIPELINE_WHOLE_MODULE,
    _EXECUTION_PIPELINE_STAGED,
)
_EXECUTION_PIPELINE_DEFAULT = _EXECUTION_PIPELINE_WHOLE_MODULE
_EXECUTION_PIPELINE_UNSET = object()
_MH1_WALK_ENVIRONMENT_VARIABLE = "SYMMETRIX_MH1_WALK"
_MH1_WALK_NATIVE = "native"
_MH1_WALK_PYTHON = "python"
_MH1_WALK_CHOICES = (_MH1_WALK_NATIVE, _MH1_WALK_PYTHON)
# The families that mount the MH-1 stage sequence in their own bundle and
# drive it from their own native whole-model transaction rather than the
# Python walk: the polar family mounts it as its backbone's stages beside its
# own native global half.
_STAGE_BUNDLE_MOUNTED_FAMILIES = ("MACE_Polar",)
_MH1_WALK_UNSET = object()
# The retained families without policy-v3 cells (MACE_Polar, MACELES) keep
# their target-family dispatch and report no policy resolution.
_POLICY_ADMITTED_MODEL_TYPES = frozenset(("MACE", "MACEField", "MACE_Nonlinear"))

# Compatibility surface used by atombatch 0.1.x.  The implementation lives in
# neighbor_graph so the calculator and external joined-graph callers share the
# same provider and receiver-major ordering policy.
neighbor_list = neighbor_graph.neighbor_list
_matscipy_neighbor_list = neighbor_graph._fast_neighbor_list
_receiver_major_neighbor_arrays = neighbor_graph.receiver_major_neighbor_arrays


# The neighbor-backend request rules are implemented in neighbor_graph so the
# calculator, the staged route, and the corrections pipeline share one
# implementation; these names stay for the callers that import them from here.
_neighbor_backend_request = neighbor_graph.neighbor_backend_request


def _mh1_dense_policy_request():
    request = os.environ.get("SYMMETRIX_MH1_DENSE_POLICY", "auto").strip().lower()
    if request not in _MH1_DENSE_POLICIES:
        choices = ", ".join(sorted(_MH1_DENSE_POLICIES))
        raise ValueError(
            f"SYMMETRIX_MH1_DENSE_POLICY must be one of {choices}; got {request!r}."
        )
    return request


_use_device_neighbor_graph = neighbor_graph.use_device_neighbor_graph


# The canonical staged keys this frontend resolves but never consumes: each
# one is derived from the model's artifact recipe (the policy resolution and
# its concrete stage map) instead, so an explicitly supplied key is refused by
# name naming Pipeline's ``staged`` mapping, the surface that honors them.
_DERIVED_STAGED_OPTIONS = frozenset(("stage_variants", "compile_policy", "policy_cell"))


def _staged_alias_declarations(aliases):
    """Group the deprecated staged keyword requests by declaring family.

    The prefixed keywords predate the family-scoped option table and keep
    working on every model for their deprecation release, so each one resolves
    through the family declaration that publishes it rather than through the
    family the model happened to resolve to.
    """

    declarations = []
    remaining = dict(aliases)
    for entry in family_registry.declared_entries():
        if entry.staged is None:
            continue
        declared = {
            option.alias: remaining.pop(option.alias)
            for option in entry.staged.options
            if option.alias is not None and option.alias in remaining
        }
        if declared:
            declarations.append((entry, declared))
    if remaining:
        raise ValueError(
            "the staged keyword(s) "
            + ", ".join(sorted(remaining))
            + " are not declared by any family entry"
        )
    return declarations


def _policy_backend_key(use_kokkos):
    """The selection-policy backend axis for this configuration.

    ``serial`` is the compiler-free non-compiled evaluator; the Kokkos
    backends key on the loaded native descriptor (``cpu`` normalizes to
    ``host`` so the cells name the execution grade, not the package).
    """

    if not use_kokkos:
        return "serial"
    descriptor = _selected_backend_descriptor()
    backend = str((descriptor or {}).get("backend", "cpu"))
    return "host" if backend == "cpu" else backend


def _mh1_canonical_edge_order(receivers, sources, shifts):
    """The MH1 walk's construction-independent edge order.

    A fully periodic graph can be enumerated by the host neighbor list or by
    the Kokkos builder, and the two enumerate the same directed edges in
    different orders. The MH1 walk is order-sensitive, so eligible graphs are
    emitted in one canonical order, ``(receiver, source, shift)``, which is a
    total order on directed edges. Applying it to an already canonical graph
    is the identity.
    """

    receivers = np.asarray(receivers, dtype=np.int64).reshape(-1)
    sources = np.asarray(sources, dtype=np.int64).reshape(-1)
    shifts = np.asarray(shifts, dtype=np.int64).reshape((-1, 3))
    if len(receivers) != len(sources) or len(receivers) != len(shifts):
        raise ValueError("Neighbor receiver, source, and shift extents must match.")
    return np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], sources, receivers))


def _hashable_identity_input(value):
    """Return a hashable form of one launch-tuning identity input.

    The tuning identity is canonical JSON over nested mappings and sequences;
    this mirrors that structure so a memo lookup can key on it directly.
    """

    if isinstance(value, dict):
        return tuple(
            (str(key), _hashable_identity_input(item))
            for key, item in sorted(value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_hashable_identity_input(item) for item in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _mace_stress_volume(atoms, cutoff=None):
    """Return the volume that normalizes the MACE stress.

    This is the cell volume whenever the cell has one, whatever its
    periodicity, so the stress is the strain derivative of the energy per
    cell volume. A cell without a volume takes the volume mace-torch divides
    by, see :func:`_mace_torch_stress_volume`.
    """

    volume = abs(float(np.linalg.det(np.asarray(atoms.cell.array, dtype=float))))
    if np.isfinite(volume) and volume > 0.0:
        return volume
    return _mace_torch_stress_volume(atoms, cutoff)


def _mace_torch_stress_volume(atoms, cutoff=None):
    """Return the volume mace-torch divides the MACE stress by.

    mace-torch's neighbor search replaces the cell vector of each nonperiodic
    axis by an extent of ``(max|positions| + 1) * 5 * cutoff`` along that axis
    (a zero cell becomes the identity first), and mace-torch divides the virial
    by the volume of that cell. The extent grows with the atoms' distance from
    the origin.
    """

    positions = np.asarray(atoms.positions, dtype=float)
    if positions.size == 0:
        raise ValueError("MACE stress evaluation requires at least one atom.")

    cell = np.array(atoms.cell.array, dtype=float, copy=True)
    if not cell.any():
        cell = np.eye(3, dtype=float)

    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not pbc.all():
        if cutoff is None:
            raise ValueError(
                "MACE nonperiodic stress evaluation requires a finite cutoff."
            )
        scale = (np.max(np.abs(positions)) + 1.0) * 5.0 * float(cutoff)
        identity = np.eye(3, dtype=float)
        for axis, periodic in enumerate(pbc):
            if periodic:
                continue
            cell[axis, :] = scale * identity[axis, :]

    volume = abs(float(np.linalg.det(cell)))
    if not np.isfinite(volume) or volume <= 0.0:
        raise ValueError("MACE stress evaluation requires a finite positive volume.")
    return volume


class _JitRequiredError(RuntimeError):
    pass


@dataclass(frozen=True)
class _JitArtifactAttempt:
    compiler: str
    source: str
    prepare: object
    arguments: dict


@dataclass(frozen=True)
class _FactorizedDeviceBackendPlan:
    backend: str
    target: dict
    normalized_target: object
    policy: str
    selected_compiler: str
    attempt_builders: dict
    loader: object
    ready_attribute: str
    artifact_attribute: str
    metadata: dict
    edge_policy: dict | None
    variant_id: str | None

    def build_attempt(self, compiler):
        return self.attempt_builders[compiler]()


@dataclass
class _NeighborCache:
    atomic_numbers: np.ndarray
    pbc: np.ndarray
    topology_cell: np.ndarray
    topology_reference_positions: np.ndarray
    topology_fractional_positions: np.ndarray
    topology_fractional_xyz: np.ndarray
    cell: np.ndarray
    reference_positions: np.ndarray
    receivers: np.ndarray
    sources: np.ndarray
    shifts: np.ndarray
    reference_xyz: np.ndarray
    inverse_cell: np.ndarray
    node_types: np.ndarray
    num_neigh: np.ndarray
    neigh_types: np.ndarray
    native_geometry_eligible: bool
    fractional_geometry_eligible: bool
    generation: int
    geometry_generation: int
    host_geometry_generation: int
    # Cutoff plus skin of the topology's candidate list.
    list_cutoff: float
    device_graph_generation: int = 0
    device_geometry_generation: int = 0
    num_edges: int = 0
    source_key: tuple[str, int] | None = None
    deferred_distances: np.ndarray | None = None
    deferred_xyz: np.ndarray | None = None
    fixed_cell_reuse: FixedCellReuseLimit | None = None


def _unsupported_atomic_numbers(atomic_numbers, supported):
    """Return, sorted, the atomic numbers present that ``supported`` lacks."""

    atomic_numbers = np.asarray(atomic_numbers).reshape(-1)
    if (
        atomic_numbers.size
        and atomic_numbers.min() >= 0
        and atomic_numbers.max() < len(chemical_symbols)
    ):
        # One counting pass instead of a Python set of every atom.  Counting
        # is limited to the chemical elements: its memory grows with the
        # largest value, so any other value takes the sorting path.
        present = np.flatnonzero(np.bincount(atomic_numbers))
    else:
        present = np.unique(atomic_numbers)
    return sorted(set(present.tolist()) - set(supported))


def _neighbor_topology_reference(cache):
    return NeighborTopologyReference(
        atomic_numbers=cache.atomic_numbers,
        pbc=cache.pbc,
        topology_cell=cache.topology_cell,
        topology_reference_positions=cache.topology_reference_positions,
        topology_fractional_positions=cache.topology_fractional_positions,
        cell=cache.cell,
        reference_positions=cache.reference_positions,
    )


# The decision the general check reaches on a geometry the fixed-cell limit
# certifies: reusable, at the same cell.
_FIXED_CELL_REUSE = NeighborReuseDecision(True, False, None, None, None)


@dataclass
class _ExplicitFactorizedGraphCache:
    generation: int
    num_nodes: int
    node_types: np.ndarray
    num_neigh: np.ndarray
    receivers: np.ndarray
    sources: np.ndarray
    reference_xyz: np.ndarray
    xyz: np.ndarray
    distances: np.ndarray
    sorted_edge_keys: np.ndarray
    sorted_edge_indices: np.ndarray
    edge_keys_unique: bool
    input_num_neigh: np.ndarray
    input_sources: np.ndarray
    input_to_prepared: np.ndarray
    prepared_to_input: np.ndarray
    prepared_missing: np.ndarray
    inactive_xyz: np.ndarray
    input_mapping_identity: bool


@dataclass
class _PendingExplicitSegment:
    positions: np.ndarray
    cell: np.ndarray
    node_types: np.ndarray
    receivers: np.ndarray
    sources: np.ndarray
    shifts: np.ndarray
    cache_generation: int
    source_key: tuple[str, int] | None = None
    geometry_deferred: bool = False


@dataclass
class _ExplicitSegmentGroupCache:
    generation: int
    num_nodes: int
    node_types: np.ndarray
    atom_counts: tuple[int, ...]
    segment_keys: tuple[tuple[str, int] | None, ...]
    edge_identities: list[np.ndarray]
    ignored_edge_identities: list[np.ndarray]
    segment_generations: list[int]
    cells: list[np.ndarray]


def _segment_edge_identities(segment):
    return np.ascontiguousarray(
        np.column_stack(
            (
                segment.receivers,
                segment.sources,
                segment.shifts,
            )
        ),
        dtype=np.int32,
    )


def _row_keys(rows):
    rows = np.ascontiguousarray(rows)
    return rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()


def _segment_identity_distances(segment, identities):
    if len(identities) == 0:
        return np.empty(0, dtype=float)
    receivers = identities[:, 0]
    sources = identities[:, 1]
    xyz = (
        segment.positions[sources]
        - segment.positions[receivers]
        + identities[:, 2:] @ segment.cell
    )
    return np.linalg.norm(xyz, axis=1)


def _materialize_segment_geometry(segments, xyz, distances, cutoff):
    xyz = np.asarray(xyz).reshape((-1, 3))
    distances = np.asarray(distances).reshape(-1)
    edge_offset = 0
    for segment in segments:
        edge_count = len(segment.receivers)
        edge_slice = slice(edge_offset, edge_offset + edge_count)
        vectors = (
            segment.positions[segment.sources]
            - segment.positions[segment.receivers]
            + segment.shifts @ segment.cell
        )
        radii = np.linalg.norm(vectors, axis=1)
        inactive = radii >= float(cutoff)
        if np.any(inactive):
            vectors = np.array(vectors, copy=True)
            vectors[inactive] *= (float(cutoff) / radii[inactive])[:, None]
            radii = np.array(radii, copy=True)
            radii[inactive] = float(cutoff)
        xyz[edge_slice] = vectors
        distances[edge_slice] = radii
        edge_offset += edge_count
    if edge_offset != len(distances):
        raise ValueError("Joined segment geometry extents are inconsistent.")


def _explicit_factorized_union(
    cached,
    num_nodes,
    node_types,
    num_neigh,
    sources,
    xyz,
    distances,
    cutoff,
):
    """Merge a fluctuating explicit edge list into a prepared superset.

    Exact-cutoff neighbor lists can lose and regain boundary edges on adjacent
    MD steps.  Direct execution keeps every edge it has prepared; an absent
    cached edge is placed at the radial cutoff, where its contribution is zero.
    New edges extend the receiver-major topology and require one new schedule.
    """

    node_types = np.ascontiguousarray(node_types, dtype=np.int32)
    num_neigh = np.ascontiguousarray(num_neigh, dtype=np.int32)
    sources = np.ascontiguousarray(sources, dtype=np.int32)
    xyz = np.ascontiguousarray(xyz, dtype=float).reshape((-1, 3))
    distances = np.ascontiguousarray(distances, dtype=float).reshape(-1)
    if int(np.sum(num_neigh, dtype=np.int64)) != len(sources) or len(sources) != len(
        xyz
    ):
        raise ValueError("MACE graph topology and geometry extents are inconsistent.")

    compatible = (
        cached is not None
        and cached.num_nodes == num_nodes
        and np.array_equal(cached.node_types, node_types)
    )
    if (
        compatible
        and np.array_equal(cached.input_num_neigh, num_neigh)
        and np.array_equal(cached.input_sources, sources)
    ):
        ignored = cached.input_to_prepared < 0
        if not np.any(ignored & (distances < float(cutoff))):
            if cached.input_mapping_identity:
                return (
                    cached.receivers,
                    cached.sources,
                    xyz,
                    distances,
                    False,
                    cached.input_to_prepared,
                    cached.reference_xyz,
                )
            np.take(
                xyz,
                cached.prepared_to_input,
                axis=0,
                out=cached.xyz,
            )
            np.take(
                distances,
                cached.prepared_to_input,
                out=cached.distances,
            )
            cached.xyz[cached.prepared_missing] = cached.inactive_xyz
            cached.distances[cached.prepared_missing] = float(cutoff)
            return (
                cached.receivers,
                cached.sources,
                cached.xyz,
                cached.distances,
                False,
                cached.input_to_prepared,
                cached.reference_xyz,
            )

    receivers = np.repeat(
        np.arange(num_nodes, dtype=np.int32), num_neigh.astype(np.int64)
    )
    if not compatible:
        return (
            receivers,
            sources,
            xyz,
            distances,
            True,
            np.arange(len(sources), dtype=np.int64),
            xyz,
        )

    matched_cached = np.full(len(sources), -1, dtype=np.int64)
    # Distinct periodic images of the same atom pair differ by a lattice
    # vector.  This tolerance follows one image through ordinary MD motion but
    # does not alias a newly encountered image onto an old one.
    match_tolerance_sq = max(1.0e-12, (0.25 * float(cutoff)) ** 2)
    current_keys = receivers.astype(np.int64) * int(num_nodes) + sources
    starts = np.searchsorted(cached.sorted_edge_keys, current_keys, side="left")
    ends = np.searchsorted(cached.sorted_edge_keys, current_keys, side="right")
    multiplicities = ends - starts
    best_squared = np.full(len(current_keys), np.inf, dtype=float)

    max_multiplicity = int(multiplicities.max(initial=0))
    for offset in range(max_multiplicity):
        eligible = np.flatnonzero(multiplicities > offset)
        sorted_positions = starts[eligible] + offset
        previous = cached.sorted_edge_indices[sorted_positions]
        delta = cached.reference_xyz[previous] - xyz[eligible]
        squared = np.einsum("ij,ij->i", delta, delta)
        better = squared < best_squared[eligible]
        selected = eligible[better]
        matched_cached[selected] = previous[better]
        best_squared[selected] = squared[better]
    matched_cached[best_squared > match_tolerance_sq] = -1

    # Nearest-image selection is normally one-to-one.  If a disappearing image
    # makes two current edges choose the same cached edge, retain the closer
    # match and treat the other as a genuinely new candidate.
    matched = np.flatnonzero(matched_cached >= 0)
    if len(matched) > 1:
        order = np.lexsort((best_squared[matched], matched_cached[matched]))
        ordered = matched[order]
        duplicate = np.zeros(len(ordered), dtype=bool)
        duplicate[1:] = matched_cached[ordered[1:]] == matched_cached[ordered[:-1]]
        matched_cached[ordered[duplicate]] = -1

    # A rebuilt cutoff-plus-skin list discovers pairs before they contribute to
    # the model.  atombatch clamps those candidates to exactly ``cutoff``;
    # leave them out of the prepared union until they become active instead of
    # rebuilding a schedule for a zero edge.
    new_edges = np.flatnonzero((matched_cached < 0) & (distances < float(cutoff)))
    current_by_cached = np.full(len(cached.sources), -1, dtype=np.int64)
    for current, previous in enumerate(matched_cached):
        if previous >= 0:
            current_by_cached[previous] = current

    norms = np.linalg.norm(cached.reference_xyz, axis=1)
    if not np.isfinite(norms).all() or not (norms > 0.0).all():
        raise ValueError("Cached MACE edge has an invalid displacement vector.")
    output_receivers = np.array(cached.receivers, copy=True)
    output_sources = np.array(cached.sources, copy=True)
    output_xyz = cached.reference_xyz * (float(cutoff) / norms)[:, None]
    output_distances = np.full(len(cached.sources), float(cutoff), dtype=float)
    output_reference_xyz = np.array(cached.reference_xyz, copy=True)
    present = np.flatnonzero(current_by_cached >= 0)
    output_xyz[present] = xyz[current_by_cached[present]]
    output_distances[present] = distances[current_by_cached[present]]
    output_reference_xyz[present] = xyz[current_by_cached[present]]
    if len(new_edges):
        current_to_output = np.array(matched_cached, copy=True)
        current_to_output[new_edges] = len(cached.sources) + np.arange(
            len(new_edges), dtype=np.int64
        )
        output_receivers = np.concatenate((output_receivers, receivers[new_edges]))
        output_sources = np.concatenate((output_sources, sources[new_edges]))
        output_xyz = np.concatenate((output_xyz, xyz[new_edges]), axis=0)
        output_reference_xyz = np.concatenate(
            (output_reference_xyz, xyz[new_edges]), axis=0
        )
        output_distances = np.concatenate(
            (output_distances, distances[new_edges]), axis=0
        )
        receiver_order = np.argsort(output_receivers, kind="stable")
        inverse_order = np.empty(len(receiver_order), dtype=np.int64)
        inverse_order[receiver_order] = np.arange(len(receiver_order), dtype=np.int64)
        mapped = current_to_output >= 0
        current_to_output[mapped] = inverse_order[current_to_output[mapped]]
        output_receivers = output_receivers[receiver_order]
        output_sources = output_sources[receiver_order]
        output_xyz = output_xyz[receiver_order]
        output_distances = output_distances[receiver_order]
        output_reference_xyz = output_reference_xyz[receiver_order]
    else:
        current_to_output = matched_cached

    return (
        np.ascontiguousarray(output_receivers, dtype=np.int32),
        np.ascontiguousarray(output_sources, dtype=np.int32),
        np.ascontiguousarray(output_xyz, dtype=float),
        np.ascontiguousarray(output_distances, dtype=float),
        bool(len(new_edges)),
        np.ascontiguousarray(current_to_output, dtype=np.int64),
        np.ascontiguousarray(output_reference_xyz, dtype=float),
    )


def _to_voigt_stress(stress):
    stress = np.asarray(stress, dtype=float)
    if stress.shape == (3, 3):
        return full_3x3_to_voigt_6_stress(stress)
    if stress.shape == (6,):
        return stress
    raise ValueError("ASE stress must have shape (6,) or (3, 3).")


def _require_matching_jit_generation_version():
    from .jit import JIT_GENERATION_VERSION

    query = getattr(symmetrix, "_required_jit_generation_version", None)
    if not callable(query):
        raise RuntimeError(
            "the native Symmetrix extension predates JIT generation versioning; "
            "rebuild it with the active source tree"
        )
    required = query()
    if isinstance(required, bool) or not isinstance(required, int) or required < 1:
        raise RuntimeError(
            "the native Symmetrix extension reported an invalid required JIT "
            "generation version"
        )
    if required != JIT_GENERATION_VERSION:
        raise RuntimeError(
            "JIT generation version mismatch: native standard modules require "
            f"{required}, but Python generators provide {JIT_GENERATION_VERSION}; "
            "rebuild or reinstall Symmetrix from one source revision"
        )
    return JIT_GENERATION_VERSION


def _factorized_device_backend_plan(
    backend,
    target,
    contract,
    dtype,
    evaluator,
    *,
    apply_edge_weights=False,
    resolve_compiler=True,
):
    if backend == "cuda":
        from .jit import (
            artifact_cache_inputs,
            prepare_execution_cuda_jit_artifact,
            prepare_nvrtc_jit_artifact,
            select_execution_cuda_jit_backend,
            execution_cuda_jit_backend_request,
            execution_cuda_r1_edge_launch_policy,
        )
        from .mace_jit_codegen import (
            R1_ARTIFACT_ENVELOPE,
            render_jit_r1_cuda_module,
            render_jit_r1_cuda_plugin,
            jit_r1_cuda_plugin_metadata,
            factorized_gpu_codegen_identity,
            normalize_jit_r1_contract,
        )

        normalized_target = target.get("compute_capability_code")
        if not isinstance(normalized_target, int):
            dotted = str(target.get("compute_capability", ""))
            major, separator, minor = dotted.partition(".")
            if not separator or not major.isdigit() or not minor.isdigit():
                raise RuntimeError(
                    "the native evaluator reported an invalid CUDA compute capability"
                )
            normalized_target = 10 * int(major) + int(minor)
        policy = (
            execution_cuda_jit_backend_request() if resolve_compiler else "deferred"
        )
        selected_compiler = (
            select_execution_cuda_jit_backend(policy) if resolve_compiler else None
        )
        launch_policy = execution_cuda_r1_edge_launch_policy(
            default_strategy="wave",
            default_logical_subgroup_width=32,
            default_edge_threads_per_block=32,
            default_persistent_blocks_per_compute_unit=8,
        )
        normalized_contract = normalize_jit_r1_contract(contract)
        reverse_edge_tile = (
            64
            if dtype == "float32"
            and evaluator.direct_foundation_requested
            and not evaluator.direct_foundation_pipeline_requested
            and normalized_contract.get("channels") == 128
            and normalized_contract["edge_harmonics"].get("l_max") == 3
            and normalized_contract["source_harmonics"].get("l_max") == 1
            else 0
        )
        metadata = jit_r1_cuda_plugin_metadata(
            contract,
            normalized_target,
            precision=dtype,
            edge_strategy=launch_policy["strategy"],
            edge_logical_subgroup_width=launch_policy["logical_subgroup_width"],
            edge_threads_per_block=launch_policy["edge_threads_per_block"],
            persistent_blocks_per_compute_unit=launch_policy[
                "persistent_blocks_per_compute_unit"
            ],
            apply_edge_weights=apply_edge_weights,
            reverse_edge_tile=reverse_edge_tile,
        )
        edge_policy = {
            "strategy": metadata["edge_strategy"],
            "logical_subgroup_width": metadata["edge_logical_subgroup_width"],
            "threads_per_block": metadata["edge_threads_per_block"],
            "persistent_blocks_per_compute_unit": metadata[
                "persistent_blocks_per_compute_unit"
            ],
        }
        abi = artifact_cache_inputs(metadata, R1_ARTIFACT_ENVELOPE)
        variant_id = (
            f"{metadata['artifact_id']}-edge-{metadata['edge_strategy']}-w"
            f"{metadata['edge_logical_subgroup_width']}-t"
            f"{metadata['edge_threads_per_block']}-b"
            f"{metadata['persistent_blocks_per_compute_unit']}"
        )

        def build_attempt(compiler):
            is_runtime = compiler == "nvrtc"
            renderer = (
                render_jit_r1_cuda_module if is_runtime else render_jit_r1_cuda_plugin
            )
            source = renderer(
                contract,
                normalized_target,
                precision=dtype,
                edge_strategy=metadata["edge_strategy"],
                edge_logical_subgroup_width=metadata["edge_logical_subgroup_width"],
                edge_threads_per_block=metadata["edge_threads_per_block"],
                persistent_blocks_per_compute_unit=metadata[
                    "persistent_blocks_per_compute_unit"
                ],
                apply_edge_weights=apply_edge_weights,
                reverse_edge_tile=reverse_edge_tile,
            )
            generator = (
                "symmetrix.jit.r1-cuda-module-v2"
                if is_runtime
                else "symmetrix.jit.r1-cuda-v3"
            )
            artifact_name = (
                "factorized_cuda_module" if is_runtime else "factorized_cuda_plugin"
            )
            return _JitArtifactAttempt(
                compiler=compiler,
                source=source,
                prepare=(
                    prepare_nvrtc_jit_artifact
                    if is_runtime
                    else prepare_execution_cuda_jit_artifact
                ),
                arguments={
                    "abi": abi,
                    "build": {
                        "generator": generator,
                        "precision": dtype,
                        "contract": metadata,
                        "gpu_codegen": (
                            metadata["gpu_codegen"]
                            if reverse_edge_tile
                            else factorized_gpu_codegen_identity(
                                contract,
                                "cuda",
                                normalized_target,
                                precision=dtype,
                                artifact_kind="module" if is_runtime else "plugin",
                                edge_strategy=metadata["edge_strategy"],
                                edge_logical_subgroup_width=metadata[
                                    "edge_logical_subgroup_width"
                                ],
                                edge_threads_per_block=metadata[
                                    "edge_threads_per_block"
                                ],
                                persistent_blocks_per_compute_unit=metadata[
                                    "persistent_blocks_per_compute_unit"
                                ],
                            )
                        ),
                    },
                    "compute_capability": target,
                    "artifact_name": artifact_name,
                },
            )

        return _FactorizedDeviceBackendPlan(
            backend="cuda",
            target=target,
            normalized_target=normalized_target,
            policy=policy,
            selected_compiler=selected_compiler,
            attempt_builders={
                "nvrtc": lambda: build_attempt("nvrtc"),
                "nvcc": lambda: build_attempt("nvcc"),
            },
            loader=evaluator._load_jit_cuda_plugin,
            ready_attribute="jit_cuda_plugin_ready",
            artifact_attribute="jit_cuda_plugin_artifact_id",
            metadata=metadata,
            edge_policy=edge_policy,
            variant_id=variant_id,
        )

    if backend == "hip":
        from .jit import (
            artifact_cache_inputs,
            normalize_execution_hip_target_identity,
            prepare_execution_hip_jit_artifact,
            prepare_hiprtc_jit_artifact,
            select_execution_hip_jit_backend,
            execution_hip_jit_backend_request,
            execution_hip_r1_edge_launch_policy,
        )
        from .mace_jit_codegen import (
            R1_ARTIFACT_ENVELOPE,
            render_jit_r1_hip_module,
            render_jit_r1_hip_plugin,
            factorized_gpu_codegen_identity,
            factorized_hip_plugin_metadata,
        )

        policy = execution_hip_jit_backend_request() if resolve_compiler else "deferred"
        selected_compiler = (
            select_execution_hip_jit_backend(policy) if resolve_compiler else None
        )
        normalized_target = normalize_execution_hip_target_identity(target)
        launch_policy = execution_hip_r1_edge_launch_policy(
            channels=contract.get("channels")
        )
        metadata = factorized_hip_plugin_metadata(
            contract,
            target,
            precision=dtype,
            edge_strategy=launch_policy["strategy"],
            edge_threads_per_block=launch_policy["edge_threads_per_block"],
            persistent_blocks_per_compute_unit=launch_policy[
                "persistent_blocks_per_compute_unit"
            ],
            apply_edge_weights=apply_edge_weights,
        )
        edge_policy = {
            "strategy": metadata["edge_strategy"],
            "logical_subgroup_width": metadata["edge_logical_subgroup_width"],
            "threads_per_block": metadata["edge_threads_per_block"],
            "persistent_blocks_per_compute_unit": metadata[
                "persistent_blocks_per_compute_unit"
            ],
        }
        abi = artifact_cache_inputs(metadata, R1_ARTIFACT_ENVELOPE)
        variant_id = (
            f"{metadata['artifact_id']}-edge-{metadata['edge_strategy']}-w"
            f"{metadata['edge_logical_subgroup_width']}-t"
            f"{metadata['edge_threads_per_block']}-b"
            f"{metadata['persistent_blocks_per_compute_unit']}"
        )

        def build_attempt(compiler):
            is_runtime = compiler == "hiprtc"
            renderer = (
                render_jit_r1_hip_module if is_runtime else render_jit_r1_hip_plugin
            )
            source = renderer(
                contract,
                target,
                precision=dtype,
                edge_strategy=metadata["edge_strategy"],
                edge_threads_per_block=metadata["edge_threads_per_block"],
                persistent_blocks_per_compute_unit=metadata[
                    "persistent_blocks_per_compute_unit"
                ],
                apply_edge_weights=apply_edge_weights,
            )
            generator = (
                "symmetrix.jit.r1-hip-module-v2"
                if is_runtime
                else "symmetrix.jit.r1-hip-v2"
            )
            artifact_name = (
                "factorized_hip_module" if is_runtime else "factorized_hip_plugin"
            )
            return _JitArtifactAttempt(
                compiler=compiler,
                source=source,
                prepare=(
                    prepare_hiprtc_jit_artifact
                    if is_runtime
                    else prepare_execution_hip_jit_artifact
                ),
                arguments={
                    "abi": abi,
                    "build": {
                        "generator": generator,
                        "precision": dtype,
                        "contract": metadata,
                        "gpu_codegen": factorized_gpu_codegen_identity(
                            contract,
                            "hip",
                            target,
                            precision=dtype,
                            artifact_kind="module" if is_runtime else "plugin",
                            edge_strategy=metadata["edge_strategy"],
                            edge_threads_per_block=metadata["edge_threads_per_block"],
                            persistent_blocks_per_compute_unit=metadata[
                                "persistent_blocks_per_compute_unit"
                            ],
                        ),
                    },
                    "target": target,
                    "artifact_name": artifact_name,
                },
            )

        return _FactorizedDeviceBackendPlan(
            backend="hip",
            target=target,
            normalized_target=normalized_target,
            policy=policy,
            selected_compiler=selected_compiler,
            attempt_builders={
                "hiprtc": lambda: build_attempt("hiprtc"),
                "hipcc": lambda: build_attempt("hipcc"),
            },
            loader=evaluator._load_jit_hip_plugin,
            ready_attribute="jit_hip_plugin_ready",
            artifact_attribute="jit_hip_plugin_artifact_id",
            metadata=metadata,
            edge_policy=edge_policy,
            variant_id=variant_id,
        )

    raise ValueError(f"unsupported Execution R1 device backend: {backend}")


def _factorized_device_installed_plan(
    backend, target, contract, dtype, evaluator, *, apply_edge_weights=False
):
    """Derive exact device R1 identity without selecting or probing a compiler."""

    return _factorized_device_backend_plan(
        backend,
        target,
        contract,
        dtype,
        evaluator,
        apply_edge_weights=apply_edge_weights,
        resolve_compiler=False,
    )


@dataclass
class _CalculationTiming:
    """Wall-clock intervals for one calculator, stored in integer nanoseconds."""

    idle_warning_threshold_ms: float | None
    calls: int = 0
    gaps: int = 0
    gaps_over_threshold: int = 0
    total_calculation_ns: int = 0
    total_idle_ns: int = 0
    max_idle_ns: int = 0
    last_calculation_ns: int = 0
    last_idle_ns: int | None = None
    previous_end_ns: int | None = None

    def record(self, start_ns: int, end_ns: int) -> None:
        self.calls += 1
        self.last_calculation_ns = end_ns - start_ns
        self.total_calculation_ns += self.last_calculation_ns
        previous_end = self.previous_end_ns
        self.previous_end_ns = end_ns
        self.last_idle_ns = None
        if previous_end is None:
            return
        self.gaps += 1
        self.last_idle_ns = start_ns - previous_end
        self.total_idle_ns += self.last_idle_ns
        self.max_idle_ns = max(self.max_idle_ns, self.last_idle_ns)
        threshold = self.idle_warning_threshold_ms
        if threshold is not None and self.last_idle_ns > threshold * 1e6:
            self.gaps_over_threshold += 1
            if self.gaps_over_threshold == 1:
                _LOGGER.warning(
                    "Symmetrix spent %.3f ms between calculate() calls %d and %d "
                    "(threshold %.3f ms). Check ASE integration, observers and "
                    "I/O. Further gaps are counted in calculation_timing_report().",
                    self.last_idle_ns / 1e6,
                    self.calls - 1,
                    self.calls,
                    threshold,
                )

    def report(self) -> dict[str, int | float | None]:
        measured_ns = self.total_calculation_ns + self.total_idle_ns
        return {
            "calls": self.calls,
            "gaps": self.gaps,
            "gaps_over_threshold": self.gaps_over_threshold,
            "idle_warning_threshold_ms": self.idle_warning_threshold_ms,
            "total_calculation_ms": self.total_calculation_ns / 1e6,
            "total_idle_ms": self.total_idle_ns / 1e6,
            "last_calculation_ms": self.last_calculation_ns / 1e6
            if self.calls
            else None,
            "last_idle_ms": self.last_idle_ns / 1e6
            if self.last_idle_ns is not None
            else None,
            "max_idle_ms": self.max_idle_ns / 1e6 if self.gaps else None,
            "idle_fraction": self.total_idle_ns / measured_ns if measured_ns else 0.0,
        }


@dataclass
class _NeighborSkinPolicy:
    width: float
    adaptive: bool
    builds: int = 0
    age: int = 0

    def next_width(self):
        if not self.adaptive:
            return self.width
        return symmetrix._next_neighbor_skin(self.width, self.age)

    def built(self, width):
        self.width = width
        self.builds += 1
        self.age = 0


class Symmetrix(Calculator):
    """ASE calculator for equivariant graph neural-network potentials.

    Parameters
    ----------
    model_file : str or pathlib.Path
        Path to a compact Symmetrix JSON model or a supported MACE
        PyTorch checkpoint. Ordinary-MACE checkpoints are converted on load
        and therefore require ``mace-torch``; compact JSON models do not.
        MACEField checkpoints must be converted to compact JSON before use.
    dtype : {"float32", "float64"}, default="float32"
        Floating-point precision used by the evaluator. Select ``float64``
        explicitly for high-precision calculations.
    streamed_edges : {"auto", "direct"}, default="direct"
        Execution routing for compact MACE models. ``direct`` runs the
        prepared factorized plan and requires its model-specific RTC artifact;
        for capacity specialization, exact installed M0/M1/R0 artifacts take
        precedence and missing contract-backed modules compile at runtime on the
        requested backend. Compilation failures surface instead of silently
        retaining builtin operators or changing backends. ``auto`` selects the
        same direct routing from model capability. Admitted single-layer models
        use built-in direct M0/R0 execution without an R1 stage, although
        capacity planning may still specialize those operators. ``factorized``
        and ``direct_streamed`` alias ``direct`` and preserve the former
        throughput behavior by changing an otherwise-``capacity`` request to
        the ``speed`` profile. Use literal ``direct`` for capacity behavior.
        The former ``reference``, ``non-compiled``, ``materialized``,
        ``generic``, and ``all_interactions`` spellings are refused: Symmetrix
        serves one direct route, so use mace-torch for the reference
        implementation. A family whose evaluator declares no streamed-edge mode
        handshake (the MACE Polar family, whose models do not enter the ordinary
        streamed-edge stack) runs its whole-model surface through the same
        direct routing. This routing is distinct from ``polar_electrostatics``,
        which is runtime boundary policy and is not serialized in the model
        JSON.
    execution_profile : {"capacity", "speed"}, default="capacity"
        Resource objective for direct Kokkos execution. ``capacity`` chooses
        the fastest qualified direct policy estimated to fit the device; when
        all estimates exceed the advisory budget it attempts the smallest
        qualified policy and lets allocation determine feasibility. ``speed``
        always uses the retained throughput policy. The current native report
        is available as :attr:`execution_plan` after graph preparation.
    use_tiled_execution : bool, default=False
        Permit capacity planning to select bounded tiled workspace execution.
        For staged MACE_Nonlinear and MACE_Polar this requests the native
        node tile grid. Polar retains the full graph for its global updates
        and uses the unfactored staged first layer for tiled reverse.
        Pin its row count with execution_staged={"tile_rows": ...}.
        For staged standard MACE this selects the tiled foundation walk.
        Whole-module planning may still choose an untiled plan.
    corrections : sequence, optional
        Add native corrections such as :class:`symmetrix.D3Correction` through
        the loaded Kokkos backend.
    dispersion : bool, default=False
        Deprecated compatibility spelling for one native D3 correction. Use
        ``corrections=[D3Correction(...)]`` instead.
    dispersion_damping : str, default="bj"
        D3 damping function (``zero``, ``bj``, ``zerom``, or ``bjm``).
    dispersion_xc : str, default="pbe"
        Exchange-correlation functional parameterization for D3.
    dispersion_cutoff : float, optional
        D3 cutoff in Angstrom. Defaults to 40 Bohr converted to Angstrom.
    dispersion_device : str, optional
        Deprecated compatibility check. Correction backend selection follows
        the loaded Symmetrix backend.
    low_memory : bool, optional
        Deprecated compatibility spelling. ``True`` maps to
        ``execution_profile="capacity"`` and ``False`` maps to ``"speed"``.
        New callers should use ``execution_profile``.
    _debug_execution_plan : str, optional
        Private development pin for a validated MH-0 internal plan. It is
        recorded in :attr:`execution_plan` and never bypasses artifact or
        low-memory eligibility checks.
        The capacity policy recomputes M1/readout state, reuses dead MH-0
        forward buffers for adjoints, uses compact float32 geometry where
        eligible, and reconstructs spherical-harmonic gradients on admitted
        CUDA, HIP, and generated-host paths. Phi1 remains retained. Float64
        retains Cartesian float64 geometry.
        For Float32 CUDA MACE-MH-1, it selects the
        ``retain-interaction-v1`` node-state policy and the bounded
        ``capacity-v1`` node arena. That policy retains the product reverse
        input, replays only pre-gate state, and uses the retained CUDA node
        schedule. HIP keeps its separately qualified conservative schedule.
        Ordinary MACE and MACEField analytical polarizability and Born-charge
        evaluation reconstruct overwritten forward state before response.
    jit : optional
        Deprecated and ignored. Direct execution requires a model-specific JIT
        specialization. Other execution algorithms do not use JIT.
    m1_polynomial_policy : {"automatic", "recompute", "retained"}, default="automatic"
        M1 polynomial workspace policy. ``automatic`` selects recomputation on
        capable Kokkos Serial, OpenMP, CUDA, or HIP evaluators when one of the
        32-, 16-, or 8-channel tiles fits backend team scratch, and otherwise
        retains polynomial values and adjoints with a diagnostic. ``retained``
        is the explicit rollback; ``recompute`` requests recomputation and
        fails with the required and available scratch bytes when unsupported.
        This policy does not alter standard-versus-runtime M0 selection.
    kernel_launch_policy : {"automatic", "static"}, default="automatic"
        Persistent GPU launch-profile policy. ``automatic`` consumes an
        already validated matching calibration record when one exists and
        otherwise immediately uses the resource-selected module or plugin default.
        It never benchmarks. ``static`` ignores calibration records and is the
        exact rollback to the qualified module or plugin descriptor default.
    execution_staged : mapping, optional
        The staged options this request passes, keyed by the option names the
        model's family entry declares (``state_policy``, ``deterministic``,
        ``tile_rows``, ...). ``None`` resolves every declared default. An
        unknown key, or a key belonging to another family's staged surface,
        raises ``ValueError`` naming the family and its accepted keys. The
        prefixed ``execution_mh0_*``, ``execution_mh1_*``, ``mh1_pipeline_walk``,
        and ``execution_deterministic`` keywords below are deprecated aliases
        of these entries and emit ``DeprecationWarning``.
    execution_mh1_scratch_budget_bytes : int or None, default=None
        Deprecated alias of ``execution_staged={"scratch_budget_bytes": ...}``.
        Maximum compact-phi workspace admitted by the generated MH-1 planner.
        ``None`` preserves retain-all execution. Smaller budgets share a
        phase-local phi buffer and recompute omitted conditioning before reverse.
        Mandatory phase scratch may exceed a budget below the reported minimum.
    execution_mh1_node_state_policy : {"full-retention-v1", "recompute-v1", "reuse-adjoints-v1", "retain-interaction-v1"}, default="full-retention-v1"
        Deprecated alias of ``execution_staged={"node_state_policy": ...}``.
        Node-state storage policy for generated MH-1 CUDA and HIP modules.
        ``recompute-v1`` reduces retained node workspace by recomputing the
        required forward state during reverse execution.
        ``reuse-adjoints-v1`` retains the reverse-required forward state but
        overwrites dead forward-message rows with their adjoints after
        evaluating the density derivative. It avoids recomputation while using
        less memory than full retention. Only the whole-module route
        implements that alias; with ``execution_pipeline="staged"`` the policy
        is refused by name, because the staged buffers are distinct views and
        the policy would retain exactly what ``full-retention-v1`` retains.
        ``retain-interaction-v1`` retains only the product-reverse input,
        reconstructs pre-gate state exactly from retained upstream state, and
        aliases dead forward-message rows with their adjoints. It is selected
        by ``low_memory=True`` for Float32 CUDA MACE-MH-1.
    execution_mh1_node_arena_policy : {"throughput-v1", "capacity-v1"}, default="throughput-v1"
        Deprecated alias of ``execution_staged={"node_arena_policy": ...}``.
        Transient node-arena policy for generated MH-1 execution.
        ``throughput-v1`` uses a wider CUDA arena to reduce repeated node-stage
        launches. On CUDA, ``capacity-v1`` selects the widest 1024-, 768-,
        512-, 384-, or 256-row arena that fits the device-memory budget,
        falling back to 512 rows when memory information is unavailable. Other
        backends retain the conservative 256-row arena. This policy is
        independent of retained node state.
    execution_mh1_tile_mode : {"untiled", "tiled"}, default="untiled"
        Deprecated alias of ``execution_staged={"tile_mode": ...}``.
        Staged MH-1 node-tiling mode. ``tiled`` runs the walk's h stages over
        the fixed per-walk receiver grid instead of the whole node range; it
        is opt-in and not the default.
    execution_mh1_tile_rows : int, default=0
        Deprecated alias of ``execution_staged={"tile_rows": ...}``.
        The staged MH-1 tile grid's row count. ``0`` selects the widest grid
        that fits the recorded device window; a positive value pins the row
        count exactly.
    execution_mh1_l0_route : {"auto", "legacy"}, default="auto"
        Deprecated alias of ``execution_staged={"l0_route": ...}``.
        Staged MH-1 layer-0 route. ``auto`` uses the prepared factored entry
        when one is available. The tiled cursor uses the staged layer-0
        entry for both ``auto`` and ``legacy``.
    execution_mh0_state_policy : {"full-retention-v1", "reuse-adjoints-v1"}, optional
        Deprecated alias of ``execution_staged={"state_policy": ...}``.
        State-storage policy for ordinary direct MH-0 inference. An explicit
        value pins the request: it survives the implied capacity plan and
        the throughput bundle. The default (``None``, stored as
        ``full-retention-v1`` unpinned) owns no route default: the staged
        route reuses dead forward tensors for their adjoints through the
        native predicate whenever its admission conditions hold, except
        staged ``MACELES``, whose charge readout is not reuse-safe and which
        stays on ``full-retention-v1``; whole-module routes keep their
        profile-driven request.
        ``reuse-adjoints-v1`` requires M1 polynomial recomputation. It is
        an expert policy and is incompatible with execution observers and
        parameter gradients. Prefer ``low_memory=True`` for the supported
        policy bundle. Throughput-qualified direct models apply the
        ``reuse-adjoints-v1`` storage policy under both execution profiles;
        enabling execution observers or parameter gradients forces
        ``full-retention-v1``.
    execution_deterministic : bool, default=False
        Deprecated alias of ``execution_staged={"deterministic": ...}``.
        Selects the deterministic overlay on the staged route: the
        ``deterministic`` variant of every reverse radial stage the model's
        stage order declares, with the ordered finalize and stress fold.
        Requires ``execution_pipeline="staged"`` and is refused by name on
        the routes whose stage sets have no deterministic variants in this
        release.
    mh1_pipeline_walk : {"native", "python"} or None, default=None
        Deprecated alias of ``execution_staged={"pipeline_walk": ...}``.
        The MH-1 bundle path's evaluation walk: ``native`` composes one
        forward/reverse pair over a persistent workspace, ``python`` keeps
        the per-call reference walk for comparison and is never selected as
        a fallback. ``None`` keeps the frontend's own precedence: an
        explicit request, then ``SYMMETRIX_MH1_WALK``, then the native
        composition pair.
    edge_geometry_policy : {"cartesian-f64-v1", "unit-f32-radius-f64-v1"}, default="cartesian-f64-v1"
        Active edge-geometry representation for ordinary factorized inference.
        ``unit-f32-radius-f64-v1`` retains float32 unit directions and float64
        radii. It is an opt-in standard MH-0 capacity mode.
    neighbor_skin : float or "auto", default="auto"
        Automatic tuning starts at 0.5 Angstrom. Untiled staged MH0 and
        MACELES adapt up to 1.5 at rebuilds. Other routes keep 0.5.
        A numeric value selects a fixed width.
        Verlet-list skin in Angstrom. Candidate neighbors are built at the
        model cutoff plus this skin and reused until any atom has moved by
        half the skin. Inactive candidates are retained at the exact
        compact-radial cutoff, where their radial contribution is zero, so the
        prepared direct schedule remains stable. Set to zero to rebuild the
        exact neighbor list every call.
    joined_neighbor_skin : float or None, default=None
        Candidate-list skin for source-keyed joined direct batches. ``None``
        uses at least 1 Angstrom while leaving ``neighbor_skin`` unchanged for
        ordinary single-structure calculations. A wider joined skin amortizes
        topology specialization across many independently moving structures;
        it does not change the model cutoff or physical interactions.
    polar_electrostatics : {"auto", "realspace", "periodic", "direct_reciprocal", "pme"}, default="auto"
        Runtime POLAR electrostatics policy. Fully non-periodic input resolves
        ``auto`` to real space; any periodic axis resolves it to the Delivery 1
        direct reciprocal implementation. ``periodic`` is the compatibility
        override for molecule-in-box evaluation. Forced ``pme`` is available
        for fully three-dimensional periodic input on qualified CUDA builds
        with an FFT provider; other backends and partial periodicity remain on
        direct reciprocal space. This setting is evaluator policy and is never
        serialized in the model JSON.
    polar_pme_mesh : sequence of 3 int, default=(64, 64, 64)
        Runtime PME mesh dimensions. This evaluator policy is intentionally
        separate from the solver-neutral model artifact.
    polar_pme_order : int, default=6
        Runtime cardinal B-spline interpolation order for forced PME.
    polar_shared_batches : bool, default=False
        Evaluate the direct-reciprocal or real-space electrostatics of
        compatible batch structures in shared calls. Batches of small
        structures run much faster on GPUs, but results differ from separate
        evaluation by rounding.
    les_electrostatics : {"auto", "explicit_sum", "pme"}, default="auto"
        Runtime MACELES periodic electrostatics solver policy. ``"auto"``
        switches fully periodic systems from ``"explicit_sum"`` to ``"pme"``
        when a particle-mesh FFT provider is available and the analytic
        atom-mode cost reaches the crossover threshold; non-periodic systems
        continue using the non-periodic solver. ``"explicit_sum"`` forces the
        explicit reciprocal sum on periodic systems. ``"pme"`` forces
        particle-mesh Ewald and fails closed on non-periodic/mixed-PBC input or
        builds without an FFT provider. Explicit LES options are rejected on
        non-MACELES models.
    les_pme_mesh : sequence of 3 int or None, default=None
        Optional explicit MACELES PME grid extents ``(nx, ny, nz)``. ``None``
        sizes the grid automatically per cell from ``||a_axis|| / dl`` with
        Nyquist-safe, FFT-friendly extents.
    les_pme_order : int, default=6
        MACELES PME cardinal B-spline interpolation order (between 2 and 6).
    head : str or None, default=None
        Prediction head selected from a multi-head Symmetrix JSON or MACE
        checkpoint. ``None`` uses the JSON's declared default head.
    total_charge, total_spin : float or None, default=None
        The PolarMACE family's graph-level charge and spin targets: the
        values its closed-form Fukui equilibration normalizes the density
        against. ``None`` takes the structure's own ``atoms.info`` entry of the
        same name, then zero. Explicit constructor or post-construction values
        are rejected for a family whose program does not carry this channel.
    fermi_level : float or None, default=None
        The PolarMACE family's graph-level fermi level. ``None`` takes the
        structure's own ``atoms.info["fermi_level"]``, then zero.
    electric_field : array or None, default=None
        Graph-level electric field with shape ``(3,)`` or ``(1, 3)``. It is the
        MACEField coupling's field and the PolarMACE family's external
        field-projection input. ``None`` takes the structure's own
        ``atoms.info["electric_field"]``, then a zero field. Explicit values
        are rejected for families other than MACEField and MACE Polar.

    Attributes
    ----------
    jit_status : str
        Specialization outcome: ``"unresolved"``, ``"loaded"``, ``"built"``,
        ``"cached"``, ``"failed"``, or ``"not_applicable"``. Specialization
        failures raise during construction.
    jit_origin : str or None
        Storage origin of an active generated artifact: ``"prebuilt"``,
        ``"cache"``, or ``"runtime"``. This is not part of artifact identity.
    jit_reason : str or None
        Explanation when specialization is disabled or not applicable.
    jit_artifact_id : str or None
        Contract-derived identity of the active JIT artifact.
    jit_variant_id : str or None
        Model and CUDA execution-policy identity of an active JIT MH-1
        CUDA variant.
    jit_forward_policy, jit_source_policy : dict or None
        Canonical generated MH-1 CUDA partition plans. These remain ``None``
        unless the corresponding plugin compiled and loaded successfully.
    jit_dense_policy : str or None
        Active MH-1 CUDA dense-operation policy. This remains ``None`` unless
        an MH-1 CUDA module compiled and loaded successfully.
    jit_node_state_policy : str or None
        Active generated MH-1 node-state policy. This remains ``None`` unless
        an MH-1 CUDA or HIP module compiled and loaded successfully.
    low_memory_policy : str
        Native whole-bundle selection: ``"disabled"``, ``"pending"``,
        ``"speed"``, ``"capacity-retained"``, or ``"capacity-y-only"``.
        A true ``low_memory`` request may therefore report ``"speed"`` when
        the normal fast path fits current device memory.
    head : str or None
        Selected prediction-head name, or ``None`` for an unnamed legacy JSON.
    available_heads : list[str]
        Prediction heads stored in the JSON.
    electric_field : array or None
        The graph-level electric field the evaluation was told to use: the
        MACEField coupling's field, and the PolarMACE family's external
        field-projection input. ``None`` means the structure's own
        ``atoms.info["electric_field"]`` (or a zero field) is used.

    Notes
    -----
    The PolarMACE family adapter resolves graph-level scalars before its one
    native whole-model transaction, and a changed value re-evaluates the
    structure. Its dipole output is the family program's ``dipole_readout``
    node and is advertised from the compiled program, so the frontend's output
    surface cannot drift from the program the evaluator carries.

    Generated Execution specialization supports ordinary MACE and compatible
    MACE-MH-1-family models on Kokkos Serial, OpenMP, and CUDA builds. Dynamic
    compilation requires a POSIX platform; host plugins use a C++20 compiler
    selected by ``CXX`` (or ``c++``). CUDA R1 specialization uses NVRTC by
    default and accepts the runtime from the ``cuda13`` package extra;
    ``SYMMETRIX_JIT_CUDA_JIT_BACKEND=nvcc`` selects the retained toolkit
    compiler. CUDA R1 and nonlinear MH1 automatic specialization both use
    NVRTC. Runtime NVCC selection remains temporarily available as a deprecated
    explicit compatibility path.
    The cache can be relocated with
    ``SYMMETRIX_JIT_CACHE``. The upstream Execution package is neither
    imported nor required.
    """

    # atombatch 0.1.x calls this hook while maintaining one Symmetrix neighbor
    # cache per trajectory.  Keep it as a static alias of the shared helper.
    _minimum_image_displacements = staticmethod(minimum_image_displacements)

    implemented_properties = list(_FIELD_ADDITIVE_PROPERTIES)
    _calculation_timing: _CalculationTiming | None = None
    #: Compatibility tombstone for callers checking that the retired Python
    #: scientific-program branch is not configured in production.
    _polar_ops = None
    _polar_contract = None
    _polar_shapes = None
    _polar_composition = None
    _macefield_response_properties = list(_FIELD_RESPONSE_PROPERTIES)
    _macefield_eps0 = 8.8541878128e-12 / 1.602176634e-19 / 1e10

    def __init__(
        self,
        model_file,
        dtype="float32",
        *legacy_positional,
        streamed_edges=_STREAMED_EDGES_UNSET,
        execution_profile="capacity",
        use_tiled_execution=False,
        low_memory=_LOW_MEMORY_UNSET,
        _debug_execution_plan=None,
        _defer_direct_jit=False,
        jit=None,
        kernel_launch_policy="automatic",
        m1_polynomial_policy="automatic",
        execution_mh1_scratch_budget_bytes=_STAGED_OPTION_UNSET,
        execution_pipeline=_EXECUTION_PIPELINE_UNSET,
        execution_deterministic=_STAGED_OPTION_UNSET,
        mh1_pipeline_walk=_MH1_WALK_UNSET,
        execution_mh1_node_state_policy=_STAGED_OPTION_UNSET,
        execution_mh1_node_arena_policy=_STAGED_OPTION_UNSET,
        execution_mh1_tile_mode=_STAGED_OPTION_UNSET,
        execution_mh1_tile_rows=_STAGED_OPTION_UNSET,
        execution_mh1_l0_route=_STAGED_OPTION_UNSET,
        execution_mh0_state_policy=_STAGED_OPTION_UNSET,
        execution_staged=None,
        edge_geometry_policy="cartesian-f64-v1",
        neighbor_skin="auto",
        joined_neighbor_skin=None,
        polar_electrostatics=_POLAR_OPTION_UNSET,
        polar_pme_mesh=_POLAR_OPTION_UNSET,
        polar_pme_order=_POLAR_OPTION_UNSET,
        polar_shared_batches=_POLAR_OPTION_UNSET,
        les_electrostatics=_LES_OPTION_UNSET,
        les_pme_mesh=_LES_OPTION_UNSET,
        les_pme_order=_LES_OPTION_UNSET,
        head=None,
        total_charge=_POLAR_OPTION_UNSET,
        total_spin=_POLAR_OPTION_UNSET,
        fermi_level=_POLAR_OPTION_UNSET,
        corrections=None,
        dispersion=False,
        dispersion_damping="bj",
        dispersion_xc="pbe",
        dispersion_cutoff=None,
        dispersion_device=None,
        metal=False,
        alchemical=None,
        **kwargs,
    ):
        explicit_polar_options = {
            name
            for name, value in (
                ("polar_electrostatics", polar_electrostatics),
                ("polar_pme_mesh", polar_pme_mesh),
                ("polar_pme_order", polar_pme_order),
                ("polar_shared_batches", polar_shared_batches),
                ("total_charge", total_charge),
                ("total_spin", total_spin),
                ("fermi_level", fermi_level),
            )
            if value is not _POLAR_OPTION_UNSET
        }
        explicit_les_options = {
            name
            for name, value in (
                ("les_electrostatics", les_electrostatics),
                ("les_pme_mesh", les_pme_mesh),
                ("les_pme_order", les_pme_order),
            )
            if value is not _LES_OPTION_UNSET
        }
        if "electric_field" in kwargs:
            explicit_polar_options.add("electric_field")
        # The deprecated staged keywords are collected before the model is
        # opened so a request is never re-derived from a keyword default: the
        # family's option table resolves these after detection.
        staged_aliases = {}
        for alias, value, unset in (
            (
                "execution_mh0_state_policy",
                execution_mh0_state_policy,
                _STAGED_OPTION_UNSET,
            ),
            ("execution_deterministic", execution_deterministic, _STAGED_OPTION_UNSET),
            ("mh1_pipeline_walk", mh1_pipeline_walk, _MH1_WALK_UNSET),
            (
                "execution_mh1_node_state_policy",
                execution_mh1_node_state_policy,
                _STAGED_OPTION_UNSET,
            ),
            (
                "execution_mh1_node_arena_policy",
                execution_mh1_node_arena_policy,
                _STAGED_OPTION_UNSET,
            ),
            (
                "execution_mh1_tile_mode",
                execution_mh1_tile_mode,
                _STAGED_OPTION_UNSET,
            ),
            (
                "execution_mh1_tile_rows",
                execution_mh1_tile_rows,
                _STAGED_OPTION_UNSET,
            ),
            ("execution_mh1_l0_route", execution_mh1_l0_route, _STAGED_OPTION_UNSET),
            (
                "execution_mh1_scratch_budget_bytes",
                execution_mh1_scratch_budget_bytes,
                _STAGED_OPTION_UNSET,
            ),
        ):
            if value is not unset:
                staged_aliases[alias] = value
        if polar_electrostatics is _POLAR_OPTION_UNSET:
            polar_electrostatics = "auto"
        if polar_pme_mesh is _POLAR_OPTION_UNSET:
            polar_pme_mesh = (64, 64, 64)
        if polar_pme_order is _POLAR_OPTION_UNSET:
            polar_pme_order = 6
        if polar_shared_batches is _POLAR_OPTION_UNSET:
            polar_shared_batches = False
        if total_charge is _POLAR_OPTION_UNSET:
            total_charge = None
        if total_spin is _POLAR_OPTION_UNSET:
            total_spin = None
        if fermi_level is _POLAR_OPTION_UNSET:
            fermi_level = None
        if polar_electrostatics not in {
            "auto",
            "realspace",
            "periodic",
            "direct_reciprocal",
            "pme",
        }:
            raise ValueError(
                "polar_electrostatics must be one of 'auto', 'realspace', "
                "'periodic', 'direct_reciprocal', or 'pme'."
            )
        try:
            polar_pme_mesh = tuple(
                _positive_runtime_integer(value, "polar_pme_mesh extent")
                for value in polar_pme_mesh
            )
        except TypeError as error:
            raise ValueError("polar_pme_mesh must contain three integers") from error
        if len(polar_pme_mesh) != 3:
            raise ValueError("polar_pme_mesh must contain three positive integers")
        polar_pme_order = _positive_runtime_integer(polar_pme_order, "polar_pme_order")
        if les_electrostatics is _LES_OPTION_UNSET:
            les_electrostatics = "auto"
        if les_pme_mesh is _LES_OPTION_UNSET:
            les_pme_mesh = None
        if les_pme_order is _LES_OPTION_UNSET:
            les_pme_order = 6
        les_electrostatics = _validate_les_electrostatics(les_electrostatics)
        les_pme_mesh = _validate_les_pme_mesh(les_pme_mesh)
        les_pme_order = _validate_les_pme_order(les_pme_order)
        # ``use_kokkos`` was the third positional argument and is retired: there
        # is one evaluator stack, and the routing is expressed through
        # ``streamed_edges``.  Both legacy forms are rejected explicitly rather
        # than silently binding the third positional slot to ``streamed_edges``.
        if legacy_positional or "use_kokkos" in kwargs:
            raise TypeError(
                "use_kokkos has been retired: Symmetrix always executes through "
                "the single Kokkos evaluator stack. Pass "
                "streamed_edges='direct' for the one generated (T3) routing."
            )
        normalized_execution_pipeline = self._normalize_execution_pipeline(
            execution_pipeline
        )
        if alchemical is not None:
            alchemical = normalize_alchemical(alchemical)
            if kwargs.get("first_interaction_residual"):
                raise ValueError(
                    "Alchemical execution does not support first_interaction_residual=True."
                )
            if metal:
                raise ValueError("Alchemical execution does not support Metal.")
            if dispersion:
                raise ValueError(
                    "Alchemical execution does not support dispersion corrections."
                )
            if _debug_execution_plan in _FIXED_WORKSPACE_TILED_PLANS or (
                normalized_execution_pipeline != _EXECUTION_PIPELINE_STAGED
                and (
                    use_tiled_execution
                    or _debug_execution_plan == "foundation-pipeline-v3-tiled"
                )
            ):
                raise ValueError(
                    "Alchemical execution does not support fixed workspace plans "
                    "(use_tiled_execution or a tiled execution plan) on "
                    "whole-module execution."
                )
        self._alchemical = alchemical
        self._alchemical_evaluated_version = None
        self._alchemical_topology = None
        self._alchemical_topology_generation = None
        self._alchemical_native_weight_identity = None
        self.metal_request = bool(metal)
        self.metal_status = "disabled"
        self.metal_device = None
        self.metal_stages = ()
        if self.metal_request:
            # Fail before any model or kernel setup: Metal is an opt-in Apple
            # GPU backend, and CPU and CUDA selection does not involve it.
            # No Metal staged route exists in this release. Refuse the pair by
            # name before any platform or device check so the request is never
            # accepted with Metal silently unused.
            if (
                self._normalize_execution_pipeline(execution_pipeline)
                == _EXECUTION_PIPELINE_STAGED
            ):
                raise ValueError(
                    "metal=True is not available with "
                    "execution_pipeline='staged': no Metal staged route exists "
                    "in this release, so the request would be ignored; use "
                    "execution_pipeline='whole-module'"
                )
            if sys.platform != "darwin":
                raise ValueError(
                    "metal=True is only available on macOS with an Apple GPU; "
                    "on Linux use the CPU or CUDA backend (selected with "
                    "SYMMETRIX_BACKEND) and leave metal unset"
                )
            # Argument errors come before build and device checks.
            if dtype != "float32":
                raise ValueError(
                    "metal=True requires dtype='float32'; Metal has no FP64"
                )
            # Fixed-workspace tiled plans process edges in chunks that the
            # Metal stages do not execute; they are a CUDA capacity feature.
            if (
                use_tiled_execution
                or _debug_execution_plan in _FIXED_WORKSPACE_TILED_PLANS
            ):
                raise ValueError(
                    "metal=True does not support fixed-workspace tiled plans; "
                    "leave use_tiled_execution unset"
                )
            if not getattr(symmetrix, "_metal_supported", lambda: False)():
                raise RuntimeError(
                    "metal=True requires a build with the Metal layer "
                    "(SYMMETRIX_METAL=ON); see docs/user/metal.md"
                )
            ready, reason = getattr(
                symmetrix, "_metal_device_ready", lambda: (True, "")
            )()
            if not ready:
                raise RuntimeError(f"metal=True has no usable Metal GPU: {reason}")
        explicit_corrections = corrections is not None
        correction_configurations = () if corrections is None else tuple(corrections)
        if alchemical is not None and correction_configurations:
            raise ValueError(
                "Alchemical execution does not support additive corrections."
            )
        if dispersion and explicit_corrections:
            raise ValueError(
                "corrections cannot be combined with legacy dispersion=True"
            )
        if dispersion:
            execution_space = getattr(
                symmetrix, "_kokkos_default_execution_space", lambda: None
            )()
            expected_device = {
                "Cuda": "cuda",
                "HIP": "hip",
            }.get(execution_space, "cpu")
            if dispersion_device is not None and dispersion_device != expected_device:
                raise ValueError(
                    "dispersion_device no longer controls backend selection; "
                    "native corrections follow the loaded Symmetrix backend "
                    f"({expected_device!r})"
                )
            warnings.warn(
                "dispersion=True is deprecated; use "
                "corrections=[D3Correction(...)] instead",
                FutureWarning,
                stacklevel=2,
            )
            correction_arguments = {
                "functional": dispersion_xc,
                "damping": dispersion_damping,
            }
            if dispersion_cutoff is not None:
                correction_arguments["cutoff"] = dispersion_cutoff
                correction_arguments["coordination_cutoff"] = min(
                    dispersion_cutoff, 40.0 * units.Bohr
                )
            correction_configurations = (D3Correction(**correction_arguments),)
        self._correction_configurations = correction_configurations
        self.dispersion = bool(dispersion)
        if "execution_mh1_pipeline" in kwargs:
            raise TypeError(
                "execution_mh1_pipeline has been retired with no alias; pass "
                "execution_pipeline='staged' for staged execution, or omit it "
                "for the whole-module default."
            )
        Calculator.__init__(self, **kwargs)
        if dtype not in ["float32", "float64"]:
            raise ValueError(
                f"Unsupported dtype '{dtype}'. Supported dtypes are 'float64' and 'float32'."
            )
        requested_streamed_edges = (
            "direct" if streamed_edges is _STREAMED_EDGES_UNSET else streamed_edges
        )
        if requested_streamed_edges not in _MODE_VOCABULARY.aliases:
            raise ValueError(
                f"streamed_edges={requested_streamed_edges!r} is not supported: "
                "Symmetrix serves one direct route. Pass "
                "streamed_edges='direct' (or 'auto'), or use mace-torch for the "
                "reference implementation."
            )
        canonical_streamed_edges = _MODE_VOCABULARY.canonical_mode(
            requested_streamed_edges
        )
        legacy_streamed_alias = (
            requested_streamed_edges in _MODE_VOCABULARY.alias_spellings
        )
        auto_streamed_edges = requested_streamed_edges == "auto"
        if execution_profile not in _EXECUTION_PROFILES:
            raise ValueError("execution_profile must be 'capacity' or 'speed'.")
        if not isinstance(use_tiled_execution, bool):
            raise ValueError("use_tiled_execution must be a bool.")
        if low_memory is not _LOW_MEMORY_UNSET and not isinstance(low_memory, bool):
            raise ValueError("low_memory must be a bool.")
        if _debug_execution_plan is not None:
            if low_memory is not _LOW_MEMORY_UNSET:
                raise ValueError(
                    "_debug_execution_plan cannot be combined with the legacy "
                    "low_memory argument."
                )
            if (
                _debug_execution_plan not in _DEBUG_EXECUTION_PLANS
                and _debug_execution_plan != "foundation-pipeline-v3-tiled"
            ):
                raise ValueError(
                    "_debug_execution_plan must be one of "
                    f"{sorted(_DEBUG_EXECUTION_PLANS)} or None."
                )
            if canonical_streamed_edges != "direct":
                raise ValueError(
                    "_debug_execution_plan requires streamed_edges='direct'."
                )
            required_profile = (
                "speed" if _debug_execution_plan == "mh0-direct-speed" else "capacity"
            )
            if execution_profile != required_profile:
                raise ValueError(
                    f"{_debug_execution_plan} requires execution_profile={required_profile!r}."
                )
        legacy_low_memory_requested = low_memory is True
        # Compatibility mapping for callers of the former public switch. New
        # code should express intent through execution_profile instead.
        if low_memory is not _LOW_MEMORY_UNSET:
            execution_profile = "capacity" if low_memory else "speed"
        elif legacy_streamed_alias and execution_profile == "capacity":
            # Aliases retain the old throughput-oriented behavior while they
            # remain available as compatibility spellings. The literal direct
            # default is the new capacity-oriented public policy.
            execution_profile = "speed"
        if use_tiled_execution:
            if canonical_streamed_edges != "direct":
                raise ValueError(
                    "use_tiled_execution=True requires streamed_edges='direct'."
                )
            if execution_profile != "capacity":
                raise ValueError(
                    "use_tiled_execution=True requires execution_profile='capacity'."
                )
        if legacy_low_memory_requested:
            if canonical_streamed_edges != "direct":
                raise ValueError("low_memory=True requires streamed_edges='direct'.")
        if alchemical is not None and canonical_streamed_edges != "direct":
            raise ValueError("Alchemical execution requires streamed_edges='direct'.")
        self.execution_profile = execution_profile
        self.use_tiled_execution = use_tiled_execution
        self._debug_execution_plan = _debug_execution_plan
        self._defer_direct_jit = bool(_defer_direct_jit)
        self._direct_jit_configured = False
        self.low_memory_request = (
            execution_profile == "capacity" and canonical_streamed_edges == "direct"
        )

        self.low_memory = False
        self.low_memory_policy = "disabled"
        self.low_memory_selection_reason = "low_memory=False"
        self.edge_geometry_policy = self._normalize_edge_geometry_policy(
            edge_geometry_policy
        )
        normalized_m1_polynomial_policy = self._normalize_m1_polynomial_policy(
            m1_polynomial_policy
        )
        self._auto_neighbor_skin = (
            isinstance(neighbor_skin, str) and neighbor_skin == "auto"
        )
        if self._auto_neighbor_skin:
            neighbor_skin = 0.5
        if (
            isinstance(neighbor_skin, (bool, str))
            or not np.isscalar(neighbor_skin)
            or not np.isfinite(neighbor_skin)
            or neighbor_skin < 0.0
        ):
            raise ValueError("neighbor_skin must be a finite non-negative number.")
        self.neighbor_skin = float(neighbor_skin)
        self._skin_policy = None
        self._joined_neighbor_skin_requested = joined_neighbor_skin is not None
        if joined_neighbor_skin is None:
            joined_neighbor_skin = max(self.neighbor_skin, 1.0)
        if (
            isinstance(joined_neighbor_skin, bool)
            or not np.isscalar(joined_neighbor_skin)
            or not np.isfinite(joined_neighbor_skin)
            or joined_neighbor_skin < self.neighbor_skin
        ):
            raise ValueError(
                "joined_neighbor_skin must be finite and at least neighbor_skin."
            )
        self.joined_neighbor_skin = float(joined_neighbor_skin)
        self._neighbor_cache = None
        self._trajectory_neighbor_caches = {}
        self._trajectory_neighbor_cache_watched = set()
        self.neighbor_cache_build_count = 0
        self.prepared_graph_prepare_count = 0
        self.neighbor_cache_reuse_count = 0
        self.neighbor_cache_geometry_update_count = 0
        self.neighbor_cache_host_geometry_materialization_count = 0
        self.neighbor_graph_backend = "unresolved"
        self._pipeline_neighbor_backend = None
        self._execution_native_geometry_identity = None
        self._execution_native_cell_identity = None
        self._execution_graph_identity = None
        self._execution_graph_native_generation = 0
        self._field_factorized_graph_cache = None
        # Joined direct batches submit explicit edge geometry with ``atoms``
        # unset.  Keep their topology-specialized schedule alive across steps;
        # the edge coordinates are still streamed on every call.
        self._explicit_factorized_graph_cache = None
        self._explicit_segment_group_cache = None
        self._pending_explicit_segments = []
        self._joined_group_fast_geometry_ready = False
        self._deprecate_jit_argument(jit)
        self.streamed_edges_requested = requested_streamed_edges
        self.streamed_edges_alias = (
            requested_streamed_edges if legacy_streamed_alias else None
        )
        self.streamed_edges_resolution_reason = None
        self.jit_policy = "unresolved"
        self.kernel_launch_policy = self._normalize_kernel_launch_policy(
            kernel_launch_policy
        )
        self.m1_polynomial_policy_request = normalized_m1_polynomial_policy
        self.m1_polynomial_policy = "retained"
        self.m1_polynomial_policy_reason = None
        self.mh0_state_policy = "full-retention-v1"
        self.mh0_state_policy_reason = None
        self.kernel_launch_tuning_status = (
            "static" if self.kernel_launch_policy == "static" else "unresolved"
        )
        self.kernel_launch_tuning_cache_key = None
        self.kernel_launch_tuning_reason = None
        self._kernel_launch_tuning_applied_key = None
        # Memo of the last resolved (identity, cache key) pair. The identity is
        # canonical JSON hashed every call otherwise, which costs more than the
        # lookup it guards.
        self._kernel_launch_tuning_memo = {}
        self._kernel_launch_dtype = dtype
        self._dtype = dtype
        self.jit_status = "unresolved"
        self.jit_origin = None
        self.jit_cache_key = None
        self.jit_artifact_path = None
        self.jit_artifact_id = None
        self.jit_compiler_backend = None
        self.jit_compiler_request = None
        self.jit_diagnostics = ()
        self.jit_reason = None
        self._direct_artifact_diagnostic = None
        self.jit_forward_policy = None
        self.jit_source_policy = None
        self.jit_edge_policy = None
        self.jit_dense_policy = None
        self.jit_node_state_policy = None
        self.jit_variant_id = None
        self.jit_operator_modules = {}
        self._macefield_electric_field = None
        self._macefield_response_graph_generation = 0
        self._electric_field = kwargs.get("electric_field", None)
        # The PolarMACE family's graph-level scalar channel: the total charge
        # and spin the Fukui equilibration targets, the fermi level, and the
        # external electric field the field-projection node couples.  They are
        # resolved per evaluation exactly as the MACEField field is (explicit
        # value, then the atoms' own info, then the neutral default), and the
        # last resolution is retained so a changed input invalidates the
        # cached results.
        self._total_charge = total_charge
        self._total_spin = total_spin
        self._fermi_level = fermi_level
        self._polar_graph_inputs = None
        self._explicit_polar_options = frozenset(explicit_polar_options)
        self._explicit_les_options = frozenset(explicit_les_options)
        self._les_testing_override_generation = 0
        self._les_testing_override_active = False
        self.les_electrostatics = les_electrostatics
        self.les_pme_mesh = les_pme_mesh
        self.les_pme_order = les_pme_order
        self._les_solver_diagnostics = {
            "requested_solver": les_electrostatics,
            "resolved_solver": "unresolved",
            "solver_reason": "not_evaluated",
            "pme_mesh": list(les_pme_mesh) if les_pme_mesh is not None else None,
            "pme_order": les_pme_order,
            "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
            "estimated_atom_mode_pairs": 0,
        }
        self.polar_electrostatics = polar_electrostatics
        self.polar_pme_mesh = polar_pme_mesh
        self.polar_pme_order = polar_pme_order
        self.polar_shared_batches = polar_shared_batches
        self.polar_electrostatics_diagnostics = {
            "requested_solver": polar_electrostatics,
            "resolved_solver": "unresolved",
            "solver_reason": "not_evaluated",
            "automatic_atom_count": 0,
            "automatic_reciprocal_mode_count": 0,
            "automatic_reciprocal_mode_count_is_lower_bound": False,
            "automatic_atom_mode_pair_count": 0,
            "automatic_atom_mode_pair_threshold": 40_000_000,
            "n_k": 0,
            "reciprocal_allocation_elements": 0,
            "reciprocal_allocation_bytes": 0,
            "reciprocal_table_elements": 0,
            "reciprocal_table_bytes": 0,
            "particle_mesh_active_bytes": 0,
            "particle_mesh_capacity_bytes": 0,
            "particle_mesh_volume": 0,
            "particle_mesh_shape": [0, 0, 0],
            "particle_mesh_rebuilds": 0,
            "particle_mesh_reuses": 0,
            "particle_mesh_forward_plan_builds": 0,
            "particle_mesh_forward_plan_reuses": 0,
            "particle_mesh_inverse_plan_builds": 0,
            "particle_mesh_inverse_plan_reuses": 0,
            "delta_chain_workspace_bytes": 0,
        }
        from .mp0 import warn_if_mp0

        identity_model_data = self._read_json_model(model_file)
        if identity_model_data is not None:
            warn_if_mp0(identity_model_data.get("compact_radial"))
        if identity_model_data is not None and (
            family_registry.declared_registry().detect(
                model_type=identity_model_data.get("model_type", "MACE")
            )
            is None
        ):
            # Family resolution would report an unknown model_type before the
            # native loader can name the retired format; the radial rejection
            # takes precedence over that validation.
            self._refuse_pair_spline_radials(identity_model_data)
        if (
            normalized_execution_pipeline == _EXECUTION_PIPELINE_STAGED
            and identity_model_data is not None
            and isinstance(identity_model_data.get("model_type", "MACE"), str)
            and isinstance(identity_model_data.get("has_field_coupling", False), bool)
        ):
            json_metadata = {
                "model_type": identity_model_data.get("model_type", "MACE"),
                "has_field_coupling": identity_model_data.get(
                    "has_field_coupling", False
                ),
            }
        else:
            json_metadata = self._json_metadata(model_file)
        if alchemical is not None and json_metadata is not None:
            validate_alchemical_model(
                identity_model_data,
                head=head,
                allow_field_coupling=(
                    normalized_execution_pipeline == _EXECUTION_PIPELINE_STAGED
                ),
            )
        self._model_has_field_coupling = (
            bool(json_metadata.get("has_field_coupling", False))
            if json_metadata is not None
            else False
        )
        self._model_single_layer_readout = (
            bool(json_metadata.get("single_layer_readout", False))
            if json_metadata is not None
            else False
        )
        self._model_has_zbl = (
            bool(identity_model_data.get("has_zbl", False))
            if identity_model_data is not None
            else (
                bool(json_metadata.get("has_zbl", False))
                if json_metadata is not None
                else False
            )
        )

        if not hasattr(symmetrix, "MACEKokkos"):
            raise RuntimeError("Symmetrix was built without Kokkos support.")
        json_model_type = (
            json_metadata.get("model_type", "MACE")
            if json_metadata is not None
            else None
        )
        self._native_model_type = (
            json_model_type if json_model_type is not None else "MACE"
        )
        self._require_metal_model_family()
        MACE = self._native_evaluator_class(
            json_model_type if json_model_type is not None else "MACE",
            dtype,
        )
        # Keep the parsed source through staged admission. Both the JIT
        # identity and the head projection refer to this same model file.
        jit_model_data = (
            identity_model_data
            if normalized_execution_pipeline == _EXECUTION_PIPELINE_STAGED
            else None
        )
        try:
            self.evaluator = MACE(str(model_file), "" if head is None else head)
        except RuntimeError as error:
            if not self._is_native_json_parse_error(error):
                raise
            if json_metadata is not None or str(model_file).lower().endswith(".json"):
                raise
            self._raise_if_macefield_checkpoint(model_file)

            # import this here so that torch/mace support isn't needed if file is already symmetrix json
            from .extract_mace_data import extract_mace_data

            kwargs_extract = {
                k: v for k, v in kwargs.items() if k in ["species", "num_spline_points"]
            }
            if head is not None:
                kwargs_extract["head"] = head
            logging.info(
                f"Converting model from pytorch model to symmetrix dict with {kwargs_extract}"
            )
            data = None
            identity_model_data = None
            import hashlib

            model_stat = Path(model_file).stat()
            cache_key = hashlib.sha256(
                (
                    str(Path(model_file).resolve())
                    + f"|{model_stat.st_size}|{model_stat.st_mtime_ns}|"
                    + json.dumps({"head": head, **kwargs_extract}, sort_keys=True)
                ).encode()
            ).hexdigest()
            extracted_dir = Path.home() / ".cache" / "symmetrix"
            extracted_dir.mkdir(parents=True, exist_ok=True)
            extracted_path = extracted_dir / f"extracted-model-{cache_key}.json"
            if extracted_path.exists():
                data = json.loads(extracted_path.read_text())
                warn_if_mp0(data.get("compact_radial"))
            else:
                data = extract_mace_data(model_file, **kwargs_extract)
                temporary = extracted_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data))
                os.replace(temporary, extracted_path)
            identity_model_data = data
            if alchemical is not None:
                validate_alchemical_model(
                    data,
                    head=head,
                    allow_field_coupling=(
                        normalized_execution_pipeline == _EXECUTION_PIPELINE_STAGED
                    ),
                )
            jit_model_data = data
            self._native_model_type = data.get("model_type", "MACE")
            self._model_single_layer_readout = bool(
                data.get("single_layer_readout", False)
            )
            self._model_has_zbl = bool(data.get("has_zbl", False))
            MACE = self._native_evaluator_class(data.get("model_type", "MACE"), dtype)
            # Keep exactly one persistent extracted JSON file for the session
            # and construct from it, so the staged arm can release the parsed
            # tree and re-read the durable file on the prepare path.
            self._extracted_model_file = str(extracted_path)
            logging.debug(
                "Loading converted model through persistent JSON file %s",
                extracted_path,
            )
            self.evaluator = MACE(str(extracted_path), "" if head is None else head)

        self._model_single_layer_readout = bool(
            getattr(
                self.evaluator,
                "single_layer_readout",
                self._model_single_layer_readout,
            )
        )
        selected_head = getattr(self.evaluator, "selected_head", "")
        self.head = selected_head or None
        self.available_heads = list(getattr(self.evaluator, "available_heads", []))
        if identity_model_data is not None:
            from .prediction_heads import select_prediction_head

            identity_model_data = select_prediction_head(identity_model_data, self.head)

        from .mace_jit_artifact_common import mace_les_evaluator_identity

        model_identity = mace_les_evaluator_identity(
            {} if identity_model_data is None else identity_model_data
        )
        self.model_type = model_identity["model_type"]
        self.mace_les_parameters_sha256 = model_identity["mace_les_parameters_sha256"]
        self.mace_les_evaluator_fingerprint = model_identity[
            "mace_les_evaluator_fingerprint"
        ]
        self._is_mace_les = bool(getattr(self.evaluator, "is_mace_les", False))
        if self._is_mace_les != (self.model_type == "MACELES"):
            raise RuntimeError(
                "native evaluator MACELES identity does not match the selected model"
            )
        self._require_metal_model_family()
        # The family entry is resolved once here, so the prepared-path
        # capability gate on the execution path is an attribute read.
        self._family_entry = family_registry.declared_registry().detect(
            model_type=self._native_model_type
        )
        self._family_frontend_adapter = (
            None
            if self._family_entry is None
            else family_registry.frontend_adapter_of(self._family_entry)
        )
        # Resolve the staged keywords through the option tables the family
        # entries declare.  The detected family's table owns the canonical
        # ``execution_staged`` request and refuses a key it does not publish; a
        # deprecated prefixed keyword keeps working on every model for its
        # deprecation release, so it resolves through the family that publishes
        # it.  The union of the declared defaults fills every knob a family
        # does not declare, which is why these attributes exist for every
        # model.
        if self._family_entry is None:
            raise ValueError(
                f"Unsupported Symmetrix model_type {self._native_model_type!r}."
            )
        if (
            self._family_entry.key == "MACE"
            and "execution_mh1_tile_mode" in staged_aliases
        ):
            raise ValueError(
                "family 'mace' declares no deprecated staged option "
                "'execution_mh1_tile_mode'; pass 'tile_mode' through "
                "execution_staged instead."
            )
        staged_options = {}
        for staged_entry in family_registry.declared_entries():
            if staged_entry.staged is None:
                continue
            staged_options.update(
                resolve_staged_options(staged_entry, None, aliases={})
            )
        alias_declarations = _staged_alias_declarations(staged_aliases)
        staged_options.update(
            resolve_staged_options(
                self._family_entry,
                execution_staged,
                aliases=next(
                    (
                        declared
                        for entry, declared in alias_declarations
                        if entry is self._family_entry
                    ),
                    {},
                ),
            )
        )
        for staged_entry, declared_aliases in alias_declarations:
            if staged_entry is self._family_entry:
                continue
            other_resolved = resolve_staged_options(
                staged_entry, None, aliases=declared_aliases
            )
            for option in staged_entry.staged.options:
                if option.alias in declared_aliases:
                    staged_options[option.name] = other_resolved[option.name]
        # The keys the caller explicitly supplied: ``execution_staged``
        # membership plus the deprecated aliases, never a default the table
        # filled in.  The admission knobs above are derived from the model's
        # artifact recipe instead, so an explicitly supplied one is refused by
        # name rather than accepted and ignored.
        supplied_staged_keys = set(() if execution_staged is None else execution_staged)
        for staged_entry, declared_aliases in alias_declarations:
            supplied_staged_keys.update(
                option.name
                for option in staged_entry.staged.options
                if option.alias in declared_aliases
            )
        derived = _DERIVED_STAGED_OPTIONS.intersection(supplied_staged_keys)
        if derived:
            key = sorted(derived)[0]
            raise ValueError(
                f"the staged option {key!r} is derived from the model's "
                "artifact recipe on the calculator; pass it through "
                "Pipeline's staged mapping to override it"
            )
        self.execution_deterministic = staged_options["deterministic"]
        self._r1_schedule = staged_options["r1_schedule"]
        self._stage_autotune = staged_options["autotune"]
        self.execution_mh1_node_state_policy = staged_options["node_state_policy"]
        self.execution_mh1_node_arena_policy = staged_options["node_arena_policy"]
        self.execution_tile_mode = staged_options["tile_mode"]
        self.execution_mh1_tile_mode = (
            staged_options["tile_mode"]
            if self._native_model_type in ("MACE_Nonlinear", "MACE_Polar")
            else "untiled"
        )
        self.execution_mh1_tile_rows = staged_options["tile_rows"]
        self.execution_mh1_l0_route = staged_options["l0_route"]
        self._execution_mh0_state_policy_explicit = (
            staged_options["state_policy"] is not None
        )
        self.execution_mh0_state_policy = (
            staged_options["state_policy"]
            if staged_options["state_policy"] is not None
            else "full-retention-v1"
        )
        self.execution_tile_atoms = int(staged_options["tile_atoms"])
        self.execution_memory_budget_bytes = int(staged_options["memory_budget_bytes"])
        self._supplied_staged_keys = frozenset(supplied_staged_keys)
        if self.execution_tile_mode != "tile-v4" and (
            self.execution_tile_atoms != 0 or self.execution_memory_budget_bytes != 0
        ):
            raise ValueError(
                "execution_staged options 'tile_atoms' and 'memory_budget_bytes' "
                "require tile_mode='tile-v4'."
            )
        if (
            self._native_model_type in ("MACE_Nonlinear", "MACE_Polar")
            and self.execution_tile_mode == "tile-v4"
            and (
                self.execution_mh1_tile_rows != 0 or "tile_rows" in supplied_staged_keys
            )
        ):
            raise ValueError(
                "execution_staged option 'tile_rows' conflicts with "
                "tile_mode='tile-v4'; use 'tile_atoms' or "
                "'memory_budget_bytes' instead."
            )
        unsupported_family_options = set(self._explicit_polar_options)
        if self._has_native_field_coupling():
            unsupported_family_options.discard("electric_field")
        if self._family_frontend_adapter is None and unsupported_family_options:
            names = ", ".join(sorted(unsupported_family_options))
            raise ValueError(
                f"Polar-only MACE_Polar option(s) {names} were supplied to "
                f"model family {self._native_model_type!r}"
            )
        if not self._is_mace_les and self._explicit_les_options:
            names = ", ".join(sorted(self._explicit_les_options))
            raise ValueError(
                f"LES-only MACELES option(s) {names} were supplied to "
                f"model family {self._native_model_type!r}"
            )
        # The selection-policy cell is data. This port reports it and carries
        # its selected recipe and concrete stage map; it does not re-default
        # the target branch's established execution knobs, which keep their
        # existing public defaults.
        self.policy_resolution = None
        if self._native_model_type in _POLICY_ADMITTED_MODEL_TYPES:
            self.policy_resolution = _resolve_selection_policy(
                model_type=self._native_model_type,
                backend=_policy_backend_key(True),
                precision=dtype,
                execution_profile=(
                    self.execution_profile
                    if self.execution_profile in _EXECUTION_PROFILES
                    else None
                ),
            )
        self._resolved_execution_profile = (
            self.execution_profile
            if self.execution_profile in _EXECUTION_PROFILES
            else None
        )
        self._selection_policy_path = _resolved_policy_path()
        self.size_regime = None
        self.size_regime_resolution = None
        self._size_regime_key = None
        if self.policy_resolution is not None:
            self._log_policy_resolution()
        # Evaluation ownership: one switch for every family. The whole-module
        # owner is this release's default on every backend; staged execution is
        # an explicit opt-in only. The environment variable seeds an unset
        # request; an explicit argument wins over it.
        self.execution_pipeline = self._normalize_execution_pipeline(execution_pipeline)
        self._execution_pipeline_requested = (
            execution_pipeline is not _EXECUTION_PIPELINE_UNSET
            or _EXECUTION_PIPELINE_ENVIRONMENT_VARIABLE in os.environ
        )
        requested_walk = staged_options["pipeline_walk"]
        self.mh1_pipeline_walk = (
            self._normalize_mh1_pipeline_walk()
            if requested_walk is None
            else requested_walk
        )
        if self.mh1_pipeline_walk is None:
            self.mh1_pipeline_walk = _MH1_WALK_NATIVE
        # Resolve the family mechanism and its compiled-stage request once, so
        # a missing implementation or a mismatched target fails before any
        # artifact work and before the streamed-edge routing is settled.
        self.staged_mechanism = None
        self.staged_recipe = None
        self.staged_stage_variants = {}
        self.staged_target = None
        self.staged_selection_reason = None
        self._mh0_staged_session: StagedSession | None = None
        self._mh0_staged_session_thread = None
        self._mh0_staged_pipeline = None
        self._mh0_staged_handle = None
        self._mh0_pipeline_prepared = None
        self._staged_model_data = None
        self._staged_model_file = getattr(self, "_extracted_model_file", None) or str(
            model_file
        )
        if self.execution_pipeline == _EXECUTION_PIPELINE_STAGED:
            # The staged arm can read the durable model file on demand after
            # admission releases the evaluator's parsed model tree.
            set_model_source = getattr(
                self.evaluator, "_set_mh1_model_source_file", None
            )
            if set_model_source is not None:
                set_model_source(self._staged_model_file)
        mh1_tiled_request = (
            self.use_tiled_execution
            and self.execution_pipeline == _EXECUTION_PIPELINE_STAGED
            and self._native_model_type in ("MACE_Nonlinear", "MACE_Polar")
        )
        if mh1_tiled_request:
            if self.mh1_pipeline_walk != _MH1_WALK_NATIVE:
                raise ValueError(
                    "use_tiled_execution=True requires the native MH1 walk"
                )
            if (
                "tile_mode" in supplied_staged_keys
                and self.execution_mh1_tile_mode != "tiled"
            ):
                raise ValueError(
                    "use_tiled_execution=True conflicts with "
                    f"tile_mode={self.execution_mh1_tile_mode!r}"
                )
            self.execution_mh1_tile_mode = "tiled"
            self.execution_tile_mode = "tiled"
        mh0_staged_v3_request = (
            self.execution_pipeline == _EXECUTION_PIPELINE_STAGED
            and self._native_model_type in ("MACE", "MACELES", "MACEField")
            and (self.use_tiled_execution or self.execution_tile_mode == "tile-v3")
        )
        if mh0_staged_v3_request:
            if (
                self.use_tiled_execution
                and "tile_mode" in supplied_staged_keys
                and self.execution_tile_mode != "tile-v3"
            ):
                raise ValueError(
                    "use_tiled_execution=True conflicts with "
                    f"tile_mode={self.execution_tile_mode!r}; pass "
                    "tile_mode='tile-v3' or omit tile_mode for "
                    "foundation-pipeline-v3-tiled."
                )
            self.execution_tile_mode = "tile-v3"
            self.use_tiled_execution = True
        self._configure_staged_pipeline_selection(jit_model_data)
        if (
            self._native_model_type == "MACE_Nonlinear"
            and self._model_has_zbl
            and self.execution_pipeline == _EXECUTION_PIPELINE_STAGED
            and self.mh1_pipeline_walk == _MH1_WALK_PYTHON
        ):
            raise PolicyAdmissionError(
                "the MH1 Python reference walk does not implement ZBL pair "
                "repulsion; select mh1_pipeline_walk='native' for the staged "
                "evaluator-native correction"
            )
        if self.policy_resolution is not None and self.staged_selection_reason is None:
            self.staged_selection_reason = self.policy_resolution.reason
        self._mh1_pipeline_active = False
        self._polar_pipeline_active = False
        self._mh1_pipeline_bundle_source = None
        self._mh1_pipeline_records = {}
        self._mh1_pipeline_model_data = None
        self._mh1_pipeline_target = None
        self._mh1_pipeline_generation = 0
        self._mh1_pipeline_preparation = None
        # The prepared layer-0 entries admitted with the bundle. Keyed by the
        # model identity, sorted species vocabulary, and precision, so a session
        # rebuilt for a new neighbour graph reuses them instead of re-running
        # the 3.80 s Task-1 preparation.
        self._mh1_l0_store = None
        self._mh1_spline_store = None
        self._mh1_pipeline_native = None
        # The retained staged MH-1 session: one Pipeline over this
        # calculator's own evaluator and admitted bundle, reused across
        # calls until its geometry, admission, or owning thread changes.
        self._mh1_session_pipeline = None
        self._mh1_session = None
        self._mh1_session_identity = None
        self._mh1_session_thread = None
        self._mh1_pipeline_prepared = None
        self._mh1_pipeline_packet_extents = None
        if (
            self.low_memory_request
            and not legacy_low_memory_requested
            and not family_registry.supports_surface(
                self._family_entry, self.evaluator, "mode_handshake"
            )
        ):
            # The implied capacity plan is the streamed-edge families' bundle
            # (MH-0's state and edge-geometry policies, MH-1's retained
            # interaction state), selected by the direct default.  A family
            # that declares no mode handshake states its own routing set, so no
            # plan is implied for it; an explicit low_memory request is still
            # refused below.
            self.low_memory_request = False
            self.low_memory_selection_reason = (
                "implied low-memory plan unavailable for family "
                f"{self._family_entry.key!r}; using default execution policies"
            )

        if alchemical is not None:
            # The weight-aware packet surface is the family's own declaration,
            # so a backend that lacks it fails naming the missing method rather
            # than evaluating through an unweighted path.
            family_registry.require_surface(
                self._family_entry, self.evaluator, "alchemical"
            )

        if not bool(
            getattr(self.evaluator, "supports_streamed_edges", True)
        ) and family_registry.supports_surface(
            self._family_entry, self.evaluator, "mode_handshake"
        ):
            # A mode-handshake evaluator without streamed edges (non-fast-path
            # MH1) cannot serve a streamed request; refuse instead of silently
            # downgrading. A family without that handshake states its own
            # routing set.
            raise ValueError(
                f"the {self._native_model_type} evaluator does not support "
                "streamed execution."
            )

        if self.execution_pipeline == _EXECUTION_PIPELINE_STAGED:
            # Staged execution owns the graph and the evaluation; it replaces
            # the direct route rather than layering on another one.  The direct
            # routing is also what supplies the generated whole-model artifact
            # the low-memory admission needs.
            canonical_streamed_edges = "direct"
            # The implied capacity plan is the MH-1 whole-module route's
            # retained node state (or MH-0's state and edge-geometry policies).
            # A mounted family (the polar family) drives its own native
            # transaction and carries no such plan, so it is not converted into
            # a low-memory request here.
            self.low_memory_request = (
                self.execution_profile == "capacity"
                and not legacy_low_memory_requested
                and self._native_model_type != "MACE_Polar"
            )

        # MACE_Nonlinear edge functions also take the element embeddings, so
        # with the cutoff inside the radial basis (apply_cutoff=True) they do
        # not vanish at r_max.  The one direct route keeps the edges up to
        # cutoff + skin and evaluates those beyond r_max at r_max, which is not
        # the trained behavior, so such a model is refused rather than silently
        # evaluated differently; mace-torch is the reference implementation.
        if self._native_model_type == "MACE_Nonlinear" and bool(
            (identity_model_data or {})
            .get("radial_embedding", {})
            .get("apply_cutoff", False)
        ):
            raise ValueError(
                "MACE_Nonlinear models with radial_embedding.apply_cutoff=True "
                "require the reference edge evaluation that Symmetrix no longer "
                "serves. Use mace-torch for the reference implementation, or "
                "pass streamed_edges='direct' with a model trained with "
                "apply_cutoff=False."
            )

        if (
            self.low_memory_request
            and not legacy_low_memory_requested
            and self._native_model_type == "MACE_Nonlinear"
            and dtype != "float32"
        ):
            warnings.warn(
                "The implied low-memory execution plan for MACE_Nonlinear "
                "models requires dtype 'float32'; keeping the default "
                "execution policies for this evaluator. Pass dtype='float32' "
                "to enable the low-memory direct plan.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.low_memory_request = False
            self.low_memory_selection_reason = (
                "implied low-memory plan unavailable for MACE_Nonlinear "
                f"{dtype}; using default execution policies"
            )

        if self.low_memory_request and self._native_model_type not in (
            "MACE",
            "MACELES",
            "MACEField",
            "MACE_Nonlinear",
        ):
            raise ValueError(
                "low_memory=True currently supports MACE, MACELES, MACEField, "
                "and MACE_Nonlinear models."
            )
        if self.low_memory_request:
            if self._native_model_type == "MACE_Nonlinear":
                if dtype != "float32":
                    raise ValueError(
                        "low_memory=True for MACE_Nonlinear requires dtype 'float32'."
                    )
                if not (
                    mh1_tiled_request and "node_state_policy" in supplied_staged_keys
                ):
                    self.execution_mh1_node_state_policy = "retain-interaction-v1"
                self.execution_mh1_node_arena_policy = "capacity-v1"
            else:
                # An explicit argument is a pinned request: it survives this
                # implied plan, which only supplies the low-memory default.
                if not self._execution_mh0_state_policy_explicit:
                    self.execution_mh0_state_policy = "reuse-adjoints-v1"
                self.edge_geometry_policy = (
                    "unit-f32-radius-f64-v1"
                    if dtype == "float32"
                    else "cartesian-f64-v1"
                )

        if family_registry.supports_surface(
            self._family_entry, self.evaluator, "mode_handshake"
        ):
            routing = family_registry.routing_of(
                self._family_entry, canonical_streamed_edges
            )
            if routing is None:
                raise ValueError(
                    f"family {self._family_entry.key!r} serves no "
                    f"streamed_edges={canonical_streamed_edges!r} mode through "
                    "the compact streamed-edge handshake; its declared routings "
                    "are "
                    + ", ".join(route.key for route in self._family_entry.routings)
                    + "."
                )
            self.evaluator.set_streamed_edges(routing.native_mode)
        else:
            # A family that declares no streamed-edge handshake still declares
            # the direct routing.  There is no mode to hand to the evaluator:
            # the routing selects whether the frontend loads its generated
            # subprogram, while the evaluator keeps its native plan.
            routing = family_registry.routing_of(
                self._family_entry, canonical_streamed_edges
            )
            if routing is None:
                raise ValueError(
                    f"family {self._family_entry.key!r} serves no "
                    f"streamed_edges={canonical_streamed_edges!r} routing; its "
                    "declared routings are "
                    + ", ".join(route.key for route in self._family_entry.routings)
                    + "."
                )
        if auto_streamed_edges:
            self.streamed_edges_resolution_reason = (
                "auto selected direct because Symmetrix serves one direct "
                "execution route"
            )
        # The routing is the public vocabulary; the native execution-mode
        # spelling is what the evaluator's own plan and artifact APIs accept, so
        # both are kept.
        self.streamed_edges = routing.key
        self._native_streamed_edges = routing.native_mode
        self.execution_algorithm = routing.key
        self._les_geometry_setter = None
        if self._is_mace_les:
            (self._les_geometry_setter,) = family_registry.require_surface(
                self._family_entry, self.evaluator, "mace_les_geometry"
            )
        fixed_workspace_setter = getattr(
            self.evaluator, "_set_use_tiled_execution", None
        )
        # MH1 sizes its node tiles on the staged workspace at begin_walk.
        # Only MH0 has a fixed-workspace plan on the evaluator itself.
        if (
            self.use_tiled_execution and not mh1_tiled_request
        ) or self._debug_execution_plan == "foundation-pipeline-v3-tiled":
            if not callable(fixed_workspace_setter):
                raise RuntimeError(
                    "use_tiled_execution=True requires a compatible Kokkos evaluator."
                )
            fixed_workspace_setter(True)
        elif callable(fixed_workspace_setter):
            fixed_workspace_setter(False)
        tile_v4_setter = getattr(self.evaluator, "_set_tile_v4_options", None)
        if self.execution_tile_mode == "tile-v4":
            if self.execution_pipeline != _EXECUTION_PIPELINE_STAGED:
                raise ValueError(
                    "tile_mode='tile-v4' requires execution_pipeline='staged'."
                )
            if self._native_model_type in ("MACE", "MACELES", "MACEField"):
                if not callable(tile_v4_setter):
                    raise RuntimeError(
                        "tile_mode='tile-v4' requires a compatible MH0 Kokkos evaluator."
                    )
                tile_v4_setter(
                    True,
                    self.execution_tile_atoms,
                    self.execution_memory_budget_bytes,
                    self.neighbor_skin,
                )
        elif callable(tile_v4_setter):
            tile_v4_setter(False, 0, 0, 0.0)
        native_plan_request = getattr(
            self.evaluator, "_set_execution_plan_request", None
        )
        native_plan_resolve = getattr(self.evaluator, "_resolve_execution_plan", None)
        self._native_execution_plan_available = callable(
            native_plan_request
        ) and callable(native_plan_resolve)
        if (
            self._native_execution_plan_available
            and self.execution_profile in _EXECUTION_PROFILES
        ):
            debug_plan = self._debug_execution_plan
            if debug_plan == "foundation-pipeline-v3-tiled":
                if self.execution_pipeline != "staged":
                    raise ValueError(
                        "foundation-pipeline-v3-tiled requires "
                        "execution_pipeline='staged'."
                    )
                # The tiled request is the fixed-workspace opt-in under
                # staged planning: the debug-plan spelling translates to it
                # rather than a native plan pin, whose vocabulary is the
                # whole-module declared space.
                debug_plan = ""
            native_plan_request(
                self._native_streamed_edges,
                self.execution_profile,
                "" if debug_plan is None else debug_plan,
            )
        self._configure_m1_polynomial_policy()
        launch_policy_setter = getattr(
            self.evaluator, "_set_kernel_launch_policy", None
        )
        if launch_policy_setter is not None:
            launch_policy_setter(self.kernel_launch_policy)
        self._configure_execution_mh1_node_arena_policy()
        if self._defer_direct_jit:
            self._deferred_direct_jit_consumed = False
            self._direct_jit_arguments = {
                "model_file": model_file,
                "model_data": jit_model_data,
                "dtype": dtype,
                "streamed_edges": self._native_streamed_edges,
            }
        else:
            self._configure_jit(
                model_file=model_file,
                model_data=jit_model_data,
                dtype=dtype,
                streamed_edges=self._native_streamed_edges,
            )
        self._configure_staged_pipeline()
        if self.execution_pipeline == _EXECUTION_PIPELINE_STAGED:
            release_model_json = getattr(
                self.evaluator, "_release_staged_model_json", None
            )
            if release_model_json is not None:
                release_model_json()
        if self.metal_request and self._native_model_type == "MACE_Polar":
            self._configure_metal_polar()
        if self.metal_request and self.metal_status != "ready":
            raise RuntimeError(
                "metal=True requires generated direct R1 execution on a host "
                f"backend; JIT status is {self.jit_status!r}"
            )
        # An explicit state policy is pinned before any plan resolution so
        # the native capacity/speed bundle cannot re-derive it.
        self._apply_explicit_mh0_state_policy()
        if not self._defer_direct_jit:
            self._resolve_direct_execution_policy()
        scratch_budget_bytes = staged_options["scratch_budget_bytes"]
        if scratch_budget_bytes is not None:
            setter = getattr(
                self.evaluator, "_set_execution_mh1_scratch_budget_bytes", None
            )
            if setter is None:
                raise ValueError(
                    "execution_mh1_scratch_budget_bytes requires a Kokkos "
                    "MACE-MH-1 evaluator."
                )
            setter(scratch_budget_bytes)
        self.cutoff = self.evaluator.r_cut
        self.implemented_properties = list(type(self).implemented_properties)
        if self._is_mace_les:
            self.implemented_properties.extend(
                ("les_energy", "mace_les_energy", "latent_charges")
            )
        if self._has_native_field_coupling():
            self.implemented_properties.append("node_energy")
            self.implemented_properties.extend(self._macefield_response_properties)
        if self._family_frontend_adapter is not None:
            self._family_frontend_adapter.configure(self)
        self._correction_pipeline = CorrectionPipeline(
            correction_configurations,
            native=symmetrix,
            dtype=self._dtype,
        )
        self._refresh_diagnostics()

    @property
    def alchemical(self):
        """Immutable virtual topology with explicitly mutable slot coefficients."""
        return self._alchemical

    @staticmethod
    def _deprecate_jit_argument(policy):
        if policy is not None:
            warnings.warn(
                "The jit parameter is deprecated and ignored. Direct execution "
                "requires RTC specialization; use mace-torch for the reference "
                "implementation.",
                FutureWarning,
                stacklevel=3,
            )

    @staticmethod
    def _normalize_kernel_launch_policy(policy):
        if policy not in _KERNEL_LAUNCH_POLICIES:
            choices = ", ".join(sorted(_KERNEL_LAUNCH_POLICIES))
            raise ValueError(f"kernel_launch_policy must be one of {choices}.")
        return policy

    @staticmethod
    def _normalize_edge_geometry_policy(policy):
        if not isinstance(policy, str) or policy not in _EDGE_GEOMETRY_POLICIES:
            choices = ", ".join(
                repr(value) for value in sorted(_EDGE_GEOMETRY_POLICIES)
            )
            raise ValueError(f"edge_geometry_policy must be one of {choices}.")
        return policy

    def _log_policy_resolution(self):
        resolution = self.policy_resolution
        _LOGGER.info(
            "selection policy cell %s: profile=%s pipeline=%s walk=%s "
            "compile_policy=%s artifact_recipe=%s stage_variants=%s "
            "promotion=%s/%s (%s)",
            resolution.cell_id,
            self._resolved_execution_profile,
            resolution.pipeline,
            resolution.walk,
            resolution.compile_policy,
            resolution.artifact_recipe,
            dict(resolution.stage_variants),
            resolution.promotion.id,
            resolution.promotion.state,
            resolution.reason,
        )

    def _log_size_regime_resolution(self, resolution):
        """Report the band and its admission - visible, never a silent variant.

        A recorded ``regressed`` admission is a promotion statement, not a
        changed evaluation: the log names the band, the cell that answered and
        the recorded reason at WARNING, so a small-graph evaluation cannot be
        mistaken for a qualified one.
        """

        message = "selection policy " + resolution.report
        if resolution.state == "supported":
            _LOGGER.info("%s", message)
        else:
            _LOGGER.warning("%s", message)

    def _resolve_size_regime(self, num_atoms, num_directed_edges):
        """Resolve the evaluated configuration's size band and admission.

        The policy is data, so the band-specific cell answers when the policy
        declares one for the band and the wildcard cell answers otherwise; the
        resolution is cached per (atoms, directed edges) so a repeated
        evaluation logs once. This step reports, it never switches variants.
        """

        key = (int(num_atoms), int(num_directed_edges))
        if self.policy_resolution is None:
            return None
        if self._size_regime_key == key:
            return self.size_regime_resolution
        resolution = _resolve_size_regime_policy(
            model_type=self.policy_resolution.model_type,
            backend=self.policy_resolution.backend,
            precision=self.policy_resolution.precision,
            property_set=self.policy_resolution.property_set,
            num_atoms=key[0],
            num_directed_edges=key[1],
            execution_profile=(
                self.execution_profile
                if self.execution_profile in _EXECUTION_PROFILES
                else None
            ),
            path=self._selection_policy_path,
        )
        self._size_regime_key = key
        self.size_regime_resolution = resolution
        self.size_regime = resolution.band.name
        self._log_size_regime_resolution(resolution)
        return resolution

    @property
    def size_regime_state(self):
        """The admission state of the last evaluation's size regime."""

        resolution = self.size_regime_resolution
        return None if resolution is None else resolution.state

    @staticmethod
    def _normalize_execution_pipeline(policy):
        """Normalize the evaluation-mode request.

        ``None`` means the argument was left unset: this release's default is
        the whole-module owner. ``staged`` runs the family's staged
        implementation; it is an explicit opt-in. Precedence: an explicit
        argument wins, then ``SYMMETRIX_EXECUTION_PIPELINE``, then the default.
        """

        if policy is _EXECUTION_PIPELINE_UNSET:
            requested = os.environ.get(_EXECUTION_PIPELINE_ENVIRONMENT_VARIABLE)
            if requested is None:
                return _EXECUTION_PIPELINE_DEFAULT
            if requested not in _EXECUTION_PIPELINE_CHOICES:
                raise ValueError(
                    f"{_EXECUTION_PIPELINE_ENVIRONMENT_VARIABLE} must be one of "
                    f"{list(_EXECUTION_PIPELINE_CHOICES)}; got {requested!r}."
                )
            return requested
        if not isinstance(policy, str) or policy not in _EXECUTION_PIPELINE_CHOICES:
            raise ValueError(
                "execution_pipeline must be one of "
                f"{list(_EXECUTION_PIPELINE_CHOICES)}; got {policy!r}."
            )
        return policy

    def start_calculation_timing(
        self, *, idle_warning_threshold_ms: float | None = None
    ):
        """Start a fresh timing window for successful calls to calculate().

        A positive threshold logs the first longer gap in the window. With
        no threshold, the calculator records timings silently. The intervals
        measure host wall time without synchronizing the accelerator.
        """
        if idle_warning_threshold_ms is not None:
            if (
                isinstance(idle_warning_threshold_ms, bool)
                or not isinstance(idle_warning_threshold_ms, Real)
                or not math.isfinite(idle_warning_threshold_ms)
                or idle_warning_threshold_ms <= 0
            ):
                raise ValueError(
                    "idle_warning_threshold_ms must be a positive finite number or None"
                )
            idle_warning_threshold_ms = float(idle_warning_threshold_ms)
        self._calculation_timing = _CalculationTiming(idle_warning_threshold_ms)

    def calculation_timing_report(self) -> dict[str, int | float | None] | None:
        """Return a snapshot of the active timing window, or None when disabled."""
        timing = self._calculation_timing
        return timing.report() if timing is not None else None

    def stop_calculation_timing(self) -> dict[str, int | float | None] | None:
        """Stop recording and return the final snapshot."""
        report = self.calculation_timing_report()
        self._calculation_timing = None
        return report

    def radial_table_cache_report(self) -> dict[str, Any]:
        """Return pair and assembled radial-table cache statistics."""
        report = dict(self.evaluator.radial_table_cache_report())
        store = getattr(self, "_mh1_spline_store", None)
        if store is not None:
            report["launch_set"] = store.report()
        return report

    def set_radial_table_cache_limits(
        self, max_pair_bytes, max_pair_entries, max_set_bytes, max_set_entries
    ):
        """Set the in-memory pair and assembled radial-table cache limits."""
        self.evaluator.set_radial_table_cache_limits(
            max_pair_bytes, max_pair_entries, max_set_bytes, max_set_entries
        )
        store = getattr(self, "_mh1_spline_store", None)
        if store is not None:
            store.set_limits(max_set_bytes, max_set_entries)

    def autotune_report(self) -> dict[str, dict[str, Any]]:
        """Return tuning diagnostics keyed by the tuned stage name."""

        return read_autotune_report(
            getattr(self.evaluator, "foundation_pipeline_report", {})
        )

    def r1_schedule_report(self) -> dict[str, dict[str, Any]]:
        """Return available R1 schedule diagnostics keyed by stage name."""

        return read_r1_schedule_report(
            getattr(self.evaluator, "foundation_pipeline_report", {})
        )

    def _configure_staged_pipeline_selection(self, jit_model_data):
        """Resolve the family mechanism, recipe, variants, and target.

        Availability is the only admission rule: a family or backend whose
        staged machinery does not exist is refused by name, and missing parity
        evidence is never a refusal. The selected family also checks the
        target, precision, and workspace plan before loading a bundle.
        """

        if self.execution_pipeline != _EXECUTION_PIPELINE_STAGED:
            if self._stage_autotune:
                raise ValueError("autotune requires execution_pipeline='staged'")
            if self._r1_schedule != "auto":
                raise ValueError("r1_schedule requires execution_pipeline='staged'")
            if self.execution_deterministic:
                # The switch is a staged-route selection modifier: it has no
                # whole-module meaning, so the combination is refused by name
                # rather than accepted and ignored.
                raise ValueError(
                    "execution_deterministic=True requires "
                    "execution_pipeline='staged': the deterministic stage "
                    "variants are the staged route's opt-in selection; pass "
                    "execution_pipeline='staged' or leave "
                    "execution_deterministic unset."
                )
            if (
                self._native_model_type in ("MACE", "MACELES", "MACEField")
                and self.execution_tile_mode != "untiled"
            ) or self.execution_tile_mode == "tile-v4":
                raise ValueError(
                    f"tile_mode={self.execution_tile_mode!r} requires "
                    "execution_pipeline='staged'."
                )
            return
        family = self._native_model_type
        model_data = jit_model_data
        if model_data is None:
            model_data = self._read_json_model(self._staged_model_file)
        if isinstance(model_data, dict):
            from .prediction_heads import select_prediction_head

            model_data = select_prediction_head(model_data, self.head)
        self._staged_model_data = model_data
        backend = _policy_backend_key(True)

        if family in ("MACE_Nonlinear", "MACE_Polar"):
            if (
                family == "MACE_Nonlinear"
                and self.mh1_pipeline_walk == _MH1_WALK_PYTHON
                and len(model_data["interactions"]) != 2
            ):
                raise PolicyAdmissionError(
                    "The Python reference walk requires two MH1 interactions. "
                    "Use the native staged walk for one or three interactions."
                )
            if family == "MACE_Polar" and self.execution_mh1_tile_mode == "tiled":
                if self.mh1_pipeline_walk != _MH1_WALK_NATIVE:
                    raise ValueError("Tiled Polar requires the native MH1 walk")
                self.execution_mh1_l0_route = "legacy"
            if self.execution_tile_mode == "tile-v4":
                if self.mh1_pipeline_walk != _MH1_WALK_NATIVE:
                    raise ValueError("tile_mode='tile-v4' requires the native MH1 walk")
                if self.alchemical is not None:
                    raise PolicyAdmissionError(
                        "tile_mode='tile-v4' does not support alchemical "
                        "weight-mixing evaluations."
                    )
                num_interactions = len(model_data.get("interactions", ()))
                if num_interactions not in (1, 2, 3):
                    raise PolicyAdmissionError(
                        f"tile_mode='tile-v4' serves 1-, 2-, and 3-layer "
                        f"{family} models only."
                    )
                if family == "MACE_Polar":
                    self.execution_mh1_l0_route = "legacy"
            if self.execution_deterministic:
                # The MH-1 stage set has no deterministic variants, and the
                # ordered finalize/stress fold is an MH-0 staged selection.
                raise ValueError(
                    "execution_deterministic=True is not available for "
                    f"{family} on backend {backend!r}: the MH-1 staged route "
                    "has no deterministic stage variants in this release; "
                    "use execution_pipeline='staged' without "
                    "execution_deterministic, or select "
                    "execution_pipeline='whole-module'."
                )
            self.staged_mechanism = "mh1-bundle"
            recipe = _explicit_stage_recipe(family, backend)
            if recipe is None:
                raise PolicyAdmissionError(
                    "execution_pipeline='staged' is not available for "
                    f"{family} on backend {backend!r}: the selection "
                    "policy admits no explicit MH1 stage-bundle recipe for it"
                )
            self.staged_recipe = recipe.id
            self.staged_stage_variants = dict(_concrete_stage_variants(recipe))
            self.staged_target = self._mh1_pipeline_bundle_target()
            if self.staged_target is None:
                raise PolicyAdmissionError(
                    "execution_pipeline='staged' is not available for "
                    f"{family} on backend {backend!r}: this backend "
                    "offers no staged target"
                )
            self.staged_selection_reason = (
                f"execution_pipeline='staged' selected the {recipe.id} stage "
                f"recipe for {family} (explicit opt-in)"
            )
            _LOGGER.info(
                "Staged execution: mechanism=%s family=%s target=%s recipe=%s "
                "stage_variants=%s",
                self.staged_mechanism,
                family,
                self.staged_target,
                self.staged_recipe,
                self.staged_stage_variants,
            )
            return

        if family not in ("MACE", "MACEField", "MACELES"):
            raise PolicyAdmissionError(
                "execution_pipeline='staged' is not available for family "
                f"{family!r}: it has no staged implementation in this release"
            )
        if self.execution_deterministic and family in ("MACEField", "MACELES"):
            # Their staged routes keep native terms (the field response, the
            # LES terms) whose deterministic bodies are not qualified, so the
            # switch refuses by name instead of selecting partial variants.
            raise ValueError(
                f"execution_deterministic=True is not available for {family}: "
                "its staged route has no qualified deterministic stage "
                "variants in this release; use execution_pipeline='staged' "
                "without execution_deterministic, or select "
                "execution_pipeline='whole-module'."
            )
        if model_data is None:
            raise PolicyAdmissionError(
                "execution_pipeline='staged' requires the model's JSON "
                f"contract, and {self._staged_model_file!r} could not be read"
            )
        # A deterministic caller never reaches the tiled gate: the switch's
        # own refusal names it first, for either tiled spelling and the
        # whole-module tiled plans (the mainline's switch tests pin it).
        if self.execution_deterministic and (
            self.use_tiled_execution
            or self._debug_execution_plan in _FIXED_WORKSPACE_TILED_PLANS
            or self._debug_execution_plan == "foundation-pipeline-v3-tiled"
        ):
            raise ValueError(
                "execution_deterministic=True does not take a "
                "fixed-workspace tiled plan: the deterministic staged "
                "route runs untiled with retained harmonics; leave "
                "use_tiled_execution unset and clear the tiled "
                "_debug_execution_plan, or select "
                "execution_pipeline='whole-module'."
            )
        # The staged tiled plan (foundation-pipeline-v3-tiled) is the route's
        # one bounded-workspace request: explicit (the fixed-workspace
        # opt-in or its debug-plan spelling), full-retention,
        # and one- or two-layer field-free standard MACE. Every other
        # combination keeps a named refusal, exactly as T1 left the rest.
        tiled_request = (
            self.use_tiled_execution
            or self._debug_execution_plan == "foundation-pipeline-v3-tiled"
        )
        if tiled_request:
            if (
                family != "MACE"
                or model_data.get("num_interactions", 2) not in (1, 2)
                or (
                    self.alchemical is not None
                    and (
                        model_data.get("num_interactions", 2) != 2
                        or model_data.get("single_layer_readout", False)
                        or model_data.get("has_field_coupling", False)
                        or model_data.get("first_interaction_residual", False)
                    )
                )
            ):
                raise PolicyAdmissionError(
                    "the staged tiled walk serves one- and two-layer "
                    "field-free standard MACE only"
                )
            if self._execution_mh0_state_policy_explicit and (
                self.execution_mh0_state_policy != "full-retention-v1"
            ):
                raise PolicyAdmissionError(
                    "foundation-pipeline-v3-tiled requires full-retention-v1; "
                    "leave execution_mh0_state_policy unset or pass "
                    "'full-retention-v1'"
                )
            # The walk refuses adjoint reuse, so the plan pins the retained
            # layout over the staged route's implied reuse default.
            self.execution_mh0_state_policy = "full-retention-v1"
            self._execution_mh0_state_policy_explicit = True
        if self.execution_tile_mode == "tile-v4":
            if tiled_request:
                raise ValueError(
                    "tile_mode='tile-v4' conflicts with "
                    "use_tiled_execution=True / foundation-pipeline-v3-tiled."
                )
            if self.execution_deterministic:
                raise ValueError(
                    "execution_deterministic=True does not support "
                    "tile_mode='tile-v4': tile force folds accumulate "
                    "through atomics."
                )
            has_field = bool(model_data.get("has_field_coupling", False))
            num_interactions = model_data.get("num_interactions", 2)
            if family not in ("MACE", "MACEField", "MACELES"):
                raise PolicyAdmissionError(
                    "tile_mode='tile-v4' serves MACE (1- or 2-layer), "
                    "MACEField (2-layer), and MACELES (2-layer) models only."
                )
            if (has_field or family == "MACEField") and (
                not has_field
                or family not in ("MACE", "MACEField")
                or num_interactions != 2
                or model_data.get("h1_affine_mode") != "pre_linear_up"
            ):
                raise PolicyAdmissionError(
                    "tile_mode='tile-v4' MACEField requires a two-layer "
                    "pre-linear-up field-coupled model."
                )
            if family == "MACE" and num_interactions not in (1, 2):
                raise PolicyAdmissionError(
                    "tile_mode='tile-v4' serves one- and two-layer MACE " "models only."
                )
            if family == "MACELES" and num_interactions != 2:
                raise PolicyAdmissionError(
                    "tile_mode='tile-v4' requires a two-layer MACELES model."
                )
            if self.alchemical is not None:
                if (
                    family not in ("MACE", "MACEField")
                    or num_interactions != 2
                    or model_data.get("single_layer_readout", False)
                    or model_data.get("first_interaction_residual", False)
                    or (
                        not has_field
                        and model_data.get("h1_affine_mode") == "pre_linear_up"
                    )
                ):
                    raise PolicyAdmissionError(
                        "tile_mode='tile-v4' alchemical weight mixing serves "
                        "two-layer MACE and MACEField models only."
                    )
            if family == "MACELES":
                if self._execution_mh0_state_policy_explicit and (
                    self.execution_mh0_state_policy != "full-retention-v1"
                ):
                    raise PolicyAdmissionError(
                        "tile_mode='tile-v4' on MACELES requires "
                        "full-retention-v1; leave execution_mh0_state_policy "
                        "unset or pass 'full-retention-v1'."
                    )
                self.execution_mh0_state_policy = "full-retention-v1"
                self._execution_mh0_state_policy_explicit = True
        if family == "MACELES":
            from .pipeline_artifacts import RouteInfo

            self.staged_mechanism = "foundation-in-evaluator"
            route = RouteInfo(
                family_key="MACE",
                model_type="MACELES",
                route="two_layer",
                stage_order=(),
                field_enabled=False,
            )
        else:
            from .pipeline_artifacts import resolve_route

            self.staged_mechanism = "foundation-cursor"
            route = resolve_route(model_data)
            # The whole-module bounded-workspace plans are still refused
            # before any bundle is loaded rather than accepted and left
            # unused; the staged tiled plan's request was admitted above and
            # never reaches these refusals.
            if self._debug_execution_plan in _FIXED_WORKSPACE_TILED_PLANS:
                raise PolicyAdmissionError(
                    "execution_pipeline='staged' does not run the fixed-workspace "
                    f"plan {self._debug_execution_plan!r}: the staged route runs "
                    "untiled with retained harmonics; use "
                    "execution_pipeline='whole-module' for "
                    f"{self._debug_execution_plan!r}."
                )
            if self._debug_execution_plan == "mh0-direct-capacity-y-only":
                raise PolicyAdmissionError(
                    "y-only staged execution is not a plan; use the y-only "
                    "stage variants"
                )
            # The request value is validated here; the staged route applies it
            # per evaluation under the whole-module rules.
            _neighbor_backend_request()
        from . import prepare
        from .pipeline_artifacts import validate_target_precision

        target = prepare._foundation_target(backend)
        validate_target_precision(route, target, self._dtype)
        # The foundation stage bundle is admitted only when the evaluator
        # declares the direct foundation policy. This runs before the plan
        # request and the generated-artifact pass, so the staged bundle
        # replaces stage execution, not that admission.
        self.evaluator._set_direct_foundation(True)
        self.evaluator._set_direct_foundation_pipeline(True)
        self.evaluator.set_streamed_edges("direct")
        recipe_id, variants = prepare._stage_selection(
            family, backend, precision=self._dtype
        )
        self.staged_recipe = recipe_id
        self.staged_stage_variants = dict(variants)
        self.staged_stage_variants.update(
            radial_schedule_variants(
                self._r1_schedule,
                self._stage_autotune,
                target=target,
                precision=self._dtype,
                single_layer=route.is_single_layer,
                deterministic=self.execution_deterministic,
            )
        )
        self.staged_target = target
        self.staged_selection_reason = (
            f"execution_pipeline='staged' selected the {recipe_id} stage recipe "
            f"for {family} (explicit opt-in; the staged route owns execution)"
        )
        _LOGGER.info(
            "Staged execution: mechanism=%s family=%s target=%s recipe=%s "
            "stage_variants=%s",
            self.staged_mechanism,
            family,
            self.staged_target,
            self.staged_recipe,
            self.staged_stage_variants,
        )

    @staticmethod
    def _normalize_mh1_pipeline_walk():
        """Resolve the bundle path's evaluation walk from the environment.

        The keyword request is resolved through the family's option table
        before this point, so only an unset request reaches here: precedence is
        ``SYMMETRIX_MH1_WALK``, then the native composition pair.
        """

        requested = os.environ.get(_MH1_WALK_ENVIRONMENT_VARIABLE)
        if requested is None:
            return None
        if requested not in _MH1_WALK_CHOICES:
            raise ValueError(
                f"{_MH1_WALK_ENVIRONMENT_VARIABLE} must be one of "
                f"{list(_MH1_WALK_CHOICES)}; got {requested!r}."
            )
        return requested

    @property
    def mh1_node_state_policy_resolved(self):
        """The staged workspace's actual node-state policy.

        ``None`` until the native MH1 walk has sized its carrier; afterwards it
        is the workspace's ``node_state_policy``, which is the configured
        ``execution_mh1_node_state_policy`` (a mismatch raises in the native
        carrier rather than reporting a false residency).
        """

        native = getattr(self, "_mh1_pipeline_native", None)
        workspace = None if native is None else native.workspace
        if workspace is None:
            return None
        return str(workspace.node_state_policy)

    @property
    def mh1_node_state_policy_effective(self):
        """The residency the walk actually runs, which is what a capacity
        claim must describe.

        The untiled route sizes every field unconditionally, so it retains
        everything whatever the configured policy says. Only a tiled walk
        honours the policy's residency map, so an untiled walk reports
        ``full-retention-v1`` even when a narrower policy is configured.
        """

        native = getattr(self, "_mh1_pipeline_native", None)
        workspace = None if native is None else native.workspace
        if workspace is None:
            return None
        if str(workspace.tile_mode) != "tiled":
            return "full-retention-v1"
        return str(workspace.node_state_policy)

    @staticmethod
    def _normalize_m1_polynomial_policy(policy):
        if policy not in _M1_POLYNOMIAL_POLICIES:
            choices = ", ".join(
                repr(value) for value in sorted(_M1_POLYNOMIAL_POLICIES)
            )
            raise ValueError(f"m1_polynomial_policy must be one of {choices}.")
        return policy

    @staticmethod
    def _apply_default_policy(setter, request):
        """Apply a construction-time default that the bundle may override.

        Kokkos evaluators take a ``pin`` flag on their ``_set_*_policy`` hooks:
        a pinned request keeps its value across the automatic throughput
        bundle, while the defaults applied here must stay overridable. An
        evaluator without the flag (test doubles, legacy evaluators) accepts
        the request alone.
        """

        try:
            setter(request, pin=False)
        except TypeError:
            setter(request)

    def _configure_m1_polynomial_policy(self):
        setter = getattr(self.evaluator, "_set_m1_polynomial_policy", None)
        request = self.m1_polynomial_policy_request
        if setter is None:
            if request in ("automatic", "retained"):
                self.m1_polynomial_policy_reason = (
                    "the active evaluator does not expose M1 recomputation"
                )
                return
            raise ValueError(
                "m1_polynomial_policy='recompute' requires a compatible "
                "Kokkos MACE evaluator."
            )
        self._apply_default_policy(setter, request)
        self.m1_polynomial_policy = str(
            getattr(self.evaluator, "m1_polynomial_policy", request)
        )
        reason = getattr(self.evaluator, "m1_recompute_fallback_reason", "")
        self.m1_polynomial_policy_reason = str(reason) or None

    def _apply_explicit_mh0_state_policy(self):
        """Pin an explicit request before any plan resolution."""

        if not self._execution_mh0_state_policy_explicit:
            return
        setter = getattr(self.evaluator, "_set_mh0_state_policy", None)
        if setter is None:
            if self.execution_mh0_state_policy == "full-retention-v1":
                return
            raise ValueError(
                "execution_mh0_state_policy='reuse-adjoints-v1' requires a "
                "compatible Kokkos MACE evaluator."
            )
        setter(self.execution_mh0_state_policy, pin=True)

    def _configure_execution_mh0_state_policy(self):
        setter = getattr(self.evaluator, "_set_mh0_state_policy", None)
        request = self.execution_mh0_state_policy
        if setter is None:
            if request == "full-retention-v1":
                self.mh0_state_policy_reason = (
                    "the active evaluator does not expose MH-0 state reuse"
                )
                return
            raise ValueError(
                "execution_mh0_state_policy='reuse-adjoints-v1' requires a "
                "compatible Kokkos MACE evaluator."
            )
        if self._execution_mh0_state_policy_explicit:
            # An explicit argument is pinned: neither the throughput bundle
            # nor the staged default may override it.
            setter(request, pin=True)
        else:
            self._apply_default_policy(setter, request)
        self.mh0_state_policy = str(
            getattr(self.evaluator, "mh0_state_policy", request)
        )
        reason = getattr(self.evaluator, "mh0_state_policy_fallback_reason", "")
        self.mh0_state_policy_reason = str(reason) or None

    def _configure_edge_geometry_policy(self):
        setter = getattr(self.evaluator, "_set_edge_geometry_policy", None)
        if setter is None:
            if self.edge_geometry_policy == "cartesian-f64-v1":
                return
            raise ValueError(
                "edge_geometry_policy='unit-f32-radius-f64-v1' requires a "
                "compatible Kokkos MACE evaluator."
            )
        self._apply_default_policy(setter, self.edge_geometry_policy)
        self.edge_geometry_policy = str(
            getattr(self.evaluator, "edge_geometry_policy", self.edge_geometry_policy)
        )

    def _configure_execution_mh1_node_arena_policy(self):
        setter = getattr(self.evaluator, "_set_execution_mh1_node_arena_policy", None)
        if setter is None:
            if self.execution_mh1_node_arena_policy == "throughput-v1":
                return
            raise ValueError(
                "execution_mh1_node_arena_policy='capacity-v1' requires a "
                "compatible Kokkos MACE-MH-1 evaluator."
            )
        setter(self.execution_mh1_node_arena_policy)
        self.execution_mh1_node_arena_policy = str(
            getattr(
                self.evaluator,
                "execution_mh1_node_arena_policy",
                self.execution_mh1_node_arena_policy,
            )
        )

    def _configure_low_memory(self):
        if self._native_model_type == "MACE_Nonlinear":
            self.low_memory = True
            self.low_memory_policy = "mh1-retain-interaction-v1"
            self.low_memory_selection_reason = (
                "MACE-MH-1 low-memory selection: retain interaction output, "
                "recompute pre-gate state, and use the capacity node arena"
            )
            return
        setter = getattr(self.evaluator, "_set_low_memory", None)
        if setter is None:
            raise ValueError(
                "low_memory=True requires a compatible Kokkos direct MH-0 evaluator."
            )
        setter(True)
        self.low_memory = bool(
            getattr(
                self.evaluator,
                "low_memory_requested",
                getattr(self.evaluator, "low_memory", False),
            )
        )
        if not self.low_memory:
            raise RuntimeError(
                "the native evaluator did not activate the requested low-memory bundle"
            )
        self.m1_polynomial_policy = str(
            getattr(self.evaluator, "m1_polynomial_policy", "recompute")
        )
        self.m1_polynomial_policy_reason = (
            str(getattr(self.evaluator, "m1_recompute_fallback_reason", "")) or None
        )
        self.mh0_state_policy = str(
            getattr(self.evaluator, "mh0_state_policy", "reuse-adjoints-v1")
        )
        self.mh0_state_policy_reason = (
            str(getattr(self.evaluator, "mh0_state_policy_fallback_reason", "")) or None
        )
        self.edge_geometry_policy = str(
            getattr(
                self.evaluator,
                "edge_geometry_policy",
                "unit-f32-radius-f64-v1",
            )
        )
        self._sync_low_memory_policy_state()

    def _rebuild_device_neighbor_graph(self, cache, atoms):
        """Rebuild the device-resident periodic graph after a cell change.

        A family without ``prepared_cell_update`` cannot move its prepared
        graph to the new cell, so the graph is built again at the current
        geometry, and later neighbor reuse is measured from that geometry.
        """
        device_builder = getattr(
            self.evaluator, "_prepare_periodic_factorized_graph", None
        )
        if not callable(device_builder):
            raise family_registry.MissingCapabilityError(
                "the evaluator cannot refresh its device neighbor graph after a "
                "cell-geometry change"
            )
        positions = np.array(atoms.positions, dtype=float)
        device_graph = device_builder(
            np.asarray(cache.node_types, dtype=np.int32),
            np.ascontiguousarray(positions).reshape(-1),
            np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
            np.ascontiguousarray(cache.inverse_cell, dtype=float).reshape(-1),
            self.cutoff + self.neighbor_skin,
        )
        self._sync_low_memory_policy_state()
        num_edges = int(device_graph["num_edges"])
        validate_graph_cardinality(len(positions), num_edges)
        cache.device_graph_generation = int(device_graph["generation"])
        cache.device_geometry_generation = cache.geometry_generation
        cache.num_edges = num_edges
        cache.list_cutoff = self.cutoff + self.neighbor_skin
        cache.topology_cell = np.array(cache.cell, copy=True)
        cache.topology_reference_positions = np.array(positions, copy=True)
        cache.topology_fractional_positions = np.ascontiguousarray(
            positions @ cache.inverse_cell, dtype=float
        )
        cache.reference_positions = np.array(positions, copy=True)
        cache.fixed_cell_reuse = fixed_cell_reuse_limit(
            _neighbor_topology_reference(cache),
            cutoff=self.cutoff,
            skin=self.neighbor_skin,
        )

    def _sync_low_memory_policy_state(self):
        if not getattr(self, "low_memory_request", False) and not getattr(
            self, "_native_execution_plan_available", False
        ):
            return
        if self._native_model_type == "MACE_Nonlinear":
            return
        self.low_memory = bool(
            getattr(self.evaluator, "low_memory_requested", self.low_memory)
        )
        self.low_memory_policy = str(
            getattr(self.evaluator, "low_memory_policy", self.low_memory_policy)
        )
        self.low_memory_selection_reason = str(
            getattr(
                self.evaluator,
                "low_memory_selection_reason",
                self.low_memory_selection_reason,
            )
        )
        self.m1_polynomial_policy = str(
            getattr(
                self.evaluator,
                "m1_polynomial_policy",
                self.m1_polynomial_policy,
            )
        )
        self.mh0_state_policy = str(
            getattr(self.evaluator, "mh0_state_policy", self.mh0_state_policy)
        )
        reason = getattr(self.evaluator, "mh0_state_policy_fallback_reason", None)
        self.mh0_state_policy_reason = None if reason is None else (str(reason) or None)
        self.edge_geometry_policy = str(
            getattr(
                self.evaluator,
                "edge_geometry_policy",
                self.edge_geometry_policy,
            )
        )

    def _kernel_launch_implementation_identity(self):
        values = []
        for value in (self.jit_cache_key, self.jit_artifact_id):
            if value:
                values.append(str(value))
        for name in (
            "standard_m0_module_id",
            "standard_r0_module_id",
            "factorized_jit_artifact_id",
        ):
            value = getattr(self.evaluator, name, None)
            if callable(value):
                value = value()
            if value:
                values.append(str(value))
        return "+".join(sorted(set(values)))

    def _kernel_launch_model_identity(self):
        values = [self.mace_les_evaluator_fingerprint]
        for name in (
            "standard_m0_model_structure_fingerprint",
            "standard_r0_model_structure_fingerprint",
            "factorized_jit_contract_fingerprint",
        ):
            value = getattr(self.evaluator, name, None)
            if callable(value):
                value = value()
            if value:
                values.append(str(value))
        return (
            "+".join(sorted(set(values)))
            or self._kernel_launch_implementation_identity()
        )

    def _apply_kernel_launch_tuning(self, num_nodes, num_edges, properties):
        self._last_kernel_launch_properties = tuple(properties)
        if self.kernel_launch_policy == "static":
            self.kernel_launch_tuning_status = "static"
            return False
        environment = getattr(
            self.evaluator, "execution_device_execution_environment", None
        )
        if not isinstance(environment, dict) or not environment.get("available"):
            self.kernel_launch_tuning_status = "ineligible"
            self.kernel_launch_tuning_reason = "device execution is unavailable"
            return False
        backend = environment.get("backend")
        if backend not in ("cuda", "hip"):
            self.kernel_launch_tuning_status = "ineligible"
            self.kernel_launch_tuning_reason = (
                f"Execution launch tuning does not support backend {backend!r}; "
                "CUDA or HIP is required"
            )
            return False
        implementation_identity = self._kernel_launch_implementation_identity()
        if not implementation_identity:
            self.kernel_launch_tuning_status = "ineligible"
            self.kernel_launch_tuning_reason = (
                "no tunable launch implementation is active"
            )
            return False
        from .kernel_launch_tuning import (
            load_kernel_launch_tuning_record,
            kernel_launch_tuning_cache_key,
            kernel_launch_tuning_identity,
            kernel_launch_workload_identity,
        )

        model_identity = self._kernel_launch_model_identity()
        workload = kernel_launch_workload_identity(
            int(num_nodes), int(num_edges), properties
        )
        # The identity is a canonical-JSON digest of everything below, so the
        # memo key carries the same inputs in a cheap hashable form.
        memo_key = (
            implementation_identity,
            model_identity,
            self._kernel_launch_dtype,
            _hashable_identity_input(environment),
            _hashable_identity_input(workload),
        )
        memo = getattr(self, "_kernel_launch_tuning_memo", None)
        if memo is None:
            memo = self._kernel_launch_tuning_memo = {}
        resolved = memo.get(memo_key)
        if resolved is None:
            identity = kernel_launch_tuning_identity(
                device_environment=environment,
                implementation_identity=implementation_identity,
                model_identity=model_identity,
                precision=self._kernel_launch_dtype,
                workload=workload,
            )
            resolved = (identity, kernel_launch_tuning_cache_key(identity))
            # One entry is all this guard ever reads; keeping more would only
            # retain stale identities.
            memo.clear()
            memo[memo_key] = resolved
        identity, cache_key = resolved
        self.kernel_launch_tuning_cache_key = cache_key
        if self._kernel_launch_tuning_applied_key == cache_key:
            return False
        clear = getattr(self.evaluator, "_clear_kernel_launch_profile_overrides", None)
        if clear is None:
            self.kernel_launch_tuning_status = "ineligible"
            self.kernel_launch_tuning_reason = (
                "native launch-profile controls are unavailable"
            )
            return False
        lookup = load_kernel_launch_tuning_record(identity)
        if lookup.status != "loaded":
            policy_changed = self.kernel_launch_tuning_status == "calibrated"
            if policy_changed:
                clear()
            self.kernel_launch_tuning_status = (
                "resource_default" if lookup.status == "missing" else "ignored"
            )
            self.kernel_launch_tuning_reason = lookup.reason
            self._kernel_launch_tuning_applied_key = cache_key
            return policy_changed
        clear()
        try:
            for decision in lookup.record["decision"]:
                if decision["kind"] == "module":
                    self.evaluator._set_kernel_launch_profile_override(
                        decision["profile_id"],
                        decision["blocks_per_compute_unit"],
                    )
                else:
                    self.evaluator._set_jit_device_plugin_launch_override(
                        decision["stage"],
                        decision["blocks_per_compute_unit"],
                    )
        except (AttributeError, RuntimeError, ValueError) as error:
            clear()
            self.kernel_launch_tuning_status = "ignored"
            self.kernel_launch_tuning_reason = f"{type(error).__name__}: {error}"
        else:
            self.kernel_launch_tuning_status = "calibrated"
            self.kernel_launch_tuning_reason = None
        self._kernel_launch_tuning_applied_key = cache_key
        return True

    @property
    def kernel_launch_profile_diagnostics(self):
        diagnostics = getattr(self.evaluator, "kernel_launch_profile_diagnostics", {})
        return dict(diagnostics) if isinstance(diagnostics, dict) else {}

    @property
    def r0_diagnostics(self):
        """Semantic R0 selection with backend and artifact metadata separated."""

        from .r0_reporting import r0_diagnostics

        return r0_diagnostics(self.evaluator)

    @property
    def execution_plan(self):
        """Current native execution selection and graph-time diagnostics.

        The report is pending until the first prepared graph has been sized.
        Private debug pins are deliberately surfaced as their selection source.
        The candidate list is the family-declared plan space; a family that
        declares none reports the single implicit candidate it selected.
        """
        report = getattr(self.evaluator, "execution_plan_report", None)
        if isinstance(report, dict):
            result = dict(report)
        else:
            result = self._implicit_plan_report(
                requested_algorithm=self.execution_algorithm,
                requested_profile=self.execution_profile,
                selection_source="legacy_adapter",
                selected_id=self.execution_algorithm,
                selection_reason="native execution-plan reporting is unavailable",
            )
        result.update(
            {
                "model_type": self.model_type,
                "mace_les_parameters_sha256": self.mace_les_parameters_sha256,
                "mace_les_evaluator_fingerprint": (self.mace_les_evaluator_fingerprint),
            }
        )
        return result

    @staticmethod
    def _implicit_plan_report(
        *,
        requested_algorithm,
        requested_profile,
        selection_source,
        selected_id,
        selection_reason,
    ):
        """The report of a family that declares no plan space.

        Without a candidate space there is no alternative to qualify and no
        byte estimator to consult, so the selected plan is reported as the one
        implicit candidate, carrying the selection reason as its own.
        """
        return {
            "requested_algorithm": requested_algorithm,
            "requested_profile": requested_profile,
            "selection_source": selection_source,
            "state": "active",
            "selected_id": selected_id,
            "selection_reason": selection_reason,
            "available_bytes": 0,
            "reserve_bytes": 0,
            "boundary_attempt": False,
            "candidates": [
                {
                    "id": selected_id,
                    "qualified": True,
                    "estimated_bytes": 0,
                    "reason": selection_reason,
                }
            ],
        }

    @staticmethod
    def _read_json_model(model_file):
        try:
            with Path(model_file).open(encoding="utf-8") as stream:
                value = json.load(stream)
        except (OSError, TypeError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def _refuse_pair_spline_radials(model_data):
        format_version = int(model_data.get("symmetrix_format_version", 1))
        radial = model_data.get(
            "radial_representation",
            "pair-splines" if format_version == 1 else None,
        )
        if radial != "compact":
            raise ValueError(
                "the standard-MACE pair-spline radial representation (export "
                "format v1) is no longer supported; re-export the checkpoint "
                "with symmetrix_extract_mace"
            )

    def _jit_failed(self, reason, diagnostics=()):
        self.jit_status = "failed"
        self.jit_reason = str(reason)
        self.jit_diagnostics = tuple(str(value) for value in diagnostics)
        message = f"Execution JIT is unavailable: {self.jit_reason}"
        if self.jit_diagnostics:
            message += "\nExecution JIT diagnostics:\n" + "\n".join(
                self.jit_diagnostics
            )
        message += (
            "\nRTC specialization for direct execution does not fall back. Use "
            "mace-torch for the reference implementation."
        )
        if self._direct_artifact_diagnostic is not None:
            from .jit import direct_artifact_diagnostic_text

            message += direct_artifact_diagnostic_text(self._direct_artifact_diagnostic)
        raise _JitRequiredError(message)

    @staticmethod
    def _direct_artifact_failure_cause(
        *,
        artifact_rejected,
        cache_entry_present,
        artifact_present,
        compiler_available,
        backend="host",
    ):
        """Classify a direct-mode R1 artifact failure into its four documented causes.

        The classification is the execution layer's, so every family's frontend
        reports the same four causes for the same observable signals.
        """

        from .jit import direct_artifact_failure_cause

        return direct_artifact_failure_cause(
            artifact_rejected=artifact_rejected,
            cache_entry_present=cache_entry_present,
            artifact_present=artifact_present,
            compiler_available=compiler_available,
            backend=backend,
        )

    @staticmethod
    def _direct_artifact_compiler_available(backend):
        """Report whether the R1 compiler for ``backend`` can build an artifact."""

        from .jit import direct_artifact_compiler_available

        return direct_artifact_compiler_available(backend)

    def _record_direct_artifact_diagnostic(
        self, *, artifact_rejected, cache_key, artifact_path, backend
    ):
        """Record the four-way R1 artifact cause for a failed direct preparation."""

        from .jit import direct_artifact_cache_entry_present

        self._direct_artifact_diagnostic = self._direct_artifact_failure_cause(
            artifact_rejected=artifact_rejected,
            cache_entry_present=direct_artifact_cache_entry_present(cache_key),
            artifact_present=artifact_path is not None,
            compiler_available=self._direct_artifact_compiler_available(backend),
            backend=backend,
        )
        publisher = getattr(self.evaluator, "_set_direct_artifact_diagnostic", None)
        if callable(publisher):
            publisher(*self._direct_artifact_diagnostic)

    def _configure_low_memory_operator_modules(
        self,
        *,
        model_data,
        dtype,
        backend,
        target,
        jit_generation_version,
        prefer_host_m0_plugin=False,
    ):
        from .jit import native_source_content_sha256
        from .mace_jit_operator_artifact import (
            prepare_low_memory_operator_modules,
        )

        modules, diagnostics = prepare_low_memory_operator_modules(
            self.evaluator,
            model_data=model_data,
            precision=dtype,
            backend=backend,
            target=target,
            jit_generation_version=jit_generation_version,
            source_content_sha256=native_source_content_sha256(symmetrix),
            prefer_host_m0_plugin=prefer_host_m0_plugin,
            apply_edge_weights=self.alchemical is not None,
        )
        self.jit_operator_modules.update(modules)
        self.jit_diagnostics = (*self.jit_diagnostics, *diagnostics)

    def _configure_metal_r1(self, model_data):
        """Move R1, the standard R0 first interaction, and M0 onto the Metal GPU."""

        from .metal_codegen import metal_r1_metadata, render_jit_r1_metal_source

        loader = getattr(self.evaluator, "_load_metal_r1_module", None)
        if loader is None:
            raise RuntimeError("the native evaluator does not provide Metal R1 support")
        contract = model_data.get("execution_contracts", {}).get("R1")
        if not contract:
            raise RuntimeError("Metal R1 execution requires an Execution R1 contract")
        metadata = metal_r1_metadata(contract)
        loader(
            render_jit_r1_metal_source(contract),
            metadata["channels"],
            metadata["edge_harmonics"],
            metadata["source_harmonics"],
            metadata["output_components"],
        )
        if not self.evaluator._metal_r1_module_ready():
            raise RuntimeError("the evaluator did not retain the Metal R1 module")
        load_r0 = getattr(self.evaluator, "_load_metal_r0_module", None)
        if load_r0 is not None:
            load_r0()
        m0_contract = model_data.get("execution_contracts", {}).get("M0")
        load_m0 = getattr(self.evaluator, "_load_metal_m0_module", None)
        if m0_contract and load_m0 is not None:
            from .metal_codegen import metal_m0_metadata, render_jit_m0_metal_source

            m0 = metal_m0_metadata(m0_contract)
            load_m0(
                render_jit_m0_metal_source(m0_contract),
                m0["channels"],
                m0["input_components"],
                m0["output_components"],
                m0["term_count"],
            )
        load_m1 = getattr(self.evaluator, "_load_metal_m1_module", None)
        if m0_contract and load_m1 is not None:
            from .metal_codegen import metal_m1_metadata, render_jit_m1_metal_source

            m1 = metal_m1_metadata(m0_contract)
            load_m1(
                render_jit_m1_metal_source(m0_contract),
                m1["channels"],
                m1["input_components"],
                m1["output_components"],
                m1["term_count"],
            )
        # Stages without a loaded module, such as M1 for models whose M1
        # contraction has no standard module, stay on the CPU.
        evaluator = self.evaluator
        self.metal_stages = tuple(
            stage
            for stage, ready in (
                ("R0", getattr(evaluator, "_metal_r0_module_ready", lambda: False)()),
                ("M0", getattr(evaluator, "_metal_m0_module_ready", lambda: False)()),
                ("R1", True),
                (
                    "M1",
                    getattr(evaluator, "_metal_m1_module_ready", lambda: False)()
                    and bool(getattr(evaluator, "standard_m1_module_ready", False)),
                ),
            )
            if ready
        )
        self.metal_status = "ready"
        self.metal_device = self.evaluator._metal_r1_device_name()

    def _configure_metal_polar(self):
        load = getattr(self.evaluator, "_load_metal_tensor_products", None)
        if not callable(load):
            raise RuntimeError(
                "metal=True requires an evaluator with Metal tensor products"
            )
        load()
        self.metal_stages = ("TP",)
        self.metal_status = "ready"
        self.metal_device = getattr(symmetrix, "_metal_device_name", lambda: "")()

    def metal_statistics(self):
        """Return Metal launch counts and GPU/staging seconds."""

        query = getattr(self.evaluator, "_metal_statistics", None)
        if callable(query):
            return dict(query())
        tensor_products = getattr(
            self.evaluator, "_metal_tensor_product_statistics", None
        )
        if callable(tensor_products) and self.metal_status == "ready":
            forward, reverse, gpu_seconds, staging_seconds = tensor_products()
            return {
                "tensor_product_forward_launches": int(forward),
                "tensor_product_reverse_launches": int(reverse),
                "gpu_seconds": gpu_seconds,
                "staging_seconds": staging_seconds,
            }
        return {}

    def configure_direct_jit(self):
        """Run the generated-artifact pass a deferred direct constructor skipped.

        ``Symmetrix(..., _defer_direct_jit=True)`` records the execution-plan
        request and the JIT arguments without configuring the generated
        artifact.  The caller installs its foundation policy and then calls
        this method once to configure the artifact and resolve the execution
        plan; a second call refuses rather than resolving the plan twice.
        When another path (such as the staged-bundle installer) already ran
        the generated-artifact pass, only the plan resolution is repeated.
        """

        if not self._defer_direct_jit:
            raise RuntimeError(
                "configure_direct_jit requires _defer_direct_jit=True; the "
                "constructor already configured the direct JIT artifact"
            )
        if self._deferred_direct_jit_consumed:
            raise RuntimeError(
                "configure_direct_jit was already called; the direct JIT "
                "artifact and execution plan are configured"
            )
        self._deferred_direct_jit_consumed = True
        if not self._direct_jit_configured:
            self._configure_jit(**self._direct_jit_arguments)
        self._apply_explicit_mh0_state_policy()
        self._resolve_direct_execution_policy()

    def _resolve_direct_execution_policy(self):
        """Resolve the requested plan or fall back to the static policy."""

        if (
            self._native_execution_plan_available
            and self.execution_profile in _EXECUTION_PROFILES
        ):
            self.evaluator._resolve_execution_plan()
            self._sync_low_memory_policy_state()
        elif self.low_memory_request:
            self._configure_low_memory()
        else:
            self._configure_execution_mh0_state_policy()
            self._configure_edge_geometry_policy()
            self.low_memory = bool(getattr(self.evaluator, "low_memory", False))
            self.low_memory_policy = str(
                getattr(self.evaluator, "low_memory_policy", "disabled")
            )
            self.low_memory_selection_reason = str(
                getattr(
                    self.evaluator,
                    "low_memory_selection_reason",
                    "low_memory=False",
                )
            )

    def _configure_jit(
        self,
        *,
        model_file,
        model_data,
        dtype,
        streamed_edges,
    ):
        self._direct_jit_configured = True
        if streamed_edges not in ("direct",):
            if self.execution_pipeline == _EXECUTION_PIPELINE_STAGED:
                raise PolicyAdmissionError(
                    "execution_pipeline='staged' requires "
                    "streamed_edges='direct'; the staged route owns its "
                    "execution and never falls back to another path"
                )
            self.jit_policy = "not_applicable"
            self.jit_status = "not_applicable"
            self.jit_reason = "streamed_edges does not require RTC"
            return

        from .prediction_heads import select_prediction_head

        # The bundle records the model file's canonical identity (the publish
        # directory and the next lookup's identity); the head-projected
        # payload hashes differently and would fail the next verification.
        from .foundation_pipeline_artifact import _canonical_fingerprint

        if model_data is None:
            model_data = self._read_json_model(model_file)
        if model_data is None:
            self._jit_failed("the loaded model JSON is unavailable")
            return
        bundle_model_identity = _canonical_fingerprint({"model_file": model_data})
        model_data = select_prediction_head(model_data, self.head)
        model_type = model_data.get("model_type", "MACE")
        family = family_registry.declared_registry().detect(model_type=model_type)
        if (
            family is not None
            and family.routings
            and all(routing.surface == "whole_model" for routing in family.routings)
        ):
            # A family whose every declared routing is the whole-model surface
            # runs one native transaction and owns no factorable artifact, so
            # there is nothing for the generated-artifact pass to prepare.  It
            # never consults the policy: no artifact means no RTC decision.
            self.jit_policy = "not_applicable"
            self.jit_status = "not_applicable"
            self.jit_reason = "the whole-model direct route needs no artifact"
            return

        from .jit import (
            JIT_DISABLED_POLICY,
            JIT_POLICY_ENVIRONMENT_VARIABLE,
            load_validated_jit_artifact,
            remove_jit_quarantine,
            resolve_jit_policy,
        )

        self.jit_policy = resolve_jit_policy()
        if self.jit_policy == JIT_DISABLED_POLICY:
            self._jit_failed(
                f"{JIT_POLICY_ENVIRONMENT_VARIABLE}=none is incompatible "
                f"with streamed_edges={streamed_edges!r}"
            )

        route = family.generated_contract if family is not None else None
        if route is None or route.json_key is None or route.specialization is None:
            self._jit_failed(
                "Execution JIT currently supports ordinary MACE, MACEField, and "
                "compatible MACE-MH-1-family models"
            )
            return
        if (
            route.specialization == "mh1"
            and self.execution_pipeline == _EXECUTION_PIPELINE_STAGED
        ):
            # Staged owns MH1 execution: the whole-module plugin is never
            # loaded on this route. The bundle is installed by the staged
            # dispatcher, after this generated-artifact pass.
            self._staged_bundle_model_identity = bundle_model_identity
            return
        if family_registry.variant_of(family, model_data) == "single_layer":
            execution_space_query = getattr(
                symmetrix, "_kokkos_default_execution_space", None
            )
            execution_space = (
                execution_space_query() if execution_space_query is not None else None
            )
            environment_query = getattr(
                self.evaluator, "execution_device_execution_environment", None
            )
            device_environment = (
                environment_query()
                if callable(environment_query)
                else environment_query
            )
            if not isinstance(device_environment, dict):
                module_environment_query = getattr(
                    symmetrix, "_execution_device_execution_environment", None
                )
                device_environment = (
                    module_environment_query()
                    if callable(module_environment_query)
                    else {}
                )
            backend = device_environment.get("backend")
            if self.low_memory_request and (
                backend in ("cuda", "hip")
                or execution_space in ("Cuda", "HIP")
                or execution_space in _JIT_HOST_EXECUTION_SPACES
            ):
                if backend == "cuda" or execution_space == "Cuda":
                    resolved_backend = "cuda"
                elif backend == "hip" or execution_space == "HIP":
                    resolved_backend = "hip"
                else:
                    resolved_backend = "host"
                self._configure_low_memory_operator_modules(
                    model_data=model_data,
                    dtype=dtype,
                    backend=resolved_backend,
                    target=device_environment,
                    jit_generation_version=_require_matching_jit_generation_version(),
                )
            self.jit_status = "not_applicable"
            self.jit_reason = (
                "single-layer invariant readout uses prepared R0/M0 execution "
                "without an R1 specialization"
            )
            return
        specialization = route.specialization
        contract_name = route.json_key
        contract = model_data.get("execution_contracts", {}).get(contract_name)
        if not isinstance(contract, dict):
            self._jit_failed(
                f"the model does not contain a Execution {contract_name} contract"
            )
            return

        selected_forward_policy = None
        selected_source_policy = None
        selected_edge_policy = None
        selected_dense_policy = None
        selected_node_state_policy = None
        selected_variant_id = None
        mh1_v3_contract = None
        launch_plan = None
        try:
            jit_generation_version = _require_matching_jit_generation_version()
            if specialization == "mh1":
                from .mace_nonlinear_execution_contract import (
                    project_execution_mh1_v3_contract,
                )

                validator_symbol = route.validator
                if validator_symbol is None:
                    raise ValueError(
                        f"the {family.key} family does not declare an MH-1 "
                        "contract validator"
                    )
                validator = family_registry.resolve_symbol(validator_symbol)
                contract = validator(model_data, contract)
                mh1_v3_contract = project_execution_mh1_v3_contract(contract)
                set_contract_identity = getattr(
                    self.evaluator,
                    "_set_execution_mh1_contract_identity",
                    None,
                )
                if callable(set_contract_identity):
                    set_contract_identity(
                        mh1_v3_contract["tag"],
                        mh1_v3_contract["generation_fingerprint"],
                        mh1_v3_contract["semantic_fingerprint"],
                        mh1_v3_contract["structure_fingerprint"],
                        mh1_v3_contract["interaction_count"],
                    )
                set_v4_contract_identity = getattr(
                    self.evaluator,
                    "_set_execution_mh1_v4_contract_identity",
                    None,
                )
                if callable(set_v4_contract_identity):
                    set_v4_contract_identity(
                        contract["tag"],
                        contract["generation_fingerprint"],
                        contract["semantic_fingerprint"],
                        contract["structure_fingerprint"],
                        contract["runtime_layout_fingerprint"],
                        contract["interaction_count"],
                    )
            execution_space_query = getattr(
                symmetrix, "_kokkos_default_execution_space", None
            )
            execution_space = (
                execution_space_query() if execution_space_query is not None else None
            )
            environment_query = getattr(
                self.evaluator, "execution_device_execution_environment", None
            )
            device_environment = (
                environment_query()
                if callable(environment_query)
                else environment_query
            )
            if not isinstance(device_environment, dict):
                module_environment_query = getattr(
                    symmetrix, "_execution_device_execution_environment", None
                )
                device_environment = (
                    module_environment_query()
                    if callable(module_environment_query)
                    else {}
                )
            execution_backend = device_environment.get("backend")
            if execution_space in _JIT_HOST_EXECUTION_SPACES:
                if specialization == "mh1":
                    loader_name = "_load_jit_mh1_host_plugin_v7"
                else:
                    loader_name = "_load_jit_host_plugin"
                if not hasattr(self.evaluator, loader_name):
                    raise RuntimeError(
                        "the native evaluator does not provide the host-plugin ABI"
                    )
                jit_backend = "host"
                cuda_environment = None
            elif execution_backend == "cuda" or execution_space == "Cuda":
                loader_name = (
                    "_load_jit_mh1_cuda_plugin_v5"
                    if specialization == "mh1"
                    else "_load_jit_cuda_plugin"
                )
                if not hasattr(self.evaluator, loader_name):
                    raise RuntimeError(
                        "the native evaluator does not provide the generated "
                        f"{model_type} CUDA-plugin ABI"
                    )
                cuda_environment = device_environment
                if not cuda_environment:
                    cuda_environment = getattr(
                        self.evaluator, "device_cuda_environment", None
                    )
                    if callable(cuda_environment):
                        cuda_environment = cuda_environment()
                if not isinstance(cuda_environment, dict) or not bool(
                    cuda_environment.get("available", False)
                ):
                    raise RuntimeError(
                        "the native evaluator did not report a usable CUDA target"
                    )
                jit_backend = "cuda"
            elif execution_backend == "hip" or execution_space == "HIP":
                loader_name = (
                    "_load_jit_mh1_cuda_plugin_v5"
                    if specialization == "mh1"
                    else "_load_jit_hip_plugin"
                )
                if not hasattr(self.evaluator, loader_name):
                    raise RuntimeError(
                        "the native evaluator does not provide the generated "
                        "Execution R1 HIP-plugin ABI"
                    )
                if not bool(device_environment.get("available", False)):
                    raise RuntimeError(
                        "the native evaluator did not report a usable HIP target"
                    )
                jit_backend = "hip"
            else:
                raise RuntimeError(
                    "the Kokkos default execution space is not supported by Execution JIT"
                )
            if (
                specialization == "mh1"
                and jit_backend == "host"
                and self.execution_mh1_node_state_policy == "reuse-adjoints-v1"
            ):
                raise RuntimeError(
                    "the selected execution_mh1_node_state_policy "
                    "currently requires a generated CUDA or HIP module"
                )

            from .jit import native_source_content_sha256

            device_plan = None
            installed_resolution = None
            if specialization == "r1" and jit_backend in ("cuda", "hip"):
                plan_target = (
                    cuda_environment if jit_backend == "cuda" else device_environment
                )
                from .installed_operator_artifact import (
                    installed_operator_build_target,
                    resolve_installed_operator_artifact,
                )

                if (
                    installed_operator_build_target(
                        native_module=symmetrix, backend=jit_backend
                    )
                    is not None
                ):
                    device_plan = _factorized_device_installed_plan(
                        jit_backend,
                        plan_target,
                        contract,
                        dtype,
                        self.evaluator,
                        apply_edge_weights=self.alchemical is not None,
                    )
                    installed_loader = device_plan.loader
                    if jit_backend == "cuda":
                        installed_blocks = device_plan.metadata[
                            "persistent_blocks_per_compute_unit"
                        ]

                        def installed_loader(path):
                            device_plan.loader(path, installed_blocks)

                    installed_resolution = resolve_installed_operator_artifact(
                        operator="R1",
                        identity=device_plan.metadata["generated_identity"],
                        abi={
                            "tag": device_plan.metadata["abi"],
                            "version": device_plan.metadata["abi_version"],
                        },
                        required_capabilities=device_plan.metadata["capabilities"],
                        loader=installed_loader,
                        admitted=lambda: bool(
                            getattr(
                                self.evaluator,
                                device_plan.ready_attribute,
                                False,
                            )
                        ),
                        native_module=symmetrix,
                        policy=self.jit_policy,
                    )
                    self.jit_diagnostics = (
                        *self.jit_diagnostics,
                        *installed_resolution.diagnostics,
                    )
                if (
                    installed_resolution is None
                    or installed_resolution.status != "resolved"
                ):
                    device_plan = _factorized_device_backend_plan(
                        jit_backend,
                        plan_target,
                        contract,
                        dtype,
                        self.evaluator,
                        apply_edge_weights=self.alchemical is not None,
                    )
                self.jit_compiler_request = device_plan.policy
                self.jit_compiler_backend = device_plan.selected_compiler
                if (
                    installed_resolution is not None
                    and installed_resolution.status == "resolved"
                ):
                    self.jit_compiler_request = "prebuilt"
                    self.jit_compiler_backend = "prebuilt"
                metadata = device_plan.metadata
                selected_edge_policy = device_plan.edge_policy
                selected_variant_id = device_plan.variant_id
                ready_attribute = device_plan.ready_attribute
                artifact_attribute = device_plan.artifact_attribute
                load_plugin = device_plan.loader
                if (
                    installed_resolution is not None
                    and installed_resolution.status == "resolved"
                ):
                    source = "installed-prebuilt-r1"

                    def prepare(*args, **kwargs):
                        return None

                    prepare_arguments = {
                        "abi": {
                            "tag": metadata["abi"],
                            "version": metadata["abi_version"],
                        },
                        "build": {"generator": "installed-prebuilt-r1"},
                    }
                else:
                    attempt = device_plan.build_attempt(self.jit_compiler_backend)
                    source = attempt.source
                    prepare = attempt.prepare
                    prepare_arguments = attempt.arguments
            elif specialization == "mh1" and jit_backend == "hip":
                from .jit import (
                    execution_hip_jit_backend_request,
                    prepare_hiprtc_jit_artifact,
                    select_execution_hip_jit_backend,
                )
                from .mace_nonlinear_jit_codegen import (
                    MH1_HIP_MODULE_ABI,
                    MH1_HIP_MODULE_ABI_VERSION,
                    execution_mh1_hip_module_v4_launch_plan,
                    execution_mh1_hip_module_v4_metadata,
                    render_execution_mh1_hip_module_v4,
                )

                self.jit_compiler_request = execution_hip_jit_backend_request()
                self.jit_compiler_backend = select_execution_hip_jit_backend(
                    self.jit_compiler_request
                )
                if self.jit_compiler_backend != "hiprtc":
                    raise RuntimeError(
                        "generated MACE-MH-1 HIP specialization requires hipRTC; "
                        "hipcc artifacts are not supported"
                    )
                metadata = execution_mh1_hip_module_v4_metadata(
                    contract,
                    device_environment,
                    node_state_policy=self.execution_mh1_node_state_policy,
                )
                source = render_execution_mh1_hip_module_v4(
                    contract,
                    device_environment,
                    node_state_policy=self.execution_mh1_node_state_policy,
                    precision=dtype,
                )
                launch_plan = execution_mh1_hip_module_v4_launch_plan(
                    contract,
                    device_environment,
                    node_state_policy=self.execution_mh1_node_state_policy,
                    precision=dtype,
                )
                selected_forward_policy = metadata["forward_policy"]
                selected_source_policy = metadata["source_policy"]
                selected_edge_policy = metadata["edge_policy"]
                selected_node_state_policy = metadata["node_state_policy"]
                selected_variant_id = (
                    f"{metadata['artifact_id']}-target-"
                    f"{metadata['target_id'].removeprefix('sha256:')[:12]}"
                    f"-node-{metadata['node_state_policy']}"
                )
                prepare = prepare_hiprtc_jit_artifact
                prepare_arguments = {
                    "abi": {
                        "tag": MH1_HIP_MODULE_ABI,
                        "version": MH1_HIP_MODULE_ABI_VERSION,
                    },
                    "build": {
                        "generator": "symmetrix.jit.mh1-hip-module-v1",
                        "precision": dtype,
                        "contract": metadata,
                        "launch_plan": launch_plan,
                    },
                    "target": device_environment,
                    "artifact_name": "execution_mh1_hip_module",
                }
                ready_attribute = "jit_mh1_cuda_plugin_v5_ready"
                artifact_attribute = "jit_mh1_cuda_plugin_artifact_id"
                load_plugin = getattr(self.evaluator, loader_name)
            elif jit_backend == "cuda":
                from .jit import (
                    prepare_execution_cuda_jit_artifact,
                    prepare_nvrtc_jit_artifact,
                    select_execution_cuda_jit_backend,
                    execution_cuda_jit_backend_request,
                )

                compute_capability = cuda_environment.get("compute_capability_code")
                if not isinstance(compute_capability, int):
                    dotted = str(cuda_environment.get("compute_capability", ""))
                    major, separator, minor = dotted.partition(".")
                    if not separator or not major.isdigit() or not minor.isdigit():
                        raise RuntimeError(
                            "the native evaluator reported an invalid CUDA "
                            "compute capability"
                        )
                    compute_capability = 10 * int(major) + int(minor)
                self.jit_compiler_request = execution_cuda_jit_backend_request()
                self.jit_compiler_backend = select_execution_cuda_jit_backend(
                    self.jit_compiler_request
                )
                if specialization == "mh1" and self.jit_compiler_backend != "nvrtc":
                    raise RuntimeError(
                        "generation-19 MACE-MH-1 CUDA specialization requires "
                        "the composed NVRTC module; the retired monolithic "
                        "plugin renderer is unavailable"
                    )
                if specialization == "mh1":
                    from . import mace_nonlinear_jit_codegen as jit_codegen

                    metadata_function = getattr(
                        jit_codegen, "jit_mh1_cuda_plugin_v5_metadata", None
                    )
                    module_render_function = getattr(
                        jit_codegen, "render_execution_mh1_cuda_module_v4", None
                    )
                    launch_plan_function = getattr(
                        jit_codegen,
                        "execution_mh1_cuda_module_v4_launch_plan",
                        None,
                    )
                    forward_policy_function = getattr(
                        jit_codegen,
                        "resolve_execution_mh1_cuda_forward_policy",
                        None,
                    )
                    source_policy_function = getattr(
                        jit_codegen,
                        "resolve_execution_mh1_cuda_source_policy",
                        None,
                    )
                    edge_policy_function = getattr(
                        jit_codegen,
                        "resolve_execution_mh1_cuda_edge_policy",
                        None,
                    )
                    if (
                        metadata_function is None
                        or module_render_function is None
                        or launch_plan_function is None
                        or forward_policy_function is None
                        or source_policy_function is None
                        or edge_policy_function is None
                    ):
                        raise RuntimeError(
                            "generated MACE-MH-1 CUDA specialization is not "
                            "available in this Symmetrix build"
                        )
                    forward_policy = forward_policy_function(
                        mh1_v3_contract, compute_capability, "auto"
                    )
                    source_policy = source_policy_function(
                        mh1_v3_contract, compute_capability, "auto"
                    )
                    edge_policy = edge_policy_function(
                        mh1_v3_contract, compute_capability, "auto"
                    )
                    dense_policy = _mh1_dense_policy_request()
                    metadata = metadata_function(
                        contract,
                        compute_capability,
                        forward_policy=forward_policy,
                        source_policy=source_policy,
                        edge_policy=edge_policy,
                        node_state_policy=self.execution_mh1_node_state_policy,
                    )
                    source = module_render_function(
                        contract,
                        compute_capability,
                        forward_policy=forward_policy,
                        source_policy=source_policy,
                        edge_policy=edge_policy,
                        node_state_policy=self.execution_mh1_node_state_policy,
                        precision=dtype,
                    )
                    launch_plan = launch_plan_function(
                        contract,
                        compute_capability,
                        forward_policy=forward_policy,
                        source_policy=source_policy,
                        edge_policy=edge_policy,
                        node_state_policy=self.execution_mh1_node_state_policy,
                        precision=dtype,
                        dense_policy=dense_policy,
                    )
                    selected_forward_policy = forward_policy
                    selected_source_policy = source_policy
                    selected_edge_policy = edge_policy
                    selected_dense_policy = dense_policy
                    selected_node_state_policy = metadata["node_state_policy"]
                    selected_variant_id = (
                        f"{metadata['artifact_id']}-fwd-"
                        f"{forward_policy['policy_id'].removeprefix('sha256:')[:12]}"
                        "-src-"
                        f"{source_policy['policy_id'].removeprefix('sha256:')[:12]}"
                        "-edge-"
                        f"{edge_policy['policy_id'].removeprefix('sha256:')[:12]}"
                        f"-node-{metadata['node_state_policy']}"
                        f"-dense-{dense_policy}"
                    )
                    generator = "symmetrix.jit.mh1-cuda-module-v1"
                    artifact_name = "execution_mh1_cuda_module"
                    ready_attribute = "jit_mh1_cuda_plugin_v5_ready"
                    artifact_attribute = "jit_mh1_cuda_plugin_artifact_id"
                prepare = (
                    prepare_nvrtc_jit_artifact
                    if self.jit_compiler_backend == "nvrtc"
                    else prepare_execution_cuda_jit_artifact
                )
                abi_tag = metadata["abi"]
                abi_version = metadata["abi_version"]
                if specialization == "mh1" and launch_plan is not None:
                    abi_tag = jit_codegen.MH1_CUDA_MODULE_ABI
                    abi_version = jit_codegen.MH1_CUDA_MODULE_ABI_VERSION
                prepare_arguments = {
                    "abi": {
                        "tag": abi_tag,
                        "version": abi_version,
                    },
                    "build": {
                        "generator": generator,
                        "precision": dtype,
                        "contract": metadata,
                    },
                    "compute_capability": cuda_environment,
                    "artifact_name": artifact_name,
                }
                if launch_plan is not None:
                    prepare_arguments["build"]["launch_plan"] = launch_plan
                load_plugin = getattr(self.evaluator, loader_name)
            else:
                from .jit import prepare_jit_artifact

                if specialization == "mh1":
                    from . import mace_nonlinear_jit_codegen as jit_codegen
                    from .mace_nonlinear_jit_codegen import (
                        execution_mh1_node_program_metadata,
                    )

                    from .mace_nonlinear_jit_codegen import (
                        render_jit_mh1_host_plugin_v7 as render_function,
                    )

                    generator = "symmetrix.jit.mh1-host-v7-composed"
                    ready_attribute = "jit_mh1_host_plugin_v7_ready"
                    mh1_abi = (
                        jit_codegen.MH1_HOST_PLUGIN_V7_ABI,
                        jit_codegen.MH1_HOST_PLUGIN_V7_ABI_VERSION,
                    )

                    def metadata_function(value):
                        return execution_mh1_node_program_metadata(
                            value,
                            backend="host",
                            node_state_policy=self.execution_mh1_node_state_policy,
                        )

                    artifact_name = "jit_mh1_host_plugin"
                    artifact_attribute = "jit_mh1_host_plugin_artifact_id"
                else:
                    from .mace_jit_codegen import (
                        render_jit_r1_host_plugin as render_function,
                    )
                    from .mace_jit_codegen import (
                        jit_r1_host_plugin_metadata as metadata_function,
                    )

                    generator = "symmetrix.jit.r1-host-v2"
                    artifact_name = "factorized_host_plugin"
                    ready_attribute = "jit_host_plugin_ready"
                    artifact_attribute = "jit_host_plugin_artifact_id"
                if specialization == "r1":
                    from .installed_operator_artifact import (
                        installed_operator_build_target,
                    )
                    from .jit import probe_compiler_identity, resolve_host_jit_policy

                    installed_r1_target = installed_operator_build_target(
                        native_module=symmetrix, backend="host"
                    )
                    requested_host_target = device_environment.get("cpu_target")
                    if requested_host_target is None:
                        requested_host_target = device_environment.get("host_target")
                    if requested_host_target is not None and (
                        not isinstance(requested_host_target, str)
                        or not requested_host_target
                    ):
                        raise RuntimeError(
                            "the host Execution R1 target must be a nonempty string"
                        )
                    host_compiler_command = None
                    host_policy = None
                    if installed_r1_target is None:
                        host_compiler_command, _ = probe_compiler_identity()
                        host_policy = resolve_host_jit_policy(
                            host_compiler_command, target=requested_host_target
                        )
                    initial_r1_target = (
                        installed_r1_target
                        if host_policy is None
                        else host_policy.effective_target
                    )
                    metadata = metadata_function(
                        contract,
                        precision=dtype,
                        apply_edge_weights=self.alchemical is not None,
                        target=initial_r1_target,
                    )
                    source = render_function(
                        contract,
                        precision=dtype,
                        apply_edge_weights=self.alchemical is not None,
                        target=initial_r1_target,
                    )
                else:
                    metadata = metadata_function(contract)
                    source = render_function(
                        contract,
                        precision=dtype,
                        node_state_policy=self.execution_mh1_node_state_policy,
                    )
                    if specialization == "mh1":
                        selected_node_state_policy = metadata["node_state_policy"]
                        metadata = {
                            **metadata,
                            "abi": mh1_abi[0],
                            "abi_version": mh1_abi[1],
                        }
                prepare = prepare_jit_artifact
                prepare_arguments = {
                    "abi": {
                        "tag": metadata["abi"],
                        "version": metadata["abi_version"],
                    },
                    "build": {
                        "generator": generator,
                        "precision": dtype,
                        "contract": metadata,
                    },
                    "cxx_flags": None,
                    "artifact_name": artifact_name,
                }
                load_plugin = getattr(self.evaluator, loader_name)

            if device_plan is None:
                # The device plan above already derived its ABI block from the
                # envelope; every other publication path validates it here, so no
                # published artifact can carry an incomplete identity.
                from .jit import validate_artifact_envelope

                if specialization == "mh1":
                    from .mace_nonlinear_jit_codegen import (
                        NONLINEAR_ARTIFACT_ENVELOPE,
                    )

                    envelope = NONLINEAR_ARTIFACT_ENVELOPE
                else:
                    from .mace_jit_codegen import R1_ARTIFACT_ENVELOPE

                    envelope = R1_ARTIFACT_ENVELOPE
                validate_artifact_envelope(metadata, envelope)

            prepare_arguments["build"] = {
                **prepare_arguments["build"],
                "jit_generation_version": jit_generation_version,
            }
            source_content_sha256 = native_source_content_sha256(symmetrix)
            prepare_arguments["source_content_sha256"] = source_content_sha256
            prepare_arguments["show_progress"] = True
            if jit_backend == "cuda":
                if self.jit_compiler_backend == "nvrtc":
                    prepare_arguments["nvrtc_options"] = ("--split-compile=2",)
                elif self.jit_compiler_backend == "nvcc":
                    prepare_arguments["nvcc_flags"] = ("--split-compile=2",)
            if specialization == "mh1" and launch_plan is not None:
                launch_plan_json = json.dumps(
                    launch_plan, sort_keys=True, separators=(",", ":")
                )

                def load_artifact(path):
                    load_plugin(path, launch_plan_json)

            elif specialization == "r1" and jit_backend == "cuda":
                blocks_per_compute_unit = metadata["persistent_blocks_per_compute_unit"]

                def load_artifact(path):
                    load_plugin(path, blocks_per_compute_unit)

            else:
                load_artifact = load_plugin

            if specialization == "r1" and installed_resolution is None:
                from .installed_operator_artifact import (
                    resolve_installed_operator_artifact,
                )

                installed_resolution = resolve_installed_operator_artifact(
                    operator="R1",
                    identity=metadata.get(
                        "generated_identity",
                        {"artifact_id": metadata["artifact_id"]},
                    ),
                    abi=prepare_arguments["abi"],
                    required_capabilities=metadata.get("capabilities", 0),
                    loader=load_artifact,
                    admitted=lambda: bool(
                        getattr(self.evaluator, ready_attribute, False)
                    ),
                    native_module=symmetrix,
                    policy=self.jit_policy,
                )
                self.jit_diagnostics = (
                    *self.jit_diagnostics,
                    *installed_resolution.diagnostics,
                )

            if (
                specialization == "r1"
                and jit_backend == "host"
                and installed_resolution is not None
                and installed_resolution.status != "resolved"
            ):
                if host_policy is None:
                    host_compiler_command, _ = probe_compiler_identity()
                    host_policy = resolve_host_jit_policy(
                        host_compiler_command, target=requested_host_target
                    )
                runtime_target = host_policy.effective_target
                if runtime_target != initial_r1_target:
                    metadata = metadata_function(
                        contract,
                        precision=dtype,
                        apply_edge_weights=self.alchemical is not None,
                        target=runtime_target,
                    )
                    source = render_function(
                        contract,
                        precision=dtype,
                        apply_edge_weights=self.alchemical is not None,
                        target=runtime_target,
                    )
                    validate_artifact_envelope(metadata, R1_ARTIFACT_ENVELOPE)
                    prepare_arguments["abi"] = {
                        "tag": metadata["abi"],
                        "version": metadata["abi_version"],
                    }
                    prepare_arguments["build"] = {
                        **prepare_arguments["build"],
                        "contract": metadata,
                    }
                prepare_arguments.update(
                    cxx=host_compiler_command,
                    cxx_flags=None,
                    host_policy=host_policy,
                )

            def prepare_r1():
                return prepare(source, **prepare_arguments)

            operator_plan = None
            operator_futures = {}
            r1_future = None
            execution_contracts = model_data.get("execution_contracts", {})
            parallel_operator_backend = None
            product_requests = None
            if specialization == "mh1" and isinstance(
                contract.get("node_program"), dict
            ):
                from .mace_jit_operator_artifact import (
                    _mh1_product_artifact_requests,
                )
                from .mace_nonlinear_execution_contract import (
                    project_execution_mh1_product_contract,
                )

                mh1_product_descriptors = tuple(
                    layer["product"] for layer in contract["node_program"]["layers"]
                )
                projected_products = tuple(
                    project_execution_mh1_product_contract(
                        product,
                        # The contraction ABI follows the validated output
                        # basis. Polar-S retains a scalar-only final product;
                        # keeping it does not turn that product into M0.
                        final=len(product["blocks"]["output"]) == 1,
                    )
                    for product in mh1_product_descriptors
                )
                product_requests = _mh1_product_artifact_requests(projected_products)
                parallel_operator_backend = jit_backend
            elif (
                specialization == "r1"
                and self.low_memory_request
                and jit_backend == "cuda"
            ):
                parallel_operator_backend = "cuda"
            elif (
                specialization == "r1"
                and self.low_memory_request
                and jit_backend == "host"
                and isinstance(execution_contracts.get("M0"), dict)
            ):
                parallel_operator_backend = "host"
            if parallel_operator_backend is not None and (
                installed_resolution is None
                or installed_resolution.status != "resolved"
            ):
                from concurrent.futures import ThreadPoolExecutor

                from .mace_jit_operator_artifact import (
                    _plan_low_memory_operator_modules,
                    _prepare_with_initial_future,
                    _submit_operator_artifact_jobs,
                )

                operator_plan = _plan_low_memory_operator_modules(
                    self.evaluator,
                    model_data=model_data,
                    precision=dtype,
                    backend=parallel_operator_backend,
                    target=(
                        cuda_environment
                        if parallel_operator_backend == "cuda"
                        else device_environment
                    ),
                    jit_generation_version=jit_generation_version,
                    source_content_sha256=source_content_sha256,
                    prefer_host_m0_plugin=parallel_operator_backend == "host",
                    apply_edge_weights=self.alchemical is not None,
                    operator_requests=product_requests,
                )
                if operator_plan.jobs:
                    with ThreadPoolExecutor(
                        max_workers=(
                            1 + len(operator_plan.jobs)
                            if parallel_operator_backend == "cuda"
                            else 2
                        ),
                        thread_name_prefix="symmetrix-jit",
                    ) as executor:
                        r1_future = executor.submit(prepare_r1)
                        operator_futures = _submit_operator_artifact_jobs(
                            executor, operator_plan.jobs
                        )
                    prepare_r1 = _prepare_with_initial_future(prepare_r1, r1_future)

            if (
                installed_resolution is not None
                and installed_resolution.status == "resolved"
            ):
                result = installed_resolution
                retained_quarantines = ()
                self.jit_cache_key = None
                self.jit_status = "loaded"
                self.jit_origin = "prebuilt"
            else:
                attempt = load_validated_jit_artifact(
                    prepare_r1,
                    load_artifact,
                    artifact_key=lambda loaded: (
                        self.jit_compiler_backend,
                        loaded.cache_key,
                        str(loaded.artifact_path),
                    ),
                )
                self.jit_cache_key = attempt.cache_key
                self.jit_diagnostics = (
                    *self.jit_diagnostics,
                    *attempt.diagnostics,
                )
                if attempt.status == "unavailable":
                    self._record_direct_artifact_diagnostic(
                        artifact_rejected=False,
                        cache_key=attempt.cache_key,
                        artifact_path=attempt.result.artifact_path,
                        backend=jit_backend,
                    )
                    self._jit_failed(
                        attempt.result.reason
                        or "the JIT cache did not produce an artifact",
                        self.jit_diagnostics,
                    )
                    return
                if attempt.status == "load-failed":
                    raise attempt.error
                if attempt.status == "exhausted":
                    self._record_direct_artifact_diagnostic(
                        artifact_rejected=True,
                        cache_key=attempt.cache_key,
                        artifact_path=None,
                        backend=jit_backend,
                    )
                    self._jit_failed(
                        "the loaded R1 artifact was rejected as stale",
                        self.jit_diagnostics,
                    )
                result = attempt.result
                retained_quarantines = attempt.quarantines
                self.jit_status = result.status
                self.jit_origin = "cache" if result.status == "cached" else "runtime"
                self.jit_diagnostics = (
                    *self.jit_diagnostics,
                    "origin="
                    + self.jit_origin
                    + " status="
                    + ("hit" if self.jit_origin == "cache" else "compiled"),
                )
            if hasattr(self.evaluator, ready_attribute) and not bool(
                getattr(self.evaluator, ready_attribute)
            ):
                raise RuntimeError(
                    f"the evaluator did not retain the loaded {jit_backend} plugin"
                )
            for retained_quarantine in retained_quarantines:
                self.jit_diagnostics = (
                    *self.jit_diagnostics,
                    *remove_jit_quarantine(retained_quarantine),
                )
            self.jit_artifact_path = str(result.artifact_path)
            self.jit_artifact_id = getattr(
                self.evaluator, artifact_attribute, metadata["artifact_id"]
            )
            self.jit_forward_policy = selected_forward_policy
            self.jit_source_policy = selected_source_policy
            self.jit_edge_policy = selected_edge_policy
            self.jit_dense_policy = selected_dense_policy
            self.jit_node_state_policy = selected_node_state_policy
            self.jit_variant_id = selected_variant_id
            if specialization == "mh1" and product_requests is not None:
                from .mace_jit_operator_artifact import (
                    _load_low_memory_operator_modules,
                    _validate_mh1_product_module_records,
                )

                if operator_plan is None:
                    raise RuntimeError("MH-1 product artifact plan is incomplete")
                modules, diagnostics = _load_low_memory_operator_modules(
                    self.evaluator,
                    operator_plan,
                    prepared=operator_futures,
                )
                module_target = next(iter(modules.values())).get("target")
                validated_modules = _validate_mh1_product_module_records(
                    modules,
                    product_requests,
                    backend=jit_backend,
                    precision=dtype,
                    target=module_target,
                )
                if not bool(
                    getattr(
                        self.evaluator,
                        "execution_mh1_product_modules_ready",
                        False,
                    )
                ):
                    raise RuntimeError(
                        "the evaluator did not retain the complete MH-1 product "
                        "artifact set"
                    )
                self.jit_operator_modules.update(validated_modules)
                self.jit_diagnostics = (*self.jit_diagnostics, *diagnostics)
            if specialization == "r1" and jit_backend == "host" and self.metal_request:
                self._configure_metal_r1(model_data)
            if specialization == "r1" and self.low_memory_request:
                if operator_plan is not None:
                    from .mace_jit_operator_artifact import (
                        _load_low_memory_operator_modules,
                    )

                    modules, diagnostics = _load_low_memory_operator_modules(
                        self.evaluator,
                        operator_plan,
                        prepared=operator_futures,
                    )
                    self.jit_operator_modules.update(modules)
                    self.jit_diagnostics = (
                        *self.jit_diagnostics,
                        *diagnostics,
                    )
                elif jit_backend in ("cuda", "hip"):
                    self._configure_low_memory_operator_modules(
                        model_data=model_data,
                        dtype=dtype,
                        backend=jit_backend,
                        target=(
                            cuda_environment
                            if jit_backend == "cuda"
                            else device_environment
                        ),
                        jit_generation_version=jit_generation_version,
                    )
                elif jit_backend == "host" and callable(
                    getattr(self.evaluator, "_set_low_memory", None)
                ):
                    self._configure_low_memory_operator_modules(
                        model_data=model_data,
                        dtype=dtype,
                        backend="host",
                        target=device_environment,
                        jit_generation_version=jit_generation_version,
                        prefer_host_m0_plugin=True,
                    )
            self.jit_reason = None
        except _JitRequiredError:
            raise
        except Exception as exc:
            diagnostics = (*self.jit_diagnostics, f"{type(exc).__name__}: {exc}")
            self._jit_failed(exc, diagnostics)

    def _configure_staged_pipeline(self):
        """Install the family's staged execution into the one evaluator.

        The generated-artifact pass has already run (``_configure_jit``), so
        the whole-model admission credential exists; this method installs the
        staged bundle and, for the cursor families, admits the route. It never
        constructs a second evaluator.
        """

        if self.execution_pipeline != _EXECUTION_PIPELINE_STAGED:
            return
        from .jit import jit_cache_root

        model_data = self._staged_model_data
        if model_data is None:
            model_data = self._read_json_model(self._staged_model_file)
        if model_data is None:
            raise PolicyAdmissionError(
                "execution_pipeline='staged' requires the model's JSON contract, "
                f"and {self._staged_model_file!r} could not be read"
            )
        resolution = self.policy_resolution
        compile_policy = (
            resolution.compile_policy if resolution is not None else "prepare-on-miss"
        )
        policy_cell = resolution.cell_id if resolution is not None else "<unresolved>"
        cache_root = jit_cache_root().expanduser().resolve()

        if self.staged_mechanism == "mh1-bundle":
            from .foundation_pipeline_artifact import _canonical_fingerprint

            model_identity = getattr(self, "_staged_bundle_model_identity", None)
            if model_identity is None:
                model_identity = _canonical_fingerprint({"model_file": model_data})
            self._configure_mh1_pipeline_bundle(
                model_data=model_data,
                model_identity=model_identity,
                target=self.staged_target,
            )
            return

        from . import family_registry
        from . import pipeline_artifacts as artifacts
        from .pipeline import Pipeline
        from .staged_bundle import load_foundation_stage_bundle

        if (
            self.execution_tile_mode == "untiled"
            and self._native_model_type in ("MACE", "MACELES")
            and self.alchemical is None
        ):
            self._skin_policy = _NeighborSkinPolicy(
                self.neighbor_skin, self._auto_neighbor_skin
            )

        if self.staged_mechanism == "foundation-in-evaluator":
            # The LES terms stay native in the evaluator; the staged bundle
            # replaces only its stage execution.
            prepared = load_foundation_stage_bundle(
                self.evaluator,
                model_data,
                target=self.staged_target,
                stage_variants=self.staged_stage_variants,
                cache_root=cache_root,
                compile_policy=compile_policy,
                policy_cell=policy_cell,
                deterministic=self.execution_deterministic,
            )
            if self.execution_deterministic:
                self._record_deterministic_selection(prepared["stages"])
            return

        route = artifacts.resolve_route(model_data)
        entry = family_registry.declared_registry().by_key(route.family_key)
        precision = artifacts.evaluator_precision(self.evaluator)
        target, precision = artifacts.validate_target_precision(
            route, self.staged_target, precision
        )
        handle = artifacts.EvaluatorHandle(evaluator=self.evaluator)
        prepared, _packet_extents = artifacts.prepare_staged_artifacts(
            handle,
            Path(self._staged_model_file),
            dict(model_data),
            route,
            entry,
            target=target,
            precision=precision,
            cache_root=cache_root,
            overrides={},
            stage_variants=self.staged_stage_variants,
            compile_policy=compile_policy,
            policy_cell=policy_cell,
            deterministic=self.execution_deterministic,
            resolve_plan=False,
        )
        self._retire_mh0_session()
        self._mh0_staged_handle = handle
        self._mh0_pipeline_prepared = prepared
        # No Pipeline cache_root: that root is the development override
        # cache, and the production JIT root is refused there. The session
        # prepares over the owner's admitted bundle and never compiles.
        self._mh0_staged_pipeline = Pipeline(
            self._staged_model_file,
            target=target,
            precision=precision,
            neighbor_skin=self.neighbor_skin,
            model_data=model_data,
        )
        if self.execution_deterministic:
            self._record_deterministic_selection(tuple(prepared.records))

    def _record_deterministic_selection(self, stage_order):
        """Record the deterministic overlay an admission just applied.

        The overlay is decided where the model's stage order is known (the
        bundle loader), so the calculator records the admitted variants and
        a reason that names them after admission: a replaced evaluator's
        re-admission recomputes both rather than replaying construction's.
        """

        selected = [
            stage for stage in ("r0_reverse", "r1_reverse") if stage in stage_order
        ]
        self.staged_stage_variants = {
            **self.staged_stage_variants,
            **{stage: "deterministic" for stage in selected},
        }
        self.staged_selection_reason = (
            f"{self.staged_selection_reason} execution_deterministic=True "
            "selected the deterministic variant of " + ", ".join(selected) + "."
        )

    @staticmethod
    def _native_evaluator_class(model_type, dtype):
        """Return the native evaluator class the model's family declares."""

        return family_registry.resolve_model_evaluator_class(
            model_type=model_type,
            dtype=dtype,
            native=symmetrix,
        )

    def _resolved_family_entry(self):
        """Return the family entry this calculator's evaluator was resolved from.

        A constructed calculator carries the entry its model type resolved to;
        a calculator assembled directly for a focused test resolves it from its
        model type on first use, so the capability gate reads one declaration
        either way.
        """

        entry = getattr(self, "_family_entry", None)
        if entry is not None:
            return entry
        model_type = getattr(self, "_native_model_type", "MACE")
        entry = family_registry.declared_registry().detect(model_type=model_type)
        if entry is None:
            raise ValueError(f"Unsupported Symmetrix model_type '{model_type}'.")
        return entry

    @staticmethod
    def _is_native_json_parse_error(error):
        message = str(error)
        return "[json.exception.parse_error." in message or (
            "not native json" in message.lower()
        )

    @staticmethod
    def _is_native_json_schema_error(error):
        message = str(error)
        return "[json.exception." in message and not (
            Symmetrix._is_native_json_parse_error(error)
        )

    @staticmethod
    def _json_metadata(model_file):
        try:
            model_type, has_field_coupling = symmetrix._model_metadata(str(model_file))
            return {
                "model_type": model_type,
                "has_field_coupling": has_field_coupling,
            }
        except RuntimeError as error:
            if Symmetrix._is_native_json_schema_error(error):
                raise
            return None
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def _require_metal_model_family(self):
        if not self.metal_request:
            return
        if self._native_model_type == "MACE_Polar":
            # The backbone's direct tensor products run on the Metal GPU; the
            # Polar chain and electrostatics stay on the host.
            return
        if self._native_model_type == "MACE" and not self._model_single_layer_readout:
            # Like the generated direct R1 path on the CPU and CUDA, the Metal
            # stages support edge harmonics up to l_max 3.
            l_max = getattr(getattr(self, "evaluator", None), "l_max", None)
            if l_max is not None and l_max > 3:
                raise ValueError(
                    f"metal=True supports l_max up to 3, as does "
                    f"streamed_edges='direct'; this model has l_max {l_max}. "
                    "Leave metal unset and use streamed_edges='direct'."
                )
            return
        # Only two-interaction standard MACE has been qualified on the Metal
        # stages; other families would reach them untested.
        family = (
            "single-layer MACE"
            if self._native_model_type == "MACE"
            else self._native_model_type
        )
        raise ValueError(
            "metal=True supports two-interaction standard MACE and MACE-POLAR-1 "
            f"models; {family} is not qualified on the Metal backend. Leave metal unset "
            "to evaluate it on the CPU."
        )

    def _raise_if_macefield_checkpoint(self, model_file):
        try:
            import torch
        except ImportError:
            return

        model = torch.load(
            model_file,
            map_location=torch.device("cpu"),
            weights_only=False,
        )

        is_macefield = type(model).__name__ == "MACEField" or (
            hasattr(model, "field_feats") and hasattr(model, "field_linear")
        )
        if is_macefield:
            if self.alchemical is not None:
                raise ValueError(
                    "Alchemical execution does not support MACEField models."
                )
            raise RuntimeError(
                "MACEField PyTorch checkpoints cannot be used directly with Symmetrix. "
                "Convert/extract the model to Symmetrix JSON first, then pass the JSON file."
            )

    def check_state(self, atoms, tol=1e-15):
        state = super().check_state(atoms, tol=tol)
        if (
            self.alchemical is not None
            and self._alchemical_evaluated_version != self.alchemical.version
            and "info" not in state
        ):
            state.append("info")
        if (
            self._has_native_field_coupling()
            and not state
            and (
                not hasattr(self, "atoms")
                or not equal(
                    self._macefield_electric_field,
                    self._resolve_electric_field(atoms),
                    atol=tol,
                )
            )
        ):
            state.append("info")
        if (
            not state
            and getattr(self, "_family_frontend_adapter", None) is not None
            and not self._family_frontend_adapter.inputs_unchanged(self, atoms, tol)
        ):
            state.append("info")
        return state

    def _has_native_field_coupling(self):
        return hasattr(self, "evaluator") and getattr(
            self.evaluator, "has_field_coupling", False
        )

    def _validate_family_input_mutation(self, name):
        """Reject a family-specific input after family detection selected none."""

        if not hasattr(self, "_family_frontend_adapter"):
            return
        if self._family_frontend_adapter is not None:
            return
        if name == "electric_field" and self._has_native_field_coupling():
            return
        raise ValueError(
            f"Polar-only MACE_Polar option {name} cannot be assigned to "
            f"model family {self._native_model_type!r}"
        )

    def _validate_les_input_mutation(self, name: str):
        if not hasattr(self, "_is_mace_les"):
            return
        if self._is_mace_les:
            return
        raise ValueError(
            f"LES-only MACELES option {name} cannot be assigned to "
            f"model family {self._native_model_type!r}"
        )

    def _reset_les_solver_diagnostics_after_mutation(self):
        self._les_testing_override_active = False
        if hasattr(self, "evaluator") and getattr(self, "_is_mace_les", False):
            pm_diag = self.evaluator._les_particle_mesh_diagnostics_for_testing
            self._les_testing_override_generation = int(
                pm_diag.get("testing_override_generation", 0)
            )
        if hasattr(self, "_les_solver_diagnostics"):
            self._les_solver_diagnostics = {
                "requested_solver": self._les_electrostatics,
                "resolved_solver": "unresolved",
                "solver_reason": "not_evaluated",
                "pme_mesh": (
                    list(self._les_pme_mesh) if self._les_pme_mesh is not None else None
                ),
                "pme_order": self._les_pme_order,
                "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
                "estimated_atom_mode_pairs": 0,
            }
        if hasattr(self, "results"):
            self.results.clear()
        if hasattr(self, "evaluator") and getattr(self, "_is_mace_les", False):
            self._refresh_diagnostics()

    @property
    def les_electrostatics(self):
        """Runtime periodic electrostatics policy for MACELES."""

        return self._les_electrostatics

    @les_electrostatics.setter
    def les_electrostatics(self, value):
        normalized = _validate_les_electrostatics(value)
        self._validate_les_input_mutation("les_electrostatics")
        self._les_electrostatics = normalized
        self._reset_les_solver_diagnostics_after_mutation()

    @property
    def les_pme_mesh(self):
        """Runtime PME mesh dimensions for MACELES (or None for automatic sizing)."""

        return self._les_pme_mesh

    @les_pme_mesh.setter
    def les_pme_mesh(self, value):
        mesh = _validate_les_pme_mesh(value)
        self._validate_les_input_mutation("les_pme_mesh")
        self._les_pme_mesh = mesh
        self._reset_les_solver_diagnostics_after_mutation()

    @property
    def les_pme_order(self):
        """Runtime PME cardinal B-spline interpolation order for MACELES."""

        return self._les_pme_order

    @les_pme_order.setter
    def les_pme_order(self, value):
        order = _validate_les_pme_order(value)
        self._validate_les_input_mutation("les_pme_order")
        self._les_pme_order = order
        self._reset_les_solver_diagnostics_after_mutation()

    @property
    def polar_electrostatics(self):
        """Runtime electrostatics policy for the MACE Polar family."""

        return self._polar_electrostatics

    @polar_electrostatics.setter
    def polar_electrostatics(self, value):
        if value not in {
            "auto",
            "realspace",
            "periodic",
            "direct_reciprocal",
            "pme",
        }:
            raise ValueError(
                "polar_electrostatics must be one of 'auto', 'realspace', "
                "'periodic', 'direct_reciprocal', or 'pme'"
            )
        self._validate_family_input_mutation("polar_electrostatics")
        self._polar_electrostatics = value
        if hasattr(self, "results"):
            self.results.clear()

    @property
    def polar_pme_mesh(self):
        """Runtime PME mesh dimensions for the MACE Polar family."""

        return self._polar_pme_mesh

    @polar_pme_mesh.setter
    def polar_pme_mesh(self, value):
        try:
            mesh = tuple(
                _positive_runtime_integer(extent, "polar_pme_mesh extent")
                for extent in value
            )
        except TypeError as error:
            raise ValueError("polar_pme_mesh must contain three integers") from error
        if len(mesh) != 3:
            raise ValueError("polar_pme_mesh must contain three positive integers")
        self._validate_family_input_mutation("polar_pme_mesh")
        self._polar_pme_mesh = mesh
        if hasattr(self, "results"):
            self.results.clear()

    @property
    def polar_pme_order(self):
        """Runtime PME cardinal B-spline interpolation order."""

        return self._polar_pme_order

    @polar_pme_order.setter
    def polar_pme_order(self, value):
        order = _positive_runtime_integer(value, "polar_pme_order")
        self._validate_family_input_mutation("polar_pme_order")
        self._polar_pme_order = order
        if hasattr(self, "results"):
            self.results.clear()

    @property
    def polar_shared_batches(self):
        """Whether compatible Polar batch structures share electrostatics calls."""

        return self._polar_shared_batches

    @polar_shared_batches.setter
    def polar_shared_batches(self, value):
        if not isinstance(value, bool):
            raise ValueError("polar_shared_batches must be True or False")
        self._validate_family_input_mutation("polar_shared_batches")
        self._polar_shared_batches = value
        if hasattr(self, "results"):
            self.results.clear()

    @property
    def total_charge(self):
        """The total charge the PolarMACE equilibration targets, if set."""
        return self._total_charge

    @total_charge.setter
    def total_charge(self, value):
        self._validate_family_input_mutation("total_charge")
        self._total_charge = value
        self.results.clear()

    @property
    def total_spin(self):
        """The total spin the PolarMACE equilibration targets, if set."""
        return self._total_spin

    @total_spin.setter
    def total_spin(self, value):
        self._validate_family_input_mutation("total_spin")
        self._total_spin = value
        self.results.clear()

    @property
    def fermi_level(self):
        """The fermi level the PolarMACE graph carries, if set."""
        return self._fermi_level

    @fermi_level.setter
    def fermi_level(self, value):
        self._validate_family_input_mutation("fermi_level")
        self._fermi_level = value
        self.results.clear()

    def _program_declares_polar_dipole_output(self):
        """Report whether this family's compiled program carries a dipole.

        The dipole is the PolarMACE family's own output (its ``dipole_readout``
        node, fed by the equilibrated density); reading it off the program the
        evaluator compiles is what keeps the frontend's output surface and the
        program from drifting apart.
        """

        if not hasattr(self, "evaluator"):
            return False
        if not family_registry.supports_surface(
            self._resolved_family_entry(), self.evaluator, "polar_graph_inputs"
        ):
            return False
        program = getattr(self.evaluator, "family_program", None)
        if not isinstance(program, dict):
            return False
        return any(
            isinstance(node, dict) and node.get("kind") == "dipole_readout"
            for node in program.get("operators", ())
        )

    def _polar_graph_inputs_unchanged(self, atoms, tol):
        """Report whether the resolved polar graph inputs are the last ones."""

        resolved = self._resolve_polar_graph_inputs(atoms)
        previous = self._polar_graph_inputs
        return bool(equal(previous, resolved, atol=tol))

    def _resolve_polar_graph_inputs(self, atoms=None):
        """Resolve the PolarMACE family's graph-level scalar program inputs.

        Precedence is the MACEField field's: an explicitly set value wins, then
        the structure's own ``atoms.info`` entry, then the neutral default
        (zero charge and spin, zero fermi level, and a zero field).  The result
        is the tuple the family's declared input surface takes.
        """

        if atoms is None:
            atoms = getattr(self, "atoms", None)
        info = getattr(atoms, "info", None) or {}
        return {
            "total_charge": self._resolve_polar_scalar(
                "total_charge", info, self._total_charge, 0.0
            ),
            "total_spin": self._resolve_polar_scalar(
                "total_spin", info, self._total_spin, 0.0
            ),
            "fermi_level": self._resolve_polar_scalar(
                "fermi_level", info, self._fermi_level, 0.0
            ),
            "electric_field": self._resolve_electric_field(atoms),
        }

    @staticmethod
    def _resolve_polar_scalar(name, info, explicit, default):
        if explicit is not None:
            value = explicit
        elif name in info:
            value = info[name]
        else:
            return default
        if isinstance(value, bool) or not np.isscalar(value):
            raise ValueError(
                f"the PolarMACE {name} input must be a graph-level scalar."
            )
        resolved = float(value)
        if not np.isfinite(resolved):
            raise ValueError(f"the PolarMACE {name} input must be finite.")
        return resolved

    def _apply_polar_graph_inputs(self, atoms=None):
        """Hand the family's graph inputs to its declared input surface.

        The channel is the family's own: a family that declares no polar input
        surface (every other family) leaves the evaluation untouched.
        """

        family = self._resolved_family_entry()
        if not family_registry.supports_surface(
            family, self.evaluator, "polar_graph_inputs"
        ):
            return
        (set_polar_graph_inputs,) = family_registry.require_surface(
            family, self.evaluator, "polar_graph_inputs"
        )
        inputs = self._resolve_polar_graph_inputs(atoms)
        set_polar_graph_inputs(
            inputs["total_charge"],
            inputs["total_spin"],
            inputs["fermi_level"],
            np.asarray(inputs["electric_field"], dtype=float).reshape(-1),
        )
        self._polar_graph_inputs = inputs

    def _compose_polar(
        self,
        atoms,
        mace_inputs,
        compute_reverse=False,
        materialize_diagnostics=False,
    ):
        """The family's chain and long-range composition for this evaluation.

        The backbone half is the atomic reference plus the interaction energy
        the evaluator already produced; what the family adds is the oracle's
        own composition of the chain and the global nodes:

            E = e0 + inter + local_electron(chain) + kspace + correction
                + sum_lanes E_lane . mu_lane

        with the chain's equilibrated density feeding the k-space energy, the
        pbc-selected analytic correction, and the dipole readout.  The lanes
        are the family's graph-input channel (``total_charge``, ``total_spin``,
        the electric field in lanes 1..3, and the fermi level in lane 0, which
        the oracle fills and never couples).
        """

        num_nodes = int(mace_inputs[0])
        node_types = np.asarray(mace_inputs[1], dtype=np.int64).reshape(-1)
        native_program = getattr(self.evaluator, "polar_delta_native_program", None)
        if not callable(native_program):
            raise family_registry.MissingCapabilityError(
                "the MACE Polar staged test oracle requires the native "
                "polar_delta_native_program capability; retained-layer "
                "materialization is not a supported compatibility path"
            )
        positions = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
        cell = np.ascontiguousarray(np.asarray(atoms.cell, dtype=np.float64)).reshape(
            1, 3, 3
        )
        pbc = np.asarray(atoms.pbc, dtype=bool).reshape(1, 3).astype(np.int32)
        # The composition is one graph per evaluation: the frontend's atoms are
        # one structure, so the node-to-graph index it hands the chain, the
        # cache and every readout is a single all-zero column, and the
        # graph-level reads below (``[0]`` on the energy, the correction, the
        # dipole, and the stress tensor) address that one graph.
        node_graph_index = np.zeros(num_nodes, dtype=np.int32)
        inputs = self._polar_graph_inputs or {}
        total_charge = float(inputs.get("total_charge", 0.0))
        # The channel's own default is the resolution's, so an unset spin means
        # the same thing here as it does in ``_resolve_polar_graph_inputs``.
        total_spin = float(inputs.get("total_spin", 0.0))
        electric_field = np.asarray(
            inputs.get("electric_field", (0.0, 0.0, 0.0)), dtype=np.float64
        ).reshape(3)
        # Lane 0 is the fermi level, which the oracle's external-potential
        # buffer carries as zeros and never couples: the record's fermi-lane
        # channel is bit-identical to its singlet, so the composition passes
        # zeros there too rather than coupling a lane the model ignores.
        external_potential = np.array(
            [[0.0, electric_field[0], electric_field[1], electric_field[2]]],
            dtype=np.float64,
        )
        state = native_program(
            node_types=node_types,
            positions=positions,
            cell=cell,
            graph_pbc=pbc,
            node_graph_index=node_graph_index,
            total_charge=[total_charge],
            total_spin=[total_spin],
            external_potential=external_potential,
            compute_reverse=compute_reverse,
            materialize_outputs=materialize_diagnostics,
            polar_electrostatics=self.polar_electrostatics,
        )
        solver_keys = (
            "requested_solver",
            "resolved_solver",
            "solver_reason",
            "automatic_atom_count",
            "automatic_reciprocal_mode_count",
            "automatic_reciprocal_mode_count_is_lower_bound",
            "automatic_atom_mode_pair_count",
            "automatic_atom_mode_pair_threshold",
            "n_k",
            "reciprocal_allocation_elements",
            "reciprocal_allocation_bytes",
            "reciprocal_table_elements",
            "reciprocal_table_bytes",
            "particle_mesh_active_bytes",
            "particle_mesh_capacity_bytes",
            "particle_mesh_volume",
            "particle_mesh_shape",
            "particle_mesh_rebuilds",
            "particle_mesh_reuses",
            "particle_mesh_forward_plan_builds",
            "particle_mesh_forward_plan_reuses",
            "particle_mesh_inverse_plan_builds",
            "particle_mesh_inverse_plan_reuses",
            "delta_chain_workspace_bytes",
        )
        # Staged programs can report the selected solver without allocating a
        # particle mesh.  Merge the workspace and call result per field rather
        # than replacing the complete result when one optional PME field is
        # absent.  Explicit zero values prevent diagnostics from a preceding
        # PME evaluation leaking into a later direct-solver evaluation.
        diagnostic_source = {
            **self.evaluator.polar_delta_workspace(),
            **state,
        }
        particle_mesh_defaults = {
            "particle_mesh_active_bytes": 0,
            "particle_mesh_capacity_bytes": 0,
            "particle_mesh_volume": 0,
            "particle_mesh_shape": [0, 0, 0],
            "particle_mesh_rebuilds": 0,
            "particle_mesh_reuses": 0,
            "particle_mesh_forward_plan_builds": 0,
            "particle_mesh_forward_plan_reuses": 0,
            "particle_mesh_inverse_plan_builds": 0,
            "particle_mesh_inverse_plan_reuses": 0,
            "delta_chain_workspace_bytes": 0,
        }
        solver_diagnostics = {
            key: diagnostic_source.get(key, particle_mesh_defaults[key])
            if key in particle_mesh_defaults
            else diagnostic_source[key]
            for key in solver_keys
        }
        self.polar_electrostatics_diagnostics = solver_diagnostics
        if not materialize_diagnostics:
            return {
                "positions": positions,
                "pbc": pbc,
                "electric_field": electric_field,
                "total_charge": total_charge,
                "total_spin": total_spin,
                "cell": cell,
                "node_graph_index": node_graph_index,
                "external_potential": external_potential,
                "_native_layer_seed_installed": compute_reverse,
                "_native_resident_outputs": True,
                **solver_diagnostics,
            }
        kspace = float(np.asarray(state["electrostatic_energy_kspace"]).reshape(-1)[0])
        correction = float(
            np.asarray(state["electrostatic_energy_correction"]).reshape(-1)[0]
        )
        dipole = np.asarray(state["dipole"], dtype=np.float64).reshape(3)
        local_electron = float(
            np.asarray(state["local_electron_energy"]).reshape(-1)[0]
        )
        field_energy = float(np.asarray(state["external_field_energy"]).reshape(-1)[0])
        result = {
            "positions": positions,
            "pbc": pbc,
            "electric_field": electric_field,
            "energy": float(np.asarray(state["energy"]).reshape(-1)[0]),
            "local_electron_energy": local_electron,
            "electrostatic_energy_kspace": kspace,
            "electrostatic_energy_correction": correction,
            "external_field_energy": field_energy,
            "dipole": dipole,
            "total_charge": total_charge,
            "total_spin": total_spin,
            "cell": cell,
            "node_graph_index": node_graph_index,
            "external_potential": external_potential,
            "_native_layer_seed_installed": compute_reverse,
            **solver_diagnostics,
        }
        if compute_reverse:
            result.update(
                {
                    "positions_adjoint": np.asarray(
                        state["positions_adjoint"], dtype=np.float64
                    ),
                    "strain_adjoint": np.asarray(
                        state["strain_adjoint"], dtype=np.float64
                    ).reshape(-1, 3, 3),
                    "stress": np.asarray(state["stress"], dtype=np.float64).reshape(
                        -1, 3, 3
                    ),
                }
            )
            if "node_features_adjoint" in state:
                result["node_features_adjoint"] = np.asarray(
                    state["node_features_adjoint"], dtype=np.float64
                )
        return result

    def _compose_polar_reverse(self):
        """Run the native reverse of the complete polar energy program.

        Python supplies compact model inputs and receives compact final
        adjoints.  The density, phase-table, geometry, correction, dipole, and
        stress composition stays in libsymmetrix, including its shared device
        accumulators.

        Three products come back, and each has an owner:

        * ``energy_gradient``/``forces`` -- the *fixed-feature* position
          gradient of the polar terms, added to the backbone's;
        * ``layer_product_seed`` -- the chain's seed of the node features it
          was handed, i.e. of the backbone's retained per-layer products,
          split per layer for the reverse tap.  Positions move the products,
          the products move the chain, and only the backbone's own reverse can
          carry that half;
        * ``stress`` -- the complete polar stress, including cell metadata,
          analytic correction, and the position virial.
        """

        composition = self._polar_composition
        # The granular long-range adjoints remain exposed for reference tests,
        # but production's forward state feeds its reverse before the native
        # call returns; Python only reshapes the compact final products.
        position_seed = np.asarray(composition["positions_adjoint"], dtype=np.float64)
        # The chain's seed of its own node features is a seed of the
        # backbone's per-layer products (the features it was handed are the
        # retained products), so it is returned split per layer, in the
        # retention's order and basis: the family adopts it on the backbone's
        # reverse to collect the cross term its composition owns but cannot
        # differentiate -- positions change the products, the products change
        # the chain, and only the backbone's own reverse can carry that.
        layer_product_seed = None
        if not composition.get("_native_layer_seed_installed", False):
            feature_seed = np.asarray(
                composition["node_features_adjoint"], dtype=np.float64
            )
            width = int(self._polar_shapes["node_feature_dimension"])
            layers = int(self._polar_shapes["interaction_count"])
            layer_product_seed = [
                np.ascontiguousarray(
                    feature_seed[:, index * width : (index + 1) * width]
                )
                for index in range(layers)
            ]
            if feature_seed.shape[1] != layers * width:
                raise RuntimeError(
                    "the chain's node-feature seed carries "
                    f"{feature_seed.shape[1]} columns but the contract's "
                    f"{layers} layer(s) of width {width} account for "
                    f"{layers * width}: the seed and the retention disagree on the "
                    "backbone's product layout."
                )
        return {
            "energy_gradient": position_seed,
            "forces": -position_seed,
            "layer_product_seed": layer_product_seed,
            "strain": composition["strain_adjoint"],
            "stress": composition["stress"],
        }

    def _materialize_polar_diagnostics(self):
        """Explicitly materialize private polar state for diagnostic callers.

        Normal energy/force/stress evaluation deliberately keeps this state in
        native memory. This opt-in path recomputes a matching unseeded backbone
        forward, asks the native polar program for its diagnostic outputs, and
        leaves the already served public results unchanged.
        """

        if self._family_frontend_adapter is None or self.atoms is None:
            raise RuntimeError(
                "polar diagnostics require a completed PolarMACE evaluation."
            )
        mace_inputs = self._mace_inputs(self.atoms)
        self.evaluator.clear_layer_product_seed()
        self._compute_mace(mace_inputs, atoms=self.atoms)
        try:
            diagnostic = self._compose_polar(
                self.atoms,
                mace_inputs,
                compute_reverse=True,
                materialize_diagnostics=True,
            )
        finally:
            self.evaluator.clear_layer_product_seed()
        diagnostic["polar_stress"] = np.array(
            diagnostic["stress"], dtype=np.float64, copy=True
        )
        self._polar_composition = diagnostic
        return diagnostic

    def _compose_polar_stress(self, seeds):
        """Return the complete polar stress produced by libsymmetrix."""

        return np.asarray(seeds["stress"], dtype=np.float64).reshape(-1, 3, 3)

    def _polar_dipole_output(self):
        """Return the PolarMACE program's dipole output for this evaluation.

        The composition produces the dipole (the program's ``dipole_readout``
        node fed by the chain's equilibrated density), so this is a readout of
        the evaluation that ran; a dipole requested before any evaluation of
        this calculator is refused by name rather than answered with a number
        the model did not produce.
        """

        composition = self._polar_composition
        if composition is not None:
            return np.asarray(composition["dipole"], dtype=float).reshape(3)
        raise PropertyNotImplementedError(
            "the PolarMACE dipole output is produced by the family's own "
            "composition (the program's dipole_readout node, fed by the "
            "chain's equilibrated density), and no evaluation of this "
            "calculator has run it yet: request the energy and the composition "
            "produces the dipole with it."
        )

    @property
    def electric_field(self):
        return self._electric_field

    @electric_field.setter
    def electric_field(self, value):
        self._validate_family_input_mutation("electric_field")
        self._electric_field = value
        self.results.clear()

    def _resolve_electric_field(self, atoms=None):
        if atoms is None:
            atoms = self.atoms

        if self._electric_field is not None:
            field = self._electric_field
        elif "electric_field" in atoms.info:
            field = atoms.info["electric_field"]
        elif "REF_electric_field" in atoms.info:
            field = atoms.info["REF_electric_field"]
        else:
            field = np.zeros(3)

        field = np.asarray(field, dtype=float)
        if field.shape == (3,):
            return field
        if field.shape == (1, 3):
            return field.reshape(3)
        if field.shape == (len(atoms), 3):
            raise ValueError(
                "MACEField ASE electric_field must be a graph-level electric_field "
                "with shape (3,) or (1, 3); per-atom fields are not supported."
            )
        raise ValueError("electric_field must have shape (3,) or (1, 3).")

    def _materialize_neighbor_cache_geometry(self):
        cache = self._neighbor_cache
        if cache is None:
            raise RuntimeError("Neighbor geometry requires a prepared cache.")
        if cache.device_graph_generation != 0:
            raise RuntimeError(
                "A device-resident neighbor graph has no host edge geometry."
            )
        if cache.host_geometry_generation != cache.geometry_generation:
            cache.reference_xyz = np.ascontiguousarray(
                cache.reference_positions[cache.sources]
                - cache.reference_positions[cache.receivers]
                + cache.shifts @ cache.cell,
                dtype=float,
            )
            cache.host_geometry_generation = cache.geometry_generation
            self.neighbor_cache_host_geometry_materialization_count += 1
        return cache

    def _joined_neighbor_source_key(self, atoms):
        source = atoms.info.get(_ATOMBATCH_SOURCE_KEY)
        if source is None:
            return None
        key = ("source", id(source))
        watched = getattr(self, "_trajectory_neighbor_cache_watched", None)
        if watched is None:
            watched = set()
            self._trajectory_neighbor_cache_watched = watched
        if key in watched:
            return key

        owner = weakref.ref(self)

        def release():
            calculator = owner()
            if calculator is None:
                return
            getattr(calculator, "_trajectory_neighbor_caches", {}).pop(key, None)
            getattr(calculator, "_trajectory_neighbor_cache_watched", set()).discard(
                key
            )

        try:
            weakref.finalize(source, release)
        except TypeError:
            return None
        watched.add(key)
        return key

    @property
    def neighbor_diagnostics(self):
        """Current single-structure candidate list, without a device readback."""
        policy = self._skin_policy
        session = self._mh0_staged_session
        cache = self._neighbor_cache
        if session is not None:
            edges = session.graph_edges
        elif cache is not None and cache.source_key is None:
            edges = cache.num_edges
        else:
            return None
        return dict(
            backend=self.neighbor_graph_backend,
            adaptive=bool(policy and policy.adaptive),
            skin=policy.width if policy else self.neighbor_skin,
            builds=policy.builds if policy else self.neighbor_cache_build_count,
            candidate_edges=edges,
        )

    def _cached_neighbor_geometry(
        self,
        atoms,
        native_geometry=False,
        allow_device_neighbor_graph=True,
        *,
        collect_explicit_segment=True,
    ):
        atomic_numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        cell = np.asarray(atoms.cell, dtype=float)
        positions = np.asarray(atoms.positions, dtype=float)
        source_key = None
        if (
            native_geometry
            and not allow_device_neighbor_graph
            and getattr(self.evaluator, "streamed_edges_mode", None)
            in _PREPARED_EXECUTION_MODES
        ):
            source_key = self._joined_neighbor_source_key(atoms)
        topology_skin = (
            getattr(self, "joined_neighbor_skin", self.neighbor_skin)
            if source_key is not None
            else self.neighbor_skin
        )
        policy = (
            getattr(self, "_skin_policy", None)
            if allow_device_neighbor_graph and native_geometry and source_key is None
            else None
        )
        if policy is not None:
            topology_skin = policy.width if policy.adaptive else self.neighbor_skin
        if source_key is None:
            cache = self._neighbor_cache
        else:
            trajectory_caches = getattr(self, "_trajectory_neighbor_caches", None)
            if trajectory_caches is None:
                trajectory_caches = {}
                self._trajectory_neighbor_caches = trajectory_caches
            cache = trajectory_caches.get(source_key)
            if (
                cache is None
                and getattr(self._neighbor_cache, "source_key", None) == source_key
            ):
                cache = self._neighbor_cache
            self._neighbor_cache = cache
        if (
            cache is not None
            and cache.device_graph_generation != 0
            and getattr(self.evaluator, "factorized_graph_generation", None)
            not in (None, cache.device_graph_generation)
        ):
            # The evaluator released this device graph (an execution-profile
            # change invalidates it), so its token cannot be reused.
            cache = None
        if cache is not None and self.cutoff + topology_skin > cache.list_cutoff:
            # The cutoff or skin was raised after this topology was built: its
            # candidate list is shorter than the one now requested.
            cache = None
        displacements = None
        native_reuse = False
        cell_changed = False
        geometry_reference_positions = None
        if cache is not None and (
            allow_device_neighbor_graph or cache.device_graph_generation == 0
        ):
            reference = _neighbor_topology_reference(cache)
            native_route = native_geometry and cache.native_geometry_eligible
            # The fixed-cell certificate is qualified for direct fixed-weight
            # evaluation of one structure under native geometry, whether the
            # host or the device built the graph; joined, explicit-edge,
            # field-coupled and stateful evaluations keep the general check.
            fixed_cell_route = (
                native_route
                and allow_device_neighbor_graph
                and source_key is None
                and not self._has_native_field_coupling()
                and getattr(
                    self.evaluator,
                    "factorized_execution_profile",
                    "direct_fixed_weight",
                )
                == "direct_fixed_weight"
            )
            if fixed_cell_route and fixed_cell_reuse_holds(
                cache.fixed_cell_reuse,
                reference=reference,
                atomic_numbers=atomic_numbers,
                positions=positions,
                cell=cell,
                pbc=pbc,
                cutoff=self.cutoff,
                skin=topology_skin,
            ):
                reuse = _FIXED_CELL_REUSE
            else:
                reuse = neighbor_topology_reuse(
                    reference=reference,
                    atomic_numbers=atomic_numbers,
                    positions=positions,
                    cell=cell,
                    pbc=pbc,
                    cutoff=self.cutoff,
                    skin=topology_skin,
                    # The native-geometry path returns before it reads the
                    # displacements, so a bound is enough to decide reuse there.
                    bound_only=bool(native_geometry and cache.native_geometry_eligible),
                )
            cell_changed = reuse.cell_changed
            geometry_reference_positions = reuse.geometry_reference_positions
            if reuse.reusable:
                # The decision measures the displacement against the same
                # reference this geometry update uses, so its array is the one
                # the native edge geometry needs; only a changed cell has to be
                # expressed from a fresh zero displacement. A bound-only or
                # fixed-cell decision carries no array, and the native-geometry
                # path that requested it measures on the device instead.
                if cell_changed:
                    displacements = np.zeros_like(positions)
                elif native_route:
                    # Native geometry measures each displacement on the
                    # device from its own reference; only host edge geometry
                    # reads host displacements.
                    native_reuse = True
                elif reuse.displacements is None:
                    displacements = np.zeros_like(positions)
                else:
                    displacements = reuse.displacements
                self.neighbor_cache_reuse_count += 1

        if policy is not None and (displacements is not None or native_reuse):
            policy.age += 1
        if displacements is None and not native_reuse:
            if policy is not None and policy.adaptive and cache is not None:
                topology_skin = policy.next_width()
            native_geometry_eligible = True
            fractional_geometry_eligible = bool(np.all(pbc))
            if np.any(pbc):
                try:
                    inverse_cell = np.linalg.inv(cell)
                except np.linalg.LinAlgError:
                    inverse_cell = np.zeros((3, 3), dtype=float)
                    native_geometry_eligible = False
                    fractional_geometry_eligible = False
            else:
                inverse_cell = np.zeros((3, 3), dtype=float)
                fractional_geometry_eligible = False
            if fractional_geometry_eligible:
                topology_fractional_positions = np.ascontiguousarray(
                    positions @ inverse_cell, dtype=float
                )
            else:
                topology_fractional_positions = np.empty((0, 3), dtype=float)
            type_by_atomic_number = {
                atomic_number: index
                for index, atomic_number in enumerate(self.evaluator.atomic_numbers)
            }
            node_types = np.asarray(
                [type_by_atomic_number[value] for value in atomic_numbers],
                dtype=np.int32,
            )
            device_builder = getattr(
                self.evaluator, "_prepare_periodic_factorized_graph", None
            )
            neighbor_backend = (
                getattr(self, "_pipeline_neighbor_backend", None)
                or _neighbor_backend_request()
            )
            # Residual OFF models report factorized_state for their whole-module
            # schedule. Staged LES uses the compact foundation graph instead.
            staged_les = (
                getattr(self, "staged_mechanism", None) == "foundation-in-evaluator"
                and self.execution_tile_mode == "untiled"
                and self.evaluator.foundation_pipeline_ready
                and not self.evaluator.factorized_observer_enabled
                and not self.evaluator.execution_parameter_gradients_enabled
            )
            device_profile_supported = staged_les or (
                getattr(
                    self.evaluator,
                    "factorized_execution_profile",
                    "direct_fixed_weight",
                )
                == "direct_fixed_weight"
            )
            device_graph_eligible = neighbor_graph.device_graph_eligible(
                allow_device_neighbor_graph=allow_device_neighbor_graph,
                native_geometry=native_geometry,
                fully_periodic=fractional_geometry_eligible,
                streamed_edges_mode=getattr(
                    self.evaluator, "streamed_edges_mode", None
                ),
                builder_callable=callable(device_builder),
                # The refusal names the geometry conditions only: a stateful
                # profile keeps its host graph under an explicit request.
                device_profile_supported=True,
            )
            if neighbor_backend == "kokkos" and not device_graph_eligible:
                raise RuntimeError(
                    "SYMMETRIX_NEIGHBOR_BACKEND=kokkos requires fully periodic "
                    "direct Kokkos execution with native geometry support."
                )
            space = getattr(
                symmetrix, "_kokkos_default_execution_space", lambda: None
            )()
            # A host-built Polar graph resubmits topology and reference vectors
            # on every step. Keep them resident on staged CUDA even below 512.
            minimum_atoms = (
                neighbor_graph.STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS
                if getattr(self, "_polar_pipeline_active", False) and space == "Cuda"
                else neighbor_graph.AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS
            )
            if staged_les and space == "Cuda":
                # CUDA stripes the search by receiver. Tiny cells still
                # spend more on kernel launches than a host list costs.
                minimum_atoms = 128
            use_device_graph = _use_device_neighbor_graph(
                neighbor_backend,
                device_graph_eligible and device_profile_supported,
                len(atomic_numbers),
                space,
                minimum_atoms=minimum_atoms,
            )
            if use_device_graph:
                device_graph = device_builder(
                    node_types,
                    np.ascontiguousarray(positions, dtype=float).reshape(-1),
                    np.ascontiguousarray(cell, dtype=float).reshape(-1),
                    np.ascontiguousarray(inverse_cell, dtype=float).reshape(-1),
                    self.cutoff + topology_skin,
                )
                self._sync_low_memory_policy_state()
                num_edges = int(device_graph["num_edges"])
                validate_graph_cardinality(len(atomic_numbers), num_edges)
                receivers = np.empty(0, dtype=np.int32)
                sources = np.empty(0, dtype=np.int32)
                shifts = np.empty((0, 3), dtype=np.int32)
                num_neigh = np.empty(0, dtype=np.int32)
                neigh_types = np.empty(0, dtype=np.int32)
                device_graph_generation = int(device_graph["generation"])
                topology_fractional_xyz = np.empty((0, 3), dtype=float)
                self.neighbor_graph_backend = "kokkos"
            else:
                graph = build_host_neighbor_graph(atoms, self.cutoff + topology_skin)
                receivers = graph.receivers
                sources = graph.sources
                shifts = graph.shifts
                num_edges = graph.num_edges
                num_neigh = graph.num_neigh
                neigh_types = graph.neighbor_types(node_types)
                device_graph_generation = 0
                self.neighbor_graph_backend = "host"
                if fractional_geometry_eligible:
                    topology_fractional_xyz = np.ascontiguousarray(
                        topology_fractional_positions[sources]
                        - topology_fractional_positions[receivers]
                        + shifts,
                        dtype=float,
                    )
                else:
                    topology_fractional_xyz = np.empty((0, 3), dtype=float)
            cache = _NeighborCache(
                atomic_numbers=np.array(atomic_numbers, copy=True),
                pbc=np.array(pbc, copy=True),
                topology_cell=np.array(cell, copy=True),
                topology_reference_positions=np.array(positions, copy=True),
                topology_fractional_positions=topology_fractional_positions,
                topology_fractional_xyz=topology_fractional_xyz,
                cell=np.array(cell, copy=True),
                reference_positions=np.array(positions, copy=True),
                receivers=receivers,
                sources=sources,
                shifts=np.ascontiguousarray(shifts),
                reference_xyz=np.empty((0, 3), dtype=float),
                inverse_cell=np.ascontiguousarray(inverse_cell, dtype=float),
                node_types=node_types,
                num_neigh=num_neigh,
                neigh_types=neigh_types,
                native_geometry_eligible=native_geometry_eligible,
                fractional_geometry_eligible=fractional_geometry_eligible,
                generation=self.neighbor_cache_build_count + 1,
                geometry_generation=self.neighbor_cache_geometry_update_count + 1,
                host_geometry_generation=0,
                list_cutoff=self.cutoff + topology_skin,
                device_graph_generation=device_graph_generation,
                device_geometry_generation=(
                    self.neighbor_cache_geometry_update_count + 1
                    if device_graph_generation != 0
                    else 0
                ),
                num_edges=num_edges,
                source_key=source_key,
            )
            if native_geometry and fractional_geometry_eligible and source_key is None:
                cache.fixed_cell_reuse = fixed_cell_reuse_limit(
                    _neighbor_topology_reference(cache),
                    cutoff=self.cutoff,
                    skin=topology_skin,
                )
            self._neighbor_cache = cache
            if policy is not None:
                policy.built(topology_skin)
                policy.age = 1
            self.neighbor_cache_build_count += 1
            self.neighbor_cache_geometry_update_count += 1
            displacements = np.zeros_like(positions)
        elif cell_changed:
            if geometry_reference_positions is None:
                raise RuntimeError(
                    "Cell-aware neighbor reuse requires normalized reference positions."
                )
            inverse_cell = reuse.inverse_cell
            if inverse_cell is None:
                raise RuntimeError(
                    "Cell-aware neighbor reuse requires an invertible cell."
                )
            native_geometry_eligible = True
            cache.cell = np.array(cell, copy=True)
            cache.reference_positions = np.array(
                geometry_reference_positions, copy=True
            )
            cache.inverse_cell = np.ascontiguousarray(inverse_cell, dtype=float)
            cache.native_geometry_eligible = native_geometry_eligible
            cache.fractional_geometry_eligible = bool(
                native_geometry_eligible and np.all(pbc)
            )
            self.neighbor_cache_geometry_update_count += 1
            cache.geometry_generation = self.neighbor_cache_geometry_update_count
            displacements = np.zeros_like(positions)

        if source_key is not None:
            self._trajectory_neighbor_caches[source_key] = cache

        if native_geometry and cache.native_geometry_eligible:
            if (
                collect_explicit_segment
                and not allow_device_neighbor_graph
                and getattr(self.evaluator, "streamed_edges_mode", None)
                in _PREPARED_EXECUTION_MODES
                and cache.device_graph_generation == 0
            ):
                pending_segments = getattr(self, "_pending_explicit_segments", None)
                if pending_segments is None:
                    pending_segments = []
                    self._pending_explicit_segments = pending_segments
                geometry_deferred = bool(
                    source_key is not None
                    and getattr(self, "_joined_group_fast_geometry_ready", False)
                )
                pending_segments.append(
                    _PendingExplicitSegment(
                        positions=np.array(positions, dtype=float, copy=True),
                        cell=np.array(cell, dtype=float, copy=True),
                        node_types=np.array(
                            cache.node_types, dtype=np.int32, copy=True
                        ),
                        receivers=np.array(cache.receivers, dtype=np.int32, copy=True),
                        sources=np.array(cache.sources, dtype=np.int32, copy=True),
                        shifts=np.array(cache.shifts, dtype=np.int32, copy=True),
                        cache_generation=int(cache.generation),
                        source_key=source_key,
                        geometry_deferred=geometry_deferred,
                    )
                )
                if geometry_deferred:
                    if (
                        cache.deferred_distances is None
                        or len(cache.deferred_distances) != cache.num_edges
                    ):
                        cache.deferred_distances = np.full(
                            cache.num_edges, self.cutoff, dtype=float
                        )
                        cache.deferred_xyz = np.zeros((cache.num_edges, 3), dtype=float)
                        cache.deferred_xyz[:, 0] = self.cutoff
                    return (
                        np.ascontiguousarray(cache.receivers),
                        np.ascontiguousarray(cache.sources),
                        cache.deferred_distances,
                        cache.deferred_xyz,
                    )
            return (
                np.ascontiguousarray(cache.receivers),
                np.ascontiguousarray(cache.sources),
                None,
                None,
            )

        cache = self._materialize_neighbor_cache_geometry()
        xyz = (
            cache.reference_xyz
            + displacements[cache.sources]
            - displacements[cache.receivers]
        )
        distances = np.linalg.norm(xyz, axis=1)
        if (
            getattr(self.evaluator, "streamed_edges_mode", None)
            in _PREPARED_EXECUTION_MODES
        ):
            inactive = distances >= self.cutoff
            if np.any(inactive):
                xyz = np.array(xyz, copy=True)
                distances = np.array(distances, copy=True)
                xyz[inactive] *= (self.cutoff / distances[inactive])[:, None]
                distances[inactive] = self.cutoff
            return (
                np.ascontiguousarray(cache.receivers),
                np.ascontiguousarray(cache.sources),
                np.ascontiguousarray(distances),
                np.ascontiguousarray(xyz),
            )
        active = distances < self.cutoff
        return (
            np.ascontiguousarray(cache.receivers[active]),
            np.ascontiguousarray(cache.sources[active]),
            np.ascontiguousarray(distances[active]),
            np.ascontiguousarray(xyz[active]),
        )

    def _alchemical_inputs(self, atoms):
        config = self.alchemical
        resolved_config = resolve_alchemical_config(
            config, atoms.numbers, self.evaluator.atomic_numbers
        )
        receivers, sources, distances, xyz = self._cached_neighbor_geometry(
            atoms, native_geometry=False, allow_device_neighbor_graph=False
        )
        cache = self._neighbor_cache
        if self._alchemical_topology_generation != cache.generation:
            self._alchemical_topology = expand_alchemical_topology(
                atomic_numbers=atoms.numbers,
                receivers=receivers,
                sources=sources,
                shifts=cache.shifts,
                config=resolved_config,
            )
            self._alchemical_topology_generation = cache.generation
        topology = self._alchemical_topology
        type_by_number = {
            number: index for index, number in enumerate(self.evaluator.atomic_numbers)
        }
        node_types = np.asarray(
            [type_by_number[number] for number in topology.node_atomic_numbers],
            dtype=np.int32,
        )
        edge_map = topology.edge_to_original_edge
        validate_graph_cardinality(len(node_types), len(edge_map))
        return (
            len(node_types),
            node_types,
            topology.num_neigh,
            topology.edge_sources,
            np.ascontiguousarray(node_types[topology.edge_sources]),
            np.ascontiguousarray(xyz[edge_map]),
            np.ascontiguousarray(distances[edge_map]),
            topology.edge_receivers,
        )

    def _mh1_pipeline_bundle_target(self):
        """Return the staged target the loaded execution space defines.

        Host, the loaded CUDA device's own ``sm_<cc>``, and the loaded HIP
        device's ``gfx<arch>`` derive here; an unavailable or malformed device
        architecture fails closed (``None``) rather than selecting a different
        route, because there is no artifact for it.
        """

        from .pipeline_targets import is_gfx_stage_target

        backend = self.policy_resolution.backend if self.policy_resolution else None
        execution_space_query = getattr(
            symmetrix, "_kokkos_default_execution_space", None
        )
        execution_space = (
            execution_space_query() if execution_space_query is not None else None
        )
        if backend == "cuda" or execution_space == "Cuda":
            environment = getattr(self.evaluator, "device_cuda_environment", None)
            if callable(environment):
                environment = environment()
            if not isinstance(environment, dict) or not environment.get("available"):
                return None
            capability = environment.get("compute_capability_code")
            if capability is None:
                dotted = str(environment.get("compute_capability", "")).replace(".", "")
                capability = dotted if dotted.isdigit() else None
            if capability is None:
                return None
            try:
                capability = int(capability)
            except (TypeError, ValueError):
                return None
            return f"sm_{capability // 10}{capability % 10}"
        if backend == "hip" or execution_space in ("Hip", "HIP"):
            architecture = str(symmetrix._backend_build_info().get("architecture", ""))
            return architecture if is_gfx_stage_target(architecture) else None
        return "host"

    def _mh1_graph_inputs(self, atoms):
        """The MH1 walk's host graph.

        The native Kokkos neighbor graph is not a qualification target for the
        staged walk in this release, so a ``kokkos`` request is refused by
        name instead of silently substituting a different enumeration. The
        host neighbor list is the same graph the retained direct route builds.
        """

        request = _neighbor_backend_request()
        if request == "kokkos":
            raise RuntimeError(
                "the MH1 stage-bundle walk requires the host neighbor graph; "
                "SYMMETRIX_NEIGHBOR_BACKEND=kokkos is not qualified on this "
                "route. Leave the backend automatic or host, or select "
                "execution_pipeline='whole-module'."
            )
        (
            num_nodes,
            node_types,
            num_neigh,
            j_list,
            neigh_types,
            xyz,
            r,
            i_list,
        ) = self._mace_inputs(atoms)
        if r is None or xyz is None:
            raise RuntimeError(
                "the MH1 pipeline bundle walk requires explicit host graph "
                "geometry (xyz and distances), and the host neighbor list did "
                "not produce them"
            )
        self.neighbor_graph_backend = "host"
        return (
            num_nodes,
            node_types,
            num_neigh,
            j_list,
            neigh_types,
            xyz,
            r,
            i_list,
        )

    # -- retained staged MH-1 session ------------------------------------
    def _mh1_session_geometry_identity(self, atoms):
        """The graph identity a retained session cannot survive a change of.

        Positions are excluded on purpose: the prepared skin covers them, and
        the session decides. Node count, species composition, cell, and
        periodicity rebuild the candidate topology, so they must be identical.
        """

        numbers = np.ascontiguousarray(atoms.numbers, dtype=np.int64)
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        pbc = np.ascontiguousarray(atoms.pbc, dtype=np.bool_)
        digest = hashlib.sha256(
            numbers.tobytes() + cell.tobytes() + pbc.tobytes()
        ).hexdigest()
        return (len(atoms), digest)

    def _retire_mh1_session(self):
        """Drop the retained session, closing it when this thread owns it."""

        session = self._mh1_session
        self._mh1_session = None
        self._mh1_session_pipeline = None
        self._mh1_session_identity = None
        self._mh1_session_thread = None
        self._mh1_pipeline_native = None
        if session is None:
            return
        try:
            session.close()
        except RuntimeError:
            # A session prepared on another thread refuses to close here; the
            # cursor is released when the reference is collected. The owner
            # thread is recorded, so a same-thread caller never reaches this.
            pass

    def _build_mh1_session(self, atoms, identity):
        """One session over this calculator's evaluator and admitted bundle."""

        from . import pipeline_artifacts as artifacts
        from .pipeline import Pipeline

        prepared = self._mh1_pipeline_prepared
        packet_extents = self._mh1_pipeline_packet_extents
        if prepared is None or packet_extents is None:
            raise RuntimeError(
                "the staged MH-1 session requires the admitted bundle's prepared "
                "artifacts and packet extents; the bundle was not admitted"
            )
        pipeline = Pipeline(
            self._staged_model_file,
            target=self._mh1_pipeline_target,
            precision=self._kernel_launch_dtype,
            neighbor_skin=self.neighbor_skin,
            model_data=self._mh1_pipeline_model_data,
            mh1_node_state_policy=self.execution_mh1_node_state_policy,
            mh1_tile_mode=self.execution_mh1_tile_mode,
            mh1_tile_rows=self.execution_mh1_tile_rows,
            mh1_l0_route=self.execution_mh1_l0_route,
            # The bundle's walk preparation is admitted once with the rest of
            # the artifacts and depends only on the model and precision, so a
            # rebuild for a new neighbour graph reuses it (7.07 s at 5,000
            # atoms) instead of projecting and fingerprinting the product tree
            # again.
            walk_preparation=self._mh1_pipeline_preparation,
            # The prepared layer-0 entries are likewise admitted once: a
            # rebuild for a new neighbour graph hands the previous carrier's
            # store to the new one (3.80 s at 5,000 atoms), which then only
            # re-binds the entry to its own workspace.
            l0_store=self._mh1_l0_store,
        )
        session = pipeline.prepare(
            atoms,
            handle=artifacts.EvaluatorHandle(
                evaluator=self.evaluator, mh1_spline_store=self._mh1_spline_store
            ),
            prepared=prepared,
            packet_extents=packet_extents,
            volume=_mace_stress_volume(atoms, self.cutoff),
        )
        self._mh1_session_pipeline = pipeline
        self._mh1_session = session
        self._mh1_session_identity = identity
        self._mh1_session_thread = threading.get_ident()
        # Diagnostics and the tiling tests read the walk's carrier off the
        # calculator; the session owns it, so this is a view, never a second
        # construction.
        self._mh1_pipeline_native = session._carrier
        self._mh1_l0_store = session.l0_store()
        self._mh1_spline_store = session._carrier._spline_store
        return session

    def _mh1_session_for(self, atoms, *, rebuild=False):
        """The session for this geometry, advanced in place when the skin covers it."""

        from .pipeline import NeighborGraphStaleError

        identity = self._mh1_session_geometry_identity(atoms)
        session = self._mh1_session
        if (
            session is not None
            and self._mh1_session_thread == threading.get_ident()
            and session._carrier is not None
            and session._handle.evaluator is self.evaluator
        ):
            if not rebuild and identity == self._mh1_session_identity:
                try:
                    # The identity includes the cell. A zero-volume cell can
                    # still have a position-dependent stress denominator.
                    if abs(np.linalg.det(atoms.cell.array)) > 0.0:
                        session.update_geometry(atoms.positions)
                    else:
                        session.update_geometry(
                            atoms.positions,
                            atoms.cell.array,
                            volume=_mace_stress_volume(atoms, self.cutoff),
                        )
                    return session
                except NeighborGraphStaleError:
                    pass
        self._retire_mh1_session()
        return self._build_mh1_session(atoms, identity)

    def _compute_mh1_pipeline_session(self, session, properties):
        """Run the retained staged session and publish the reductions it owns."""

        session.run_until("finished")
        energies = np.array(
            np.asarray(session.state_array("node_energies"), dtype=np.float64),
            copy=True,
        )
        forces = np.array(
            np.asarray(session.state_array("node_forces"), dtype=np.float64),
            copy=True,
        )
        results = {
            "energy": float(np.sum(energies, dtype=np.float64)),
            "free_energy": float(np.sum(energies, dtype=np.float64)),
            "energies": energies,
            "forces": forces,
        }
        if "stress" in properties:
            stress = np.array(
                np.asarray(session.state_array("stress"), dtype=np.float64),
                copy=True,
            ).reshape(3, 3)
            results["stress"] = full_3x3_to_voigt_6_stress(stress)
        return results

    def _retire_mh0_session(self):
        """Drop the retained staged MH-0 session, closing it on its owning thread."""

        session = self._mh0_staged_session
        self._mh0_staged_session = None
        self._mh0_staged_session_thread = None
        if session is None:
            return
        try:
            session.close()
        except RuntimeError:
            pass

    def _mh0_session_for(
        self,
        atoms,
        *,
        electric_field=None,
        neighbor_backend="automatic",
        alchemical=None,
    ):
        """Return the retained staged MH-0 session, preparing it on first use."""

        pipeline = self._mh0_staged_pipeline
        prepared = self._mh0_pipeline_prepared
        handle = self._mh0_staged_handle
        if pipeline is None or prepared is None or handle is None:
            raise RuntimeError("no staged foundation route is admitted")
        session = self._mh0_staged_session
        current_thread = threading.get_ident()
        if (
            session is not None
            and not session._closed
            and self._mh0_staged_session_thread == current_thread
            and session._handle.evaluator is self.evaluator
        ):
            return session
        self._retire_mh0_session()
        if handle.evaluator is not self.evaluator:
            from . import pipeline_artifacts as artifacts

            handle = artifacts.EvaluatorHandle(evaluator=self.evaluator)
            self._mh0_staged_handle = handle
        session = pipeline.prepare(
            atoms,
            electric_field=electric_field,
            handle=handle,
            prepared=prepared,
            neighbor_backend=neighbor_backend,
            alchemical=alchemical,
        )
        if self._skin_policy is not None:
            session._skin_policy = self._skin_policy
            self._skin_policy.built(self.neighbor_skin)
        self._mh0_staged_session = session
        self._mh0_staged_session_thread = current_thread
        return session

    def close(self):
        """Release retained staged sessions without releasing the evaluator.

        The sessions share this calculator's evaluator, so closing them never
        releases the evaluator itself; ``evaluator = None`` remains the way to
        drop that, as every test and teardown already does.
        """

        if self._calculation_timing is not None:
            self._calculation_timing.previous_end_ns = None
        self._retire_mh1_session()
        self._retire_mh0_session()

    def _configure_mh1_pipeline_bundle(self, *, model_data, model_identity, target):
        """Load the stage bundle and route MH1 direct execution through it.

        The order is the shared lookup's: a named manifest, the
        package-installed bundles, the user-local compiled-bundle cache, then
        compile-on-miss into the user cache only. A hit loads the manifest and
        writes nothing; a miss follows the policy cell's compile policy -
        ``prepare-on-miss`` prepares with the package build's declared host
        tier, while ``package-only`` fails loudly naming the cell, the target
        and the searched roots. The kind-5 loader commits the bundle
        all-or-nothing. The whole-module owner stays available through its
        documented selection and is this release's default.
        """
        if self.execution_mh1_node_state_policy == "reuse-adjoints-v1":
            # The staged carrier refuses this name for the same reason: its
            # buffers are distinct views, so the alias would retain exactly
            # what full-retention-v1 retains. Refusing at admission keeps the
            # configuration error at construction rather than at first use.
            raise ValueError(
                "the staged MH-1 route does not implement "
                "'reuse-adjoints-v1': its buffers are distinct views, so the "
                "policy would retain exactly what 'full-retention-v1' "
                "retains. Use 'full-retention-v1' for the same footprint, or "
                "select the whole-module route, which does alias dead "
                "forward rows."
            )

        from .jit import jit_cache_root, stage_package_roots
        from .mh1_pipeline_stages import model_execution_contract
        from .mh1_pipeline_artifact import resolve_mh1_stage_set_bundle
        from .mh1_pipeline_topology import (
            load_mh1_pipeline_bundle,
            mh1_model_extents,
            mh1_packet_extents,
            mh1_pipeline_artifact_stages,
            mh1_pipeline_bundle_json,
        )

        resolution = self.policy_resolution
        cell = resolution.cell_id if resolution is not None else "<unresolved>"
        compile_policy = (
            resolution.compile_policy if resolution is not None else "prepare-on-miss"
        )
        # The explicitly selected recipe's complete concrete map, resolved at
        # construction. A model's map is never reused for another's.
        stage_variants = (
            dict(self.staged_stage_variants) if self.staged_stage_variants else {}
        )
        package_roots = stage_package_roots()
        user_cache = jit_cache_root().expanduser().resolve()
        for package_root in package_roots:
            resolved_root = package_root.expanduser().resolve()
            if resolved_root in user_cache.parents or resolved_root == user_cache:
                raise PolicyAdmissionError(
                    f"selection policy cell {cell}: the MH1 bundle user cache "
                    f"'{user_cache}' lies inside the package root "
                    f"'{resolved_root}'. Compilation writes only to a "
                    "user-local cache, never into a package; point "
                    "SYMMETRIX_JIT_CACHE outside the configured package roots."
                )

        try:
            contract = model_execution_contract(model_data)
            packet_extents = mh1_packet_extents(contract)
            model_extents = mh1_model_extents(model_data)
            selection = resolve_mh1_stage_set_bundle(
                model_data,
                evaluator=self.evaluator,
                target=target,
                compile_policy=compile_policy,
                stage_variants=stage_variants,
                model_identity=model_identity,
                cache_root=user_cache,
                package_roots=package_roots,
                precision=self._kernel_launch_dtype,
            )
            if selection["status"] != "ready":
                if compile_policy == "prepare-on-miss":
                    raise RuntimeError(
                        selection.get("reason")
                        or "the MH1 source-keyed stage lookup failed"
                    )
                roots = ", ".join(str(root) for root in package_roots) or "none"
                lookup = selection.get("lookup") or {}
                diagnostics = "".join(
                    f"\n  [{diagnostic}]"
                    for diagnostic in lookup.get("diagnostics", [])[:3]
                )
                raise PolicyAdmissionError(
                    f"selection policy cell {cell}: no source-keyed MH1 stage "
                    f"artifacts for this model and target '{target}' in the "
                    f"package roots ({roots}) or the user cache '{user_cache}', "
                    f"and the cell's compile policy is {compile_policy!r}. "
                    "Install a pre-specialized stage package and point "
                    "SYMMETRIX_STAGE_PACKAGE_ROOTS at that root, or select a "
                    "cell whose compile policy is 'prepare-on-miss'. "
                    f"Lookup: {selection.get('reason', '')}{diagnostics}"
                )
            outcome = selection["lookup"]
            prepared = {
                "status": outcome["status"],
                "stages": {
                    record["stage"]: dict(record)
                    for record in (item["record"] for item in outcome["outcomes"])
                },
                "pending": {
                    item["stage"]: item["reason"]
                    for item in outcome["outcomes"]
                    if item["status"] == "pending"
                },
                "source": selection["source"],
            }
            if prepared["status"] != "ready" or prepared["pending"]:
                missing = sorted(prepared["pending"])
                raise RuntimeError(
                    "the MH1 stage bundle is incomplete; unrendered slots: "
                    + ", ".join(missing)
                )
            stage_requests = []
            for stage in mh1_pipeline_artifact_stages(packet_extents["layers"]):
                record = dict(prepared["stages"][stage])
                record.setdefault(
                    "artifact_sha256",
                    record.get("so_sha256") or record.get("cubin_sha256"),
                )
                stage_requests.append(record)
            bundle = mh1_pipeline_bundle_json(packet_extents, stage_requests)
            load_mh1_pipeline_bundle(
                self.evaluator,
                bundle,
                packet_extents,
                model_extents,
                return_manifest=False,
            )
            if not bool(self.evaluator.mh1_pipeline_bundle_ready):
                raise RuntimeError(
                    "the evaluator did not retain the loaded MH1 pipeline bundle"
                )
        except PolicyAdmissionError:
            raise
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            self._jit_failed(f"the MH1 pipeline bundle path failed: {exc}")
            return
        # A selection served entirely by an existing package/cache/requested
        # entry reports "cached": this process loaded it, whatever build status
        # the publisher recorded. A compiled or mixed selection contains at
        # least one row this process built, so preserve every record's own
        # build_status instead of collapsing the whole set to "cached".
        preserve_record_status = selection["source"] in ("compiled", "mixed")
        statuses = (
            [
                record.get("build_status", "cached")
                for record in prepared["stages"].values()
            ]
            if preserve_record_status
            else ["cached"]
        )
        fingerprints = "".join(
            sorted(
                record["stage_fingerprint"] for record in prepared["stages"].values()
            )
        )
        digest = hashlib.sha256(fingerprints.encode("utf-8")).hexdigest()[:16]
        self.jit_status = "built" if "built" in statuses else "cached"
        self.jit_reason = None
        self.jit_artifact_id = f"mh1-pipeline-bundle-{digest}"
        self.jit_variant_id = f"mh1-pipeline-{target}-v1"
        # Where the bundle came from: "package" and "user-cache" are lookups
        # that wrote nothing, "compiled" is a prepare-on-miss into the user
        # cache. Reported with the policy resolution so a run's provenance is
        # visible without inspecting the cache.
        self._mh1_pipeline_bundle_source = str(prepared.get("source", "compiled"))
        _LOGGER.info(
            "MH1 pipeline bundle: source=%s target=%s cell=%s recipe=%s stages=%d",
            self._mh1_pipeline_bundle_source,
            target,
            cell,
            self.staged_recipe,
            len(prepared["stages"]),
        )
        # The lockstep cursor exposes two layers. Other depths are owned
        # directly by the native evaluator, as is the Polar transaction.
        self._polar_pipeline_active = (
            self._native_model_type in _STAGE_BUNDLE_MOUNTED_FAMILIES
        )
        self._mh1_pipeline_active = (
            not self._polar_pipeline_active
            and packet_extents["layers"] == 2
            and getattr(self, "execution_tile_mode", "untiled") != "tile-v4"
        )
        self._mh1_pipeline_records = prepared["stages"]
        self._mh1_pipeline_model_data = model_data
        self._mh1_pipeline_target = target
        self._mh1_pipeline_generation = int(
            self.evaluator.mh1_pipeline_table_generation
        )
        # The session over this bundle shares the admission: its public stage
        # records, its bundle generation, and the packet extents the loaded
        # bundle declared. A reload retires the retained session below.
        from . import pipeline_artifacts as _pipeline_artifacts
        from .mh1_pipeline_topology import mh1_pipeline_artifact_stages

        self._mh1_pipeline_prepared = _pipeline_artifacts.admitted_mh1_artifacts(
            mh1_pipeline_artifact_stages(packet_extents["layers"]),
            prepared["stages"],
            cache_root=None,
        )
        self._mh1_pipeline_packet_extents = packet_extents
        self._retire_mh1_session()
        if not self._mh1_pipeline_active:
            # Native staged execution requires the loaded bundle. No Python
            # reference walk or cursor session is involved on these paths.
            self.evaluator.set_mh1_pipeline_walk(_MH1_WALK_NATIVE)
            if self.execution_mh1_tile_mode == "tiled":
                self.evaluator._configure_mh1_walk_tiling(
                    self.execution_mh1_tile_rows, self.execution_mh1_node_state_policy
                )
            elif self.execution_tile_mode == "tile-v4":
                self.evaluator._set_mh1_tile_v4_options(
                    True,
                    self.execution_tile_atoms,
                    self.execution_memory_budget_bytes,
                    self.neighbor_skin,
                )
            if self.evaluator.mh1_pipeline_walk != _MH1_WALK_NATIVE:
                raise RuntimeError(
                    "the evaluator did not retain the native stage walk the "
                    f"{self._native_model_type} bundle requires"
                )
            self._mh1_pipeline_preparation = None
            self._mh1_pipeline_native = None
            return
        from .mh1_pipeline_walk import prepare_walk

        # The preparation's scalar tables follow the evaluator's precision:
        # an FP64 native carrier must not start from float32-quantized model
        # parameters. The Python reference walk keeps its own float32
        # preparation (it is built by its own entry point).
        # The native evaluator has already validated and reduced this loaded
        # model. Reuse its arrays while the original model tree is retained.
        self._mh1_pipeline_preparation = prepare_walk(
            model_data,
            reduction=self.evaluator._mh1_walk_model_reduction(),
            precision=(
                self._kernel_launch_dtype
                if self.mh1_pipeline_walk == _MH1_WALK_NATIVE
                else "float32"
            ),
        )
        # The native walk's carrier is built by the retained session
        # (``_build_mh1_session``), which publishes it here for diagnostics.
        # A newly admitted bundle starts with no prepared layer-0 entries: the
        # store's keys carry the model identity, but the binding they describe
        # belongs to this bundle's evaluator.
        self._mh1_pipeline_native = None
        self._mh1_l0_store = None
        self._mh1_spline_store = None

    def _compute_mh1_pipeline(self, mace_inputs, atoms=None, properties=None):
        """The MH1 reference walk over the calculator's host graph.

        This entry serves ``mh1_pipeline_walk="python"`` only: it rebuilds the
        host graph and harmonics per call and runs the Python forward,
        reverse, and reduction chain, which is the independent reference the
        native session is checked against. The native walk does not reach
        here; it runs through the retained ``Pipeline`` session so the
        candidate topology, harmonics, and prepared plan survive between
        calls.
        """

        if properties is None:
            properties = ["energy"]
        (
            num_nodes,
            node_types,
            num_neigh,
            j_list,
            neigh_types,
            xyz,
            r,
            i_list,
        ) = mace_inputs
        model_data = self._mh1_pipeline_model_data
        if model_data is None:
            raise RuntimeError(
                "the MH1 pipeline bundle walk requires the retained bundle "
                "model payload; the bundle path was not configured"
            )
        if xyz is None or r is None:
            raise RuntimeError(
                "the MH1 pipeline bundle walk requires explicit host graph "
                "geometry (xyz and distances)"
            )
        from .mh1_pipeline_walk import prepare_walk

        preparation = self._mh1_pipeline_preparation
        if preparation is None:
            preparation = prepare_walk(model_data)

        if self.mh1_pipeline_walk == _MH1_WALK_NATIVE:
            raise RuntimeError(
                "the native MH1 walk runs through the retained Pipeline session; "
                "this reference entry serves only mh1_pipeline_walk='python'"
            )
        evaluator = self.evaluator
        evaluator._require_mh1_pipeline_table_generation(self._mh1_pipeline_generation)
        # The model's edge contract is r < cutoff. The skin-padded host graph
        # retains candidate edges at r >= cutoff (clamped to the cutoff for
        # the prepared schedules); that candidate evaluation is the model's
        # left limit at the cutoff, not a model edge. The walk consumes only
        # contract edges.
        distances_all = np.ascontiguousarray(r, dtype=float)
        active = distances_all < self.cutoff
        if not bool(np.all(active)):
            xyz_all = np.ascontiguousarray(xyz, dtype=float).reshape(-1, 3)
            distances = np.ascontiguousarray(distances_all[active])
            xyz = np.ascontiguousarray(xyz_all[active])
            j_list = np.asarray(j_list)[active]
            i_list = np.asarray(i_list)[active]
            neigh_types = np.asarray(neigh_types)[active]
            num_neigh = np.bincount(i_list, minlength=int(num_nodes))
        else:
            distances = distances_all
        xyz_flat = np.ascontiguousarray(xyz, dtype=float).reshape(-1)
        harmonics = evaluator._compute_mh1_pipeline_harmonics(xyz_flat)
        evaluator._prepare_mh1_pair_splines(
            np.asarray(node_types, dtype=np.int32),
            np.asarray(neigh_types, dtype=np.int32),
        )
        tables = evaluator.mh1_pair_spline_tables()
        sources = np.asarray(j_list, dtype=np.int64)
        receivers = np.asarray(i_list, dtype=np.int64)
        graph_state = {
            "nodes": int(num_nodes),
            "edges": int(sources.size),
            "node_types": np.asarray(node_types, dtype=np.int32),
            "neigh_types": np.asarray(neigh_types, dtype=np.int32),
            "num_neigh": np.asarray(num_neigh, dtype=np.int64),
            "sources": sources,
            "radius": np.asarray(distances, dtype=np.float64),
            "xyz": xyz_flat,
            "harmonics": np.asarray(harmonics, dtype=np.float32),
            "harmonics_extent": (int(sources.size), harmonics.shape[1]),
        }
        layouts = preparation.layouts
        graph_state["global_types"] = tables["global_types"]
        graph_state["tables"] = tables["layers"]
        from .mh1_pipeline_walk import walk_forward, walk_reductions, walk_reverse

        forward = walk_forward(
            graph_state,
            self._mh1_pipeline_model_data,
            self._mh1_pipeline_records,
            layouts,
            preparation=preparation,
        )
        reverse = walk_reverse(
            graph_state,
            self._mh1_pipeline_model_data,
            self._mh1_pipeline_records,
            forward,
            preparation=preparation,
        )
        energies = np.asarray(forward["energies"], dtype=np.float64)
        atom_forces, stress_tensor = walk_reductions(
            reverse["directed"],
            sources,
            receivers,
            xyz_flat,
            num_nodes=int(num_nodes),
            volume=(
                atoms.get_volume()
                if "stress" in properties and atoms is not None
                else None
            ),
        )
        results = {
            "energy": float(np.sum(energies, dtype=np.float64)),
            "free_energy": float(np.sum(energies, dtype=np.float64)),
            "energies": energies,
            "forces": atom_forces,
        }
        if "stress" in properties and atoms is not None:
            results["stress"] = full_3x3_to_voigt_6_stress(stress_tensor)
        return results

    def _mace_inputs(
        self, atoms, native_geometry=False, allow_device_neighbor_graph=True
    ):
        if self.alchemical is not None:
            return self._alchemical_inputs(atoms)
        atomic_numbers = atoms.get_atomic_numbers()
        mace_atomic_numbers = self.evaluator.atomic_numbers
        unsupported = _unsupported_atomic_numbers(atomic_numbers, mace_atomic_numbers)
        if unsupported:
            raise ValueError(
                f"Model does not support atomic numbers {unsupported}. "
                f"Supported atomic numbers are {mace_atomic_numbers}."
            )
        neighbor_backend = (
            getattr(self, "_pipeline_neighbor_backend", None)
            or _neighbor_backend_request()
        )
        # Polar always binds a prepared graph, even at the exact cutoff.
        if (
            self.neighbor_skin > 0.0
            or native_geometry
            or getattr(self, "_native_model_type", "MACE") == "MACE_Polar"
        ):
            if neighbor_backend == "kokkos" and self.neighbor_skin <= 0.0:
                raise RuntimeError(
                    "SYMMETRIX_NEIGHBOR_BACKEND=kokkos requires a positive "
                    "neighbor_skin and native prepared geometry."
                )
            i_list, j_list, r, xyz = self._cached_neighbor_geometry(
                atoms,
                native_geometry=native_geometry,
                allow_device_neighbor_graph=(
                    allow_device_neighbor_graph and self.neighbor_skin > 0.0
                ),
            )
        else:
            if neighbor_backend == "kokkos":
                raise RuntimeError(
                    "SYMMETRIX_NEIGHBOR_BACKEND=kokkos requires a positive "
                    "neighbor_skin and native prepared geometry."
                )
            i_list, j_list, r, xyz = neighbor_graph.host_neighbor_list(
                atoms, self.cutoff, "ijdD"
            )
            self.neighbor_graph_backend = "host"
        num_nodes = len(atoms)
        cache = getattr(self, "_neighbor_cache", None)
        graph_edges = (
            cache.num_edges
            if cache is not None and cache.device_graph_generation != 0
            else len(i_list)
        )
        validate_graph_cardinality(num_nodes, graph_edges)
        native_cardinality_guard = getattr(
            self.evaluator, "_validate_graph_cardinality", None
        )
        if callable(native_cardinality_guard):
            native_cardinality_guard(num_nodes, num_nodes, graph_edges)
        if native_geometry and r is None and xyz is None:
            cache = self._neighbor_cache
            return (
                num_nodes,
                cache.node_types,
                cache.num_neigh,
                j_list,
                cache.neigh_types,
                xyz,
                r,
                i_list,
            )
        type_by_atomic_number = {
            atomic_number: index
            for index, atomic_number in enumerate(mace_atomic_numbers)
        }
        ase_atomic_numbers = atomic_numbers.tolist()
        node_types = [type_by_atomic_number[value] for value in ase_atomic_numbers]
        num_neigh = np.bincount(i_list, minlength=num_nodes)
        neigh_types = [type_by_atomic_number[ase_atomic_numbers[j]] for j in j_list]
        return num_nodes, node_types, num_neigh, j_list, neigh_types, xyz, r, i_list

    def _compute_explicit_segment_group(
        self,
        segments,
        node_types,
        distances,
        family,
        prepare_graph,
    ):
        """Evaluate a joined direct batch from one prepared segment group."""

        if len(segments) < 2:
            return None
        stress_requested = "stress" in getattr(
            self, "_last_kernel_launch_properties", ()
        )
        prepare_batch = getattr(self.evaluator, "_prepare_factorized_batch", None)
        reduce_segmented_stress = getattr(
            self.evaluator, "_reduce_segmented_stress", None
        )
        prepare_segment_geometry = getattr(
            self.evaluator, "_prepare_factorized_segment_geometry", None
        )
        update_segment_cells = getattr(
            self.evaluator, "_update_factorized_segment_cells", None
        )
        native_segment_geometry = (
            callable(prepare_batch)
            and callable(prepare_segment_geometry)
            and callable(update_segment_cells)
        )
        if stress_requested and not (
            callable(prepare_batch) and callable(reduce_segmented_stress)
        ):
            return None
        atom_counts = tuple(len(segment.positions) for segment in segments)
        num_nodes = sum(atom_counts)
        node_types = np.ascontiguousarray(node_types, dtype=np.int32)
        segment_types = np.concatenate(
            [segment.node_types for segment in segments]
        ).astype(np.int32, copy=False)
        edge_counts = [len(segment.receivers) for segment in segments]
        if (
            num_nodes != len(node_types)
            or not np.array_equal(segment_types, node_types)
            or sum(edge_counts) != len(distances)
        ):
            return None

        cached = getattr(self, "_explicit_segment_group_cache", None)
        evaluator_generation = getattr(
            self.evaluator, "factorized_graph_generation", None
        )
        compatible = (
            cached is not None
            and cached.generation in (evaluator_generation, None)
            and cached.num_nodes == num_nodes
            and cached.atom_counts == atom_counts
            and cached.segment_keys == tuple(segment.source_key for segment in segments)
            and np.array_equal(cached.node_types, node_types)
        )
        rebuild = not compatible
        geometry_rebind = rebuild
        if compatible:
            for index, segment in enumerate(segments):
                cell_changed = not np.array_equal(cached.cells[index], segment.cell)
                generation_changed = (
                    cached.segment_generations[index] != segment.cache_generation
                )
                identities = _segment_edge_identities(segment)
                previous_ignored = cached.ignored_edge_identities[index]
                ignored = previous_ignored
                activated = np.empty((0, 5), dtype=np.int32)
                if len(ignored):
                    active_ignored = _segment_identity_distances(
                        segment, ignored
                    ) < float(self.cutoff)
                    activated = ignored[active_ignored]
                    ignored = ignored[~active_ignored]
                if generation_changed:
                    current_keys = _row_keys(identities)
                    prepared_keys = _row_keys(cached.edge_identities[index])
                    known_keys = prepared_keys
                    if len(previous_ignored):
                        known_keys = np.concatenate(
                            (known_keys, _row_keys(previous_ignored))
                        )
                    new_edge = ~np.isin(current_keys, known_keys, assume_unique=True)
                    new_identities = identities[new_edge]
                    if len(new_identities):
                        active_new = _segment_identity_distances(
                            segment, new_identities
                        ) < float(self.cutoff)
                        activated = np.concatenate(
                            (activated, new_identities[active_new]), axis=0
                        )
                        ignored = np.concatenate(
                            (ignored, new_identities[~active_new]), axis=0
                        )
                cached.ignored_edge_identities[index] = np.ascontiguousarray(
                    ignored, dtype=np.int32
                )
                if len(activated):
                    cached.edge_identities[index] = np.concatenate(
                        (cached.edge_identities[index], activated),
                        axis=0,
                    )
                    order = np.lexsort(
                        tuple(
                            cached.edge_identities[index][:, column]
                            for column in range(4, -1, -1)
                        )
                    )
                    cached.edge_identities[index] = np.ascontiguousarray(
                        cached.edge_identities[index][order]
                    )
                    rebuild = True
                    geometry_rebind = True
                if cell_changed:
                    geometry_rebind = True
                cached.segment_generations[index] = segment.cache_generation
                cached.cells[index] = np.array(segment.cell, copy=True)
        else:
            cached = _ExplicitSegmentGroupCache(
                generation=0,
                num_nodes=num_nodes,
                node_types=np.array(node_types, copy=True),
                atom_counts=atom_counts,
                segment_keys=tuple(segment.source_key for segment in segments),
                edge_identities=[
                    _segment_edge_identities(segment) for segment in segments
                ],
                ignored_edge_identities=[
                    np.empty((0, 5), dtype=np.int32) for _ in segments
                ],
                segment_generations=[segment.cache_generation for segment in segments],
                cells=[np.array(segment.cell, copy=True) for segment in segments],
            )

        positions = np.ascontiguousarray(
            np.concatenate([segment.positions for segment in segments]),
            dtype=float,
        ).reshape(-1)
        if rebuild:
            receivers = []
            sources = []
            node_offset = 0
            for segment, identities in zip(segments, cached.edge_identities):
                local_receivers = identities[:, 0]
                local_sources = identities[:, 1]
                receivers.append(local_receivers + node_offset)
                sources.append(local_sources + node_offset)
                node_offset += len(segment.positions)
            receivers = np.ascontiguousarray(np.concatenate(receivers), dtype=np.int32)
            sources = np.ascontiguousarray(np.concatenate(sources), dtype=np.int32)
            num_neigh = np.bincount(receivers, minlength=num_nodes).astype(np.int32)
            cached.generation = prepare_graph(
                num_nodes,
                node_types,
                num_neigh,
                sources,
                np.ascontiguousarray(node_types[sources], dtype=np.int32),
            )
            self._sync_low_memory_policy_state()
            if callable(prepare_batch):
                edge_offsets = np.concatenate(
                    (
                        np.zeros(1, dtype=np.int64),
                        np.cumsum(
                            [len(values) for values in cached.edge_identities],
                            dtype=np.int64,
                        ),
                    )
                )
                prepare_batch(cached.generation, edge_offsets)
            if native_segment_geometry:
                edge_shifts = np.ascontiguousarray(
                    np.concatenate(
                        [values[:, 2:] for values in cached.edge_identities]
                    ),
                    dtype=np.int32,
                )
                cells = np.ascontiguousarray(
                    np.concatenate([segment.cell.reshape(-1) for segment in segments]),
                    dtype=float,
                )
                prepare_segment_geometry(
                    cached.generation,
                    positions,
                    edge_shifts.reshape(-1),
                    cells,
                )
                geometry_rebind = False
            self._explicit_segment_group_cache = cached

        if geometry_rebind and native_segment_geometry:
            cells = np.ascontiguousarray(
                np.concatenate([segment.cell.reshape(-1) for segment in segments]),
                dtype=float,
            )
            update_segment_cells(cached.generation, cells)
            geometry_rebind = False

        if geometry_rebind:
            reference_xyz = []
            for segment, identities in zip(segments, cached.edge_identities):
                local_receivers = identities[:, 0]
                local_sources = identities[:, 1]
                shifts = identities[:, 2:]
                reference_xyz.append(
                    segment.positions[local_sources]
                    - segment.positions[local_receivers]
                    + shifts @ segment.cell
                )
            reference_xyz = np.ascontiguousarray(
                np.concatenate(reference_xyz), dtype=float
            )
            (prepare_geometry,) = family_registry.require_surface(
                family, self.evaluator, "prepared_geometry"
            )
            update_reference_geometry = getattr(
                self.evaluator, "_update_factorized_reference_geometry", None
            )
            if not rebuild and callable(update_reference_geometry):
                update_reference_geometry(
                    cached.generation,
                    positions,
                    reference_xyz.reshape(-1),
                )
            else:
                identity_cell = np.eye(3, dtype=float).reshape(-1)
                prepare_geometry(
                    cached.generation,
                    positions,
                    reference_xyz.reshape(-1),
                    identity_cell,
                    identity_cell,
                    np.zeros(3, dtype=np.int32),
                )

        (compute_positions,) = family_registry.require_surface(
            family, self.evaluator, "prepared_positions"
        )
        compute_positions(
            cached.generation,
            positions,
        )
        self._joined_group_fast_geometry_ready = True
        return cached.generation

    def _compute_mace(self, mace_inputs, atoms=None):
        num_nodes, node_types, num_neigh, j_list, neigh_types, xyz, r, _ = mace_inputs
        pending_segments = getattr(self, "_pending_explicit_segments", [])
        self._pending_explicit_segments = []
        if atoms is not None:
            # A regular calculator evaluation owns the evaluator's prepared
            # graph lifecycle.  Do not let a later joined batch reuse a token
            # that an intervening native-geometry call may have replaced.
            self._explicit_factorized_graph_cache = None
            self._explicit_segment_group_cache = None
            self._joined_group_fast_geometry_ready = False
        family = self._resolved_family_entry()
        # The family's graph-level scalar channel is input to whatever routing
        # follows, so it enters here, before the graph is prepared: the same
        # prepared lifecycle the graph itself travels.
        self._apply_polar_graph_inputs(atoms)
        mode = getattr(self.evaluator, "streamed_edges_mode", None)
        if mode in _PREPARED_EXECUTION_MODES:
            prepare_graph, compute_prepared = family_registry.require_surface(
                family, self.evaluator, "prepared"
            )
            native_geometry = xyz is None and r is None
            if (xyz is None) != (r is None):
                raise ValueError("MACE geometry must provide both xyz and distances.")
            if atoms is None and not native_geometry and pending_segments:
                deferred_geometry = any(
                    segment.geometry_deferred for segment in pending_segments
                )
                segment_generation = self._compute_explicit_segment_group(
                    pending_segments,
                    node_types,
                    np.ascontiguousarray(r, dtype=float).reshape(-1),
                    family,
                    prepare_graph,
                )
                if segment_generation is not None:
                    self._explicit_factorized_graph_cache = None
                    return segment_generation
                if deferred_geometry:
                    _materialize_segment_geometry(pending_segments, xyz, r, self.cutoff)
                self._joined_group_fast_geometry_ready = False
            if native_geometry:
                (compute_positions,) = family_registry.require_surface(
                    family, self.evaluator, "prepared_positions"
                )
                cache = self._neighbor_cache
                if atoms is None or cache is None:
                    raise RuntimeError(
                        "Native Execution geometry requires atoms and a prepared "
                        "neighbor cache."
                    )
                if cache.device_graph_generation != 0:
                    if (
                        cache.device_geometry_generation != cache.geometry_generation
                        and not family_registry.supports_surface(
                            family, self.evaluator, "prepared_cell_update"
                        )
                    ):
                        self._rebuild_device_neighbor_graph(cache, atoms)
                    graph_generation = cache.device_graph_generation
                    if cache.device_geometry_generation != cache.geometry_generation:
                        (update_cell,) = family_registry.require_surface(
                            family, self.evaluator, "prepared_cell_update"
                        )
                        update_cell(
                            graph_generation,
                            np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
                            np.ascontiguousarray(
                                cache.inverse_cell, dtype=float
                            ).reshape(-1),
                        )
                        cache.device_geometry_generation = cache.geometry_generation
                    compute_positions(
                        graph_generation,
                        np.ascontiguousarray(atoms.positions, dtype=float).reshape(-1),
                    )
                    return graph_generation
                # Evaluation is geometry-only: the prepared graph belongs to one
                # neighbor-cache generation, and resending an unchanged topology
                # only re-walks every prepared edge. The evaluator drops the
                # prepared graph (generation 0) whenever its schedule, species, or
                # planner state changes, so a live generation is reusable; a
                # different live generation means another graph was prepared on
                # this evaluator and this topology must be submitted again.
                graph_identity = (id(self.evaluator), cache.generation)
                native_generation = int(
                    getattr(self.evaluator, "factorized_graph_generation", 0)
                )
                if (
                    graph_identity != self._execution_graph_identity
                    or native_generation == 0
                    or native_generation != self._execution_graph_native_generation
                ):
                    graph_generation = prepare_graph(
                        num_nodes, node_types, num_neigh, j_list, neigh_types
                    )
                    self.prepared_graph_prepare_count += 1
                    self._execution_graph_identity = graph_identity
                    self._execution_graph_native_generation = int(graph_generation)
                else:
                    graph_generation = native_generation
                self._sync_low_memory_policy_state()
                if self._compute_fixed_workspace_shift_geometry(
                    family, graph_generation, atoms
                ):
                    return graph_generation
                if self._can_use_fractional_geometry(cache):
                    (prepare_fractional_geometry,) = family_registry.require_surface(
                        family, self.evaluator, "prepared_fractional_geometry"
                    )
                    (update_cell,) = family_registry.require_surface(
                        family, self.evaluator, "prepared_cell_update"
                    )
                    geometry_identity = (
                        id(self.evaluator),
                        graph_generation,
                        cache.generation,
                        "fractional",
                    )
                    cell_identity = (
                        id(self.evaluator),
                        graph_generation,
                        cache.geometry_generation,
                    )
                    if geometry_identity != self._execution_native_geometry_identity:
                        prepare_fractional_geometry(
                            graph_generation,
                            np.ascontiguousarray(
                                cache.topology_fractional_positions, dtype=float
                            ).reshape(-1),
                            np.ascontiguousarray(
                                cache.topology_fractional_xyz, dtype=float
                            ).reshape(-1),
                            np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
                            np.ascontiguousarray(
                                cache.inverse_cell, dtype=float
                            ).reshape(-1),
                            np.ascontiguousarray(cache.pbc, dtype=np.int32).reshape(-1),
                        )
                        self._execution_native_geometry_identity = geometry_identity
                        self._execution_native_cell_identity = cell_identity
                    elif cell_identity != self._execution_native_cell_identity:
                        update_cell(
                            graph_generation,
                            np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
                            np.ascontiguousarray(
                                cache.inverse_cell, dtype=float
                            ).reshape(-1),
                        )
                        self._execution_native_cell_identity = cell_identity
                else:
                    (prepare_geometry,) = family_registry.require_surface(
                        family, self.evaluator, "prepared_geometry"
                    )
                    cache = self._materialize_neighbor_cache_geometry()
                    geometry_identity = (
                        id(self.evaluator),
                        graph_generation,
                        cache.geometry_generation,
                        "cartesian",
                    )
                    if geometry_identity != self._execution_native_geometry_identity:
                        prepare_geometry(
                            graph_generation,
                            np.ascontiguousarray(
                                cache.reference_positions, dtype=float
                            ).reshape(-1),
                            np.ascontiguousarray(
                                cache.reference_xyz, dtype=float
                            ).reshape(-1),
                            np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
                            np.ascontiguousarray(
                                cache.inverse_cell, dtype=float
                            ).reshape(-1),
                            np.ascontiguousarray(cache.pbc, dtype=np.int32).reshape(-1),
                        )
                        self._execution_native_geometry_identity = geometry_identity
                        self._execution_native_cell_identity = None
                compute_positions(
                    graph_generation,
                    np.ascontiguousarray(atoms.positions, dtype=float).reshape(-1),
                )
                return graph_generation

            xyz_array = np.ascontiguousarray(xyz, dtype=float).reshape((-1, 3))
            distances = np.ascontiguousarray(r, dtype=float)
            if (
                not np.isfinite(xyz_array).all()
                or not np.isfinite(distances).all()
                or not (distances > 0.0).all()
            ):
                raise ValueError(
                    "MACE graph has an invalid distance or displacement vector."
                )
            node_types_array = np.ascontiguousarray(node_types, dtype=np.int32)
            cached = getattr(self, "_explicit_factorized_graph_cache", None)
            cached_generation = (
                getattr(self.evaluator, "factorized_graph_generation", None)
                if cached is not None
                else None
            )
            if cached is not None and cached_generation not in (
                None,
                cached.generation,
            ):
                cached = None
            cache_explicit = (
                atoms is None and self.alchemical is None and hasattr(self, "cutoff")
            )
            if cache_explicit:
                (
                    receivers,
                    sources,
                    xyz_array,
                    distances,
                    topology_changed,
                    input_to_prepared,
                    reference_xyz,
                ) = _explicit_factorized_union(
                    cached,
                    num_nodes,
                    node_types_array,
                    num_neigh,
                    j_list,
                    xyz_array,
                    distances,
                    self.cutoff,
                )
                num_neigh_array = np.bincount(receivers, minlength=num_nodes).astype(
                    np.int32
                )
                neigh_types_array = np.ascontiguousarray(
                    node_types_array[sources], dtype=np.int32
                )
            else:
                sources = np.ascontiguousarray(j_list, dtype=np.int32)
                receivers = np.repeat(
                    np.arange(num_nodes, dtype=np.int32),
                    np.asarray(num_neigh, dtype=np.int64),
                )
                num_neigh_array = np.ascontiguousarray(num_neigh, dtype=np.int32)
                neigh_types_array = np.ascontiguousarray(neigh_types, dtype=np.int32)
                topology_changed = True
            reuse = cached is not None and not topology_changed
            if reuse:
                graph_generation = cached.generation
            else:
                graph_generation = prepare_graph(
                    num_nodes,
                    node_types_array,
                    num_neigh_array,
                    sources,
                    neigh_types_array,
                )
            if cache_explicit:
                input_present = np.flatnonzero(input_to_prepared >= 0)
                prepared_present = input_to_prepared[input_present]
                prepared_to_input = np.zeros(len(sources), dtype=np.int64)
                prepared_to_input[prepared_present] = input_present
                prepared_missing = np.flatnonzero(
                    np.bincount(prepared_present, minlength=len(sources)) == 0
                )
                inactive_xyz = np.array(
                    xyz_array[prepared_missing], dtype=float, copy=True
                )
                input_mapping_identity = len(input_to_prepared) == len(
                    sources
                ) and np.array_equal(
                    input_to_prepared,
                    np.arange(len(sources), dtype=np.int64),
                )
                if reuse:
                    if not input_mapping_identity:
                        cached.xyz = xyz_array
                        cached.distances = distances
                    cached.reference_xyz = reference_xyz
                    cached.input_num_neigh = np.array(num_neigh, copy=True)
                    cached.input_sources = np.array(j_list, dtype=np.int32, copy=True)
                    cached.input_to_prepared = np.array(
                        input_to_prepared, dtype=np.int64, copy=True
                    )
                    cached.prepared_to_input = prepared_to_input
                    cached.prepared_missing = prepared_missing
                    cached.inactive_xyz = inactive_xyz
                    cached.input_mapping_identity = input_mapping_identity
                    self._explicit_factorized_graph_cache = cached
                else:
                    edge_keys = receivers.astype(np.int64) * int(num_nodes) + sources
                    edge_order = np.argsort(edge_keys, kind="stable")
                    sorted_edge_keys = np.ascontiguousarray(edge_keys[edge_order])
                    self._explicit_factorized_graph_cache = (
                        _ExplicitFactorizedGraphCache(
                            generation=graph_generation,
                            num_nodes=num_nodes,
                            node_types=np.array(node_types_array, copy=True),
                            num_neigh=np.array(num_neigh_array, copy=True),
                            receivers=np.array(receivers, copy=True),
                            sources=np.array(sources, copy=True),
                            reference_xyz=np.array(reference_xyz, copy=True),
                            xyz=np.array(xyz_array, copy=True),
                            distances=np.array(distances, copy=True),
                            sorted_edge_keys=sorted_edge_keys,
                            sorted_edge_indices=np.ascontiguousarray(
                                edge_order, dtype=np.int64
                            ),
                            edge_keys_unique=(
                                len(sorted_edge_keys) < 2
                                or bool(
                                    np.all(
                                        sorted_edge_keys[1:] != sorted_edge_keys[:-1]
                                    )
                                )
                            ),
                            input_num_neigh=np.array(
                                num_neigh, dtype=np.int32, copy=True
                            ),
                            input_sources=np.array(j_list, dtype=np.int32, copy=True),
                            input_to_prepared=np.array(
                                input_to_prepared, dtype=np.int64, copy=True
                            ),
                            prepared_to_input=prepared_to_input,
                            prepared_missing=prepared_missing,
                            inactive_xyz=inactive_xyz,
                            input_mapping_identity=input_mapping_identity,
                        )
                    )
            if self.alchemical is not None:
                weight_identity = (
                    graph_generation,
                    self._alchemical_topology_generation,
                    self.alchemical.version,
                    tuple(self.alchemical.weights),
                )
                if weight_identity != self._alchemical_native_weight_identity:
                    topology = self._alchemical_topology
                    node_weights, edge_weights = topology.resolve_weights(
                        self.alchemical.weights
                    )
                    self.evaluator._set_alchemical_weights(
                        graph_generation, node_weights, edge_weights
                    )
                    self._alchemical_native_weight_identity = weight_identity
            self._sync_low_memory_policy_state()
            if self._compute_fixed_workspace_shift_geometry(
                family, graph_generation, atoms
            ):
                return graph_generation
            compute_prepared(
                graph_generation,
                np.ascontiguousarray(xyz_array, dtype=float).reshape(-1),
                distances,
            )
            return graph_generation
        if xyz is None or r is None:
            raise RuntimeError(
                "Native geometry is unavailable for this evaluator path."
            )
        xyz_flat = np.ascontiguousarray(xyz, dtype=float).reshape(-1)
        distances = np.ascontiguousarray(r, dtype=float)
        (compute_reduced,) = family_registry.require_surface(
            family, self.evaluator, "reduced"
        )
        compute_reduced(
            num_nodes,
            node_types,
            num_neigh,
            j_list,
            neigh_types,
            xyz_flat,
            distances,
        )
        return 0

    def _can_use_fractional_geometry(self, cache=None):
        if cache is None:
            cache = self._neighbor_cache
        family = self._resolved_family_entry()
        return (
            getattr(self, "_native_model_type", "MACE") == "MACE"
            and cache is not None
            and cache.fractional_geometry_eligible
            and getattr(self.evaluator, "streamed_edges_mode", None)
            in _PREPARED_EXECUTION_MODES
            and not self._has_native_field_coupling()
            and family_registry.supports_surface(
                family, self.evaluator, "prepared_fractional_geometry"
            )
            and family_registry.supports_surface(
                family, self.evaluator, "prepared_cell_update"
            )
        )

    def _fixed_workspace_plan_selected(self):
        native_plan = getattr(self.evaluator, "execution_plan_report", None)
        return (
            isinstance(native_plan, dict)
            and native_plan.get("selected_id") in _FIXED_WORKSPACE_TILED_PLANS
        )

    def _fixed_workspace_geometry_eligible(self):
        return self._model_single_layer_readout or self._fixed_workspace_plan_selected()

    def _compute_fixed_workspace_shift_geometry(self, family, graph_generation, atoms):
        if not self._fixed_workspace_plan_selected():
            return False
        cache = getattr(self, "_neighbor_cache", None)
        if atoms is None or cache is None:
            raise RuntimeError(
                "Fixed-workspace tiled execution requires atoms and a prepared "
                "neighbor cache."
            )
        (prepare_shift_geometry,) = family_registry.require_surface(
            family, self.evaluator, "prepared_shift_geometry"
        )
        (compute_positions,) = family_registry.require_surface(
            family, self.evaluator, "prepared_positions"
        )
        geometry_identity = (
            id(self.evaluator),
            graph_generation,
            cache.geometry_generation,
            "integer-shifts",
        )
        if geometry_identity != self._execution_native_geometry_identity:
            prepare_shift_geometry(
                graph_generation,
                np.ascontiguousarray(cache.reference_positions, dtype=float).reshape(
                    -1
                ),
                np.ascontiguousarray(cache.shifts, dtype=np.int32).reshape(-1),
                np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
                np.ascontiguousarray(cache.inverse_cell, dtype=float).reshape(-1),
                np.ascontiguousarray(cache.pbc, dtype=np.int32).reshape(-1),
            )
            self._execution_native_geometry_identity = geometry_identity
            self._execution_native_cell_identity = None
        compute_positions(
            graph_generation,
            np.ascontiguousarray(atoms.positions, dtype=float).reshape(-1),
        )
        return True

    def _can_use_native_geometry(self, properties):
        if self.alchemical is not None:
            return False
        if self.neighbor_skin <= 0.0 and not self._fixed_workspace_geometry_eligible():
            return False
        family = self._resolved_family_entry()
        if "stress" in properties and not family_registry.supports_surface(
            family, self.evaluator, "reduced_stress"
        ):
            return False
        mode = getattr(self.evaluator, "streamed_edges_mode", None)
        if self._has_native_field_coupling():
            requires_response = any(
                prop in ("becs", "polarizability") for prop in properties
            )
            if requires_response and not family_registry.supports_surface(
                family, self.evaluator, "prepared_field_response"
            ):
                return False
            return (
                mode in _PREPARED_EXECUTION_MODES
                and family_registry.supports_surface(
                    family, self.evaluator, "prepared_graph"
                )
                and family_registry.supports_surface(
                    family, self.evaluator, "prepared_geometry"
                )
                and family_registry.supports_surface(
                    family, self.evaluator, "prepared_field_positions"
                )
            )
        return (
            mode in _PREPARED_EXECUTION_MODES
            and family_registry.supports_surface(
                family, self.evaluator, "prepared_graph"
            )
            and family_registry.supports_surface(
                family, self.evaluator, "prepared_geometry"
            )
            and family_registry.supports_surface(
                family, self.evaluator, "prepared_positions"
            )
        )

    def _compute_macefield(self, atoms, electric_field, mace_inputs=None):
        if mace_inputs is None:
            mace_inputs = self._mace_inputs(atoms)
        num_nodes, node_types, num_neigh, j_list, neigh_types, xyz, r, i_list = (
            mace_inputs
        )
        field = np.ascontiguousarray(electric_field, dtype=float).reshape(-1)
        family = self._resolved_family_entry()
        mode = getattr(self.evaluator, "streamed_edges_mode", None)
        self._macefield_response_graph_generation = 0
        if mode in _PREPARED_EXECUTION_MODES:
            prepare_graph, compute_prepared = family_registry.require_surface(
                family, self.evaluator, "prepared_field"
            )
            native_geometry = xyz is None and r is None
            if (xyz is None) != (r is None):
                raise ValueError(
                    "MACEField geometry must provide both xyz and distances."
                )
            if native_geometry:
                (compute_positions,) = family_registry.require_surface(
                    family, self.evaluator, "prepared_field_positions"
                )
                (prepare_geometry,) = family_registry.require_surface(
                    family, self.evaluator, "prepared_geometry"
                )
                cache = self._neighbor_cache
                if cache is None:
                    raise RuntimeError(
                        "Native MACEField geometry requires a prepared neighbor cache."
                    )
                if cache.device_graph_generation != 0:
                    graph_generation = cache.device_graph_generation
                    if cache.device_geometry_generation != cache.geometry_generation:
                        (update_cell,) = family_registry.require_surface(
                            family, self.evaluator, "prepared_cell_update"
                        )
                        update_cell(
                            graph_generation,
                            np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
                            np.ascontiguousarray(
                                cache.inverse_cell, dtype=float
                            ).reshape(-1),
                        )
                        cache.device_geometry_generation = cache.geometry_generation
                    compute_positions(
                        graph_generation,
                        np.ascontiguousarray(atoms.positions, dtype=float).reshape(-1),
                        field,
                    )
                    self._macefield_response_graph_generation = graph_generation
                    return mace_inputs
                # The field route resolves the stateful ``factorized_state``
                # profile, so the neighbor cache never holds a device graph and
                # the prepared graph is resubmitted on every evaluation. A
                # prepared graph belongs to one neighbor-cache topology: reuse
                # it while the evaluator still reports the cached generation
                # (its schedule, species, and planner changes zero it otherwise)
                # and the cache's topology key is unchanged. Geometry keeps its
                # own identity below, so a cell change still re-prepares it;
                # ``update_factorized_cell`` only admits fractional or shift
                # geometry, not this Cartesian field geometry.
                topology_identity = (
                    id(self.evaluator),
                    cache.generation,
                    cache.source_key,
                )
                native_generation = int(
                    getattr(self.evaluator, "factorized_graph_generation", 0)
                )
                cached = self._field_factorized_graph_cache
                if (
                    cached is not None
                    and cached[1] == topology_identity
                    and native_generation != 0
                    and native_generation == cached[0]
                ):
                    graph_generation = native_generation
                else:
                    graph_generation = prepare_graph(
                        num_nodes, node_types, num_neigh, j_list, neigh_types
                    )
                    self._field_factorized_graph_cache = (
                        int(graph_generation),
                        topology_identity,
                    )
                self._sync_low_memory_policy_state()
                cache = self._materialize_neighbor_cache_geometry()
                geometry_identity = (
                    id(self.evaluator),
                    graph_generation,
                    cache.geometry_generation,
                    "cartesian-field",
                )
                if geometry_identity != self._execution_native_geometry_identity:
                    prepare_geometry(
                        graph_generation,
                        np.ascontiguousarray(
                            cache.reference_positions, dtype=float
                        ).reshape(-1),
                        np.ascontiguousarray(cache.reference_xyz, dtype=float).reshape(
                            -1
                        ),
                        np.ascontiguousarray(cache.cell, dtype=float).reshape(-1),
                        np.ascontiguousarray(cache.inverse_cell, dtype=float).reshape(
                            -1
                        ),
                        np.ascontiguousarray(cache.pbc, dtype=np.int32).reshape(-1),
                    )
                    self._execution_native_geometry_identity = geometry_identity
                    self._execution_native_cell_identity = None
                compute_positions(
                    graph_generation,
                    np.ascontiguousarray(atoms.positions, dtype=float).reshape(-1),
                    field,
                )
                self._macefield_response_graph_generation = graph_generation
                return mace_inputs

            xyz_flat = np.ascontiguousarray(xyz, dtype=float).reshape(-1)
            distances = np.ascontiguousarray(r, dtype=float)
            if (
                not np.isfinite(xyz_flat).all()
                or not np.isfinite(distances).all()
                or not (distances > 0.0).all()
                or not np.isfinite(field).all()
            ):
                raise ValueError(
                    "MACEField graph has an invalid distance, displacement, or field."
                )
            graph_generation = prepare_graph(
                num_nodes, node_types, num_neigh, j_list, neigh_types
            )
            self._sync_low_memory_policy_state()
            compute_prepared(graph_generation, xyz_flat, distances, field)
            self._macefield_response_graph_generation = graph_generation
            return mace_inputs
        if xyz is None or r is None:
            raise RuntimeError(
                "Native MACEField geometry is unavailable for this evaluator path."
            )
        xyz_flat = np.ascontiguousarray(xyz, dtype=float).reshape(-1)
        distances = np.ascontiguousarray(r, dtype=float)
        (compute_reduced_field,) = family_registry.require_surface(
            family, self.evaluator, "reduced_field"
        )
        compute_reduced_field(
            num_nodes,
            node_types,
            num_neigh,
            j_list,
            neigh_types,
            xyz_flat,
            distances,
            field,
        )
        return mace_inputs

    def _calculate_macefield_responses(
        self, atoms, electric_field, properties, mace_inputs
    ):
        volume = atoms.get_volume()
        raw_polarization = -np.asarray(self.evaluator.electric_field_adj, dtype=float)
        if raw_polarization.shape != (3,):
            raise PropertyNotImplementedError(
                "MACEField response properties require a graph-level electric_field with shape (3,)."
            )

        results = {"polarization": np.array(raw_polarization / volume, copy=True)}

        field_derivatives_computed = False
        force_derivatives_computed = False
        force_derivative_bins = False

        def compute_field_derivatives(include_forces=False):
            nonlocal field_derivatives_computed, force_derivatives_computed
            nonlocal force_derivative_bins
            if include_forces and force_derivatives_computed:
                return
            if field_derivatives_computed and not include_forces:
                return
            field = np.asarray(electric_field, dtype=float).flatten()
            compute_prepared_response = getattr(
                self.evaluator,
                "_compute_prepared_factorized_field_response",
                None,
            )
            if (
                callable(compute_prepared_response)
                and self._macefield_response_graph_generation != 0
            ):
                compute_prepared_response(
                    self._macefield_response_graph_generation,
                    field,
                    include_forces,
                    scatter_bec_bins=include_forces,
                )
                field_derivatives_computed = True
                force_derivatives_computed = include_forces
                force_derivative_bins = include_forces
                return

            num_nodes, node_types, num_neigh, j_list, neigh_types, xyz, r, _ = (
                mace_inputs
            )
            if include_forces:
                compute_current_bins = getattr(
                    self.evaluator,
                    "_compute_current_electric_field_bec_bins",
                    None,
                )
                compute_current_response = getattr(
                    self.evaluator,
                    "_compute_current_electric_field_force_derivative",
                    None,
                )
                response_args = (
                    num_nodes,
                    node_types,
                    num_neigh,
                    j_list,
                    neigh_types,
                    xyz.flatten(),
                    r,
                    field,
                )
                if callable(compute_current_bins):
                    compute_current_bins(
                        *response_args,
                        self._macefield_response_graph_generation,
                    )
                    force_derivative_bins = True
                elif callable(compute_current_response):
                    compute_current_response(
                        *response_args,
                        self._macefield_response_graph_generation,
                    )
                else:
                    self.evaluator.compute_electric_field_force_derivative(
                        *response_args
                    )
                field_derivatives_computed = True
                force_derivatives_computed = True
            else:
                compute_current_response = getattr(
                    self.evaluator,
                    "_compute_current_electric_field_hessian",
                    None,
                )
                compute_response = (
                    compute_current_response
                    if callable(compute_current_response)
                    else self.evaluator.compute_electric_field_hessian
                )
                response_args = (
                    num_nodes,
                    node_types,
                    num_neigh,
                    j_list,
                    neigh_types,
                    xyz.flatten(),
                    r,
                    field,
                )
                if callable(compute_current_response):
                    compute_response(
                        *response_args,
                        self._macefield_response_graph_generation,
                    )
                else:
                    compute_response(*response_args)
                field_derivatives_computed = True

        if "polarizability" in properties:
            compute_field_derivatives(include_forces="becs" in properties)
            polarizability = -np.asarray(
                self.evaluator.electric_field_hessian, dtype=float
            ).reshape(3, 3)
            results["polarizability"] = np.array(
                (polarizability / volume / self._macefield_eps0).reshape(9),
                copy=True,
            )

        if "becs" in properties:
            compute_field_derivatives(include_forces=True)
            if force_derivative_bins:
                becs = np.array(
                    self.evaluator.electric_field_bec_bins, dtype=float, copy=True
                ).reshape(len(atoms), 3, 3)
            else:
                num_nodes, _, _, j_list, _, xyz, _, i_list = mace_inputs
                pair_derivatives = np.asarray(
                    self.evaluator.electric_field_force_derivative,
                    dtype=float,
                ).reshape(3, -1, 3)[:, : len(i_list), :]
                becs = np.zeros((len(atoms), 3, 3))
                for field_component in range(3):
                    for cartesian in range(3):
                        becs[:, field_component, cartesian] = np.bincount(
                            j_list,
                            weights=pair_derivatives[field_component, :, cartesian],
                            minlength=num_nodes,
                        ) - np.bincount(
                            i_list,
                            weights=pair_derivatives[field_component, :, cartesian],
                            minlength=num_nodes,
                        )
            results["becs"] = becs.reshape(len(atoms), 9)

        return results

    def _calculate_staged_foundation(
        self, atoms, properties, neighbor_backend, mace_inputs=None
    ):
        """Publish the staged cursor's reduced result on the ASE surface.

        Exactly the keys the direct route publishes for this family: the
        per-atom node energies, the reduced forces, the requested stress, and
        for field models the field-relative node energies, polarization and
        the field-differenced ``polarizability`` and ``becs``.
        With alchemical weights the cursor runs on the expanded graph and its
        node rows are reduced to the physical atoms as the direct route
        reduces them.
        """

        if self._mh0_staged_pipeline is None:
            raise RuntimeError("no staged foundation route is admitted")
        if self.execution_tile_mode == "tile-v4":
            if getattr(self.evaluator, "factorized_observer_enabled", False):
                raise PolicyAdmissionError(
                    "tile_mode='tile-v4' refuses execution observers."
                )
            if getattr(self.evaluator, "execution_parameter_gradients_enabled", False):
                raise PolicyAdmissionError(
                    "tile_mode='tile-v4' refuses execution parameter gradients."
                )
            return self._calculate_staged_tile_v4(atoms, properties)
        if (
            self.use_tiled_execution
            or self._debug_execution_plan == "foundation-pipeline-v3-tiled"
        ) and getattr(self.evaluator, "factorized_observer_enabled", False):
            # The tiled arm drives the native walk directly and returns
            # before the cursor arm's observer capture, so the calculator
            # refuses the combination by name rather than capturing
            # nothing.
            raise PolicyAdmissionError(
                "the staged tiled walk serves no execution observer: "
                "disable the observer or leave use_tiled_execution unset"
            )
        field_coupling = self._has_native_field_coupling()
        if field_coupling:
            electric_field = self._resolve_electric_field(atoms)
        else:
            electric_field = None
        alchemical = None
        if self.alchemical is not None:
            from .pipeline_artifacts import AlchemicalGraph

            if mace_inputs is None:
                mace_inputs = self._mace_inputs(atoms)
            alchemical = AlchemicalGraph(
                inputs=mace_inputs,
                topology=self._alchemical_topology,
                slot_weights=tuple(self.alchemical.weights),
                version=self.alchemical.version,
            )
        session = self._mh0_session_for(
            atoms,
            electric_field=electric_field,
            neighbor_backend=neighbor_backend,
            alchemical=alchemical,
        )

        def configure_launch(graph_edges):
            num_nodes = len(atoms)
            self._resolve_size_regime(num_nodes, graph_edges)
            return self._apply_kernel_launch_tuning(num_nodes, graph_edges, properties)

        reduced = session._evaluate_foundation(
            atoms,
            electric_field=electric_field,
            neighbor_backend=neighbor_backend,
            alchemical=alchemical,
            configure_launch=configure_launch,
        )
        self.neighbor_graph_backend = (
            "kokkos" if session.graph_backend == "device" else "host"
        )
        node_energies = np.asarray(reduced["node_energies"], dtype=np.float64)
        atom_forces = np.asarray(reduced["atom_forces"], dtype=np.float64).reshape(
            (-1, 3)
        )
        if alchemical is not None:
            node_energies = np.bincount(
                self._alchemical_topology.node_to_original_atom,
                weights=node_energies,
                minlength=len(atoms),
            )
            physical_forces = np.zeros((len(atoms), 3), dtype=float)
            np.add.at(
                physical_forces,
                self._alchemical_topology.node_to_original_atom,
                atom_forces,
            )
            atom_forces = physical_forces
        total_energy = float(np.sum(node_energies, dtype=np.float64))
        results = {
            "energy": total_energy,
            "free_energy": total_energy,
            "energies": node_energies,
            "forces": atom_forces,
        }
        if field_coupling:
            species = {
                int(z): index for index, z in enumerate(self.evaluator.atomic_numbers)
            }
            atomic_energies = np.asarray(self.evaluator.atomic_energies, dtype=float)
            if alchemical is not None:
                node_weights, _ = self._alchemical_topology.resolve_weights(
                    alchemical.slot_weights
                )
                virtual_types = np.asarray(
                    [
                        species[int(z)]
                        for z in self._alchemical_topology.node_atomic_numbers
                    ],
                    dtype=int,
                )
                reference_energies = np.bincount(
                    self._alchemical_topology.node_to_original_atom,
                    weights=node_weights * atomic_energies[virtual_types],
                    minlength=len(atoms),
                )
            else:
                node_types = np.asarray(
                    [species[int(z)] for z in atoms.numbers], dtype=int
                )
                reference_energies = atomic_energies[node_types]
            results["node_energy"] = node_energies - reference_energies
            if "polarization" in properties:
                results["polarization"] = np.asarray(
                    reduced["polarization"], dtype=np.float64
                ).reshape(3)
            if "polarizability" in properties or "becs" in properties:
                # The perturbed evaluations follow the unperturbed one, so
                # every key above stays the value at the applied field.
                results.update(
                    self._staged_field_differences(
                        atoms,
                        electric_field,
                        properties,
                        neighbor_backend,
                        alchemical=alchemical,
                    )
                )
            self._macefield_electric_field = np.array(electric_field, copy=True)
        if self.alchemical is not None:
            self._alchemical_evaluated_version = self.alchemical.version
        if "stress" in properties:
            stress_tensor = np.asarray(reduced["stress"], dtype=np.float64).reshape(
                (3, 3)
            )
            # The cursor divides the virial by the graph volume, which is 1.0
            # for a zero-cell molecule; the whole-module route divides by the
            # MACE effective volume. Rescale to that denominator.
            graph_volume = float(reduced["volume"])
            effective_volume = _mace_stress_volume(atoms, self.cutoff)
            stress_tensor = stress_tensor * (graph_volume / effective_volume)
            results["stress"] = full_3x3_to_voigt_6_stress(stress_tensor)
        observer = getattr(self.evaluator, "foundation_pipeline_observer", {})
        if observer:
            results["factorized_observer"] = observer
        self._refresh_diagnostics()
        return results

    def _tile_v4_inputs(self, atoms, properties):
        """Extract system coordinates, species indices, cell, PBC, and volume."""

        lut = getattr(self, "_tile_v4_species_lut", None)
        if lut is None:
            atomic_numbers = [int(z) for z in self.evaluator.atomic_numbers]
            max_z = max(atomic_numbers) if atomic_numbers else 0
            lut = np.full(max(max_z + 1, 128), -1, dtype=np.int32)
            for idx, z in enumerate(atomic_numbers):
                if 0 <= z < lut.shape[0]:
                    lut[z] = idx
            self._tile_v4_species_lut = lut
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        if numbers.size == 0:
            node_types = np.empty(0, dtype=np.int32)
        else:
            if np.any(numbers < 0) or np.any(numbers >= lut.shape[0]):
                bad = int(numbers[(numbers < 0) | (numbers >= lut.shape[0])][0])
                raise ValueError(f"Atomic number {bad} is not supported by this model.")
            node_types = lut[numbers]
            if np.any(node_types < 0):
                bad = int(numbers[node_types < 0][0])
                raise ValueError(f"Atomic number {bad} is not supported by this model.")
            node_types = np.ascontiguousarray(node_types, dtype=np.int32)
        positions = np.ascontiguousarray(atoms.positions, dtype=np.float64).reshape(-1)
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64).reshape(-1)
        pbc = np.ascontiguousarray(atoms.pbc, dtype=np.int32).reshape(-1)
        if atoms.cell.rank == 3:
            eval_volume = float(atoms.get_volume())
        elif "stress" in properties:
            eval_volume = float(_mace_stress_volume(atoms, self.cutoff))
        else:
            eval_volume = 0.0
        return positions, node_types, cell, pbc, eval_volume

    def _calculate_staged_tile_v4(self, atoms, properties):
        """Evaluate MH0 (standard MACE, MACEField, alchemical) via tile-v4."""

        alchemical_kwargs = {}
        alchemical_desc = None
        if self.alchemical is not None:
            (
                atom_virtual_offsets,
                virtual_types,
                virtual_slots,
                slot_weights,
            ) = build_alchemical_tile_descriptors(
                atoms, self.alchemical, self.evaluator.atomic_numbers
            )
            alchemical_desc = (
                atom_virtual_offsets,
                virtual_types,
                virtual_slots,
                slot_weights,
            )
            alchemical_kwargs = {
                "atom_virtual_offsets": atom_virtual_offsets,
                "virtual_types": virtual_types,
                "virtual_slots": virtual_slots,
                "slot_weights": slot_weights,
            }
            positions = np.ascontiguousarray(atoms.positions, dtype=np.float64).reshape(
                -1
            )
            cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64).reshape(-1)
            pbc = np.ascontiguousarray(atoms.pbc, dtype=np.int32).reshape(-1)
            if atoms.cell.rank == 3:
                eval_volume = float(atoms.get_volume())
            elif "stress" in properties:
                eval_volume = float(_mace_stress_volume(atoms, self.cutoff))
            else:
                eval_volume = 0.0
            if len(atoms) == 0:
                node_types = np.empty(0, dtype=np.int32)
            else:
                node_types = np.ascontiguousarray(
                    virtual_types[atom_virtual_offsets[:-1]], dtype=np.int32
                )
        else:
            positions, node_types, cell, pbc, eval_volume = self._tile_v4_inputs(
                atoms, properties
            )
        field_coupling = self._has_native_field_coupling()
        electric_field = None
        field_volume = 0.0
        compute_polarizability = False
        compute_becs = False
        if field_coupling:
            electric_field = np.ascontiguousarray(
                self._resolve_electric_field(atoms), dtype=np.float64
            ).reshape(3)
            if atoms.cell.rank == 3:
                raw_volume = float(atoms.get_volume())
                field_volume = raw_volume if raw_volume > 0.0 else 1.0
            else:
                field_volume = 1.0
            compute_polarizability = "polarizability" in properties
            compute_becs = "becs" in properties

        reduced = dict(
            symmetrix.compute_tile_v4_foundation_pipeline_evaluation(
                self.evaluator,
                positions,
                node_types,
                cell,
                pbc,
                self.execution_tile_atoms,
                eval_volume,
                self.execution_memory_budget_bytes,
                electric_field=electric_field,
                field_volume=field_volume,
                compute_polarizability=compute_polarizability,
                compute_becs=compute_becs,
                response_field_step=float(_STAGED_RESPONSE_FIELD_STEP),
                eps0=float(self._macefield_eps0),
                **alchemical_kwargs,
            )
        )
        node_energies = np.asarray(reduced["node_energies"], dtype=np.float64)
        atom_forces = np.asarray(reduced["atom_forces"], dtype=np.float64).reshape(
            (-1, 3)
        )
        total_energy = float(np.sum(node_energies, dtype=np.float64))
        results = {
            "energy": total_energy,
            "free_energy": total_energy,
            "energies": node_energies,
            "forces": atom_forces,
        }
        if field_coupling:
            atomic_energies = np.asarray(self.evaluator.atomic_energies, dtype=float)
            if alchemical_desc is not None:
                (
                    atom_virtual_offsets,
                    virtual_types,
                    virtual_slots,
                    slot_weights,
                ) = alchemical_desc
                if len(atoms) == 0:
                    reference_energies = np.empty(0, dtype=np.float64)
                else:
                    if slot_weights.size > 0:
                        safe_slots = np.maximum(virtual_slots, 0)
                        node_weights_virt = np.where(
                            virtual_slots < 0, 1.0, slot_weights[safe_slots]
                        )
                    else:
                        node_weights_virt = np.ones(
                            virtual_types.size, dtype=np.float64
                        )
                    reference_energies = np.add.reduceat(
                        node_weights_virt * atomic_energies[virtual_types],
                        atom_virtual_offsets[:-1],
                    )
            else:
                reference_energies = atomic_energies[node_types]
            results["node_energy"] = node_energies - reference_energies
            if "polarization" in properties:
                results["polarization"] = np.asarray(
                    reduced["polarization"], dtype=np.float64
                ).reshape(3)
            if compute_polarizability:
                results["polarizability"] = np.asarray(
                    reduced["polarizability"], dtype=np.float64
                ).reshape(9)
            if compute_becs:
                results["becs"] = np.asarray(reduced["becs"], dtype=np.float64).reshape(
                    (len(atoms), 9)
                )
            self._macefield_electric_field = np.array(electric_field, copy=True)
        if self.alchemical is not None:
            self._alchemical_evaluated_version = self.alchemical.version
        if "stress" in properties:
            stress_tensor = np.asarray(reduced["stress"], dtype=np.float64).reshape(
                (3, 3)
            )
            effective_volume = _mace_stress_volume(atoms, self.cutoff)
            if eval_volume > 0.0 and effective_volume > 0.0:
                stress_tensor = stress_tensor * (eval_volume / effective_volume)
            results["stress"] = full_3x3_to_voigt_6_stress(stress_tensor)
        self._refresh_diagnostics()
        return results

    def _calculate_staged_tile_v4_les(self, atoms, properties):
        """Evaluate staged MACELES via barrier-partitioned rematerialized tile-v4."""

        if getattr(self.evaluator, "factorized_observer_enabled", False):
            raise PolicyAdmissionError(
                "tile_mode='tile-v4' refuses execution observers."
            )
        if getattr(self.evaluator, "execution_parameter_gradients_enabled", False):
            raise PolicyAdmissionError(
                "tile_mode='tile-v4' refuses execution parameter gradients."
            )
        self._configure_les_electrostatics_for_atoms(atoms)
        positions, node_types, cell, pbc, eval_volume = self._tile_v4_inputs(
            atoms, properties
        )
        reduced = dict(
            symmetrix.compute_tile_v4_les_evaluation(
                self.evaluator,
                positions,
                node_types,
                cell,
                pbc,
                self.execution_tile_atoms,
                eval_volume,
                self.execution_memory_budget_bytes,
            )
        )
        node_energies = np.asarray(reduced["node_energies"], dtype=np.float64)
        atom_forces = np.asarray(reduced["atom_forces"], dtype=np.float64).reshape(
            (-1, 3)
        )
        total_energy = float(np.sum(node_energies, dtype=np.float64))
        results = {
            "energy": total_energy,
            "free_energy": total_energy,
            "energies": node_energies,
            "forces": atom_forces,
        }
        if "stress" in properties:
            stress_tensor = np.asarray(reduced["stress"], dtype=np.float64).reshape(
                (3, 3)
            )
            effective_volume = _mace_stress_volume(atoms, self.cutoff)
            if eval_volume > 0.0 and effective_volume > 0.0:
                stress_tensor = stress_tensor * (eval_volume / effective_volume)
            results["stress"] = full_3x3_to_voigt_6_stress(stress_tensor)
        self.results = results
        self._publish_les_results(atoms)
        return self.results

    def _calculate_staged_tile_v4_mh1(self, atoms, properties):
        """Evaluate staged MH1 (1L/2L/3L) via tile-v4 spatial-tile streaming."""

        if getattr(self.evaluator, "factorized_observer_enabled", False) or getattr(
            self.evaluator, "execution_parameter_gradients_enabled", False
        ):
            raise ValueError(
                "MH1 tile-v4 does not support factorized observers or "
                "parameter gradients."
            )
        positions, node_types, cell, pbc, eval_volume = self._tile_v4_inputs(
            atoms, properties
        )
        include_forces = "forces" in properties
        include_stress = "stress" in properties
        reduced = dict(
            self.evaluator._compute_mh1_tile_v4_evaluation(
                positions,
                node_types,
                cell,
                pbc,
                self.execution_tile_atoms,
                eval_volume,
                self.execution_memory_budget_bytes,
                include_forces,
                include_stress,
            )
        )
        node_energies = np.asarray(reduced["node_energies"], dtype=np.float64)
        total_energy = float(np.sum(node_energies, dtype=np.float64))
        results = {
            "energy": total_energy,
            "free_energy": total_energy,
            "energies": node_energies,
        }
        if include_forces:
            results["forces"] = np.asarray(
                reduced["atom_forces"], dtype=np.float64
            ).reshape((-1, 3))
        if include_stress:
            stress_tensor = np.asarray(reduced["stress"], dtype=np.float64).reshape(
                (3, 3)
            )
            effective_volume = _mace_stress_volume(atoms, self.cutoff)
            if eval_volume > 0.0 and effective_volume > 0.0:
                stress_tensor = stress_tensor * (eval_volume / effective_volume)
            results["stress"] = full_3x3_to_voigt_6_stress(stress_tensor)
        self._refresh_diagnostics()
        return results

    def _staged_field_differences(
        self, atoms, field, properties, neighbor_backend, alchemical=None
    ):
        """Field responses of the staged route by central field differences.

        The staged cursor returns the field adjoint only, so each response
        is taken on its first-order derivative: the route is evaluated at
        ``field +/- _STAGED_RESPONSE_FIELD_STEP`` along each axis, six
        perturbed fields on its prepared graph, and every requested property
        is differenced on those same six evaluations. ``polarizability`` is
        the difference of the reduced polarization divided by
        ``2 * step * eps0``, the whole-module identity
        ``polarizability = -hessian / volume / eps0``; ``becs`` is the
        difference of the reduced forces divided by ``2 * step``, the
        whole-module field derivative of the force. Both are flattened as
        whole-module publishes them: component and perturbed axis for
        ``polarizability``, atom, field component and cartesian direction for
        ``becs``. With alchemical weights, all six perturbed evaluations carry
        the exact same expanded topology and weights, and virtual forces are
        reduced onto physical atoms before differencing. A field change
        prepares no new graph, and the whole-module response entries are never
        called.

        Returns one entry per requested property among ``polarizability``
        and ``becs``.
        """

        session = self._mh0_session_for(
            atoms,
            electric_field=field,
            neighbor_backend=neighbor_backend,
            alchemical=alchemical,
        )
        field = np.asarray(field, dtype=np.float64).reshape(3)
        step = float(_STAGED_RESPONSE_FIELD_STEP)
        differences = {}
        if "polarizability" in properties:
            differences["polarizability"] = np.zeros((3, 3), dtype=np.float64)
        if "becs" in properties:
            differences["becs"] = np.zeros((len(atoms), 3, 3), dtype=np.float64)
        for axis in range(3):
            probes = []
            for sign in (1.0, -1.0):
                probe = field.copy()
                probe[axis] += sign * step
                probes.append(
                    session.evaluate(
                        atoms,
                        electric_field=probe,
                        neighbor_backend=neighbor_backend,
                        alchemical=alchemical,
                    )
                )
            if "polarizability" in differences:
                values = [
                    np.asarray(reduced["polarization"], dtype=np.float64).reshape(3)
                    for reduced in probes
                ]
                differences["polarizability"][:, axis] = (values[0] - values[1]) / (
                    2.0 * step * self._macefield_eps0
                )
            if "becs" in differences:
                forces = []
                for reduced in probes:
                    probe_forces = np.asarray(
                        reduced["atom_forces"], dtype=np.float64
                    ).reshape((-1, 3))
                    if alchemical is not None:
                        physical_forces = np.zeros((len(atoms), 3), dtype=np.float64)
                        np.add.at(
                            physical_forces,
                            alchemical.topology.node_to_original_atom,
                            probe_forces,
                        )
                        probe_forces = physical_forces
                    forces.append(probe_forces)
                differences["becs"][:, axis, :] = (forces[0] - forces[1]) / (2.0 * step)
        if "polarizability" in differences:
            differences["polarizability"] = differences["polarizability"].reshape(9)
        if "becs" in differences:
            differences["becs"] = differences["becs"].reshape(len(atoms), 9)
        return differences

    def _collect_mace_results(
        self,
        atoms,
        mace_inputs,
        properties=None,
        execution_graph_generation=0,
    ):
        if properties is None:
            properties = self.implemented_properties
        num_nodes, node_types, _, j_list, _, xyz, _, i_list = mace_inputs
        want_stress = "stress" in properties
        collect_prepared = getattr(self.evaluator, "_collect_prepared_results", None)
        stress_volume = (
            _mace_stress_volume(atoms, getattr(self, "cutoff", None))
            if want_stress
            else 1.0
        )
        if callable(collect_prepared) and execution_graph_generation:
            # One fence for node energies, forces and stress instead of one
            # blocking device read per property.
            node_energies, atom_forces, stress_tensor = collect_prepared(
                num_nodes,
                stress_volume,
                want_stress,
                execution_graph_generation,
            )
            node_energies = np.asarray(node_energies, dtype=np.float64)
            atom_forces = np.asarray(atom_forces, dtype=float).reshape((num_nodes, 3))
            if self.alchemical is not None:
                node_energies = np.bincount(
                    self._alchemical_topology.node_to_original_atom,
                    weights=node_energies,
                    minlength=len(atoms),
                )
                physical_forces = np.zeros((len(atoms), 3), dtype=float)
                np.add.at(
                    physical_forces,
                    self._alchemical_topology.node_to_original_atom,
                    atom_forces,
                )
                atom_forces = physical_forces
            total_energy = np.sum(node_energies, dtype=np.float64)
            results = {
                "energy": float(total_energy),
                "free_energy": float(total_energy),
                "energies": node_energies,
                "forces": atom_forces,
            }
            if self._has_native_field_coupling():
                atomic_energies = np.asarray(
                    self.evaluator.atomic_energies, dtype=float
                )
                results["node_energy"] = (
                    node_energies - atomic_energies[np.asarray(node_types, dtype=int)]
                )
            if "dipole" in properties:
                results["dipole"] = self._polar_dipole_output()
            if want_stress:
                results["stress"] = full_3x3_to_voigt_6_stress(
                    np.asarray(stress_tensor, dtype=np.float64).reshape((3, 3))
                )
            return results
        # Graph-wide observables accumulate in FP64 even when model arithmetic
        # and the evaluator's materialized outputs use FP32.
        node_energy_array = getattr(self.evaluator, "_node_energies", None)
        node_energies = np.asarray(
            node_energy_array(num_nodes)
            if callable(node_energy_array)
            else self.evaluator.node_energies,
            dtype=np.float64,
        )
        if self.alchemical is not None:
            node_energies = np.bincount(
                self._alchemical_topology.node_to_original_atom,
                weights=node_energies,
                minlength=len(atoms),
            )
        total_energy = np.sum(node_energies, dtype=np.float64)
        results = {
            "energy": float(total_energy),
            "free_energy": float(total_energy),
            "energies": node_energies,
        }
        if self._has_native_field_coupling():
            atomic_energies = np.asarray(self.evaluator.atomic_energies, dtype=float)
            results["node_energy"] = (
                node_energies - atomic_energies[np.asarray(node_types, dtype=int)]
            )

        reduce_atom_forces = getattr(self.evaluator, "_reduce_atom_forces", None)
        if callable(reduce_atom_forces):
            atom_forces = np.asarray(
                reduce_atom_forces(
                    num_nodes,
                    i_list,
                    j_list,
                    execution_graph_generation,
                ),
                dtype=float,
            ).reshape((num_nodes, 3))
        else:
            pair_forces = np.asarray(self.evaluator.node_forces, dtype=float).reshape(
                (-1, 3)
            )
            pair_forces = np.array(pair_forces[: len(i_list), :], copy=True)
            atom_forces = np.zeros((num_nodes, 3))
            for component in range(3):
                atom_forces[:, component] = np.bincount(
                    j_list,
                    weights=pair_forces[:, component],
                    minlength=num_nodes,
                ) - np.bincount(
                    i_list,
                    weights=pair_forces[:, component],
                    minlength=num_nodes,
                )
        if self.alchemical is not None:
            physical_forces = np.zeros((len(atoms), 3), dtype=float)
            np.add.at(
                physical_forces,
                self._alchemical_topology.node_to_original_atom,
                atom_forces,
            )
            atom_forces = physical_forces
        results["forces"] = atom_forces
        if "dipole" in properties:
            results["dipole"] = self._polar_dipole_output()
        if "stress" in properties:
            stress_volume = _mace_stress_volume(atoms, getattr(self, "cutoff", None))
            reduce_stress = getattr(self.evaluator, "_reduce_stress", None)
            if callable(reduce_stress):
                stress_tensor = np.asarray(
                    reduce_stress(
                        stress_volume,
                        np.empty(0, dtype=np.float64) if xyz is None else xyz,
                        execution_graph_generation,
                    ),
                    dtype=np.float64,
                ).reshape((3, 3))
            else:
                pair_forces = np.asarray(
                    self.evaluator.node_forces, dtype=np.float64
                ).reshape((-1, 3))
                pair_forces = np.array(pair_forces[: len(i_list), :], copy=True)
                stress_tensor = (-pair_forces.T @ xyz) / stress_volume
            results["stress"] = full_3x3_to_voigt_6_stress(stress_tensor)
        return results

    def _calculate_macefield_results(
        self, atoms, electric_field, properties, mace_inputs=None
    ):
        if mace_inputs is None:
            mace_inputs = self._mace_inputs(atoms)
        self._compute_macefield(atoms, electric_field, mace_inputs=mace_inputs)
        results = self._collect_mace_results(
            atoms,
            mace_inputs,
            properties,
            self._macefield_response_graph_generation,
        )
        if any(prop in properties for prop in self._macefield_response_properties):
            results.update(
                self._calculate_macefield_responses(
                    atoms,
                    electric_field,
                    properties,
                    mace_inputs,
                )
            )
        return results

    def _becs_requires_host_neighbor_graph(self, properties):
        """Report whether BEC assembly still needs host receiver/source lists.

        The device-bins reduction owns BEC accumulation natively, so only the
        legacy pair-derivative fallback (evaluators without the bins API)
        consumes host edge geometry.
        """
        if "becs" not in properties:
            return False
        bins = getattr(self.evaluator, "_compute_current_electric_field_bec_bins", None)
        prepared_response = getattr(
            self.evaluator, "_compute_prepared_factorized_field_response", None
        )
        return not (callable(bins) and callable(prepared_response))

    def _refresh_diagnostics(self):
        if self._is_mace_les:
            native_diagnostics = dict(self.evaluator.les_diagnostics)
            native_diagnostics.update(
                {
                    "workspace": dict(self.evaluator.les_charge_workspace_diagnostics),
                }
            )
            if hasattr(self, "_les_solver_diagnostics"):
                native_diagnostics.update(dict(self._les_solver_diagnostics))
            self.les_diagnostics = native_diagnostics
        else:
            self.les_diagnostics = None
        self.correction_diagnostics = self._correction_pipeline.diagnostics()

    def _configure_les_electrostatics_for_atoms(self, atoms):
        if not self._is_mace_les:
            return
        pbc = tuple(bool(flag) for flag in atoms.pbc)
        fully_periodic = all(pbc)
        fully_nonperiodic = not any(pbc)
        requested = self._les_electrostatics

        if not fully_periodic and not fully_nonperiodic:
            if requested == "pme":
                raise ValueError(
                    "les_electrostatics='pme' requires fully periodic input "
                    "(pbc=(True, True, True))."
                )
            return

        if fully_nonperiodic:
            if requested == "pme":
                raise ValueError(
                    "les_electrostatics='pme' requires fully periodic input "
                    "(pbc=(True, True, True))."
                )
            self._les_solver_diagnostics = {
                "requested_solver": requested,
                "resolved_solver": "nonperiodic",
                "solver_reason": "nonperiodic_input",
                "pme_mesh": None,
                "pme_order": self._les_pme_order,
                "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
                "estimated_atom_mode_pairs": 0,
            }
            return

        # Respect direct native test-hook overrides unless the caller changes
        # public les_electrostatics / les_pme_mesh / les_pme_order afterward.
        pm_diag = self.evaluator._les_particle_mesh_diagnostics_for_testing
        override_gen = int(pm_diag.get("testing_override_generation", 0))
        if override_gen != self._les_testing_override_generation:
            self._les_testing_override_generation = override_gen
            self._les_testing_override_active = True

        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        dl = float(self.evaluator.les_diagnostics["dl"])
        est_pairs_float = len(atoms) * _estimate_les_reciprocal_mode_count(cell, dl)
        est_pairs = (
            int(round(est_pairs_float))
            if math.isfinite(est_pairs_float)
            else _LES_AUTO_PME_ATOM_MODE_THRESHOLD
        )

        if self._les_testing_override_active:
            algo = pm_diag.get("periodic_algorithm", "explicit_sum")
            mesh_shape = pm_diag.get("mesh_shape")
            spline_order = int(pm_diag.get("spline_order", 0))
            self._les_solver_diagnostics = {
                "requested_solver": requested,
                "resolved_solver": (
                    "pme" if algo == "particle_mesh" else "explicit_sum"
                ),
                "solver_reason": "native_override",
                "pme_mesh": list(mesh_shape) if mesh_shape is not None else None,
                "pme_order": spline_order if spline_order > 0 else self._les_pme_order,
                "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
                "estimated_atom_mode_pairs": est_pairs,
            }
            return

        pm_capability = symmetrix._particle_mesh_capability()
        fft_available = bool(pm_capability.get("available", False))

        if requested == "explicit_sum":
            self.evaluator.use_explicit_les_periodic()
            self._les_solver_diagnostics = {
                "requested_solver": requested,
                "resolved_solver": "explicit_sum",
                "solver_reason": "explicit_sum_requested",
                "pme_mesh": None,
                "pme_order": self._les_pme_order,
                "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
                "estimated_atom_mode_pairs": est_pairs,
            }
            return

        if requested == "pme":
            if not fft_available:
                reason = pm_capability.get("reason", "unavailable")
                raise RuntimeError(
                    "les_electrostatics='pme' is unavailable because this build "
                    f"lacks a particle-mesh FFT provider ({reason})."
                )
            mesh = (
                self._les_pme_mesh
                if self._les_pme_mesh is not None
                else _auto_les_pme_mesh(cell, dl, self._les_pme_order)
            )
            self.evaluator.configure_les_particle_mesh(*mesh, self._les_pme_order)
            self._les_solver_diagnostics = {
                "requested_solver": requested,
                "resolved_solver": "pme",
                "solver_reason": "explicit_pme",
                "pme_mesh": list(mesh),
                "pme_order": self._les_pme_order,
                "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
                "estimated_atom_mode_pairs": est_pairs,
            }
            return

        # requested == "auto"
        if est_pairs >= _LES_AUTO_PME_ATOM_MODE_THRESHOLD:
            if fft_available:
                mesh = (
                    self._les_pme_mesh
                    if self._les_pme_mesh is not None
                    else _auto_les_pme_mesh(cell, dl, self._les_pme_order)
                )
                self.evaluator.configure_les_particle_mesh(*mesh, self._les_pme_order)
                self._les_solver_diagnostics = {
                    "requested_solver": requested,
                    "resolved_solver": "pme",
                    "solver_reason": "auto_above_threshold",
                    "pme_mesh": list(mesh),
                    "pme_order": self._les_pme_order,
                    "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
                    "estimated_atom_mode_pairs": est_pairs,
                }
                return
            self.evaluator.use_explicit_les_periodic()
            self._les_solver_diagnostics = {
                "requested_solver": requested,
                "resolved_solver": "explicit_sum",
                "solver_reason": "auto_pme_unavailable",
                "pme_mesh": None,
                "pme_order": self._les_pme_order,
                "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
                "estimated_atom_mode_pairs": est_pairs,
            }
            return

        self.evaluator.use_explicit_les_periodic()
        self._les_solver_diagnostics = {
            "requested_solver": requested,
            "resolved_solver": "explicit_sum",
            "solver_reason": "auto_below_threshold",
            "pme_mesh": None,
            "pme_order": self._les_pme_order,
            "auto_pme_atom_mode_threshold": _LES_AUTO_PME_ATOM_MODE_THRESHOLD,
            "estimated_atom_mode_pairs": est_pairs,
        }

    def _set_current_les_geometry(self, atoms):
        if not self._is_mace_les:
            return
        self._configure_les_electrostatics_for_atoms(atoms)
        self._les_geometry_setter(
            np.ascontiguousarray(atoms.positions, dtype=np.float64),
            np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
            np.ascontiguousarray(atoms.pbc, dtype=np.int32),
        )

    def _publish_les_results(self, atoms):
        if not self._is_mace_les:
            return
        les_energy = float(self.evaluator.les_energy)
        if not np.isfinite(les_energy):
            raise ValueError("native LES energy must be finite")
        self.results["les_energy"] = les_energy
        self.results["mace_les_energy"] = float(self.results["energy"])
        latent_charges = np.array(self.evaluator.latent_charges, dtype=float, copy=True)
        if latent_charges.shape != (len(atoms),):
            raise ValueError(
                "native LES latent charges must have shape "
                f"({len(atoms)},), got {latent_charges.shape}"
            )
        if not np.all(np.isfinite(latent_charges)):
            raise ValueError("native LES latent charges must be finite")
        self.results["latent_charges"] = latent_charges
        self._refresh_diagnostics()

    def evaluate_batch(self, structures, properties=("energy", "forces")):
        """Evaluate ``structures`` as one joined batch and split the results.

        Returns a ``list`` of ``dict``, one per input structure in input order.
        Each dict carries ``energy``, ``free_energy``, ``energies`` (except for
        MACE_Polar) and ``forces``; ``stress`` (ASE Voigt 6) is present only
        when requested,
        and family-specific outputs (``polarization`` / ``node_energy`` for
        ``MACEField``, ``les_energy`` / ``mace_les_energy`` / ``latent_charges``
        for ``MACELES``, and ``dipole`` for ``MACE_Polar``) are published for
        those families. Caller ``Atoms`` are never mutated and never retain
        batch state. With corrections, only requested additive fields are
        returned, with ``free_energy`` alongside ``energy``.

        Serves whole-module direct and staged routes across MH-0 ``MACE``,
        MH-1 ``MACE_Nonlinear`` (untiled staged ``mh1-bundle`` on host and
        CUDA ``sm_120``), ``MACEField``, ``MACELES``, and ``MACE_Polar``
        (joined backbone with per-segment polar delta chain, including
        per-structure charge, spin, fermi level, and electric field).
        Fixed-workspace tiled plans,
        ``polarizability`` / ``becs`` requests, and incompatible multi-graph
        configurations refuse by name.
        """
        from .batch import evaluate_batch

        return evaluate_batch(self, structures, properties)

    def calculate(
        self,
        atoms=None,
        properties=["energy"],
        system_changes=all_changes,
    ):
        """Evaluate ``atoms``; the results are published to ``results``."""

        timing = self._calculation_timing
        if timing is None:
            return self._calculate(atoms, properties, system_changes)

        start_ns = time.perf_counter_ns()
        try:
            self._calculate(atoms, properties, system_changes)
        except BaseException:
            # An unsuccessful evaluation breaks the interval between calls.
            timing.previous_end_ns = None
            raise
        timing.record(start_ns, time.perf_counter_ns())

    def _calculate(self, atoms, properties, system_changes):
        # Stateful requests can change after construction. Name the conflict
        # before the native execution profile reports a secondary R0 refusal.
        if self.alchemical is not None and (
            getattr(self.evaluator, "factorized_observer_enabled", False)
            or getattr(self.evaluator, "execution_parameter_gradients_enabled", False)
        ):
            raise ValueError(
                "Alchemical execution does not support parameter gradients or execution observers."
            )
        if self._is_mace_les and atoms is not None and not isinstance(atoms, Atoms):
            raise ValueError("MACELES evaluates one ASE Atoms structure at a time")
        Calculator.calculate(self, atoms, properties, system_changes)
        family_frontend_adapter = getattr(self, "_family_frontend_adapter", None)

        requested_properties = list(dict.fromkeys(properties))
        evaluation_properties = list(requested_properties)
        stress_properties = [*evaluation_properties, "stress"]
        if (
            self.atoms.cell.rank == 3
            and "stress" not in evaluation_properties
            and self._can_use_native_geometry(stress_properties)
        ):
            evaluation_properties.append("stress")

        if getattr(self, "_mh0_staged_pipeline", None) is not None:
            # The staged route builds its own graph inside the evaluation, on
            # the device or on the host; no input graph precedes it.
            self.results = self._calculate_staged_foundation(
                self.atoms,
                evaluation_properties,
                neighbor_graph.neighbor_backend_request(),
            )
            self._publish_correction_results(requested_properties)
            return
        if (
            getattr(self, "_is_mace_les", False)
            and getattr(self, "execution_pipeline", None) == _EXECUTION_PIPELINE_STAGED
            and getattr(self, "execution_tile_mode", "untiled") == "tile-v4"
        ):
            self.results = self._calculate_staged_tile_v4_les(
                self.atoms, evaluation_properties
            )
            self._publish_correction_results(requested_properties)
            return
        if (
            getattr(self, "_native_model_type", None) == "MACE_Nonlinear"
            and getattr(self, "execution_pipeline", None) == _EXECUTION_PIPELINE_STAGED
            and getattr(self, "execution_tile_mode", "untiled") == "tile-v4"
        ):
            self.results = self._calculate_staged_tile_v4_mh1(
                self.atoms, requested_properties
            )
            self._publish_correction_results(requested_properties)
            return
        if (
            getattr(self, "_native_model_type", None) == "MACE_Polar"
            and getattr(self, "execution_pipeline", None) == _EXECUTION_PIPELINE_STAGED
            and getattr(self, "execution_tile_mode", "untiled") == "tile-v4"
            and family_frontend_adapter is not None
        ):
            if getattr(self.evaluator, "factorized_observer_enabled", False) or getattr(
                self.evaluator, "execution_parameter_gradients_enabled", False
            ):
                raise ValueError(
                    "Polar tile-v4 does not support factorized observers or "
                    "parameter gradients."
                )
            self.results = family_frontend_adapter.evaluate_tile_v4(
                self, self.atoms, requested_properties
            )
            self._publish_correction_results(requested_properties)
            return
        mh1_session = None
        if self._mh1_pipeline_active and self.mh1_pipeline_walk == _MH1_WALK_NATIVE:
            mh1_session = self._mh1_session_for(self.atoms)
            # Launch tuning needs only the retained candidate extent.
            # state_summary() additionally downloads active receiver offsets.
            num_nodes, graph_edges = len(self.atoms), mh1_session.graph_edges
            self._resolve_size_regime(num_nodes, graph_edges)
            if self._apply_kernel_launch_tuning(
                num_nodes, graph_edges, evaluation_properties
            ):
                # A launch-policy change invalidates the native prepared
                # schedules the session's cursor already holds; rebuild it once
                # under the policy this call selected.
                mh1_session = self._mh1_session_for(self.atoms, rebuild=True)
            mace_inputs = None
        elif self._mh1_pipeline_active:
            mace_inputs = self._mh1_graph_inputs(self.atoms)
        elif family_frontend_adapter is not None:
            native_geometry = self._can_use_native_geometry(evaluation_properties)
            mace_inputs = self._mace_inputs(
                self.atoms,
                native_geometry=native_geometry,
                allow_device_neighbor_graph=True,
            )
        elif self._can_use_native_geometry(evaluation_properties):
            mace_inputs = self._mace_inputs(
                self.atoms,
                native_geometry=True,
                allow_device_neighbor_graph=(
                    not self._becs_requires_host_neighbor_graph(evaluation_properties)
                ),
            )
        else:
            mace_inputs = self._mace_inputs(self.atoms)
        if mh1_session is None:
            num_nodes, node_types, num_neigh, j_list, neigh_types, xyz, r, i_list = (
                mace_inputs
            )
            graph_edges = (
                self._neighbor_cache.num_edges
                if self._neighbor_cache is not None
                and self._neighbor_cache.device_graph_generation != 0
                else len(j_list)
            )
            # The size regime is policy data resolved per evaluated
            # configuration: the band comes from the atom and directed-edge
            # counts, and its admission is reported (WARNING when regressed)
            # before execution. The retained session applied the same two
            # policies from its own candidate extents before this point.
            self._resolve_size_regime(num_nodes, graph_edges)
            launch_policy_changed = self._apply_kernel_launch_tuning(
                num_nodes, graph_edges, evaluation_properties
            )
            if (
                self._neighbor_cache is not None
                and self._neighbor_cache.device_graph_generation != 0
                and launch_policy_changed
            ):
                # Launch-policy changes invalidate native prepared schedules.
                # The first graph supplies the edge cardinality used by the
                # tuning key; rebuild it once after applying that policy.
                self._neighbor_cache = None
                mace_inputs = self._mace_inputs(
                    self.atoms,
                    native_geometry=True,
                    allow_device_neighbor_graph=(
                        not self._becs_requires_host_neighbor_graph(
                            evaluation_properties
                        )
                    ),
                )
                (
                    num_nodes,
                    node_types,
                    num_neigh,
                    j_list,
                    neigh_types,
                    xyz,
                    r,
                    i_list,
                ) = mace_inputs
        if family_frontend_adapter is not None:
            self.results = family_frontend_adapter.evaluate(
                self, self.atoms, requested_properties, mace_inputs
            )
        elif self._has_native_field_coupling():
            electric_field = self._resolve_electric_field()
            self.results = self._calculate_macefield_results(
                self.atoms,
                electric_field,
                evaluation_properties,
                mace_inputs=mace_inputs,
            )
            self._macefield_electric_field = np.array(electric_field, copy=True)
        elif mh1_session is not None:
            self.results = self._compute_mh1_pipeline_session(
                mh1_session, evaluation_properties
            )
        elif self._mh1_pipeline_active:
            self.results = self._compute_mh1_pipeline(
                mace_inputs,
                atoms=self.atoms,
                properties=evaluation_properties,
            )
        else:
            self._set_current_les_geometry(self.atoms)
            graph_generation = self._compute_mace(mace_inputs, atoms=self.atoms)
            self.results = self._collect_mace_results(
                self.atoms,
                mace_inputs,
                evaluation_properties,
                graph_generation,
            )
            self._publish_les_results(self.atoms)
        self._publish_correction_results(requested_properties)

    def _publish_correction_results(self, requested_properties):
        """Add the configured corrections to the results and refresh diagnostics."""

        if self.alchemical is not None:
            self._alchemical_evaluated_version = self.alchemical.version
        correction_pipeline = getattr(self, "_correction_pipeline", None)
        if correction_pipeline:
            correction_properties = [
                name
                for name in requested_properties
                if name in _FIELD_ADDITIVE_PROPERTIES
            ]
            requested_additive = set(correction_properties)
            for name in _FIELD_ADDITIVE_PROPERTIES:
                if name not in requested_additive:
                    self.results.pop(name, None)
            correction_pipeline.add_results(
                self.atoms, self.results, correction_properties
            )
            if self._is_mace_les and (
                "energy" in requested_properties
                or "free_energy" in requested_properties
            ):
                corrected_energy = self.results.get(
                    "energy", self.results.get("free_energy")
                )
                if corrected_energy is not None:
                    additive = self._correction_configurations
                    if additive and isinstance(additive[0], D3Correction):
                        self.results["d3_energy"] = (
                            float(corrected_energy) - self.results["mace_les_energy"]
                        )
            self._refresh_diagnostics()


class FieldContributionCalculator(Calculator):
    """Return the exact finite-field contribution of a MACEField calculator.

    Additive properties are evaluated as ``Q(E) - Q(0)``. Electrical response
    properties are returned from the requested-field calculation because the
    zero-field reference is independent of the requested field.
    """

    implemented_properties = _FIELD_ADDITIVE_PROPERTIES + _FIELD_RESPONSE_PROPERTIES

    def __init__(self, field_calculator, **kwargs):
        if kwargs.get("alchemical") is not None or (
            isinstance(field_calculator, Symmetrix)
            and getattr(field_calculator, "alchemical", None) is not None
        ):
            raise ValueError(
                "FieldContributionCalculator does not support alchemical execution."
            )
        electric_field = kwargs.pop("electric_field", None)
        Calculator.__init__(self, **kwargs)
        if not isinstance(field_calculator, Symmetrix):
            raise TypeError("field_calculator must be a Symmetrix calculator.")
        if not field_calculator._has_native_field_coupling():
            raise ValueError("field_calculator must use a field-aware MACEField model.")
        self.field_calculator = field_calculator
        if electric_field is not None:
            self.field_calculator.electric_field = electric_field
        self.implemented_properties = list(type(self).implemented_properties)
        self._last_electric_field = None
        self._zero_field_atoms = None
        self._zero_field_results = None

    @property
    def electric_field(self):
        return self.field_calculator.electric_field

    @electric_field.setter
    def electric_field(self, value):
        self.field_calculator.electric_field = value
        self.results.clear()

    def _resolve_electric_field(self, atoms=None):
        if atoms is None:
            atoms = self.atoms
        return self.field_calculator._resolve_electric_field(atoms)

    def check_state(self, atoms, tol=1e-15):
        state = super().check_state(atoms, tol=tol)
        if not state and (
            self._last_electric_field is None
            or not equal(
                self._last_electric_field,
                self._resolve_electric_field(atoms),
                atol=tol,
            )
        ):
            state.append("info")
        return state

    @staticmethod
    def _zero_results(atoms):
        return {
            "energy": 0.0,
            "free_energy": 0.0,
            "energies": np.zeros(len(atoms)),
            "forces": np.zeros((len(atoms), 3)),
            "stress": np.zeros(6),
        }

    def _zero_reference_is_current(self, atoms):
        if self._zero_field_atoms is None or self._zero_field_results is None:
            return False
        return not compare_atoms(self._zero_field_atoms, atoms)

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        electric_field = self._resolve_electric_field(self.atoms)
        needs_response = any(prop in properties for prop in _FIELD_RESPONSE_PROPERTIES)
        needs_additive = any(prop in properties for prop in _FIELD_ADDITIVE_PROPERTIES)
        is_zero_field = np.array_equal(electric_field, np.zeros(3))
        mace_inputs = None

        if is_zero_field:
            results = self._zero_results(self.atoms)
            if needs_response:
                mace_inputs = self.field_calculator._mace_inputs(self.atoms)
                field_results = self.field_calculator._calculate_macefield_results(
                    self.atoms,
                    electric_field,
                    properties,
                    mace_inputs=mace_inputs,
                )
                for prop in _FIELD_RESPONSE_PROPERTIES:
                    if prop in field_results:
                        results[prop] = np.array(field_results[prop], copy=True)
        elif needs_additive:
            mace_inputs = self.field_calculator._mace_inputs(self.atoms)
            additive_properties = list(
                dict.fromkeys([*_FIELD_ADDITIVE_PROPERTIES, *properties])
            )
            if not self._zero_reference_is_current(self.atoms):
                self._zero_field_results = (
                    self.field_calculator._calculate_macefield_results(
                        self.atoms,
                        np.zeros(3),
                        additive_properties,
                        mace_inputs=mace_inputs,
                    )
                )
                self._zero_field_atoms = self.atoms.copy()

            field_results = self.field_calculator._calculate_macefield_results(
                self.atoms,
                electric_field,
                additive_properties,
                mace_inputs=mace_inputs,
            )
            results = {
                prop: np.asarray(field_results[prop])
                - np.asarray(self._zero_field_results[prop])
                for prop in _FIELD_ADDITIVE_PROPERTIES
            }
            results["energy"] = float(results["energy"])
            results["free_energy"] = float(results["free_energy"])
            for prop in _FIELD_RESPONSE_PROPERTIES:
                if prop in field_results:
                    results[prop] = np.array(field_results[prop], copy=True)
        else:
            mace_inputs = self.field_calculator._mace_inputs(self.atoms)
            field_results = self.field_calculator._calculate_macefield_results(
                self.atoms,
                electric_field,
                properties,
                mace_inputs=mace_inputs,
            )
            results = {
                prop: np.array(field_results[prop], copy=True)
                for prop in _FIELD_RESPONSE_PROPERTIES
                if prop in field_results
            }

        self.results = results
        self._last_electric_field = np.array(electric_field, copy=True)
        self.field_calculator.results.clear()


class FieldAwareCalculator(Calculator):
    """Add an exact MACEField contribution to an arbitrary ASE calculator."""

    def __init__(self, base_calculator, field_calculator, **kwargs):
        from .ensemble import SymmetrixEnsemble

        # The finite-field correction sees the original species only.
        members = (
            base_calculator.calculators
            if isinstance(base_calculator, SymmetrixEnsemble)
            else (base_calculator,)
        )
        field_owner = (
            field_calculator.field_calculator
            if isinstance(field_calculator, FieldContributionCalculator)
            else field_calculator
        )
        if (
            kwargs.get("alchemical") is not None
            or any(
                isinstance(member, Symmetrix)
                and getattr(member, "alchemical", None) is not None
                for member in members
            )
            or (
                isinstance(field_owner, Symmetrix)
                and getattr(field_owner, "alchemical", None) is not None
            )
        ):
            raise ValueError(
                "FieldAwareCalculator does not support alchemical execution."
            )
        electric_field = kwargs.pop("electric_field", _FIELD_NOT_SET)
        Calculator.__init__(self, **kwargs)
        self.base_calculator = base_calculator
        if isinstance(field_calculator, FieldContributionCalculator):
            self.field_contribution = field_calculator
        else:
            self.field_contribution = FieldContributionCalculator(field_calculator)
        self.field_calculator = self.field_contribution.field_calculator
        if electric_field is not _FIELD_NOT_SET:
            self.field_contribution.electric_field = electric_field

        additive = [
            prop
            for prop in _FIELD_ADDITIVE_PROPERTIES
            if prop in self.base_calculator.implemented_properties
            and prop in self.field_contribution.implemented_properties
        ]
        responses = [
            prop
            for prop in _FIELD_RESPONSE_PROPERTIES
            if prop in self.field_contribution.implemented_properties
        ]
        self.implemented_properties = additive + responses
        self._last_electric_field = None
        self._base_properties = set()

    @property
    def electric_field(self):
        return self.field_contribution.electric_field

    @electric_field.setter
    def electric_field(self, value):
        self.field_contribution.electric_field = value
        self.results.clear()

    def check_state(self, atoms, tol=1e-15):
        state = super().check_state(atoms, tol=tol)
        if not state and self._base_properties:
            base_state = self.base_calculator.check_state(atoms, tol=tol)
            base_results_missing = any(
                prop not in self.base_calculator.results
                for prop in self._base_properties
            )
            if base_state or base_results_missing:
                state.append("calculator")
        if not state and (
            self._last_electric_field is None
            or not equal(
                self._last_electric_field,
                self.field_contribution._resolve_electric_field(atoms),
                atol=tol,
            )
        ):
            state.append("info")
        return state

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        results = {}
        base_properties = set()
        base_atoms = self.atoms.copy()
        base_atoms.calc = None
        for prop in properties:
            field_value = self.field_contribution.get_property(prop, self.atoms)
            if prop in _FIELD_RESPONSE_PROPERTIES:
                results[prop] = field_value
            else:
                base_value = self.base_calculator.get_property(prop, base_atoms)
                if prop == "stress":
                    results[prop] = _to_voigt_stress(base_value) + _to_voigt_stress(
                        field_value
                    )
                else:
                    results[prop] = base_value + field_value
                base_properties.add(prop)
        self.results = results
        self._base_properties = base_properties
        self._last_electric_field = self.field_contribution._resolve_electric_field(
            self.atoms
        ).copy()
