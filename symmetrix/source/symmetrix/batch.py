"""Multi-structure batch evaluation: many structures, one joined neighbor graph.

A batch is evaluated as one joined, disconnected neighbor graph through the
calculator's prepared segment geometry, then split back into one result
dictionary per input structure. Two entry points share one strict admission:

* :meth:`Symmetrix.evaluate_batch` is the one-shot public call.
* :class:`JoinedBatchEvaluator` keeps the per-trajectory neighbor state and
  the joined graph across calls, so a molecular-dynamics loop pays for the
  neighbor lists and the joined schedule once per topology change.

Both execution routes are served. The whole-module direct route drives the
calculator's prepared segment group. The staged route runs one retained
foundation or MH1 cursor over the joined graph. On both routes only
positions are streamed once the graph is prepared: edge geometry, cutoff
classification, forces, and per-structure stress are computed on the
selected native execution space.

Every configuration the joined path does not serve refuses by name with a
``ValueError``; nothing falls back to another route.
"""

from __future__ import annotations

import hashlib
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from . import symmetrix as native
from .calculator import (
    _ATOMBATCH_SOURCE_KEY,
    _PREPARED_EXECUTION_MODES,
    _mace_stress_volume,
    _matscipy_neighbor_list,
    _neighbor_backend_request,
)
from .neighbor_graph import (
    HostNeighborGraph,
    edge_vectors,
    host_neighbor_list,
    receiver_major_neighbor_arrays,
    validate_graph_cardinality,
)

__all__ = ["JoinedBatchEvaluator", "SOURCE_KEY", "Source", "evaluate_batch"]

# The identity key atombatch 0.1.x reads from ``Atoms.info``. The literal is
# that package's compatibility contract, so it keeps the name.
SOURCE_KEY = _ATOMBATCH_SOURCE_KEY

_SUPPORTED_PROPERTIES = ("energy", "forces", "stress")

# Surfaces the whole-module segment group probes with a bare ``getattr`` in
# ``_compute_explicit_segment_group`` and the result split; the public surface
# admits by probing them the same way.
_WHOLE_MODULE_SURFACES = (
    "_prepare_factorized_batch",
    "_prepare_factorized_segment_geometry",
    "_update_factorized_segment_cells",
    "_reduce_atom_forces",
)

# The staged arm prepares the same joined graph, streams positions through the
# evaluator, and reduces on one foundation cursor.
_STAGED_EVALUATOR_SURFACES = (
    "_prepare_factorized_graph",
    *_WHOLE_MODULE_SURFACES[:3],
    "_prepare_prepared_factorized_positions",
)


class Source:
    """Identity of one trajectory, stored in ``Atoms.info[SOURCE_KEY]``.

    Copies of the ``Atoms`` (which deep-copy ``info``) share the same object,
    and it lives as long as the caller's trajectory, so the calculator can
    release per-trajectory neighbor state when it is garbage-collected.
    """

    __slots__ = ("__weakref__",)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return f"Source({id(self):#x})"


def uses_ase_neighbor_list():
    """Return whether Symmetrix fell back to ``ase.neighborlist``."""

    return _matscipy_neighbor_list is None


def _normalize_properties(properties):
    normalized = []
    for name in properties:
        if name not in _SUPPORTED_PROPERTIES:
            supported = ", ".join(repr(p) for p in _SUPPORTED_PROPERTIES)
            raise ValueError(
                f"evaluate_batch property {name!r} is not supported; supported "
                f"properties are {supported}."
            )
        if name not in normalized:
            normalized.append(name)
    if not normalized:
        supported = ", ".join(repr(p) for p in _SUPPORTED_PROPERTIES)
        raise ValueError(
            f"evaluate_batch requires at least one property; supported "
            f"properties are {supported}."
        )
    return tuple(normalized)


def _validate_structures(structures):
    for index, atoms in enumerate(structures):
        if not isinstance(atoms, Atoms):
            raise ValueError(
                f"evaluate_batch structure {index} is not an ase.Atoms (got "
                f"{type(atoms).__name__}); every structure must be an "
                f"ase.Atoms."
            )


def _admit_route(calculator) -> str:
    """Name the arm that serves this calculator, or refuse it by name."""

    evaluator = calculator.evaluator
    family = getattr(calculator, "_native_model_type", "MACE")
    pipeline = getattr(calculator, "execution_pipeline", "whole-module")
    if pipeline == "staged":
        mechanism = getattr(calculator, "staged_mechanism", None)
        if mechanism == "foundation-cursor":
            arm = "staged"
        elif mechanism == "mh1-bundle" and family == "MACE_Nonlinear":
            if (
                not getattr(calculator, "_mh1_pipeline_active", False)
                or getattr(calculator, "mh1_pipeline_walk", None) != "native"
            ):
                raise ValueError(
                    "evaluate_batch requires an admitted native staged MH1 walk"
                )
            if _neighbor_backend_request() == "kokkos":
                raise ValueError(
                    "evaluate_batch staged MH1 requires the host neighbor graph"
                )
            arm = "mh1"
        else:
            raise ValueError(
                "evaluate_batch does not serve execution_pipeline='staged' for "
                f"the {family} family with mechanism {mechanism!r}. "
                "Evaluate the structures one at a time with calculate()."
            )
    elif pipeline == "whole-module":
        arm = "whole-module"
    else:
        raise ValueError(
            "evaluate_batch does not serve execution_pipeline="
            f"{pipeline!r}; select 'whole-module' or 'staged'."
        )
    mode = getattr(evaluator, "streamed_edges_mode", None)
    if mode not in _PREPARED_EXECUTION_MODES:
        raise ValueError(
            "evaluate_batch requires a prepared direct execution mode "
            f"(streamed_edges='direct'); the evaluator reports {mode!r}. "
            "Select streamed_edges='direct' for evaluate_batch."
        )
    surfaces = {
        "whole-module": _WHOLE_MODULE_SURFACES,
        "staged": _STAGED_EVALUATOR_SURFACES,
        "mh1": (
            "_mh1_pipeline_forward_cursor",
            "_mh1_pipeline_configure_reverse",
            "_compute_mh1_pipeline_harmonics",
            "_require_mh1_pipeline_table_generation",
        ),
    }[arm]
    if calculator.alchemical is not None:
        raise ValueError(
            "evaluate_batch does not support alchemical execution: the joined "
            "graph is not built for an alchemical topology. Evaluate the "
            "structures one at a time with calculate()."
        )
    if calculator._has_native_field_coupling():
        raise ValueError(
            "evaluate_batch does not support electric-field (MACEField) models: "
            "the field term is not part of the joined graph. Evaluate the "
            "structures one at a time with calculate()."
        )
    if getattr(calculator, "_family_frontend_adapter", None) is not None:
        raise ValueError(
            "evaluate_batch does not support the MACE_Polar family: polar "
            "evaluation is one whole-model transaction per structure, and the "
            "joined graph carries one graph-level charge, spin and field "
            "channel. Evaluate the structures one at a time with calculate()."
        )
    if getattr(calculator, "_is_mace_les", False):
        raise ValueError(
            "evaluate_batch does not support MACELES: the LES energy and latent "
            "charges are published outside the joined path. Evaluate the "
            "structures one at a time with calculate()."
        )
    if getattr(calculator, "_correction_configurations", ()):
        raise ValueError(
            "evaluate_batch does not support dispersion corrections: "
            "corrections are applied outside the joined path. Evaluate the "
            "structures one at a time with calculate()."
        )
    if calculator._fixed_workspace_plan_selected() or getattr(
        calculator, "use_tiled_execution", False
    ):
        raise ValueError(
            "evaluate_batch does not support the selected fixed-workspace tiled "
            "plan: a tiled plan is not served by the joined path. Evaluate the "
            "structures one at a time with calculate()."
        )
    missing = [
        name for name in surfaces if not callable(getattr(evaluator, name, None))
    ]
    if arm == "mh1" and not callable(
        getattr(
            getattr(native, "_Mh1PipelineCursor", None), "reduce_segmented_stress", None
        )
    ):
        missing.append("reduce_segmented_stress")
    if arm != "mh1" and not hasattr(evaluator, "node_energies"):
        missing.append("node_energies")
    if arm == "whole-module" and not callable(
        getattr(evaluator, "_reduce_segmented_stress", None)
    ):
        missing.append("_reduce_segmented_stress")
    if arm == "staged":
        cursor_name = (
            "_FoundationPipelineCursorDouble"
            if getattr(calculator, "dtype", "float32") == "float64"
            else "_FoundationPipelineCursor"
        )
        if not callable(
            getattr(
                getattr(native, cursor_name, None), "reduce_segmented_results", None
            )
        ):
            missing.append("reduce_segmented_results")
    if missing:
        raise ValueError(
            "evaluate_batch requires the evaluator batch surface(s) "
            f"{', '.join(missing)}; the {family} evaluator does not provide "
            "them."
        )
    return arm


def _whole_module_cell(atoms, index):
    cell = np.asarray(atoms.cell.array, dtype=np.float64).reshape(3, 3)
    determinant = float(np.linalg.det(cell))
    if not np.isfinite(determinant) or determinant == 0.0:
        raise ValueError(
            f"structure {index} cannot enter the joined graph: its neighbor "
            "geometry is not native-geometry eligible (the whole-module "
            "segment geometry requires an invertible three-dimensional cell). "
            "Evaluate it one at a time with calculate(), or give it an "
            "invertible three-dimensional cell."
        )


def _staged_cell(atoms, index):
    """Return the 3x3 cell the joined segment geometry reads.

    The native segment geometry requires an invertible cell. A zero lattice
    vector on a non-periodic axis carries no shift. Complete the missing
    directions orthogonally so a rotated slab stays invertible.
    """

    cell = np.array(atoms.cell.array, dtype=np.float64).reshape(3, 3)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    zero = np.linalg.norm(cell, axis=1) == 0.0
    if np.any(zero & pbc):
        raise ValueError(
            f"structure {index} has a zero lattice vector on a periodic axis "
            "and cannot enter the joined graph. Give it a three-dimensional "
            "cell, or evaluate it one at a time with calculate()."
        )
    if np.any(zero):
        cell = atoms.cell.complete().array
    return cell


def _admit_structures(calculator, arm, structures, stress_requested):
    """Refuse by name every structure the joined path cannot carry."""

    if len(structures) < 2:
        raise ValueError(
            "evaluate_batch joins structures into one segment group and "
            f"requires at least two structures; got {len(structures)}. "
            "Evaluate a single structure with calculate()."
        )
    mace_atomic_numbers = calculator.evaluator.atomic_numbers
    supported = np.asarray(mace_atomic_numbers)
    for index, atoms in enumerate(structures):
        for key in ("total_charge", "total_spin", "electric_field"):
            if key in atoms.info:
                raise ValueError(
                    f"structure {index} carries {key!r} in atoms.info: the "
                    "joined graph carries one graph-level charge, spin and "
                    f"field channel and cannot carry a per-structure {key!r}. "
                    "Remove it or evaluate the structure one at a time."
                )
        if stress_requested and atoms.cell.rank != 3:
            raise ValueError(
                "stress requires a three-dimensional cell; structure "
                f"{index} has a cell of rank {atoms.cell.rank}. Evaluate it "
                "one at a time or request only energy and forces."
            )
        if arm == "whole-module":
            _whole_module_cell(atoms, index)
        else:
            _staged_cell(atoms, index)
        ase_numbers = np.asarray(atoms.get_atomic_numbers())
        unsupported_mask = ~np.isin(ase_numbers, supported)
        if unsupported_mask.any():
            unsupported = sorted(set(ase_numbers[unsupported_mask].tolist()))
            raise ValueError(
                f"Model does not support atomic numbers {unsupported}. "
                f"Supported atomic numbers are {mace_atomic_numbers}."
            )


def _segment_positions(positions, cache):
    """Express each atom in the image used by the cached edge shifts."""

    if not cache.pbc.any() or np.array_equal(positions, cache.reference_positions):
        return positions
    # Reuse measures motion modulo the lattice. Apply the same image change
    # per atom, never per edge: a pair may contribute several distinct images.
    images = np.rint((positions - cache.reference_positions) @ cache.inverse_cell)
    images[:, ~cache.pbc] = 0
    return positions - images @ cache.cell


@dataclass(frozen=True)
class _Topology:
    """One structure's receiver-major candidate edges and aligned positions."""

    receivers: np.ndarray
    sources: np.ndarray
    shifts: np.ndarray
    positions: np.ndarray
    # A joined graph is reused only while every candidate topology holds.
    identity: tuple[Any, ...]


def _joined_vectors(topologies, cells):
    return np.concatenate(
        [
            edge_vectors(t.positions, cell, t.receivers, t.sources, t.shifts)
            for t, cell in zip(topologies, cells.reshape(-1, 3, 3), strict=True)
        ]
    )


@dataclass(frozen=True)
class _JoinedHostGraph(HostNeighborGraph):
    """A disconnected candidate graph with one lattice per segment."""

    topologies: list[_Topology]
    cells: np.ndarray

    def edge_vectors(self, positions, cell):
        return _joined_vectors(self.topologies, self.cells)


class _JoinedGraph:
    """One retained joined graph and its cursor."""

    __slots__ = (
        "generation",
        "identities",
        "atom_counts",
        "edge_count",
        "atomic_numbers",
        "cells",
        "cursor",
        "carrier",
    )

    def __init__(
        self,
        *,
        generation,
        identities,
        atom_counts,
        edge_count,
        atomic_numbers,
        cells,
        cursor,
        carrier=None,
    ):
        self.generation = int(generation)
        self.identities = tuple(identities)
        self.atom_counts = tuple(atom_counts)
        self.edge_count = int(edge_count)
        self.atomic_numbers = atomic_numbers
        self.cells = np.array(cells, dtype=np.float64, copy=True)
        self.cursor = cursor
        self.carrier = carrier


class _JoinedBatch:
    """The joined evaluation shared by both public entry points."""

    def __init__(self, calculator, *, neighbor_cache_size=64):
        self.calculator = calculator
        self.neighbor_cache_size = int(neighbor_cache_size)
        # Exact-cutoff candidate topologies of structures without a source.
        self._neighbor_cache: OrderedDict[bytes, _Topology] = OrderedDict()
        self._joined_graph: _JoinedGraph | None = None
        self.joined_graph_prepare_count = 0
        numbers = [int(value) for value in calculator.evaluator.atomic_numbers]
        self._type_lookup = np.full(max(numbers) + 1, -1, dtype=np.int64)
        self._type_lookup[numbers] = np.arange(len(numbers))

    # -- structure topology ---------------------------------------------

    def _node_types(self, numbers):
        numbers = np.asarray(numbers, dtype=np.int64)
        known = (numbers >= 0) & (numbers < len(self._type_lookup))
        types = np.full(len(numbers), -1, dtype=np.int64)
        types[known] = self._type_lookup[numbers[known]]
        if np.any(types < 0):
            unsupported = sorted(set(numbers[types < 0].tolist()))
            supported = np.flatnonzero(self._type_lookup >= 0).tolist()
            raise ValueError(
                f"Model does not support atomic numbers {unsupported}. "
                f"Supported atomic numbers are {supported}."
            )
        return types

    def _topology(self, atoms) -> _Topology:
        """Return the candidate topology of one structure.

        A structure carrying a source identity keeps the calculator's
        per-trajectory neighbor cache at the joined skin, rebuilt only when
        the structure leaves that skin. A structure without one is served from
        an exact-cutoff list that is rebuilt whenever its geometry changes.
        """

        source = atoms.info.get(SOURCE_KEY)
        if source is not None:
            return self._trajectory_topology(atoms, source)
        return self._digest_topology(atoms)

    def _trajectory_topology(self, atoms, source) -> _Topology:
        calculator = self.calculator
        calculator._cached_neighbor_geometry(
            atoms,
            native_geometry=True,
            allow_device_neighbor_graph=False,
            collect_explicit_segment=False,
        )
        key = ("source", id(source))
        cache = getattr(calculator, "_trajectory_neighbor_caches", {}).get(key)
        if cache is None:
            cache = calculator._neighbor_cache
        return _Topology(
            receivers=np.asarray(cache.receivers, dtype=np.int32),
            sources=np.asarray(cache.sources, dtype=np.int32),
            shifts=np.asarray(cache.shifts, dtype=np.int32),
            positions=_segment_positions(atoms.positions, cache),
            identity=("cache", int(cache.generation)),
        )

    def _digest_topology(self, atoms) -> _Topology:
        digest = hashlib.blake2b(digest_size=16)
        for array in (atoms.positions, atoms.cell.array, atoms.pbc):
            digest.update(np.ascontiguousarray(array).tobytes())
        key = digest.digest()
        cached = self._neighbor_cache.get(key)
        if cached is not None:
            self._neighbor_cache.move_to_end(key)
            return cached
        cutoff = self.calculator.cutoff
        if not np.any(atoms.pbc) and atoms.cell.volume == 0.0:
            # A non-periodic cell only bounds the neighbor search.
            atoms = atoms.copy()
            atoms.set_cell(np.ptp(atoms.positions, axis=0) + 2.0 * cutoff + 1.0)
        receivers, sources, shifts = host_neighbor_list(atoms, cutoff)
        receivers, sources, shifts = receiver_major_neighbor_arrays(
            receivers, sources, shifts
        )
        topology = _Topology(
            receivers=np.asarray(receivers, dtype=np.int32),
            sources=np.asarray(sources, dtype=np.int32),
            shifts=np.ascontiguousarray(shifts, dtype=np.int32),
            positions=atoms.positions.copy(),
            identity=("digest", key),
        )
        if self.neighbor_cache_size > 0:
            self._neighbor_cache[key] = topology
            while len(self._neighbor_cache) > self.neighbor_cache_size:
                self._neighbor_cache.popitem(last=False)
        return topology

    # -- evaluation ------------------------------------------------------

    def evaluate_joined(self, structures, properties, arm):
        if arm in ("staged", "mh1"):
            return self._evaluate_staged(structures, properties, mh1=arm == "mh1")
        return self._evaluate_whole_module(structures, properties)

    def _tune(self, num_nodes, num_edges, properties):
        """Apply launch tuning; report whether the policy changed."""

        calculator = self.calculator
        tuning = getattr(calculator, "_apply_kernel_launch_tuning", None)
        if not callable(tuning):
            return False
        return bool(tuning(num_nodes, int(num_edges), list(properties)))

    def _results(self, node_energies, atom_forces, atom_counts, stresses=None):
        """Split the joined reductions into one result per structure."""

        atom_counts = np.asarray(atom_counts, dtype=np.int64)
        atom_offsets = np.concatenate(([0], np.cumsum(atom_counts)))
        energies = np.split(node_energies, atom_offsets[1:-1])
        forces = np.split(
            np.asarray(atom_forces, dtype=np.float64).reshape(-1, 3),
            atom_offsets[1:-1],
        )
        totals = np.bincount(
            np.repeat(np.arange(len(atom_counts)), atom_counts),
            weights=node_energies,
            minlength=len(atom_counts),
        )
        results = []
        for index, energy in enumerate(totals):
            result = {
                "energy": float(energy),
                "free_energy": float(energy),
                "energies": np.array(energies[index], copy=True),
                "forces": np.array(forces[index], copy=True),
            }
            if stresses is not None:
                result["stress"] = full_3x3_to_voigt_6_stress(stresses[index])
            results.append(result)
        return results

    def _evaluate_whole_module(self, structures, properties):
        """Join every structure into one native whole-module evaluation."""

        calculator = self.calculator
        evaluator = calculator.evaluator
        compute_stress = "stress" in properties
        segments = []
        calculator._pending_explicit_segments = segments
        for index, atoms in enumerate(structures):
            copy = atoms.copy()
            copy.info = dict(atoms.info)
            if copy.info.get(SOURCE_KEY) is None:
                # A one-call identity: its neighbor state is released with it.
                copy.info[SOURCE_KEY] = Source()
            calculator._mace_inputs(
                copy, native_geometry=True, allow_device_neighbor_graph=False
            )
            if len(segments) != index + 1:
                raise ValueError(
                    "evaluate_batch joined evaluation did not prepare a segment "
                    "group for every structure; the joined segment-group path was "
                    "not taken."
                )
            # Snapshot before the next frame can update the same source cache.
            segment = segments[-1]
            segment.positions = _segment_positions(
                segment.positions, calculator._neighbor_cache
            )
        atom_counts = np.array(
            [len(segment.positions) for segment in segments], dtype=np.int64
        )
        edge_counts = np.array(
            [len(segment.receivers) for segment in segments], dtype=np.int64
        )
        edge_offsets = np.concatenate(([0], np.cumsum(edge_counts)))
        num_nodes = int(atom_counts.sum())
        node_types = np.ascontiguousarray(
            np.concatenate([segment.node_types for segment in segments]), dtype=np.int32
        )
        i_list = np.concatenate(
            [
                segment.receivers + offset
                for segment, offset in zip(
                    segments, np.concatenate(([0], np.cumsum(atom_counts)))
                )
            ]
        ).astype(np.int32)
        j_list = np.concatenate(
            [
                segment.sources + offset
                for segment, offset in zip(
                    segments, np.concatenate(([0], np.cumsum(atom_counts)))
                )
            ]
        ).astype(np.int32)
        self._tune(num_nodes, int(edge_offsets[-1]), properties)
        num_neigh = np.bincount(i_list, minlength=num_nodes).astype(np.int32)
        xyz = np.zeros((int(edge_offsets[-1]), 3), dtype=float)
        distances = np.full(
            int(edge_offsets[-1]), float(calculator.cutoff), dtype=float
        )
        # The calculator can retain a superset of previously prepared edges.
        # These reductions use the current segment offsets, and a PBC change
        # can make previously valid images illegal even inside the cutoff.
        previous = calculator._explicit_segment_group_cache
        if previous is not None and previous.segment_generations != [
            segment.cache_generation for segment in segments
        ]:
            calculator._explicit_segment_group_cache = None
        generation = calculator._compute_mace(
            (
                num_nodes,
                node_types,
                num_neigh,
                j_list,
                np.ascontiguousarray(node_types[j_list], dtype=np.int32),
                xyz,
                distances,
                i_list,
            ),
            atoms=None,
        )
        group_cache = getattr(calculator, "_explicit_segment_group_cache", None)
        if group_cache is None or int(group_cache.generation) != int(generation):
            raise ValueError(
                "evaluate_batch joined evaluation did not prepare a segment "
                "group; the joined segment-group path was not taken."
            )
        node_energy_array = getattr(evaluator, "_node_energies", None)
        node_energies = np.asarray(
            node_energy_array(num_nodes)
            if callable(node_energy_array)
            else evaluator.node_energies,
            dtype=np.float64,
        )[:num_nodes]
        forces = np.asarray(
            evaluator._reduce_atom_forces(num_nodes, i_list, j_list, generation),
            dtype=np.float64,
        ).reshape(num_nodes, 3)
        stresses = None
        if compute_stress:
            # The native reduction divides every segment's virial by its own
            # stress volume, matching the ASE calculator.
            volumes = np.array(
                [_mace_stress_volume(atoms, calculator.cutoff) for atoms in structures]
            )
            stresses = np.asarray(
                evaluator._reduce_segmented_stress(volumes, edge_offsets, xyz),
                dtype=np.float64,
            ).reshape(len(structures), 3, 3)
        return self._results(node_energies, forces.reshape(-1), atom_counts, stresses)

    def _prepare_mh1(self, numbers, positions, graph):
        from . import pipeline_artifacts as artifacts

        calc = self.calculator
        model = calc._mh1_pipeline_model_data
        handle = artifacts.EvaluatorHandle(evaluator=calc.evaluator)
        # Each segment already aligns positions to its cached images. The
        # cursor must therefore use Cartesian deltas without a second wrap.
        atoms = Atoms(numbers=numbers, positions=positions.reshape(-1, 3))
        prepared = artifacts.prepare_graph(
            handle,
            model,
            artifacts.resolve_route(model),
            atoms,
            host_neighbor_graph=graph,
        )
        cursor, carrier = artifacts.make_mh1_cursor(
            handle,
            model,
            prepared,
            precision=calc._kernel_launch_dtype,
            packet_extents=calc._mh1_pipeline_packet_extents,
            node_state_policy=calc.execution_mh1_node_state_policy,
            tile_mode=calc.execution_mh1_tile_mode,
            tile_rows=calc.execution_mh1_tile_rows,
            l0_route=calc.execution_mh1_l0_route,
            preparation=calc._mh1_pipeline_preparation,
            l0_store=calc._mh1_l0_store,
        )
        calc._mh1_l0_store = carrier.l0_store
        return cursor, carrier

    def _evaluate_staged(self, structures, properties, *, mh1):
        """Join every structure into one staged evaluation.

        The joined candidate topology is prepared once as a native segment
        graph. While every segment keeps its candidate topology, each later
        call streams positions (and cells when they changed), resets the
        retained cursor, and reduces per-structure forces and stress on the
        execution space.
        """

        calculator = self.calculator
        evaluator = calculator.evaluator
        compute_stress = "stress" in properties
        topologies = [self._topology(atoms) for atoms in structures]
        atom_counts = np.array([len(atoms) for atoms in structures], dtype=np.int64)
        atom_offsets = np.concatenate(([0], np.cumsum(atom_counts)))
        num_nodes = int(atom_offsets[-1])
        edge_counts = np.array(
            [len(topology.receivers) for topology in topologies], dtype=np.int64
        )
        edge_offsets = np.concatenate(([0], np.cumsum(edge_counts)))
        num_edges = int(edge_offsets[-1])
        validate_graph_cardinality(num_nodes, num_edges)
        positions = np.ascontiguousarray(
            np.concatenate([topology.positions for topology in topologies]),
            dtype=np.float64,
        ).reshape(-1)
        cells = np.ascontiguousarray(
            np.concatenate(
                [
                    _staged_cell(atoms, index).reshape(-1)
                    for index, atoms in enumerate(structures)
                ]
            ),
            dtype=np.float64,
        )
        identities = tuple(topology.identity for topology in topologies)
        atomic_numbers = np.concatenate([atoms.numbers for atoms in structures])
        calculator._resolve_size_regime(num_nodes, num_edges)
        tuning_changed = self._tune(num_nodes, num_edges, properties)
        retained = self._joined_graph
        if mh1:
            calculator.neighbor_graph_backend = "host"
            generation = calculator._mh1_pipeline_generation
            evaluator._require_mh1_pipeline_table_generation(generation)
        else:
            generation = int(getattr(evaluator, "factorized_graph_generation", -1))
        # Foundation graphs belong to the evaluator and can be replaced by
        # calculate(). An MH1 cursor owns its graph and shares the bundle.
        reuse = (
            retained is not None
            and not tuning_changed
            and retained.identities == identities
            and retained.atom_counts == tuple(atom_counts)
            and retained.edge_count == num_edges
            and np.array_equal(retained.atomic_numbers, atomic_numbers)
            and (retained.carrier is not None) == mh1
            and generation == retained.generation
        )
        carrier = None
        if retained is not None and reuse:
            cursor, carrier = retained.cursor, retained.carrier
            changed = not np.array_equal(retained.cells, cells)
            if mh1:
                cursor.reset()
                cursor.update_geometry(
                    positions,
                    reference_positions=positions if changed else None,
                    reference_xyz=_joined_vectors(topologies, cells).reshape(-1)
                    if changed
                    else None,
                )
            else:
                if changed:
                    evaluator._update_factorized_segment_cells(generation, cells)
                evaluator._prepare_prepared_factorized_positions(positions)
                cursor.reset()
            retained.cells = cells
        else:
            # Drop the stale cursor before its graph is replaced.
            self._joined_graph = None
            sources = np.concatenate(
                [
                    topology.sources + offset
                    for topology, offset in zip(topologies, atom_offsets[:-1])
                ]
            ).astype(np.int32)
            i_list = np.concatenate(
                [
                    topology.receivers + offset
                    for topology, offset in zip(topologies, atom_offsets[:-1])
                ]
            ).astype(np.int32)
            num_neigh = np.bincount(i_list, minlength=num_nodes).astype(np.int32)
            shifts = np.ascontiguousarray(
                np.concatenate([t.shifts for t in topologies]), dtype=np.int32
            )
            if mh1:
                cursor, carrier = self._prepare_mh1(
                    atomic_numbers,
                    positions,
                    _JoinedHostGraph(
                        i_list, sources, shifts, num_neigh, topologies, cells
                    ),
                )
            else:
                node_types = self._node_types(atomic_numbers).astype(np.int32)
                generation = int(
                    evaluator._prepare_factorized_graph(
                        num_nodes,
                        node_types,
                        num_neigh,
                        np.ascontiguousarray(sources, dtype=np.int32),
                        np.ascontiguousarray(node_types[sources], dtype=np.int32),
                    )
                )
                evaluator._prepare_factorized_batch(
                    generation, np.ascontiguousarray(edge_offsets, dtype=np.int64)
                )
                evaluator._prepare_factorized_segment_geometry(
                    generation,
                    positions,
                    shifts.reshape(-1),
                    cells,
                )
                evaluator._prepare_prepared_factorized_positions(positions)
                cursor = native._make_foundation_pipeline_cursor(
                    evaluator, np.empty(0), np.empty(0), None
                )
            self._joined_graph = _JoinedGraph(
                generation=generation,
                identities=identities,
                atom_counts=atom_counts,
                edge_count=num_edges,
                atomic_numbers=atomic_numbers,
                cells=cells,
                cursor=cursor,
                carrier=carrier,
            )
            self.joined_graph_prepare_count += 1
        volumes = None
        if compute_stress:
            volumes = np.array(
                [_mace_stress_volume(atoms, calculator.cutoff) for atoms in structures]
            )
        if mh1:
            if carrier.workspace.tile_mode == "tiled":
                carrier.workspace.begin_walk(num_nodes)
            cursor.run_until("finished")
            carrier.record_session_walk(
                dict(cursor.report()), dict(cursor.reverse_report())
            )
            stresses = None
            if compute_stress:
                stresses = np.asarray(
                    cursor.reduce_segmented_stress(atom_offsets, volumes)
                ).reshape(-1, 3, 3)
            return self._results(
                np.asarray(cursor._state_field("node_energies"), dtype=np.float64),
                cursor._state_field("node_forces"),
                atom_counts,
                stresses,
            )
        cursor.run_all()
        reduced = cursor.reduce_segmented_results(atom_offsets, volumes)
        return self._results(
            np.asarray(reduced["node_energies"], dtype=np.float64),
            np.asarray(reduced["atom_forces"], dtype=np.float64),
            atom_counts,
            (
                np.asarray(reduced["stresses"], dtype=np.float64).reshape(-1, 3, 3)
                if compute_stress
                else None
            ),
        )


class JoinedBatchEvaluator(_JoinedBatch):
    """Evaluate many structures with one Symmetrix calculator in joined calls.

    ``evaluate`` returns one result dictionary per structure with ``energy``,
    ``free_energy``, ``energies``, and ``forces``, plus ``stress`` (ASE Voigt
    order, normalized by the calculator's own stress volume) when requested.

    A structure carrying ``Atoms.info[SOURCE_KEY]`` (a :class:`Source`) keeps
    one neighbor cache per trajectory, so the joined candidate topology is
    rebuilt only when that structure leaves the joined skin
    (``joined_neighbor_skin``, at least 1 angstrom by default). A structure
    without a source key is served from an exact-cutoff neighbor list that is
    rebuilt whenever its geometry changes.

    ``native_atoms`` routes structures at or above that atom count to the
    calculator's own single-structure path, where joining gains nothing;
    ``None`` (the default) joins every structure. At least two structures
    must remain in the joined set.

    Scheduling many calculators (one per trajectory of large structures) is a
    caller concern: the evaluator owns one calculator and its per-trajectory
    neighbor state.
    """

    def __init__(
        self,
        calculator,
        *,
        native_atoms=None,
        neighbor_cache_size=64,
    ):
        super().__init__(calculator, neighbor_cache_size=neighbor_cache_size)
        self.native_atoms = None if native_atoms is None else int(native_atoms)
        if uses_ase_neighbor_list():
            warnings.warn(
                "Symmetrix is using ASE's Python neighbor list because matscipy "
                "is not installed. Batched evaluation pays that Python list "
                "for every rebuilt topology, which then dominates the run time, "
                "and FP32 results can differ in rounding from the Symmetrix "
                "calculator. Install matscipy (pip install matscipy).",
                stacklevel=3,
            )

    def evaluate(self, structures, properties=("energy", "forces")):
        properties = _normalize_properties(properties)
        structures = list(structures)
        if not structures:
            return []
        _validate_structures(structures)
        arm = _admit_route(self.calculator)
        results: list[dict[str, Any] | None] = [None] * len(structures)
        large = [
            index
            for index, atoms in enumerate(structures)
            if self.native_atoms is not None and len(atoms) >= self.native_atoms
        ]
        joined = [index for index in range(len(structures)) if index not in set(large)]
        if joined:
            _admit_structures(
                self.calculator,
                arm,
                [structures[index] for index in joined],
                "stress" in properties,
            )
        for index in large:
            results[index] = self._single(structures[index], properties)
        if joined:
            for index, result in zip(
                joined,
                self.evaluate_joined(
                    [structures[index] for index in joined], properties, arm
                ),
            ):
                results[index] = result
        return results

    def _single(self, atoms, properties):
        """Evaluate one structure on the calculator's own single-structure path."""

        calculator = self.calculator
        calculator.calculate(atoms.copy(), list(properties), all_changes)
        keys = ("energy", "free_energy", "energies", "forces") + (
            ("stress",) if "stress" in properties else ()
        )
        return {
            key: float(calculator.results[key])
            if key in ("energy", "free_energy")
            else np.array(calculator.results[key], copy=True)
            for key in keys
        }


def evaluate_batch(calculator, structures, properties=("energy", "forces")):
    """Evaluate ``structures`` as one joined batch and split the results.

    Returns a ``list`` of ``dict``, one per input structure in input order.
    Each dict carries ``energy`` (FP64 sum of that structure's node energies),
    ``free_energy`` (the same float), ``energies`` (per-atom, ``(n,)``) and
    ``forces`` (``(n, 3)``); ``stress`` (ASE Voigt 6) is present only when
    requested. Caller ``Atoms`` are never mutated and never retain batch state.
    """
    properties = _normalize_properties(properties)
    structures = list(structures)
    if not structures:
        return []
    _validate_structures(structures)
    arm = _admit_route(calculator)
    _admit_structures(calculator, arm, structures, "stress" in properties)
    return _JoinedBatch(calculator).evaluate_joined(structures, properties, arm)
