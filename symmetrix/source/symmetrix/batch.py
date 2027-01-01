"""Multi-structure batch evaluation: many structures, one joined neighbor graph.

A batch is evaluated as one joined, disconnected neighbor graph through the
calculator's prepared segment geometry, then split back into one result
dictionary per input structure. Two entry points share one strict admission:

* :meth:`Symmetrix.evaluate_batch` is the one-shot public call.
* :class:`JoinedBatchEvaluator` keeps the per-trajectory neighbor state and
  the joined graph across calls, so a molecular-dynamics loop pays for the
  neighbor lists and the joined schedule once per topology change.

Both execution routes are served across standard MH-0 (``MACE``), MH-1
(``MACE_Nonlinear``), ``MACEField``, ``MACELES``, and ``MACE_Polar``:

* Whole-module direct drives the calculator's prepared segment geometry.
* Staged execution runs one retained foundation cursor (``MACE`` and
  ``MACEField``), one retained MH-1 cursor (``MACE_Nonlinear``), the
  in-evaluator staged MH-0 bundle (``MACELES``), or the joined staged MH-1
  backbone inside ``MACE_Polar``.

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

from . import symmetrix as native
from .calculator import (
    _ATOMBATCH_SOURCE_KEY,
    _FIELD_ADDITIVE_PROPERTIES,
    _PREPARED_EXECUTION_MODES,
    _mace_stress_volume,
    _matscipy_neighbor_list,
    _neighbor_backend_request,
)
from .mace_alchemical import (
    AlchemicalConfig,
    AlchemicalTopology,
    ElementMixture,
    expand_alchemical_topology,
    resolve_alchemical_config,
)
from .neighbor_graph import (
    HostNeighborGraph,
    NeighborTopologyReference,
    STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS,
    edge_vectors,
    FixedCellReuseLimit,
    fixed_cell_reuse_holds,
    _component_bounds,
    host_neighbor_list,
    minimum_image_displacements,
    neighbor_topology_reuse,
    use_device_neighbor_graph,
    receiver_major_neighbor_arrays,
    validate_graph_cardinality,
)

__all__ = ["JoinedBatchEvaluator", "SOURCE_KEY", "Source", "evaluate_batch"]

# The identity key atombatch 0.1.x reads from ``Atoms.info``. The literal is
# that package's compatibility contract, so it keeps the name.
SOURCE_KEY = _ATOMBATCH_SOURCE_KEY

_CORE_PROPERTIES = ("energy", "forces", "stress")
_SUPPORTED_PROPERTIES = (
    "energy",
    "forces",
    "stress",
    "polarization",
    "dipole",
    "latent_charges",
)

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

_SEGMENT_PREPARED_SURFACES = (
    "_prepare_factorized_graph",
    "_prepare_factorized_batch",
    "_prepare_factorized_segment_geometry",
    "_update_factorized_segment_cells",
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


def _voigt6_batch(stresses_3x3: np.ndarray) -> np.ndarray:
    """Convert shape ``(B, 3, 3)`` stress tensors to ASE Voigt-6 ``(B, 6)``."""

    s = np.asarray(stresses_3x3, dtype=np.float64).reshape(-1, 3, 3)
    out = np.empty((len(s), 6), dtype=np.float64)
    out[:, 0] = s[:, 0, 0]
    out[:, 1] = s[:, 1, 1]
    out[:, 2] = s[:, 2, 2]
    out[:, 3] = 0.5 * (s[:, 1, 2] + s[:, 2, 1])
    out[:, 4] = 0.5 * (s[:, 0, 2] + s[:, 2, 0])
    out[:, 5] = 0.5 * (s[:, 0, 1] + s[:, 1, 0])
    return out


def _normalize_properties(properties, calculator=None):
    normalized = []
    for name in properties:
        if name in ("polarizability", "becs"):
            raise ValueError(
                f"evaluate_batch does not support second-order field response "
                f"property {name!r}: evaluate one structure at a time with "
                "calculate()."
            )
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
    if calculator is not None:
        is_field = bool(calculator._has_native_field_coupling())
        is_polar = getattr(calculator, "_family_frontend_adapter", None) is not None
        is_les = bool(getattr(calculator, "_is_mace_les", False))
        if "polarization" in normalized and not is_field:
            raise ValueError(
                "evaluate_batch property 'polarization' is supported only for "
                "MACEField models."
            )
        if "dipole" in normalized and not is_polar:
            raise ValueError(
                "evaluate_batch property 'dipole' is supported only for "
                "MACE_Polar models."
            )
        if "latent_charges" in normalized and not is_les:
            raise ValueError(
                "evaluate_batch property 'latent_charges' is supported only for "
                "MACELES models."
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
    if pipeline not in ("whole-module", "staged"):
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
    if calculator.alchemical is not None:
        if (
            family != "MACE"
            or not isinstance(calculator.alchemical, (AlchemicalConfig, ElementMixture))
            or calculator._has_native_field_coupling()
            or getattr(calculator, "_model_single_layer_readout", False)
            or getattr(calculator, "_is_mace_les", False)
            or getattr(calculator, "_family_frontend_adapter", None) is not None
        ):
            raise ValueError(
                f"evaluate_batch alchemical execution requires standard two-layer MACE "
                f"with ElementMixture or AlchemicalConfig (received {family})."
            )
        if getattr(evaluator, "factorized_observer_enabled", False) or getattr(
            evaluator, "execution_parameter_gradients_enabled", False
        ):
            raise ValueError(
                "Batch alchemical execution does not support observers or parameter gradients."
            )
    if calculator._fixed_workspace_plan_selected() or getattr(
        calculator, "use_tiled_execution", False
    ):
        raise ValueError(
            "evaluate_batch does not support the selected fixed-workspace tiled "
            "plan: a tiled plan is not served by the joined path. Evaluate the "
            "structures one at a time with calculate()."
        )
    if getattr(calculator, "execution_tile_mode", None) == "tile-v4":
        raise ValueError(
            "evaluate_batch does not support tile_mode='tile-v4': "
            "tile-v4 spatial-tile streaming is not served by the joined path. "
            "Evaluate the structures one at a time with calculate()."
        )

    is_polar = getattr(calculator, "_family_frontend_adapter", None) is not None
    is_les = bool(getattr(calculator, "_is_mace_les", False))
    is_field = bool(calculator._has_native_field_coupling())
    mechanism = getattr(calculator, "staged_mechanism", None)

    if is_polar:
        if pipeline == "staged" and mechanism != "mh1-bundle":
            raise ValueError(
                "evaluate_batch does not serve execution_pipeline='staged' for "
                f"the MACE_Polar family with mechanism {mechanism!r}. "
                "Evaluate the structures one at a time with calculate()."
            )
        if not getattr(evaluator, "polar_delta_ready", False):
            raise ValueError(
                "evaluate_batch requires a MACE_Polar evaluator with configured "
                "polar deltas (polar_delta_ready=True). Evaluate the structures "
                "one at a time with calculate()."
            )
        surfaces = (*_SEGMENT_PREPARED_SURFACES, "_evaluate_polar_prepared_batch")
        missing = [
            name for name in surfaces if not callable(getattr(evaluator, name, None))
        ]
        if missing:
            raise ValueError(
                "evaluate_batch requires the MACE_Polar batch surface(s) "
                f"{', '.join(missing)}; the {family} evaluator does not provide "
                "them."
            )
        return "polar"

    if is_les:
        if pipeline == "staged" and mechanism != "foundation-in-evaluator":
            raise ValueError(
                "evaluate_batch does not serve execution_pipeline='staged' for "
                f"MACELES with mechanism {mechanism!r}: staged MACELES requires "
                "the 'foundation-in-evaluator' mechanism. Evaluate the "
                "structures one at a time with calculate()."
            )
        arm = "les-staged" if pipeline == "staged" else "les-whole-module"
        surfaces = (
            *_SEGMENT_PREPARED_SURFACES,
            "_compute_prepared_factorized_positions",
            "_reduce_atom_forces",
            "_set_les_segmented_geometry",
            "_reduce_foundation_segmented_stress"
            if arm == "les-staged"
            else "_reduce_segmented_stress",
        )
        missing = [
            name for name in surfaces if not callable(getattr(evaluator, name, None))
        ]
        for attr in ("node_energies", "latent_charges", "les_segmented_energies"):
            if not hasattr(evaluator, attr):
                missing.append(attr)
        if missing:
            raise ValueError(
                "evaluate_batch requires the MACELES batch surface(s) "
                f"{', '.join(missing)}; the {family} evaluator does not provide "
                "them."
            )
        return arm

    if is_field:
        if pipeline == "staged":
            if mechanism != "foundation-cursor":
                raise ValueError(
                    "evaluate_batch does not serve execution_pipeline='staged' "
                    f"for MACEField with mechanism {mechanism!r}. Evaluate the "
                    "structures one at a time with calculate()."
                )
            arm = "staged-field"
            surfaces = _STAGED_EVALUATOR_SURFACES
        else:
            arm = "whole-module-field"
            surfaces = (
                *_SEGMENT_PREPARED_SURFACES,
                "_compute_prepared_factorized_positions_field",
                "_reduce_atom_forces",
                "_reduce_segmented_stress",
            )
        missing = [
            name for name in surfaces if not callable(getattr(evaluator, name, None))
        ]
        if not hasattr(evaluator, "node_energies"):
            missing.append("node_energies")
        if arm == "whole-module-field" and not hasattr(evaluator, "electric_field_adj"):
            missing.append("electric_field_adj")
        if arm == "staged-field":
            cursor_name = (
                "_FoundationPipelineCursorDouble"
                if getattr(calculator, "dtype", "float32") == "float64"
                else "_FoundationPipelineCursor"
            )
            if not callable(
                getattr(
                    getattr(native, cursor_name, None),
                    "reduce_segmented_results",
                    None,
                )
            ):
                missing.append("reduce_segmented_results")
        if missing:
            raise ValueError(
                "evaluate_batch requires the MACEField batch surface(s) "
                f"{', '.join(missing)}; the {family} evaluator does not provide "
                "them."
            )
        return arm

    if pipeline == "staged":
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
    else:
        arm = "whole-module"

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
        surfaces = (*surfaces, "_set_alchemical_weights")
        if arm == "whole-module":
            surfaces += (
                "_prepare_factorized_graph",
                "_compute_prepared_factorized_positions",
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


def _add_corrections(calculator, structures, results, properties):
    """Add the calculator's corrections, such as D3, to joined results.

    The joined path evaluates the model only. Each structure's corrections
    are added as calculate() adds them to a single evaluation. Additive
    fields that were not requested would lack them and are dropped.
    """

    pipeline = getattr(calculator, "_correction_pipeline", None)
    if not pipeline:
        return results
    additive = [name for name in properties if name in _FIELD_ADDITIVE_PROPERTIES]
    kept = set(additive)
    if kept & {"energy", "free_energy"}:
        kept |= {"energy", "free_energy"}
    for result in results:
        for name in _FIELD_ADDITIVE_PROPERTIES:
            if name not in kept:
                result.pop(name, None)
    pipeline.add_batch_results(structures, results, additive)
    return results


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
    return cell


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


def _check_alchemical_structures(calculator, structures):
    if (
        isinstance(calculator.alchemical, AlchemicalConfig)
        and len({len(atoms) for atoms in structures}) > 1
    ):
        raise ValueError(
            "AlchemicalConfig uses shared site indices and requires equal atom counts. "
            "Use ElementMixture for variable-size batches."
        )
    for index, atoms in enumerate(structures):
        if "head" in atoms.info and atoms.info["head"] != calculator.head:
            raise ValueError(
                f"structure {index} requests a different head. An alchemical batch "
                f"requires one calculator head ({calculator.head!r})."
            )


def _admit_structures(
    calculator, arm, structures, properties, *, type_lookup=None, allow_single=False
):
    """Refuse by name every structure the joined path cannot carry."""

    stress_requested = "stress" in properties
    polarization_requested = "polarization" in properties
    if len(structures) < 2 and not allow_single:
        raise ValueError(
            "evaluate_batch joins structures into one segment group and "
            f"requires at least two structures; got {len(structures)}. "
            "Evaluate a single structure with calculate()."
        )
    mace_atomic_numbers = calculator.evaluator.atomic_numbers
    if type_lookup is None:
        numbers_list = [int(v) for v in mace_atomic_numbers]
        type_lookup = np.full(max(numbers_list) + 1, -1, dtype=np.int64)
        type_lookup[numbers_list] = np.arange(len(numbers_list))
    lookup_len = len(type_lookup)
    polar_adapter = getattr(calculator, "_family_frontend_adapter", None)
    whole_cells = calculator.alchemical is None and arm in (
        "whole-module",
        "whole-module-field",
        "les-whole-module",
    )
    is_les = arm in ("les-staged", "les-whole-module")
    for index, atoms in enumerate(structures):
        info = atoms.info
        if arm == "polar":
            if len(atoms) == 0:
                raise ValueError(
                    f"structure {index} is empty; MACE_Polar batched evaluation "
                    "requires non-empty structures."
                )
            polar_adapter.resolve_graph_inputs(calculator, atoms)
        elif info:
            for key in ("total_charge", "total_spin", "electric_field"):
                if key in info:
                    raise ValueError(
                        f"structure {index} carries {key!r} in atoms.info: the "
                        "joined graph carries one graph-level charge, spin and "
                        f"field channel and cannot carry a per-structure {key!r}. "
                        "Remove it or evaluate the structure one at a time."
                    )
        if is_les:
            pbc = atoms.pbc
            if bool(pbc.any()) != bool(pbc.all()):
                raise ValueError(
                    f"structure {index} has mixed-axis PBC ({pbc.tolist()}): "
                    "MACELES requires PBC to be all True or all False for "
                    "every structure."
                )
        if stress_requested and atoms.cell.rank != 3:
            raise ValueError(
                "stress requires a three-dimensional cell; structure "
                f"{index} has a cell of rank {atoms.cell.rank}. Evaluate it "
                "one at a time or request only energy and forces."
            )
        if polarization_requested and arm == "whole-module-field":
            if atoms.cell.rank != 3 or not (atoms.get_volume() > 0.0):
                raise ValueError(
                    "polarization on whole-module MACEField requires a "
                    f"three-dimensional cell; structure {index} has cell rank "
                    f"{atoms.cell.rank}."
                )
        if whole_cells:
            _whole_module_cell(atoms, index)
        else:
            cell = atoms.cell.array
            if not (cell.any(axis=1)).all():
                _staged_cell(atoms, index)
        ase_numbers = atoms.numbers
        if len(ase_numbers):
            in_bounds = (ase_numbers >= 0) & (ase_numbers < lookup_len)
            if not in_bounds.all() or (type_lookup[ase_numbers] < 0).any():
                supported = np.asarray(mace_atomic_numbers)
                unsupported = sorted(
                    set(ase_numbers[~np.isin(ase_numbers, supported)].tolist())
                )
                raise ValueError(
                    f"Model does not support atomic numbers {unsupported}. "
                    f"Supported atomic numbers are {mace_atomic_numbers}."
                )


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


@dataclass
class _AlchemicalSegments:
    """Immutable copy layout for one sequence of physical candidate graphs."""

    copies: tuple[AlchemicalTopology, ...]
    physical_offsets: np.ndarray
    physical_indices: np.ndarray
    weight_identity: tuple | None = None

    @classmethod
    def expand(cls, calculator, structures, topologies):
        copies = tuple(
            expand_alchemical_topology(
                atomic_numbers=atoms.numbers,
                receivers=t.receivers,
                sources=t.sources,
                shifts=t.shifts,
                config=resolve_alchemical_config(
                    calculator.alchemical,
                    atoms.numbers,
                    calculator.evaluator.atomic_numbers,
                ),
            )
            for atoms, t in zip(structures, topologies, strict=True)
        )
        offsets = np.cumsum([0, *map(len, structures)], dtype=np.int64)
        indices = np.concatenate(
            [
                copy.node_to_original_atom + offset
                for copy, offset in zip(copies, offsets[:-1], strict=True)
            ]
        )
        return cls(copies, offsets, indices)

    def bind(self, calculator, generation):
        config = calculator.alchemical
        weights = tuple(config.weights)
        identity = (generation, config.version, weights)
        if self.weight_identity != identity:
            nodes, edges = zip(*(copy.resolve_weights(weights) for copy in self.copies))
            calculator.evaluator._set_alchemical_weights(
                generation, np.concatenate(nodes), np.concatenate(edges)
            )
            self.weight_identity = identity


@dataclass
class _DeviceTopology:
    """Only geometry references live on the host. Edge arrays belong to the evaluator."""

    cells: np.ndarray
    pbcs: np.ndarray
    cutoff: float
    skin: float
    references: list[NeighborTopologyReference]
    build_inverse: np.ndarray
    atom_members: np.ndarray
    held: list[FixedCellReuseLimit | None]
    packed: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _pack_limits(self, structures):
        """Pack affine origins, inverses and bounds only when a cell repeats."""
        origins = np.concatenate(
            [
                ref.topology_reference_positions if limit is None else limit.origin
                for ref, limit in zip(self.references, self.held, strict=True)
            ]
        )
        inverse = self.build_inverse.copy()
        contraction = np.ones(len(self.held))
        for i, limit in enumerate(self.held):
            if limit is not None:
                inverse[i] = limit.inverse_cell
                contraction[i] = limit.contraction
        bounds = _component_bounds(
            self.cells, inverse, self.cutoff, self.skin, contraction
        )
        tracked = np.array([a.info.get(SOURCE_KEY) is not None for a in structures])
        bounds[~(tracked & self.pbcs.all(axis=1))] = 0.0
        return origins, inverse, bounds

    def align(self, positions, cells, offsets, structures):
        """Align complete members in place and return those needing a full check."""
        fixed = np.array_equal(cells, self.cells)
        if not fixed:
            same = (cells == self.cells).all(axis=(1, 2))
            if not same.any():
                return range(len(same))
        if self.packed is None:
            self.packed = self._pack_limits(structures)
        origins, inverse, bounds = self.packed
        if fixed and (
            np.array_equal(positions, origins)
            or np.abs(positions - origins).max() < bounds.min()
        ):
            return ()

        # Each atom is a row vector with its own member's cell. Only
        # tracked, fully periodic members have a positive bound.
        aligned = np.empty_like(positions)
        motion = minimum_image_displacements(
            positions[:, None, :],
            origins[:, None, :],
            self.cells[self.atom_members],
            pbc=True,
            aligned_out=aligned[:, None, :],
            inverse_cell=inverse[self.atom_members],
        )
        # Repeated offsets are empty members, not starts of reduction slices.
        nonempty = offsets[1:] > offsets[:-1]
        starts = 3 * offsets[:-1][nonempty]
        passed = ~nonempty
        passed[nonempty] = (
            np.maximum.reduceat(np.abs(motion).ravel(), starts) < bounds[nonempty]
        )
        if not fixed:
            passed &= same
        if passed.all():
            positions[:] = aligned
            return ()
        mask = passed[self.atom_members]
        positions[mask] = aligned[mask]
        return np.flatnonzero(~passed)


class _JoinedGraph:
    """One retained joined graph, cached index metadata, and optional cursor."""

    __slots__ = (
        "arm",
        "generation",
        "identities",
        "atom_counts",
        "atom_counts_arr",
        "atom_offsets",
        "edge_count",
        "edge_offsets",
        "atomic_numbers",
        "node_types",
        "i_list",
        "sources",
        "cells",
        "cursor",
        "carrier",
        "electric_field",
        "volumes",
        "field_volumes",
        "positions_buf",
        "cells_buf",
        "tuned_key",
        "alchemical",
        "device_topology",
    )

    def __init__(
        self,
        *,
        arm,
        generation,
        identities,
        atom_counts,
        atom_offsets,
        edge_count,
        edge_offsets,
        atomic_numbers,
        cells,
        cursor=None,
        carrier=None,
        electric_field=None,
        node_types=None,
        i_list=None,
        sources=None,
    ):
        self.alchemical: _AlchemicalSegments | None = None
        self.device_topology = None
        self.arm = arm
        self.generation = int(generation)
        self.identities = tuple(identities)
        self.atom_counts = tuple(int(c) for c in atom_counts)
        self.atom_counts_arr = np.asarray(atom_counts, dtype=np.int64)
        self.atom_offsets = np.ascontiguousarray(atom_offsets, dtype=np.int64)
        self.edge_count = int(edge_count)
        self.edge_offsets = np.ascontiguousarray(edge_offsets, dtype=np.int64)
        self.atomic_numbers = np.array(atomic_numbers, copy=True)
        self.node_types = node_types
        self.i_list = i_list
        self.sources = sources
        self.cells = np.array(cells, dtype=np.float64, copy=True)
        self.cursor = cursor
        self.carrier = carrier
        self.electric_field = (
            None
            if electric_field is None
            else np.array(electric_field, dtype=np.float64, copy=True)
        )
        self.volumes: np.ndarray | None = None
        self.field_volumes: np.ndarray | None = None
        self.positions_buf = np.empty(int(self.atom_offsets[-1]) * 3, dtype=np.float64)
        self.cells_buf = np.empty(len(self.atom_counts) * 9, dtype=np.float64)
        self.tuned_key: tuple[int, int, tuple[str, ...]] | None = None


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
        source_id = id(source)
        key = ("source", source_id)
        trajectory_caches = getattr(calculator, "_trajectory_neighbor_caches", None)
        cache = trajectory_caches.get(key) if trajectory_caches is not None else None
        if (
            cache is not None
            and cache.device_graph_generation == 0
            and fixed_cell_reuse_holds(
                cache.fixed_cell_reuse,
                reference=cache,
                atomic_numbers=atoms.numbers,
                positions=atoms.positions,
                cell=atoms.cell.array,
                pbc=atoms.pbc,
                cutoff=calculator.cutoff,
                skin=getattr(
                    calculator, "joined_neighbor_skin", calculator.neighbor_skin
                ),
            )
        ):
            return _Topology(
                receivers=cache.receivers,
                sources=cache.sources,
                shifts=cache.shifts,
                positions=atoms.positions,
                identity=("cache", int(cache.generation)),
            )
        calculator._cached_neighbor_geometry(
            atoms,
            native_geometry=True,
            allow_device_neighbor_graph=False,
            collect_explicit_segment=False,
        )
        cache = getattr(calculator, "_trajectory_neighbor_caches", {}).get(key)
        if cache is None:
            cache = calculator._neighbor_cache
        receivers = cache.receivers
        sources = cache.sources
        shifts = cache.shifts
        return _Topology(
            receivers=(
                receivers
                if isinstance(receivers, np.ndarray) and receivers.dtype == np.int32
                else np.asarray(receivers, dtype=np.int32)
            ),
            sources=(
                sources
                if isinstance(sources, np.ndarray) and sources.dtype == np.int32
                else np.asarray(sources, dtype=np.int32)
            ),
            shifts=(
                shifts
                if isinstance(shifts, np.ndarray) and shifts.dtype == np.int32
                else np.asarray(shifts, dtype=np.int32)
            ),
            positions=cache.aligned_positions,
            identity=("cache", int(cache.generation)),
        )

    def _digest_topology(self, atoms, *, skin=0.0) -> _Topology:
        digest = hashlib.blake2b(digest_size=16)
        if skin:
            digest.update(np.float64(skin).tobytes())
        for array in (atoms.positions, atoms.cell.array, atoms.pbc):
            digest.update(np.ascontiguousarray(array).tobytes())
        key = digest.digest()
        cached = self._neighbor_cache.get(key)
        if cached is not None:
            self._neighbor_cache.move_to_end(key)
            return cached
        cutoff = self.calculator.cutoff + skin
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
        """Evaluate one joined batch, including the calculator's corrections."""

        structures = list(structures)
        results = self._evaluate_joined_model(structures, properties, arm)
        return _add_corrections(self.calculator, structures, results, properties)

    def _evaluate_joined_model(self, structures, properties, arm):
        if self.calculator.alchemical is not None:
            # Also callable directly, without evaluate()'s admission.
            if arm != _admit_route(self.calculator):
                raise ValueError("Batch arm does not match the alchemical calculator.")
            structures = list(structures)
            _validate_structures(structures)
            properties = _normalize_properties(properties, self.calculator)
            _check_alchemical_structures(self.calculator, structures)
            _admit_structures(
                self.calculator,
                arm,
                structures,
                properties,
                type_lookup=self._type_lookup,
            )
            return self._evaluate_alchemical(structures, properties, arm)
        if arm == "staged" and self._use_device_graph(structures):
            return self._evaluate_device_staged(structures, properties)
        if arm in ("staged", "staged-field", "mh1"):
            return self._evaluate_staged(structures, properties, arm=arm)
        if arm == "whole-module-field":
            return self._evaluate_whole_module_field(structures, properties)
        if arm in ("les-staged", "les-whole-module"):
            return self._evaluate_les(
                structures, properties, staged=arm == "les-staged"
            )
        if arm == "polar":
            return self._evaluate_polar(structures, properties)
        return self._evaluate_whole_module(structures, properties)

    def _tune(self, num_nodes, num_edges, properties):
        """Apply launch tuning; report whether the policy changed."""

        calculator = self.calculator
        tuning = getattr(calculator, "_apply_kernel_launch_tuning", None)
        if not callable(tuning):
            return False
        return bool(tuning(num_nodes, int(num_edges), list(properties)))

    def _pack_positions(self, topologies, retained, atom_offsets, num_nodes):
        if retained is not None and len(retained.positions_buf) == 3 * num_nodes:
            buf = retained.positions_buf
            view = buf.reshape(num_nodes, 3)
            for idx, topology in enumerate(topologies):
                view[atom_offsets[idx] : atom_offsets[idx + 1]] = topology.positions
            return buf
        return np.ascontiguousarray(
            np.concatenate([topology.positions for topology in topologies]),
            dtype=np.float64,
        ).reshape(-1)

    def _pack_cells(self, structures, retained, *, whole_module=False):
        n = len(structures)
        if retained is not None and len(retained.cells_buf) == 9 * n:
            buf = retained.cells_buf
            view = buf.reshape(n, 3, 3)
            if whole_module:
                for index, atoms in enumerate(structures):
                    view[index] = atoms.cell.array
            else:
                for index, atoms in enumerate(structures):
                    cell = atoms.cell.array
                    if (
                        (cell[0, 0] == 0.0 and cell[0, 1] == 0.0 and cell[0, 2] == 0.0)
                        or (
                            cell[1, 0] == 0.0
                            and cell[1, 1] == 0.0
                            and cell[1, 2] == 0.0
                        )
                        or (
                            cell[2, 0] == 0.0
                            and cell[2, 1] == 0.0
                            and cell[2, 2] == 0.0
                        )
                    ):
                        view[index] = _staged_cell(atoms, index)
                    else:
                        view[index] = cell
            return buf
        fn = _whole_module_cell if whole_module else _staged_cell
        return np.ascontiguousarray(
            np.concatenate(
                [fn(atoms, index).reshape(-1) for index, atoms in enumerate(structures)]
            ),
            dtype=np.float64,
        )

    def _results(
        self,
        node_energies,
        atom_forces,
        atom_counts,
        stresses=None,
        *,
        atom_offsets=None,
        node_energy_offsets=None,
        polarizations=None,
        les_energies=None,
        latent_charges=None,
    ):
        """Split the joined reductions into one result per structure."""

        node_energies = np.asarray(node_energies, dtype=np.float64)
        forces_2d = np.asarray(atom_forces, dtype=np.float64).reshape(-1, 3)
        if atom_offsets is None:
            atom_counts_arr = np.asarray(atom_counts, dtype=np.int64)
            atom_offsets = np.concatenate(([0], np.cumsum(atom_counts_arr)))
        else:
            atom_counts_arr = np.asarray(atom_counts, dtype=np.int64)
        n = len(atom_counts_arr)
        if n > 0 and np.all(atom_counts_arr > 0):
            totals = np.add.reduceat(node_energies, atom_offsets[:-1])
        else:
            totals = np.bincount(
                np.repeat(np.arange(n), atom_counts_arr),
                weights=node_energies,
                minlength=n,
            )
        voigt_stresses = _voigt6_batch(stresses) if stresses is not None else None
        results = []
        for index in range(n):
            start = int(atom_offsets[index])
            stop = int(atom_offsets[index + 1])
            energy = float(totals[index])
            seg_energies = np.array(node_energies[start:stop], copy=True)
            result: dict[str, Any] = {
                "energy": energy,
                "free_energy": energy,
                "energies": seg_energies,
                "forces": np.array(forces_2d[start:stop], copy=True),
            }
            if node_energy_offsets is not None:
                result["node_energy"] = seg_energies - node_energy_offsets[start:stop]
            if voigt_stresses is not None:
                result["stress"] = np.array(voigt_stresses[index], copy=True)
            if polarizations is not None:
                result["polarization"] = np.array(polarizations[index], copy=True)
            if les_energies is not None:
                result["les_energy"] = float(les_energies[index])
                result["mace_les_energy"] = energy
            if latent_charges is not None:
                result["latent_charges"] = np.array(
                    latent_charges[start:stop], dtype=np.float64, copy=True
                )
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
        atom_counts = np.array(
            [len(segment.positions) for segment in segments], dtype=np.int64
        )
        atom_offsets = np.concatenate(([0], np.cumsum(atom_counts)))
        edge_counts = np.array(
            [len(segment.receivers) for segment in segments], dtype=np.int64
        )
        edge_offsets = np.concatenate(([0], np.cumsum(edge_counts)))
        num_nodes = int(atom_offsets[-1])
        node_types = np.ascontiguousarray(
            np.concatenate([segment.node_types for segment in segments]), dtype=np.int32
        )
        i_list = np.concatenate(
            [
                segment.receivers + offset
                for segment, offset in zip(segments, atom_offsets[:-1])
            ]
        ).astype(np.int32)
        j_list = np.concatenate(
            [
                segment.sources + offset
                for segment, offset in zip(segments, atom_offsets[:-1])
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
        return self._results(
            node_energies,
            forces.reshape(-1),
            atom_counts,
            stresses,
            atom_offsets=atom_offsets,
        )

    def _prepare_segment_graph(
        self,
        structures,
        properties,
        *,
        arm,
        whole_module_cells=False,
    ):
        """Prepare or reuse one joined native segmented graph."""

        calculator = self.calculator
        evaluator = calculator.evaluator
        topologies = [self._topology(atoms) for atoms in structures]
        identities = tuple(topology.identity for topology in topologies)
        retained = self._joined_graph
        expansion = None
        if calculator.alchemical is not None:
            identities = tuple(
                (identity, atoms.numbers.tobytes(), calculator.alchemical)
                for identity, atoms in zip(identities, structures, strict=True)
            )
            if retained is not None and retained.identities == identities:
                expansion = retained.alchemical
            else:
                expansion = _AlchemicalSegments.expand(
                    calculator, structures, topologies
                )
            topologies = [
                _Topology(
                    copy.edge_receivers,
                    copy.edge_sources,
                    copy.edge_shifts,
                    t.positions[copy.node_to_original_atom],
                    t.identity,
                )
                for t, copy in zip(topologies, expansion.copies, strict=True)
            ]
            atomic_numbers = np.concatenate(
                [copy.node_atomic_numbers for copy in expansion.copies]
            )
        else:
            atomic_numbers = np.concatenate([atoms.numbers for atoms in structures])
        atom_counts_tuple = tuple(len(t.positions) for t in topologies)
        num_nodes = sum(atom_counts_tuple)
        edge_counts = [len(topology.receivers) for topology in topologies]
        num_edges = sum(edge_counts)
        validate_graph_cardinality(num_nodes, num_edges)

        same_shape = (
            retained is not None
            and retained.arm == arm
            and retained.identities == identities
            and retained.atom_counts == atom_counts_tuple
            and retained.edge_count == num_edges
        )
        if same_shape:
            atom_offsets = retained.atom_offsets
            edge_offsets = retained.edge_offsets
            same_numbers = np.array_equal(retained.atomic_numbers, atomic_numbers)
        else:
            atom_offsets = np.cumsum([0, *atom_counts_tuple], dtype=np.int64)
            edge_offsets = np.cumsum([0, *edge_counts], dtype=np.int64)
            same_numbers = False

        positions = self._pack_positions(
            topologies, retained if same_shape else None, atom_offsets, num_nodes
        )
        cells = self._pack_cells(
            structures,
            retained if same_shape else None,
            whole_module=whole_module_cells,
        )

        tuned_key = (num_nodes, num_edges, tuple(properties))
        if same_shape and same_numbers and retained.tuned_key == tuned_key:
            tuning_changed = False
        else:
            calculator._resolve_size_regime(num_nodes, num_edges)
            tuning_changed = self._tune(num_nodes, num_edges, properties)

        generation = int(getattr(evaluator, "factorized_graph_generation", -1))
        reuse = (
            same_shape
            and same_numbers
            and not tuning_changed
            and generation == retained.generation
        )
        cells_changed = True
        if reuse:
            cells_changed = not np.array_equal(retained.cells, cells)
            if cells_changed:
                evaluator._update_factorized_segment_cells(generation, cells)
                retained.cells[:] = cells
                retained.volumes = None
                retained.field_volumes = None
            retained.tuned_key = tuned_key
            return retained, positions, cells, cells_changed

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
        graph = _JoinedGraph(
            arm=arm,
            generation=generation,
            identities=identities,
            atom_counts=atom_counts_tuple,
            atom_offsets=atom_offsets,
            edge_count=num_edges,
            edge_offsets=edge_offsets,
            atomic_numbers=atomic_numbers,
            cells=cells,
            node_types=node_types,
            i_list=i_list,
            sources=sources,
        )
        graph.alchemical = expansion
        graph.tuned_key = tuned_key
        self._joined_graph = graph
        self.joined_graph_prepare_count += 1
        return graph, positions, cells, True

    def _evaluate_alchemical(self, structures, properties, arm):
        calculator = self.calculator
        evaluator = calculator.evaluator
        graph, positions, _, _ = self._prepare_segment_graph(
            structures, properties, arm=arm
        )
        expansion = graph.alchemical
        expansion.bind(calculator, graph.generation)
        volumes = None
        if "stress" in properties:
            volumes = np.array(
                [_mace_stress_volume(a, calculator.cutoff) for a in structures]
            )
        stresses = None
        if arm == "staged":
            evaluator._prepare_prepared_factorized_positions(positions)
            if graph.cursor is None:
                graph.cursor = native._make_foundation_pipeline_cursor(
                    evaluator, np.empty(0), np.empty(0), None
                )
            else:
                graph.cursor.reset()
            graph.cursor.run_all()
            reduced = graph.cursor.reduce_segmented_results(graph.atom_offsets, volumes)
            energies = reduced["node_energies"]
            forces = reduced["atom_forces"]
            if volumes is not None:
                stresses = reduced["stresses"]
        else:
            evaluator._compute_prepared_factorized_positions(
                graph.generation, positions
            )
            count = int(graph.atom_offsets[-1])
            energies = evaluator._node_energies(count)
            forces = evaluator._reduce_atom_forces(
                count, graph.i_list, graph.sources, graph.generation
            )
            if volumes is not None:
                stresses = evaluator._reduce_segmented_stress(
                    volumes, graph.edge_offsets, np.zeros((graph.edge_count, 3))
                )

        # Native energies and pair derivatives already include the coefficients.
        # Sum copies once, keeping the expanded virial of each physical cell.
        offsets = expansion.physical_offsets
        physical_forces = np.zeros((offsets[-1], 3))
        np.add.at(
            physical_forces,
            expansion.physical_indices,
            np.asarray(forces).reshape(-1, 3),
        )
        return self._results(
            np.bincount(
                expansion.physical_indices, weights=energies, minlength=offsets[-1]
            ),
            physical_forces,
            np.diff(offsets),
            None if stresses is None else np.asarray(stresses).reshape(-1, 3, 3),
            atom_offsets=offsets,
        )

    def _evaluate_whole_module_field(self, structures, properties):
        """Join MACEField structures on the whole-module direct route."""

        calculator = self.calculator
        evaluator = calculator.evaluator
        compute_stress = "stress" in properties
        compute_polarization = "polarization" in properties
        graph, positions, _cells, _changed = self._prepare_segment_graph(
            structures,
            properties,
            arm="whole-module-field",
            whole_module_cells=True,
        )
        num_nodes = int(graph.atom_offsets[-1])
        electric_field = np.asarray(
            calculator._resolve_electric_field(), dtype=np.float64
        ).reshape(3)
        field_input = (
            np.ascontiguousarray(np.tile(electric_field, num_nodes), dtype=np.float64)
            if compute_polarization
            else np.ascontiguousarray(electric_field, dtype=np.float64)
        )
        evaluator._compute_prepared_factorized_positions_field(
            graph.generation, positions, field_input
        )
        node_energy_array = getattr(evaluator, "_node_energies", None)
        node_energies = np.asarray(
            node_energy_array(num_nodes)
            if callable(node_energy_array)
            else evaluator.node_energies,
            dtype=np.float64,
        )[:num_nodes]
        forces = np.asarray(
            evaluator._reduce_atom_forces(
                num_nodes, graph.i_list, graph.sources, graph.generation
            ),
            dtype=np.float64,
        ).reshape(num_nodes, 3)
        stresses = None
        if compute_stress:
            if graph.volumes is None:
                graph.volumes = np.array(
                    [
                        _mace_stress_volume(atoms, calculator.cutoff)
                        for atoms in structures
                    ],
                    dtype=np.float64,
                )
            dummy_xyz = np.zeros((graph.edge_count, 3), dtype=np.float64)
            stresses = np.asarray(
                evaluator._reduce_segmented_stress(
                    graph.volumes, graph.edge_offsets, dummy_xyz
                ),
                dtype=np.float64,
            ).reshape(len(structures), 3, 3)
        polarizations = None
        if compute_polarization:
            raw_adj = np.asarray(
                evaluator.electric_field_adj, dtype=np.float64
            ).reshape(num_nodes, 3)
            seg_adj = np.add.reduceat(raw_adj, graph.atom_offsets[:-1], axis=0)
            if graph.field_volumes is None:
                graph.field_volumes = np.array(
                    [atoms.get_volume() for atoms in structures], dtype=np.float64
                )
            polarizations = -seg_adj / graph.field_volumes[:, None]
        atomic_energies = np.asarray(evaluator.atomic_energies, dtype=np.float64)
        node_energy_offsets = atomic_energies[graph.node_types]
        return self._results(
            node_energies,
            forces.reshape(-1),
            graph.atom_counts_arr,
            stresses,
            atom_offsets=graph.atom_offsets,
            node_energy_offsets=node_energy_offsets,
            polarizations=polarizations,
        )

    def _evaluate_les(self, structures, properties, *, staged: bool):
        """Join MACELES structures on whole-module or staged foundation routes."""

        calculator = self.calculator
        evaluator = calculator.evaluator
        if calculator.les_electrostatics == "pme":
            raise ValueError(
                "les_electrostatics='pme' is not supported for batched MACELES "
                "evaluation; use 'auto' or 'explicit_sum'."
            )
        evaluator.use_explicit_les_periodic()
        compute_stress = "stress" in properties
        arm = "les-staged" if staged else "les-whole-module"
        graph, positions, cells, _changed = self._prepare_segment_graph(
            structures,
            properties,
            arm=arm,
            whole_module_cells=not staged,
        )
        num_nodes = int(graph.atom_offsets[-1])
        pbcs = np.ascontiguousarray(
            np.concatenate([np.asarray(a.pbc, dtype=np.int32) for a in structures]),
            dtype=np.int32,
        )
        # LES uses the actual per-structure coordinates (aligned positions match
        # periodic images for periodic cells and raw positions for open cells).
        evaluator._set_les_segmented_geometry(
            positions, graph.atom_offsets, cells, pbcs
        )
        evaluator._compute_prepared_factorized_positions(graph.generation, positions)
        node_energy_array = getattr(evaluator, "_node_energies", None)
        node_energies = np.asarray(
            node_energy_array(num_nodes)
            if callable(node_energy_array)
            else evaluator.node_energies,
            dtype=np.float64,
        )[:num_nodes]
        forces = np.asarray(
            evaluator._reduce_atom_forces(
                num_nodes, graph.i_list, graph.sources, graph.generation
            ),
            dtype=np.float64,
        ).reshape(num_nodes, 3)
        stresses = None
        if compute_stress:
            if graph.volumes is None:
                graph.volumes = np.array(
                    [
                        _mace_stress_volume(atoms, calculator.cutoff)
                        for atoms in structures
                    ],
                    dtype=np.float64,
                )
            if staged:
                stresses = np.asarray(
                    evaluator._reduce_foundation_segmented_stress(
                        graph.atom_offsets, graph.volumes, graph.generation
                    ),
                    dtype=np.float64,
                ).reshape(len(structures), 3, 3)
            else:
                dummy_xyz = np.zeros((graph.edge_count, 3), dtype=np.float64)
                stresses = np.asarray(
                    evaluator._reduce_segmented_stress(
                        graph.volumes, graph.edge_offsets, dummy_xyz
                    ),
                    dtype=np.float64,
                ).reshape(len(structures), 3, 3)
        latent_charges = np.asarray(evaluator.latent_charges, dtype=np.float64)[
            :num_nodes
        ]
        les_energies = np.asarray(evaluator.les_segmented_energies, dtype=np.float64)
        all_nonperiodic = not any(any(bool(flag) for flag in a.pbc) for a in structures)
        calculator._les_solver_diagnostics = {
            "requested_solver": calculator.les_electrostatics,
            "resolved_solver": "nonperiodic" if all_nonperiodic else "explicit_sum",
            "solver_reason": (
                "nonperiodic_input" if all_nonperiodic else "batch_explicit_sum"
            ),
            "pme_mesh": None,
            "pme_order": calculator.les_pme_order,
            "auto_pme_atom_mode_threshold": calculator._les_solver_diagnostics.get(
                "auto_pme_atom_mode_threshold", 2_000_000
            ),
            "estimated_atom_mode_pairs": 0,
        }
        calculator._refresh_diagnostics()
        return self._results(
            node_energies,
            forces.reshape(-1),
            graph.atom_counts_arr,
            stresses,
            atom_offsets=graph.atom_offsets,
            les_energies=les_energies,
            latent_charges=latent_charges,
        )

    def _evaluate_polar(self, structures, properties):
        """Join MACE_Polar structures over one shared backbone evaluation."""

        calculator = self.calculator
        evaluator = calculator.evaluator
        adapter = calculator._family_frontend_adapter
        requested = set(properties)
        include_forces = bool({"forces", "stress"} & requested)
        include_stress = "stress" in requested
        include_dipole = "dipole" in requested

        graph, backbone_positions, cells, _changed = self._prepare_segment_graph(
            structures,
            properties,
            arm="polar",
            whole_module_cells=False,
        )
        pbcs = np.ascontiguousarray(
            np.concatenate([np.asarray(a.pbc, dtype=np.int32) for a in structures]),
            dtype=np.int32,
        )
        graph_inputs = [adapter.resolve_graph_inputs(calculator, a) for a in structures]
        total_charges = [float(g["total_charge"]) for g in graph_inputs]
        total_spins = [float(g["total_spin"]) for g in graph_inputs]
        external_potentials = np.ascontiguousarray(
            [
                [0.0, *np.asarray(g["electric_field"], dtype=np.float64).reshape(3)]
                for g in graph_inputs
            ],
            dtype=np.float64,
        )
        native_result = evaluator._evaluate_polar_prepared_batch(
            graph_generation=graph.generation,
            node_types=graph.node_types,
            # Dipoles and the applied potential depend on the physical image.
            positions=np.concatenate(
                [a.positions for a in structures], dtype=np.float64
            ),
            backbone_positions=backbone_positions,
            atom_offsets=graph.atom_offsets,
            cells=cells,
            graph_pbcs=pbcs,
            total_charges=total_charges,
            total_spins=total_spins,
            external_potentials=external_potentials,
            include_forces=include_forces,
            include_stress=include_stress,
            include_dipole=include_dipole,
            polar_electrostatics=calculator.polar_electrostatics,
            pme_mesh=calculator.polar_pme_mesh,
            pme_spline_order=calculator.polar_pme_order,
            share_batches=calculator.polar_shared_batches,
        )
        energies = np.asarray(native_result["energies"], dtype=np.float64)
        forces_2d = (
            np.asarray(native_result["forces"], dtype=np.float64).reshape(-1, 3)
            if include_forces
            else None
        )
        stresses = (
            np.asarray(native_result["stresses"], dtype=np.float64).reshape(-1, 6)
            if include_stress
            else None
        )
        dipoles = (
            np.asarray(native_result["dipoles"], dtype=np.float64).reshape(-1, 3)
            if include_dipole
            else None
        )
        results = []
        for index in range(len(structures)):
            start = int(graph.atom_offsets[index])
            stop = int(graph.atom_offsets[index + 1])
            energy = float(energies[index])
            result: dict[str, Any] = {
                "energy": energy,
                "free_energy": energy,
            }
            if forces_2d is not None:
                result["forces"] = np.array(forces_2d[start:stop], copy=True)
            if stresses is not None:
                result["stress"] = np.array(stresses[index], copy=True)
            if dipoles is not None:
                result["dipole"] = np.array(dipoles[index], copy=True)
            results.append(result)
        return results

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

    def _use_device_graph(self, structures):
        calculator = self.calculator
        evaluator = calculator.evaluator
        eligible = (
            callable(getattr(evaluator, "_prepare_periodic_factorized_batch", None))
            and not getattr(calculator, "_model_single_layer_readout", False)
            and evaluator.streamed_edges_mode == "direct"
            and evaluator.factorized_execution_profile == "direct_fixed_weight"
            and calculator.neighbor_skin > 0
        )
        return use_device_neighbor_graph(
            _neighbor_backend_request(),
            eligible,
            sum(map(len, structures)),
            native._kokkos_default_execution_space() if eligible else None,
            minimum_atoms=STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS,
        )

    def _reuse_device_graph(self, graph, structures, positions, cells, pbcs, skin):
        """Align atom images with the retained shifts, independently per cell."""
        topology = graph.device_topology
        if (
            topology.skin != skin
            or topology.cutoff != self.calculator.cutoff
            or not np.array_equal(pbcs, topology.pbcs)
        ):
            return False
        for i in topology.align(positions, cells, graph.atom_offsets, structures):
            atoms = structures[i]
            reference = topology.references[i]
            start, stop = graph.atom_offsets[i : i + 2]
            current = positions[start:stop]
            if atoms.info.get(SOURCE_KEY) is None:
                if not np.array_equal(
                    current, reference.reference_positions
                ) or not np.array_equal(cells[i], reference.cell):
                    return False
                continue
            decision = neighbor_topology_reuse(
                reference=reference,
                atomic_numbers=atoms.numbers,
                positions=current,
                cell=cells[i],
                pbc=atoms.pbc,
                cutoff=self.calculator.cutoff,
                skin=skin,
                bound_only=True,
                limit=topology.held[i],
            )
            if not decision.reusable:
                return False
            if decision.cell_limit is not topology.held[i]:
                topology.held[i] = decision.cell_limit
                topology.packed = None
            if current is not decision.geometry_reference_positions:
                current[:] = decision.geometry_reference_positions
        # The freshly packed cells replace the working frame, never the build snapshots.
        topology.cells = cells
        return True

    def _evaluate_device_staged(self, structures, properties):
        calculator = self.calculator
        evaluator = calculator.evaluator
        counts = tuple(map(len, structures))
        offsets = np.cumsum([0, *counts], dtype=np.int64)
        num_nodes = int(offsets[-1])
        numbers = np.concatenate([atoms.numbers for atoms in structures])
        positions = np.concatenate([atoms.positions for atoms in structures])
        cells = self._pack_cells(structures, None).reshape(-1, 3, 3)
        pbcs = np.asarray([atoms.pbc for atoms in structures], dtype=bool)
        identities = tuple(id(atoms.info.get(SOURCE_KEY)) for atoms in structures)
        skin = (
            calculator.joined_neighbor_skin
            if any(atoms.info.get(SOURCE_KEY) is not None for atoms in structures)
            else 0.0
        )
        retained = self._joined_graph
        reuse = (
            retained is not None
            and retained.device_topology is not None
            and retained.generation == evaluator.factorized_graph_generation
            and retained.identities == identities
            and retained.atom_counts == counts
            and np.array_equal(retained.atomic_numbers, numbers)
            and self._reuse_device_graph(
                retained, structures, positions, cells, pbcs, skin
            )
        )
        if reuse:
            graph = retained
            key = (num_nodes, graph.edge_count, tuple(properties))
            if graph.tuned_key != key:
                calculator._resolve_size_regime(num_nodes, graph.edge_count)
                reuse = not self._tune(num_nodes, graph.edge_count, properties)
        if reuse:
            if not np.array_equal(graph.cells, cells.ravel()):
                evaluator._update_factorized_segment_cells(graph.generation, cells)
                graph.cells[:] = cells.ravel()
                graph.volumes = None
            evaluator._prepare_prepared_factorized_positions(positions)
            graph.cursor.reset()
            calculator.neighbor_cache_reuse_count += len(structures)
        else:
            self._joined_graph = None
            # A failed reuse check may have aligned a subset of the group.
            if retained is not None:
                positions = np.concatenate([atoms.positions for atoms in structures])
            inverse = np.linalg.inv(cells)
            node_types = self._node_types(numbers).astype(np.int32)
            generation, num_edges, edge_offsets = (
                evaluator._prepare_periodic_factorized_batch(
                    node_types,
                    positions,
                    cells,
                    inverse,
                    calculator.cutoff + skin,
                    offsets,
                    pbcs,
                )
            )
            calculator.neighbor_cache_build_count += len(structures)
            calculator._resolve_size_regime(num_nodes, num_edges)
            self._tune(num_nodes, num_edges, properties)
            evaluator._prepare_prepared_factorized_positions(positions)
            graph = _JoinedGraph(
                arm="staged",
                generation=generation,
                identities=identities,
                atom_counts=counts,
                atom_offsets=offsets,
                edge_count=num_edges,
                edge_offsets=edge_offsets,
                atomic_numbers=numbers,
                cells=cells.ravel(),
                cursor=native._make_foundation_pipeline_cursor(
                    evaluator,
                    np.empty(0),
                    np.empty(0),
                    None,
                ),
                node_types=node_types,
            )
            references = []
            for i in range(len(structures)):
                coords = positions[offsets[i] : offsets[i + 1]]
                references.append(
                    NeighborTopologyReference(
                        atomic_numbers=numbers[offsets[i] : offsets[i + 1]],
                        pbc=pbcs[i],
                        topology_cell=cells[i],
                        topology_reference_positions=coords,
                        topology_fractional_positions=coords @ inverse[i],
                        cell=cells[i],
                        reference_positions=coords,
                    )
                )
            graph.device_topology = _DeviceTopology(
                cells=cells,
                build_inverse=inverse,
                atom_members=np.repeat(np.arange(len(counts)), counts),
                pbcs=pbcs,
                cutoff=calculator.cutoff,
                skin=skin,
                references=references,
                held=[None] * len(structures),
            )
            self._joined_graph = graph
            self.joined_graph_prepare_count += 1
        graph.tuned_key = (num_nodes, graph.edge_count, tuple(properties))
        calculator.neighbor_graph_backend = "kokkos"
        return self._run_staged(graph, structures, properties)

    def _evaluate_staged(self, structures, properties, *, arm):
        """Join every structure into one staged evaluation.

        The joined candidate topology is prepared once as a native segment
        graph. While every segment keeps its candidate topology, each later
        call streams positions (and cells when they changed), resets the
        retained cursor, and reduces per-structure forces and stress on the
        execution space.
        """

        mh1 = arm == "mh1"
        field_coupled = arm == "staged-field"
        calculator = self.calculator
        evaluator = calculator.evaluator
        topologies = [self._topology(atoms) for atoms in structures]
        identities = tuple(topology.identity for topology in topologies)
        atom_counts_tuple = tuple(len(atoms) for atoms in structures)
        num_nodes = sum(atom_counts_tuple)
        edge_counts = [len(topology.receivers) for topology in topologies]
        num_edges = sum(edge_counts)
        validate_graph_cardinality(num_nodes, num_edges)

        electric_field = (
            np.asarray(calculator._resolve_electric_field(), dtype=np.float64).reshape(
                3
            )
            if field_coupled
            else None
        )

        retained = self._joined_graph
        same_shape = (
            retained is not None
            and retained.arm == arm
            and retained.identities == identities
            and retained.atom_counts == atom_counts_tuple
            and retained.edge_count == num_edges
        )
        if same_shape:
            atom_offsets = retained.atom_offsets
            edge_offsets = retained.edge_offsets
            atomic_numbers = np.concatenate([atoms.numbers for atoms in structures])
            same_numbers = np.array_equal(retained.atomic_numbers, atomic_numbers)
        else:
            atom_offsets = np.cumsum([0, *atom_counts_tuple], dtype=np.int64)
            edge_offsets = np.cumsum([0, *edge_counts], dtype=np.int64)
            atomic_numbers = np.concatenate([atoms.numbers for atoms in structures])
            same_numbers = False

        positions = self._pack_positions(
            topologies, retained if same_shape else None, atom_offsets, num_nodes
        )
        cells = self._pack_cells(
            structures, retained if same_shape else None, whole_module=False
        )

        tuned_key = (num_nodes, num_edges, tuple(properties))
        if same_shape and same_numbers and retained.tuned_key == tuned_key:
            tuning_changed = False
        else:
            calculator._resolve_size_regime(num_nodes, num_edges)
            tuning_changed = self._tune(num_nodes, num_edges, properties)

        if mh1:
            calculator.neighbor_graph_backend = "host"
            generation = calculator._mh1_pipeline_generation
            evaluator._require_mh1_pipeline_table_generation(generation)
        else:
            generation = int(getattr(evaluator, "factorized_graph_generation", -1))

        same_field = (not field_coupled) or (
            retained is not None
            and retained.electric_field is not None
            and np.array_equal(retained.electric_field, electric_field)
        )
        # Foundation graphs belong to the evaluator and can be replaced by
        # calculate(). An MH1 cursor owns its graph and shares the bundle.
        reuse = (
            same_shape
            and same_numbers
            and same_field
            and not tuning_changed
            and (retained.carrier is not None) == mh1
            and generation == retained.generation
        )
        carrier = None
        if retained is not None and reuse:
            graph = retained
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
            if changed:
                retained.cells[:] = cells
                retained.volumes = None
                retained.field_volumes = None
            retained.tuned_key = tuned_key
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
            node_types = None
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
                    evaluator,
                    np.empty(0),
                    np.empty(0),
                    electric_field if field_coupled else None,
                )
            graph = _JoinedGraph(
                arm=arm,
                generation=generation,
                identities=identities,
                atom_counts=atom_counts_tuple,
                atom_offsets=atom_offsets,
                edge_count=num_edges,
                edge_offsets=edge_offsets,
                atomic_numbers=atomic_numbers,
                cells=cells,
                cursor=cursor,
                carrier=carrier,
                electric_field=electric_field,
                node_types=node_types,
            )
            graph.tuned_key = tuned_key
            self._joined_graph = graph
            self.joined_graph_prepare_count += 1

        calculator.neighbor_graph_backend = "host"
        return self._run_staged(graph, structures, properties)

    def _run_staged(self, graph, structures, properties):
        calculator = self.calculator
        evaluator = calculator.evaluator
        cursor, carrier = graph.cursor, graph.carrier
        atom_offsets = graph.atom_offsets
        num_nodes = int(atom_offsets[-1])
        mh1 = graph.arm == "mh1"
        field_coupled = graph.arm == "staged-field"
        compute_stress = "stress" in properties
        compute_polarization = "polarization" in properties
        volumes = None
        if compute_stress:
            if graph.volumes is None:
                graph.volumes = np.array(
                    [
                        _mace_stress_volume(atoms, calculator.cutoff)
                        for atoms in structures
                    ],
                    dtype=np.float64,
                )
            volumes = graph.volumes
        if mh1:
            if carrier.workspace.tile_mode == "tiled":
                carrier.workspace.begin_walk(num_nodes)
            cursor.run_until("finished")
            carrier.record_session_walk(
                dict(cursor.report()), dict(cursor.reverse_report())
            )
            reduce_results = getattr(cursor, "reduce_segmented_results", None)
            if callable(reduce_results):
                reduced = reduce_results(atom_offsets, volumes)
                stresses = (
                    np.asarray(reduced["stresses"], dtype=np.float64).reshape(-1, 3, 3)
                    if compute_stress
                    else None
                )
                return self._results(
                    reduced["node_energies"],
                    reduced["atom_forces"],
                    graph.atom_counts_arr,
                    stresses,
                    atom_offsets=atom_offsets,
                )
            stresses = None
            if compute_stress:
                stresses = np.asarray(
                    cursor.reduce_segmented_stress(atom_offsets, volumes)
                ).reshape(-1, 3, 3)
            return self._results(
                np.asarray(cursor._state_field("node_energies"), dtype=np.float64),
                cursor._state_field("node_forces"),
                graph.atom_counts_arr,
                stresses,
                atom_offsets=atom_offsets,
            )
        cursor.run_all()
        field_volumes = None
        if field_coupled and compute_polarization:
            if graph.field_volumes is None:
                graph.field_volumes = np.array(
                    [
                        atoms.get_volume() if atoms.cell.rank == 3 else 1.0
                        for atoms in structures
                    ],
                    dtype=np.float64,
                )
            field_volumes = graph.field_volumes
        if field_volumes is not None:
            reduced = cursor.reduce_segmented_results(
                atom_offsets, volumes, field_volumes
            )
        else:
            reduced = cursor.reduce_segmented_results(atom_offsets, volumes)
        node_energy_offsets = None
        if field_coupled:
            atomic_energies = np.asarray(evaluator.atomic_energies, dtype=np.float64)
            node_energy_offsets = atomic_energies[graph.node_types]
        polarizations = (
            np.asarray(reduced["polarizations"], dtype=np.float64).reshape(-1, 3)
            if field_volumes is not None
            else None
        )
        return self._results(
            reduced["node_energies"],
            reduced["atom_forces"],
            graph.atom_counts_arr,
            (
                np.asarray(reduced["stresses"], dtype=np.float64).reshape(-1, 3, 3)
                if compute_stress
                else None
            ),
            atom_offsets=atom_offsets,
            node_energy_offsets=node_energy_offsets,
            polarizations=polarizations,
        )


class JoinedBatchEvaluator(_JoinedBatch):
    """Evaluate many structures with one Symmetrix calculator in joined calls.

    ``evaluate`` returns one result dictionary per structure with ``energy``,
    ``free_energy``, ``energies`` (for non-polar families), and ``forces``,
    plus ``stress`` (ASE Voigt order, normalized by the calculator's own stress
    volume) when requested, ``polarization`` and ``node_energy`` for
    ``MACEField``, ``les_energy``/``mace_les_energy``/``latent_charges`` for
    ``MACELES``, and ``dipole`` for ``MACE_Polar``. With corrections, only
    requested additive fields are returned, with ``free_energy`` alongside
    ``energy``, regardless of the ``native_atoms`` cutoff.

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
        properties = _normalize_properties(properties, self.calculator)
        structures = list(structures)
        if not structures:
            return []
        _validate_structures(structures)
        arm = _admit_route(self.calculator)
        if self.calculator.alchemical is not None:
            _check_alchemical_structures(self.calculator, structures)
        results: list[dict[str, Any] | None] = [None] * len(structures)
        large = [
            index
            for index, atoms in enumerate(structures)
            if self.native_atoms is not None and len(atoms) >= self.native_atoms
        ]
        joined = [index for index in range(len(structures)) if index not in set(large)]
        if joined and self.calculator.alchemical is None:
            _admit_structures(
                self.calculator,
                arm,
                [structures[index] for index in joined],
                properties,
                type_lookup=self._type_lookup,
            )
        for index in large:
            results[index] = self._single(structures[index], properties)
        if joined:
            joined_structures = [structures[index] for index in joined]
            joined_results = self.evaluate_joined(joined_structures, properties, arm)
            for index, result in zip(joined, joined_results):
                results[index] = result
        return results

    def _single(self, atoms, properties):
        """Evaluate one structure on the calculator's own single-structure path."""

        calculator = self.calculator
        calculator.calculate(atoms.copy(), list(properties), all_changes)
        is_polar = getattr(calculator, "_family_frontend_adapter", None) is not None
        is_les = bool(getattr(calculator, "_is_mace_les", False))
        is_field = bool(calculator._has_native_field_coupling())
        keys = ["energy"]
        if not is_polar:
            keys.append("energies")
        keys.append("forces")
        if "stress" in properties:
            keys.append("stress")
        if is_field:
            if "node_energy" in calculator.results:
                keys.append("node_energy")
            if "polarization" in properties:
                keys.append("polarization")
        if is_les:
            keys.extend(("les_energy", "mace_les_energy", "latent_charges"))
        if is_polar and "dipole" in properties:
            keys.append("dipole")
        result = {
            key: float(calculator.results[key])
            if key in ("energy", "les_energy", "mace_les_energy")
            else np.array(calculator.results[key], copy=True)
            for key in keys
            if key in calculator.results
        }
        # calculate() filters unrequested fields after corrections. The batch
        # API always pairs free_energy with the final, corrected energy.
        if "energy" in result:
            result["free_energy"] = result["energy"]
        return result


def evaluate_batch(calculator, structures, properties=("energy", "forces")):
    """Evaluate ``structures`` as one joined batch on ``calculator``.

    Returns one result dictionary per structure in input order with
    ``energy``, ``free_energy``, ``energies`` (for non-polar families), and
    ``forces``, plus ``stress`` (ASE Voigt 6) when requested and family-specific
    outputs (``polarization``/``node_energy`` for ``MACEField``,
    ``les_energy``/``mace_les_energy``/``latent_charges`` for ``MACELES``,
    ``dipole`` for ``MACE_Polar``). With corrections, only requested additive
    fields are returned, with ``free_energy`` alongside ``energy``.
    Caller ``Atoms`` are never mutated and never retain batch state.
    """

    properties = _normalize_properties(properties, calculator)
    structures = list(structures)
    if not structures:
        return []
    _validate_structures(structures)
    arm = _admit_route(calculator)
    if calculator.alchemical is None:
        _admit_structures(calculator, arm, structures, properties)
    return _JoinedBatch(calculator, neighbor_cache_size=0).evaluate_joined(
        structures, properties, arm
    )
