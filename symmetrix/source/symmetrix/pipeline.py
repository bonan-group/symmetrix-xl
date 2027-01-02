"""Public pipeline development sessions over the native MH0/MH1 cursors.

``Pipeline`` is a configured model, target, precision, private override cache,
candidate neighbor skin, and set of pending stage sources.  ``prepare`` compiles
the complete model-aware artifact set and returns an independent, thread-confined
``PipelineSession`` at ``initial``.  The session steps the native cursor,
publishes final results, resets without recompiling, and inspects logical state
without downloading a whole state payload.

The neighbor graph is built at the model cutoff plus ``neighbor_skin``.  A
Foundation cursor retains that candidate topology and compacts active edges
natively by the model cutoff; MH1 preparation projects the active graph from
the candidates.  A zero skin preserves the original exact-cutoff behavior.

The implementation deliberately keeps artifact and graph preparation in
:mod:`symmetrix.pipeline_artifacts`; this module owns only the public contract.
"""

from __future__ import annotations

import threading
import warnings
import weakref
from copy import deepcopy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self, cast

import numpy as np

from . import family_registry
from . import neighbor_graph
from . import pipeline_artifacts as artifacts
from . import symmetrix as native
from .neighbor_graph import (
    NEIGHBOR_BACKENDS,
    SKIN_REUSE_FRACTION,
    STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS,
    NeighborTopologyReference,
    device_graph_eligible,
    edge_vectors,
    neighbor_topology_reuse,
    use_device_neighbor_graph,
)
from .pipeline_artifacts import RouteInfo
from .staged_options import (
    radial_schedule_variants,
    read_autotune_report,
    read_r1_schedule_report,
    resolve_staged_options,
)

__all__ = [
    "CheckpointReport",
    "NeighborGraphStaleError",
    "Pipeline",
    "PipelineSession",
    "PolarPipelineSession",
    "StaleStateViewError",
]


@dataclass(frozen=True)
class CheckpointReport:
    """One completed semantic transition."""

    checkpoint: str
    executed: bool = True
    memoized: bool = False


@dataclass(frozen=True)
class _Override:
    stage: str
    source_path: Path | None = None
    source_text: str | None = None


# The canonical staged keys this frontend resolves but never threads into a
# session: the calculator's ``execution_staged`` mapping is the surface that
# consumes them, so an explicitly supplied key is refused by name instead of
# being accepted and ignored.
_UNCONSUMED_STAGED_OPTIONS = frozenset(
    (
        "pipeline_walk",
        "node_arena_policy",
        "scratch_budget_bytes",
        "tile_atoms",
        "memory_budget_bytes",
    )
)


def _validate_alchemical_request(
    route: RouteInfo,
    model_data: Mapping[str, Any],
    alchemical: artifacts.AlchemicalGraph | None,
) -> None:
    """Refuse alchemical graphs on unsupported routes before any compilation."""

    if alchemical is None:
        return
    artifacts.validate_alchemical_graph(route, alchemical)
    from .mace_alchemical import validate_alchemical_model

    validate_alchemical_model(
        model_data,
        head=model_data.get("selected_head"),
        allow_field_coupling=route.route == "macefield",
    )


class Pipeline:
    """One frozen development configuration.

    Configuration freezes when the first session is created.  A later override
    requires a new ``Pipeline``; already-created sessions remain valid because
    they own independent evaluators and cursors.  ``neighbor_skin`` is a finite
    nonnegative candidate-list skin in angstrom; the model cutoff alone bounds
    every numerical interaction.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        target: str,
        precision: str,
        cache_root: str | Path | None = None,
        neighbor_skin: float = 0.0,
        staged: Mapping[str, Any] | None = None,
        use_tiled_execution: bool = False,
        mh0_state_policy: str | None = None,
        mh1_node_state_policy: str | None = None,
        model_data: Mapping[str, Any] | None = None,
        mh1_tile_mode: str | None = None,
        mh1_tile_rows: int | None = None,
        mh1_l0_route: str = "auto",
        walk_preparation: Any = None,
        l0_store: Any = None,
        polar_electrostatics: str | None = None,
        polar_pme_mesh: tuple[int, int, int] | None = None,
        polar_pme_order: int | None = None,
    ) -> None:
        if (
            isinstance(neighbor_skin, bool)
            or not np.isscalar(neighbor_skin)
            or not np.isfinite(neighbor_skin)
            or neighbor_skin < 0.0
        ):
            raise ValueError("neighbor_skin must be a finite non-negative number.")
        # The model-side walk preparation. It is a function of the model and
        # precision alone, so it is built once per Pipeline (or supplied by a
        # caller that already admitted one) and shared by every session this
        # Pipeline prepares. At 5,000 atoms building it costs 7.07 s.
        self._walk_preparation = walk_preparation
        # The prepared layer-0 entries for this bundle. Shared like the walk
        # preparation: the entries are keyed by the model identity, sorted
        # species vocabulary, and precision, and only their workspace binding
        # is per session.
        self._l0_store = l0_store
        self._model_path, self._model_data = artifacts.load_model(
            model, model_data=model_data
        )
        self._route = artifacts.resolve_route(self._model_data)
        self._polar_options = {
            name: value
            for name, value in (
                ("polar_electrostatics", polar_electrostatics),
                ("polar_pme_mesh", polar_pme_mesh),
                ("polar_pme_order", polar_pme_order),
            )
            if value is not None
        }
        if self._route.route == "polar":
            if walk_preparation is not None or l0_store is not None:
                raise ValueError("Polar transactions own their native walk preparation")
            if (
                model_data is not None
                and self._model_data != artifacts.load_model(model)[1]
            ):
                raise ValueError("Polar model_data must match the model file")
        elif self._polar_options:
            raise ValueError("Polar electrostatics options require a MACE_Polar model")
        if (
            self._route.cursor_family == "mh1"
            and len(self._model_data["interactions"]) != 2
        ):
            raise ValueError(
                "MH1 lockstep Pipeline sessions require two interactions. "
                "Use Symmetrix(execution_pipeline='staged') for the native "
                "one- or three-interaction transaction."
            )
        if mh0_state_policy is not None and self._route.cursor_family != "foundation":
            raise ValueError(
                "mh0_state_policy applies to the MH-0 foundation routes; the "
                f"{self._route.route!r} route has no MH-0 state policy"
            )
        # Resolve the canonical staged request and the deprecated keywords
        # through the option table the model's family entry declares, so a
        # knob belonging to another family is refused by name and every
        # unrequested knob takes the declared default.  Pipeline imports the
        # registry, never a family module.
        if staged is None:
            request: dict[str, Any] = {}
        elif isinstance(staged, Mapping):
            request = dict(staged)
        else:
            raise ValueError(
                "staged must be a mapping of the family's staged option names "
                f"to values, not {type(staged).__name__}."
            )
        for keyword, canonical, value in (
            ("mh0_state_policy", "state_policy", mh0_state_policy),
            ("mh1_node_state_policy", "node_state_policy", mh1_node_state_policy),
            ("mh1_tile_mode", "tile_mode", mh1_tile_mode),
            ("mh1_tile_rows", "tile_rows", mh1_tile_rows),
            ("mh1_l0_route", "l0_route", mh1_l0_route),
        ):
            # "auto" is the tiling route's default spelling, so it is not an
            # explicit request and does not warn.
            if value is None or (keyword == "mh1_l0_route" and value == "auto"):
                continue
            if keyword == "mh1_tile_mode" and self._route.cursor_family == "foundation":
                raise ValueError(
                    "family 'mace' declares no deprecated staged option "
                    "'mh1_tile_mode'; pass 'tile_mode' through Symmetrix "
                    "execution_staged instead."
                )
            if canonical in request:
                raise ValueError(
                    f"the staged option {canonical!r} was passed both through "
                    f"staged and as its deprecated keyword {keyword!r}; pass "
                    "the canonical key once."
                )
            warnings.warn(
                f"{keyword} is deprecated; pass {canonical!r} through staged instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            request[canonical] = value
        if not isinstance(use_tiled_execution, bool):
            raise ValueError("use_tiled_execution must be a bool.")
        if use_tiled_execution:
            if self._route.cursor_family == "foundation":
                raise ValueError(
                    "Pipeline use_tiled_execution=True requires an MH1 cursor"
                )
            if request.setdefault("tile_mode", "tiled") != "tiled":
                raise ValueError(
                    "use_tiled_execution=True conflicts with "
                    f"tile_mode={request['tile_mode']!r}"
                )
        entry = family_registry.declared_registry().by_key(self._route.family_key)
        self._entry = entry
        resolved = resolve_staged_options(entry, request, aliases={})
        # ``request`` holds exactly the explicitly supplied keys -- the
        # mapping plus the folded deprecated keywords, never a default the
        # table filled in.  The keys below resolve through the family
        # table but no session this frontend prepares consumes them, so an
        # explicit one is refused by name instead of being accepted and
        # ignored.
        unconsumed = _UNCONSUMED_STAGED_OPTIONS.intersection(request)
        if unconsumed:
            key = sorted(unconsumed)[0]
            raise ValueError(
                f"the staged option {key!r} is not consumed by Pipeline; "
                "pass it through the calculator's execution_staged mapping "
                "to set it"
            )
        if resolved.get("tile_mode") in ("tile-v3", "tile-v4"):
            raise ValueError(
                f"tile_mode={resolved['tile_mode']!r} is not consumed by "
                "Pipeline; pass it through Symmetrix(..., "
                "execution_pipeline='staged', execution_staged=...) instead"
            )
        self._radial_variants = radial_schedule_variants(
            resolved.get("r1_schedule", "auto"),
            resolved.get("autotune", False),
            target=target,
            precision=precision,
            single_layer=self._route.is_single_layer,
            deterministic=resolved.get("deterministic", False),
            stage_variants=resolved.get("stage_variants"),
        )
        if self._radial_variants:
            resolved["stage_variants"] = {
                **(resolved["stage_variants"] or {}),
                **self._radial_variants,
            }
        if self._route.route == "polar":
            if request.get("l0_route", "auto") != "auto":
                raise ValueError("Polar transactions own the layer-0 route")
            self._polar_staged = {key: resolved[key] for key in request}
        self.staged_options = resolved
        # An unrequested knob keeps this Pipeline's own unset default rather
        # than the option table's, so a family-neutral default never overrides
        # the carrier's memory-space or tiling default.
        self._mh0_state_policy = (
            resolved["state_policy"] if "state_policy" in request else None
        )
        self.mh1_node_state_policy = (
            resolved["node_state_policy"] if "node_state_policy" in request else None
        )
        self.mh1_tile_mode = resolved["tile_mode"] if "tile_mode" in request else None
        self.mh1_tile_rows = resolved["tile_rows"] if "tile_rows" in request else None
        self.mh1_l0_route = resolved["l0_route"] if "l0_route" in request else "auto"
        self.neighbor_skin = float(neighbor_skin)
        self.target = target
        self.precision = precision
        self.cache_root = cache_root
        self._overrides: dict[str, _Override] = {}
        self._frozen = False
        self._lock = threading.RLock()
        self._closed = False

    @property
    def model(self) -> Path:
        return self._model_path

    @property
    def route(self) -> str:
        return self._route.route

    @property
    def frozen(self) -> bool:
        return self._frozen

    def override_stage(
        self,
        name: str,
        *,
        source: str | Path | None = None,
        source_text: str | None = None,
    ) -> None:
        """Register or replace one pending stage source override.

        Exactly one of ``source`` (a file path read at preparation) and
        ``source_text`` (literal text) is required.  Repeated calls for the same
        stage replace the pending source; the latest one wins.  Nothing is
        compiled here: compilation happens during ``prepare`` so an error names
        the stage and leaves no session behind.
        """

        with self._lock:
            if self._closed:
                raise RuntimeError("this Pipeline is closed")
            if self._frozen:
                raise RuntimeError(
                    "pipeline configuration is frozen after its first session; "
                    "create a new Pipeline to change a stage override"
                )
            if self.route == "polar":
                raise ValueError("Polar transactions do not support stage overrides")
            artifacts.validate_stage(self._route, name)
            if (source is None) == (source_text is None):
                raise ValueError(
                    "override_stage requires exactly one source form: pass "
                    "source=<path> or source_text=<text>, not both or neither"
                )
            if source is not None:
                path = Path(source).expanduser()
                if not path.is_file():
                    raise ValueError(
                        f"stage {name!r} source path {path} is not a readable file"
                    )
                override = _Override(stage=name, source_path=path)
            else:
                if not isinstance(source_text, str) or not source_text.strip():
                    raise ValueError(
                        f"stage {name!r} source_text must be nonempty text"
                    )
                override = _Override(stage=name, source_text=source_text)
            artifacts.validate_cache_root(self.cache_root, has_overrides=True)
            self._overrides[name] = override

    def prepare(
        self,
        graph: Any,
        *,
        electric_field: Any = None,
        handle: artifacts.EvaluatorHandle | None = None,
        prepared: artifacts.PreparedArtifacts | None = None,
        packet_extents: Any = None,
        volume: float | None = None,
        neighbor_backend: str = "host",
        alchemical: artifacts.AlchemicalGraph | None = None,
    ) -> PipelineSession | PolarPipelineSession:
        """Compile, admit, prepare, and return one independent session.

        A caller that already owns an admitted evaluator and bundle - the staged
        calculator - passes ``handle``, ``prepared``, and ``packet_extents`` to
        share them instead of compiling and loading a second copy.  The session
        then never releases that evaluator; the owner does.  ``volume``
        overrides the reverse chain's stress denominator, which the staged MH-1
        route takes from the model's effective cell volume rather than ASE's.
        """

        with self._lock:
            if self._closed:
                raise RuntimeError("this Pipeline is closed")
            _validate_alchemical_request(self._route, self._model_data, alchemical)
            if self.route == "polar":
                if any(
                    value is not None
                    for value in (handle, prepared, packet_extents, volume)
                ):
                    raise ValueError(
                        "Polar transactions own their evaluator, artifacts and volume"
                    )
                artifacts.validate_target_precision(
                    self._route, self.target, self.precision
                )
                cache = artifacts.validate_cache_root(
                    self.cache_root, has_overrides=False
                )
                field = (
                    None
                    if electric_field is None
                    else artifacts.validate_field(self._route, electric_field)
                )
                session = PolarPipelineSession(
                    self, graph, field, neighbor_backend, cache
                )
                self._frozen = True
                return session
            if handle is None and (prepared is not None or packet_extents is not None):
                raise ValueError(
                    "prepare accepts prepared artifacts and packet extents only "
                    "together with the handle that owns them"
                )
            if handle is not None and prepared is None:
                raise ValueError(
                    "prepare requires the admitted prepared artifacts when a "
                    "handle is supplied"
                )
            if handle is None:
                target, precision = artifacts.validate_target_precision(
                    self._route, self.target, self.precision
                )
            else:
                target, precision = self.target, self.precision
            field = artifacts.validate_field(self._route, electric_field)
            cache_root = artifacts.validate_cache_root(
                self.cache_root, has_overrides=bool(self._overrides)
            )
            overrides = dict(self._overrides)
            owns_handle = handle is None
            try:
                if handle is None:
                    handle = artifacts.make_evaluator(
                        self._model_path,
                        self._model_data,
                        self._route,
                        target=target,
                        precision=precision,
                        cache_root=cache_root,
                    )
                    if self._mh0_state_policy is not None:
                        # A pinned request on every session evaluator: the
                        # staged default never overrides an explicit value.
                        handle.evaluator._set_mh0_state_policy(self._mh0_state_policy)
                    prepared, packet_extents = artifacts.prepare_staged_artifacts(
                        handle,
                        self._model_path,
                        self._model_data,
                        self._route,
                        self._entry,
                        target=target,
                        precision=precision,
                        cache_root=cache_root,
                        overrides=overrides,
                        stage_variants=self.staged_options.get("stage_variants"),
                        compile_policy=(
                            self.staged_options.get("compile_policy")
                            or "prepare-on-miss"
                        ),
                        policy_cell=self.staged_options.get("policy_cell"),
                        deterministic=bool(
                            self.staged_options.get("deterministic", False)
                        ),
                    )
                elif self._radial_variants:
                    raise ValueError(
                        "a session prepared over a shared handle cannot apply "
                        "r1_schedule or autotune overrides; the owner admits its own bundle"
                    )
                elif overrides:
                    raise ValueError(
                        "a session prepared over a shared handle cannot apply "
                        "stage source overrides; the owner admits its own bundle"
                    )
                elif self._route.cursor_family == "mh1" and packet_extents is None:
                    raise ValueError(
                        "an MH-1 session over a shared handle requires the "
                        "owner's packet extents"
                    )
                if self._route.cursor_family == "foundation":
                    resolved_backend = _resolve_neighbor_backend(
                        handle.evaluator,
                        neighbor_backend,
                        graph,
                        self.neighbor_skin,
                        alchemical=alchemical,
                    )
                    cursor_graph = artifacts.prepare_graph(
                        handle,
                        self._model_data,
                        self._route,
                        graph,
                        neighbor_skin=self.neighbor_skin,
                        neighbor_backend=(
                            "kokkos" if resolved_backend == "device" else "host"
                        ),
                        alchemical=alchemical,
                    )
                    if alchemical is not None:
                        node_weights, edge_weights = (
                            alchemical.topology.resolve_weights(alchemical.slot_weights)
                        )
                        handle.evaluator._set_alchemical_weights(
                            cursor_graph.generation, node_weights, edge_weights
                        )
                else:
                    cursor_graph = artifacts.prepare_graph(
                        handle,
                        self._model_data,
                        self._route,
                        graph,
                        neighbor_skin=self.neighbor_skin,
                    )
                if volume is not None:
                    if not np.isfinite(volume) or volume <= 0.0:
                        raise ValueError(
                            "volume must be a positive finite stress denominator"
                        )
                    cursor_graph = replace(cursor_graph, volume=float(volume))
                if self._route.cursor_family == "foundation" and bool(
                    getattr(handle.evaluator, "use_tiled_execution", False)
                ):
                    # The tiled walk sizes its row slabs to the tile before
                    # creating its own cursor; eagerly constructing a full-graph
                    # cursor here would size the workspace to the whole graph.
                    cursor, carrier = None, None
                else:
                    cursor, carrier = artifacts.make_session_cursor(
                        self._entry,
                        handle,
                        self._model_data,
                        cursor_graph,
                        precision=precision,
                        packet_extents=packet_extents,
                        node_state_policy=self.mh1_node_state_policy,
                        tile_mode=self.mh1_tile_mode,
                        tile_rows=self.mh1_tile_rows,
                        l0_route=self.mh1_l0_route,
                        preparation=(
                            self._mh1_walk_preparation(precision)
                            if self._route.cursor_family == "mh1"
                            else None
                        ),
                        l0_store=self._l0_store,
                        field=field,
                    )
            except Exception:
                if owns_handle and handle is not None:
                    _release_handle(handle)
                raise
            session = PipelineSession(
                pipeline=self,
                handle=handle,
                prepared=prepared,
                cursor=cursor,
                carrier=carrier,
                graph=cursor_graph,
                field=field,
                route=self._route,
                owns_handle=owns_handle,
                alchemical=alchemical,
            )
            self._frozen = True
            return session

    def _mh1_walk_preparation(self, precision: str):
        """The MH-1 walk preparation for this Pipeline, built at most once.

        The preparation's tables, fingerprints, and product projections come
        from the model and the precision, never from the graph, so every
        session this Pipeline prepares shares one. A supplied preparation is
        used as given; its precision must match the session's, which
        ``make_mh1_cursor`` enforces.
        """

        preparation = self._walk_preparation
        if preparation is not None:
            return preparation
        from .mh1_pipeline_walk import prepare_walk

        preparation = prepare_walk(self._model_data, precision=precision)
        with self._lock:
            self._walk_preparation = preparation
        return preparation

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._overrides.clear()


def _release_handle(handle: artifacts.EvaluatorHandle) -> None:
    if handle.calculator is not None:
        handle.calculator.evaluator = None
    handle.evaluator = None
    handle.calculator = None


def _same_field(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    """Report whether two validated field requests are the same request."""

    if left is None or right is None:
        return left is None and right is None
    return np.array_equal(left, right)


def _resolve_neighbor_backend(
    evaluator: Any,
    request: str,
    atoms: Any,
    skin: float,
    *,
    alchemical: artifacts.AlchemicalGraph | None = None,
) -> str:
    """Resolve a neighbor-backend request to the graph builder it selects.

    The rules are the staged route's: ``host`` never takes the native builder,
    ``kokkos`` takes it only for a fully periodic direct native-geometry graph
    with a positive skin, and ``automatic`` takes it on an accelerator
    execution space at any cell size.  An expanded alchemical graph comes from
    the host neighbor list, so it always resolves to ``host``.
    """

    if request not in NEIGHBOR_BACKENDS:
        choices = ", ".join(sorted(NEIGHBOR_BACKENDS))
        raise ValueError(f"neighbor_backend must be one of {choices}; got {request!r}.")
    if alchemical is not None or request == "host":
        return "host"
    cell = np.asarray(atoms.cell, dtype=np.float64).reshape((3, 3))
    pbc = np.asarray(atoms.pbc, dtype=bool)
    fully_periodic = False
    if np.all(pbc):
        try:
            np.linalg.inv(cell)
            fully_periodic = True
        except np.linalg.LinAlgError:
            fully_periodic = False
    device_profile_supported = (
        getattr(evaluator, "factorized_execution_profile", "direct_fixed_weight")
        == "direct_fixed_weight"
        # A stateful profile (the execution observer) keeps the host builder:
        # native construction prepares only the direct schedule.
        and not getattr(evaluator, "factorized_observer_enabled", False)
    )
    eligible = device_graph_eligible(
        # Whole-module admits the device graph only with a positive skin, so
        # automatic at a zero skin keeps the host graph here too.
        allow_device_neighbor_graph=skin > 0.0,
        native_geometry=True,
        fully_periodic=fully_periodic,
        streamed_edges_mode=getattr(evaluator, "streamed_edges_mode", None),
        builder_callable=callable(
            getattr(evaluator, "_prepare_periodic_factorized_graph", None)
        ),
        device_profile_supported=device_profile_supported,
    )
    if request == "kokkos":
        if skin <= 0.0:
            raise RuntimeError(
                "SYMMETRIX_NEIGHBOR_BACKEND=kokkos requires a positive "
                "neighbor_skin and native prepared geometry."
            )
        if not device_profile_supported:
            raise RuntimeError(
                "SYMMETRIX_NEIGHBOR_BACKEND=kokkos requires the "
                "direct_fixed_weight execution profile; the native periodic "
                "builder prepares only the direct-profile source schedule."
            )
        if not eligible:
            raise RuntimeError(
                "SYMMETRIX_NEIGHBOR_BACKEND=kokkos requires fully periodic "
                "direct Kokkos execution with native geometry support."
            )
    execution_space = getattr(native, "_kokkos_default_execution_space", lambda: None)()
    if not use_device_neighbor_graph(
        request,
        eligible,
        len(atoms),
        execution_space,
        minimum_atoms=STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS,
    ):
        return "host"
    return "device"


def _topology_reference(
    atoms: Any, positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray
) -> NeighborTopologyReference | None:
    """Snapshot the geometry a candidate topology was built for."""

    try:
        fractional = positions @ np.linalg.inv(cell)
    except np.linalg.LinAlgError:
        # A singular cell has no fractional coordinates, so the session
        # rebuilds the host graph on every evaluation.
        return None
    return NeighborTopologyReference(
        atomic_numbers=np.array(atoms.numbers, dtype=int, copy=True),
        pbc=np.array(pbc, copy=True),
        topology_cell=np.array(cell, copy=True),
        topology_reference_positions=np.array(positions, copy=True),
        topology_fractional_positions=fractional,
        cell=np.array(cell, copy=True),
        reference_positions=np.array(positions, copy=True),
    )


class StaleStateViewError(RuntimeError):
    """A host state view outlived the transition that invalidated it."""


class NeighborGraphStaleError(RuntimeError):
    """A geometry update exceeded the prepared neighbor skin."""


class _GuardedStateArray(np.lib.mixins.NDArrayOperatorsMixin):
    """Zero-copy host indexing/slicing with checked NumPy conversion.

    NumPy strips an ndarray subclass in ``asarray`` without calling its
    ``__array__`` method. This proxy therefore owns the public boundary:
    element access remains a view, while explicit conversion returns durable
    storage and never leaks an unchecked alias of the cursor's workspace.
    """

    __array_priority__ = 1000

    def __init__(self, array, session_ref, cursor, token):
        self._array = np.asarray(array)
        self._session = session_ref
        self._cursor = cursor
        self._token = int(token)

    def _check(self) -> None:
        session = self._session()
        if (
            session is None
            or session._closed
            or session._cursor is not self._cursor
            or int(self._cursor._state_field_token()) != self._token
        ):
            raise StaleStateViewError(
                "this host state view is stale; the next step, reset, or "
                "swap_stage invalidates it (copy the array to retain it)"
            )

    def _checked_array(self):
        self._check()
        return self._array

    def _wrap_result(self, result):
        if isinstance(result, np.ndarray) and np.shares_memory(result, self._array):
            return _GuardedStateArray(result, self._session, self._cursor, self._token)
        return result

    @property
    def dtype(self):
        return self._checked_array().dtype

    @property
    def shape(self):
        return self._checked_array().shape

    @property
    def strides(self):
        return self._checked_array().strides

    @property
    def ndim(self):
        return self._checked_array().ndim

    @property
    def size(self):
        return self._checked_array().size

    @property
    def flags(self):
        return self._checked_array().flags

    def __len__(self):
        return len(self._checked_array())

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError(
                "a guarded host state view cannot honor copy=False without "
                "exposing unchecked native storage; request a durable copy"
            )
        return np.array(self._checked_array(), dtype=dtype, copy=True)

    def view(self, dtype=None):
        array = self._checked_array()
        return self._wrap_result(array.view() if dtype is None else array.view(dtype))

    def copy(self, order="C"):
        return self._checked_array().copy(order=order)

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        del subok
        result = self._checked_array().astype(dtype, order, casting, False, copy)
        return self._wrap_result(result)

    def reshape(self, *shape, order="C"):
        return self._wrap_result(self._checked_array().reshape(*shape, order=order))

    def transpose(self, *axes):
        return self._wrap_result(self._checked_array().transpose(*axes))

    @property
    def T(self):
        return self._wrap_result(self._checked_array().T)

    def ravel(self, order="C"):
        return self._wrap_result(self._checked_array().ravel(order=order))

    def flatten(self, order="C"):
        return self._checked_array().flatten(order=order)

    def squeeze(self, axis=None):
        array = self._checked_array()
        return self._wrap_result(
            array.squeeze() if axis is None else array.squeeze(axis)
        )

    @property
    def real(self):
        return self._wrap_result(self._checked_array().real)

    @property
    def imag(self):
        return self._wrap_result(self._checked_array().imag)

    def _reduce(self, name, *args, **kwargs):
        result = getattr(self._checked_array(), name)(*args, **kwargs)
        return self._wrap_result(result)

    def sum(self, *args, **kwargs):
        return self._reduce("sum", *args, **kwargs)

    def mean(self, *args, **kwargs):
        return self._reduce("mean", *args, **kwargs)

    def min(self, *args, **kwargs):
        return self._reduce("min", *args, **kwargs)

    def max(self, *args, **kwargs):
        return self._reduce("max", *args, **kwargs)

    def item(self, *args):
        return self._checked_array().item(*args)

    def tolist(self):
        return self._checked_array().tolist()

    def __bool__(self):
        return bool(self._checked_array())

    def __getitem__(self, key):
        return self._wrap_result(self._checked_array()[key])

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        kwargs = dict(kwargs)
        outputs = kwargs.get("out")
        if outputs is not None:
            kwargs["out"] = tuple(
                value._checked_array()
                if isinstance(value, _GuardedStateArray)
                else value
                for value in outputs
            )
        unwrapped = tuple(
            value._checked_array() if isinstance(value, _GuardedStateArray) else value
            for value in inputs
        )
        return getattr(ufunc, method)(*unwrapped, **kwargs)


@dataclass
class _CandidateVectors:
    """Materialize the diagnostic candidate rows only when inspected."""

    positions: np.ndarray
    cell: np.ndarray
    receivers: np.ndarray
    sources: np.ndarray
    shifts: np.ndarray

    @property
    def size(self):
        return 3 * self.sources.size

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("candidate vectors require materialization")
        xyz = edge_vectors(
            self.positions, self.cell, self.receivers, self.sources, self.shifts
        )
        return np.asarray(xyz.reshape(-1), dtype=dtype)


class _SessionLifecycle:
    def __enter__(self) -> Self:
        self._check_thread()
        self._check_closed()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _check_thread(self) -> None:
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError(
                "PipelineSession is confined to the thread that prepared it; "
                "prepare a new session on this thread instead"
            )

    def _check_closed(self) -> None:
        if self._closed:
            raise RuntimeError("PipelineSession is closed")

    def _operation(self):
        self._check_thread()
        self._check_closed()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent PipelineSession operations are unsupported")
        return _Operation(self)


class PolarPipelineSession(_SessionLifecycle):
    """An independent Polar evaluator with one coupled forward/reverse checkpoint."""

    family = "polar"
    checkpoints = ("finalize",)

    def __init__(
        self,
        pipeline: Pipeline,
        atoms: Any,
        field: np.ndarray | None,
        neighbor_backend: str,
        cache_root: Path | None,
    ):
        from .calculator import Symmetrix

        self._owner_thread = threading.get_ident()
        self._lock = threading.Lock()
        self._closed = False
        self._route = pipeline._route
        self._target = pipeline.target
        self._atoms = atoms.copy()
        self._field = field
        self._final_result = None
        self._backend = neighbor_backend
        if neighbor_backend not in NEIGHBOR_BACKENDS:
            raise ValueError(f"unsupported Polar neighbor_backend {neighbor_backend!r}")
        with artifacts._private_jit_cache(cache_root):
            calculator = Symmetrix(
                str(pipeline.model),
                dtype=pipeline.precision,
                execution_pipeline="staged",
                execution_staged=pipeline._polar_staged,
                use_tiled_execution=pipeline.mh1_tile_mode == "tiled",
                neighbor_skin=pipeline.neighbor_skin,
                **pipeline._polar_options,
            )
        if not (
            calculator._polar_pipeline_active
            and calculator.staged_target == self._target
            and calculator.evaluator.mh1_pipeline_bundle_ready
            and calculator.evaluator.mh1_pipeline_module_count
            == len(self._route.stage_order)
        ):
            calculator.close()
            raise RuntimeError(
                "Polar session requires the complete native staged backbone"
            )
        self._calculator = calculator
        self._calculator._pipeline_neighbor_backend = neighbor_backend
        self._prepared = replace(
            calculator._mh1_pipeline_prepared, cache_root=cache_root
        )

    @property
    def stages(self) -> tuple[str, ...]:
        return self._route.stage_order

    @property
    def bundle(self) -> artifacts.PreparedArtifacts:
        return self._prepared

    @property
    def position(self) -> str:
        return "finalize" if self.finished else "initial"

    @property
    def finished(self) -> bool:
        with self._operation():
            return self._final_result is not None

    def target_backend(self) -> str:
        return self._target

    def _run(self) -> None:
        self._final_result = None
        calculator = self._calculator
        calculator.electric_field = self._field
        calculator.calculate(
            self._atoms, properties=["energy", "forces", "stress", "dipole"]
        )
        if not calculator.evaluator.mh1_last_evaluation_ran_walk:
            raise RuntimeError("Polar evaluation did not execute the staged backbone")
        self._final_result = deepcopy(calculator.results)

    def evaluate(
        self,
        atoms: Any,
        *,
        electric_field: Any = None,
        neighbor_backend: str | None = None,
        alchemical: artifacts.AlchemicalGraph | None = None,
    ) -> dict[str, Any]:
        """Replace the input and run the full transaction on the retained evaluator."""
        with self._operation():
            if alchemical is not None:
                artifacts.validate_alchemical_graph(self._route, alchemical)
            if neighbor_backend is not None and neighbor_backend != self._backend:
                raise ValueError(
                    "Prepare a new Polar session to change neighbor_backend"
                )
            field = (
                None
                if electric_field is None
                else artifacts.validate_field(self._route, electric_field)
            )
            self._atoms = atoms.copy()
            self._field = field
            self._run()
            return deepcopy(self._final_result)

    def step(self) -> CheckpointReport:
        with self._operation():
            if self._final_result is not None:
                raise StopIteration
            self._run()
            return CheckpointReport("finalize")

    def run_until(self, name: str) -> CheckpointReport:
        with self._operation():
            if name != "finalize":
                raise ValueError("Polar exposes only the finalize checkpoint")
            if self._final_result is not None:
                raise ValueError(
                    "Polar session already reached finalize. Call reset first."
                )
            self._run()
            return CheckpointReport("finalize")

    def finalize(self) -> dict[str, Any]:
        """Return a private result copy, completing the prepared evaluation if needed."""
        with self._operation():
            if self._final_result is None:
                self._run()
            return deepcopy(self._final_result)

    def reset(self) -> None:
        with self._operation():
            self._final_result = None

    def state_summary(self) -> dict[str, Any]:
        with self._operation():
            return {
                "family": self.family,
                "backend": self._target,
                "finished": self._final_result is not None,
                "stage_count": len(self.stages),
                "solver": deepcopy(self._calculator.polar_electrostatics_diagnostics),
            }

    def state_array(self, name: str) -> Any:
        with self._operation():
            raise ValueError("Polar transactions expose final results only")

    def swap_stage(self, name: str, **kwargs) -> None:
        with self._operation():
            raise ValueError("Polar transactions do not support stage swaps")

    def close(self) -> None:
        self._check_thread()
        if self._closed:
            return
        self._calculator.close()
        self._calculator = None
        self._final_result = None
        self._closed = True


class PipelineSession(_SessionLifecycle):
    """One thread-confined evaluator/cursor at ``initial``.

    Native work releases the GIL around each transition.  No Python callback is
    invoked from native code, and every public operation is synchronous.
    """

    def __init__(
        self,
        *,
        pipeline: Pipeline,
        handle: artifacts.EvaluatorHandle,
        prepared: artifacts.PreparedArtifacts,
        cursor: Any,
        carrier: Any,
        graph: artifacts.CursorGraph,
        field: np.ndarray | None,
        route: RouteInfo,
        owns_handle: bool = True,
        alchemical: artifacts.AlchemicalGraph | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._owns_handle = bool(owns_handle)
        self._handle = handle
        self._prepared = (
            prepared
            if owns_handle
            else replace(
                prepared,
                records=prepared.records.copy(),
                full_records=prepared.full_records.copy(),
                generations=prepared.generations.copy(),
            )
        )
        self._stage_swaps: dict[str, dict[str, Any]] = {}
        self._cursor = cursor
        self._carrier = carrier
        self._graph = graph
        self._field = field
        self._route = route
        # The request the prepared graph and cursor answer: a later
        # ``evaluate`` re-prepares only when its geometry, species,
        # periodicity, field, neighbor backend, or alchemical graph differs
        # from these.
        self._prepared_positions = np.array(
            graph.atoms.positions, dtype=np.float64, copy=True
        )
        self._prepared_cell = np.array(
            np.asarray(graph.atoms.cell, dtype=np.float64).reshape((3, 3)), copy=True
        )
        self._prepared_numbers = np.array(graph.atoms.numbers, dtype=int, copy=True)
        self._prepared_pbc = np.array(graph.atoms.pbc, dtype=bool, copy=True)
        self._prepared_backend = "device" if graph.positions_geometry else "host"
        self._prepared_alchemical: artifacts.AlchemicalGraph | None = alchemical
        self._graph_backend = self._prepared_backend
        self._graph_edges = int(graph.candidate_edges)
        self._skin_policy = None
        self._set_device_topology(graph)
        self._device_generation = (
            int(graph.generation)
            if graph.positions_geometry and graph.generation is not None
            else 0
        )
        self._host_graph = (
            graph.host_neighbor_graph
            if not graph.positions_geometry and alchemical is None
            else None
        )
        self._host_topology: NeighborTopologyReference | None = (
            _topology_reference(
                graph.atoms,
                self._prepared_positions,
                self._prepared_cell,
                self._prepared_pbc,
            )
            if self._host_graph is not None
            else None
        )
        self._alchemical_weight_identity: tuple[int | None, int | None] | None = (
            (graph.generation, graph.alchemical_version)
            if alchemical is not None
            else None
        )
        self._cursor_reuse_key = (
            self._make_cursor_key(graph, field) if cursor is not None else None
        )
        self._owner_thread = threading.get_ident()
        self._lock = threading.Lock()
        self._closed = False
        self._final_result: dict[str, Any] | None = None
        self._failure: BaseException | None = None
        self._cartesian_shifts_ready = False
        self._reuse_reference_positions: np.ndarray | None = None
        self._reuse_cell: np.ndarray | None = None
        self._topology_reference_positions: np.ndarray | None = None
        self._topology_cell: np.ndarray | None = None
        self._topology_fractional_positions: np.ndarray | None = None
        if route.route == "mh1":
            payload = graph.payload
            reference_positions = np.array(
                payload["reference_positions"], dtype=np.float64, copy=True
            )
            topology_cell = np.array(payload["cell"], dtype=np.float64, copy=True)
            topology_inverse_cell = np.asarray(
                payload["inverse_cell"], dtype=np.float64
            )
            payload["reference_positions"] = reference_positions
            payload["reference_xyz"] = _CandidateVectors(
                reference_positions,
                topology_cell,
                payload["candidate_receivers"],
                payload["candidate_sources"],
                payload["candidate_shifts"],
            )
            self._reuse_reference_positions = reference_positions
            self._reuse_cell = topology_cell.copy()
            self._topology_reference_positions = reference_positions.copy()
            self._topology_cell = topology_cell
            self._topology_fractional_positions = np.ascontiguousarray(
                reference_positions @ topology_inverse_cell, dtype=np.float64
            )

    # -- lifecycle -----------------------------------------------------
    def close(self) -> None:
        self._check_thread()
        if self._closed:
            return
        self._closed = True
        self._cursor = None
        self._carrier = None
        self._handle.mh1_layer_tables = None
        self._handle.mh1_spline_store = None
        if self._owns_handle:
            _release_handle(self._handle)

    def update_geometry(self, positions, cell=None, *, volume=None) -> None:
        """Advance the retained MH-1 graph to a new in-skin geometry.

        The candidate topology, compiled artifacts, and workspace survive;
        only the positions (and optionally the cell) move.  A geometry the
        prepared skin no longer covers raises :class:`NeighborGraphStaleError`
        and leaves the session untouched.  ``volume`` is the reverse chain's
        stress denominator for a cell update; the MH-1 consumer passes the
        model's effective cell volume, which is not ASE's for a zero-volume
        cell.  Without a cell update the prepared denominator stands.
        """

        with self._operation():
            if self._route.route != "mh1":
                raise RuntimeError(
                    "update_geometry is only supported on the staged MH-1 "
                    "route; prepare a new session for this graph"
                )
            if not hasattr(self._cursor, "update_geometry"):
                raise RuntimeError(
                    "the native cursor does not support geometry updates"
                )
            positions = np.asarray(positions, dtype=np.float64)
            if positions.ndim != 2 or positions.shape[1] != 3:
                raise ValueError("positions must be an (N, 3) array")
            if not np.all(np.isfinite(positions)):
                raise ValueError("positions must be finite")
            graph = self._graph
            payload = graph.payload
            nodes = int(payload["nodes"])
            if positions.shape[0] != nodes:
                raise ValueError(f"positions must have one row per node ({nodes} rows)")
            if graph.neighbor_skin <= 0.0:
                raise NeighborGraphStaleError(
                    "a zero-skin graph refuses every geometry update; "
                    "prepare a new session"
                )
            pbc = np.asarray(payload["pbc"], dtype=bool)
            previous_cell = np.asarray(payload["cell"], dtype=np.float64)
            previous_inverse_cell = np.asarray(
                payload["inverse_cell"], dtype=np.float64
            )
            if cell is None:
                current_cell = previous_cell
                current_inverse_cell = previous_inverse_cell
            else:
                current_cell = np.asarray(cell, dtype=np.float64).reshape((3, 3))
                if not np.all(np.isfinite(current_cell)):
                    raise ValueError("cell must be finite")
                if bool(np.any(pbc)):
                    try:
                        current_inverse_cell = np.linalg.inv(current_cell)
                    except np.linalg.LinAlgError as error:
                        raise ValueError(
                            "cell must be invertible when an axis is periodic"
                        ) from error
                else:
                    current_inverse_cell = np.zeros((3, 3), dtype=np.float64)
            atomic_numbers = np.asarray(graph.atoms.numbers, dtype=int)
            reference = NeighborTopologyReference(
                atomic_numbers=atomic_numbers,
                pbc=pbc,
                topology_cell=cast(np.ndarray, self._topology_cell),
                topology_reference_positions=cast(
                    np.ndarray, self._topology_reference_positions
                ),
                topology_fractional_positions=cast(
                    np.ndarray, self._topology_fractional_positions
                ),
                cell=cast(np.ndarray, self._reuse_cell),
                reference_positions=cast(np.ndarray, self._reuse_reference_positions),
            )
            decision = neighbor_topology_reuse(
                reference=reference,
                atomic_numbers=atomic_numbers,
                positions=positions,
                cell=current_cell,
                pbc=pbc,
                cutoff=float(graph.cutoff),
                skin=float(graph.neighbor_skin),
            )
            if not decision.reusable:
                bound = SKIN_REUSE_FRACTION * float(graph.neighbor_skin)
                displacement = (
                    ""
                    if decision.maximum_displacement is None
                    else f"maximum displacement {decision.maximum_displacement:.6g} A, "
                )
                raise NeighborGraphStaleError(
                    "the prepared neighbor graph no longer covers the "
                    f"requested geometry ({displacement}half-skin bound "
                    f"{bound:.6g} A); prepare a new session"
                )
            # A fixed cell needs only the positions after the initial
            # translation upload. Align periodic images per atom so the
            # retained candidate shifts remain valid across boundary moves.
            translations = None
            if decision.cell_changed or not self._cartesian_shifts_ready:
                translations = np.ascontiguousarray(
                    payload["candidate_shifts"] @ current_cell
                ).reshape(-1)
            new_reuse_reference_positions = self._reuse_reference_positions
            if decision.cell_changed:
                new_reuse_reference_positions = np.ascontiguousarray(
                    decision.geometry_reference_positions, dtype=np.float64
                )
            current_positions = np.array(positions, order="C", copy=True)
            if pbc.any():
                images = np.rint(
                    (current_positions - new_reuse_reference_positions)
                    @ current_inverse_cell
                )
                images[:, ~pbc] = 0
                if images.any():
                    current_positions -= images @ current_cell
            if volume is None:
                current_volume = (
                    float(abs(np.linalg.det(current_cell))) if cell is not None else 0.0
                )
            else:
                if not np.isfinite(volume) or volume <= 0.0:
                    raise ValueError(
                        "volume must be a positive finite stress denominator"
                    )
                current_volume = float(volume)
            if self._cursor.position() != "initial":
                self._cursor.reset()
            self._cursor.update_geometry(
                current_positions,
                (
                    None
                    if cell is None
                    else np.ascontiguousarray(current_cell, dtype=np.float64)
                ),
                (
                    None
                    if cell is None
                    else np.ascontiguousarray(current_inverse_cell, dtype=np.float64)
                ),
                None,
                translations,
                current_volume,
                cartesian_shifts=True,
            )
            self._cartesian_shifts_ready = True
            payload["positions"] = current_positions
            payload["reference_positions"] = current_positions
            payload["reference_xyz"].positions = current_positions
            if cell is not None:
                payload["cell"] = current_cell.copy()
                payload["reference_xyz"].cell = payload["cell"]
                payload["inverse_cell"] = np.ascontiguousarray(
                    current_inverse_cell, dtype=np.float64
                )
            if decision.cell_changed:
                self._reuse_reference_positions = new_reuse_reference_positions
                self._reuse_cell = np.array(current_cell, copy=True)
            self._final_result = None
            self._failure = None

    # -- public state --------------------------------------------------
    @property
    def checkpoints(self) -> tuple[str, ...]:
        with self._operation():
            return tuple(self._cursor.checkpoints())

    @property
    def position(self) -> str:
        with self._operation():
            return str(self._cursor.position())

    @property
    def finished(self) -> bool:
        with self._operation():
            return bool(self._finished()) and self._final_result is not None

    @property
    def stages(self) -> tuple[str, ...]:
        """The admitted stage order the route resolved."""

        return tuple(self._route.stage_order)

    @property
    def family(self) -> str:
        """The resolved cursor family: ``"foundation"`` or ``"mh1"``."""

        return self._route.cursor_family

    @property
    def bundle(self) -> artifacts.PreparedArtifacts:
        """The prepared artifact record this session admitted."""

        return self._prepared

    @property
    def graph_backend(self) -> str:
        """``"host"`` or ``"device"``: who built the last evaluation's graph."""

        return self._graph_backend

    @property
    def graph_edges(self) -> int:
        """The directed-edge count of the last evaluation's candidate graph."""

        return self._graph_edges

    # -- evaluation ------------------------------------------------------
    def evaluate(
        self,
        atoms: Any,
        *,
        electric_field: Any = None,
        neighbor_backend: str = "automatic",
        alchemical: artifacts.AlchemicalGraph | None = None,
    ) -> dict[str, Any]:
        """Run one complete staged evaluation over ``atoms``.

        The session already owns a prepared graph for the geometry its
        ``Pipeline`` was given.  A request whose geometry, species,
        periodicity, field, neighbor backend, or alchemical graph differs
        from the prepared one replaces that graph and cursor first; a
        request matching it walks the prepared graph again.  The walk runs
        to the ``finalize`` checkpoint and publishes the same
        reduced mapping the staged route returns, with the stress volume.
        """
        return self._evaluate_foundation(
            atoms,
            electric_field=electric_field,
            neighbor_backend=neighbor_backend,
            alchemical=alchemical,
        )

    def _evaluate_foundation(
        self,
        atoms: Any,
        *,
        electric_field: Any,
        neighbor_backend: str,
        alchemical: artifacts.AlchemicalGraph | None,
        configure_launch: Callable[[int], bool] | None = None,
    ) -> dict[str, Any]:
        with self._operation():
            _validate_alchemical_request(
                self._route, self._pipeline._model_data, alchemical
            )
            if self._route.cursor_family != "foundation":
                raise RuntimeError(
                    "PipelineSession.evaluate serves the staged foundation "
                    "route; step an MH-1 session with run_until instead"
                )
            field = artifacts.validate_field(self._route, electric_field)
            backend = _resolve_neighbor_backend(
                self._handle.evaluator,
                neighbor_backend,
                atoms,
                self._graph.neighbor_skin,
                alchemical=alchemical,
            )
            prepared_this_call = False
            evaluator = self._handle.evaluator
            generation_current = self._graph.generation is None or (
                self._graph.generation
                == getattr(evaluator, "factorized_graph_generation", None)
            )
            tiled = bool(getattr(evaluator, "use_tiled_execution", False))
            if (
                not generation_current
                or (not tiled and self._cursor is None)
                or self._evaluation_state_differs(atoms, field, backend, alchemical)
            ):
                self._prepare_evaluation(atoms, field, backend, alchemical)
                prepared_this_call = True
            if configure_launch is not None and configure_launch(self._graph_edges):
                # A new launch policy invalidates the prepared schedules.
                self._cursor = None
                self._carrier = None
                self._cursor_reuse_key = None
                self._prepare_evaluation(atoms, field, backend, alchemical)
                prepared_this_call = True
            if (
                tiled
                and not prepared_this_call
                and self._graph.positions_geometry
                and self._final_result is not None
            ):
                # A tiled walk creates a new native cursor on every call.
                # Its predecessor consumed the positions generation, even
                # when the graph and coordinates have not changed.
                evaluator._prepare_prepared_factorized_positions(
                    np.ascontiguousarray(self._prepared_positions).reshape(-1)
                )
            self._final_result = None
            self._failure = None
            if tiled:
                return self._evaluate_fixed_workspace()
            if not prepared_this_call:
                position = getattr(self._cursor, "position", None)
                if callable(position) and str(position()) != "initial":
                    self._cursor.reset()
            self._cursor.run_all()
            self._capture_observer()
            self._publish_final()
            result = dict(self._final_result or {})
            if self._skin_policy is not None:
                self._skin_policy.age += 1
            result["volume"] = float(self._graph.volume)
            return result

    def _make_cursor_key(
        self, graph: artifacts.CursorGraph, field: np.ndarray | None
    ) -> tuple[int, int, bool, bytes | None] | None:
        evaluator = self._handle.evaluator
        if graph.generation is None or evaluator is None:
            return None
        return (
            id(evaluator),
            int(graph.generation),
            bool(graph.positions_geometry),
            None if field is None else np.asarray(field, dtype=np.float64).tobytes(),
        )

    def _evaluation_state_differs(
        self,
        atoms: Any,
        field: np.ndarray | None,
        backend: str,
        alchemical: artifacts.AlchemicalGraph | None,
    ) -> bool:
        if not self._geometry_matches(atoms):
            return True
        if not np.array_equal(
            np.asarray(atoms.numbers, dtype=int), self._prepared_numbers
        ):
            return True
        if not np.array_equal(np.asarray(atoms.pbc, dtype=bool), self._prepared_pbc):
            return True
        if not _same_field(self._field, field):
            return True
        if backend != self._prepared_backend:
            return True
        if alchemical is None and self._prepared_alchemical is None:
            return False
        if alchemical is None or self._prepared_alchemical is None:
            return True
        return not (
            alchemical.topology is self._prepared_alchemical.topology
            and alchemical.slot_weights == self._prepared_alchemical.slot_weights
            and alchemical.version == self._prepared_alchemical.version
        )

    def _geometry_matches(self, atoms: Any) -> bool:
        """Report whether ``atoms`` is the geometry the prepared graph holds."""

        return np.array_equal(
            np.asarray(atoms.positions, dtype=np.float64), self._prepared_positions
        ) and np.array_equal(
            np.asarray(atoms.cell, dtype=np.float64).reshape((3, 3)),
            self._prepared_cell,
        )

    def _host_candidate_graph(
        self,
        atoms: Any,
        positions: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        numbers: np.ndarray,
    ) -> Any:
        """Return the host candidate topology this evaluation prepares.

        The host branch keeps its candidate topology while the geometry stays
        inside the neighbor skin (or when only the electric field changed on
        identical geometry, species, and periodicity).  ``neighbor_topology_reuse``
        checks atomic numbers and periodicity alongside displacement, so a
        transmutation, periodicity change, singular cell, or zero-skin move
        rebuilds the host neighbor list.
        """

        cutoff = float(self._handle.evaluator.r_cut)
        skin = self._graph.neighbor_skin
        if (
            self._host_graph is not None
            and self._prepared_backend == "host"
            and self._prepared_alchemical is None
            and self._geometry_matches(atoms)
            and np.array_equal(numbers, self._prepared_numbers)
            and np.array_equal(pbc, self._prepared_pbc)
        ):
            return self._host_graph
        # A previous builder may have used a different adaptive width.
        reference = self._host_topology if self._prepared_backend == "host" else None
        if reference is not None and skin > 0.0:
            reuse = neighbor_topology_reuse(
                reference=reference,
                atomic_numbers=numbers,
                positions=positions,
                cell=cell,
                pbc=pbc,
                cutoff=cutoff,
                skin=skin,
                bound_only=True,
            )
            if reuse.reusable:
                return self._host_graph
        if self._skin_policy is not None:
            skin = self._skin_policy.next_width()
        graph = neighbor_graph.build_host_neighbor_graph(atoms, cutoff + skin)
        if self._skin_policy is not None:
            self._skin_policy.built(skin)
        self._host_graph = graph
        self._host_topology = _topology_reference(atoms, positions, cell, pbc)
        return graph

    def _set_device_topology(self, graph: artifacts.CursorGraph) -> None:
        atoms = graph.atoms
        reference = (
            _topology_reference(
                atoms,
                np.asarray(atoms.positions, dtype=np.float64),
                np.asarray(atoms.cell, dtype=np.float64).reshape(3, 3),
                np.asarray(atoms.pbc, dtype=bool),
            )
            if graph.positions_geometry
            else None
        )
        self._device_topology = reference
        self._device_reuse_limit = (
            neighbor_graph.fixed_cell_reuse_limit(
                reference, cutoff=graph.cutoff, skin=graph.neighbor_skin
            )
            if reference is not None
            else None
        )

    def _prepare_device_graph(
        self,
        atoms: Any,
        positions: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        numbers: np.ndarray,
    ) -> artifacts.CursorGraph:
        """Build the native periodic graph, or refresh positions in place."""

        reference = (
            self._device_topology if self._prepared_backend == "device" else None
        )
        reuse_generation = None
        evaluator = self._handle.evaluator
        if (
            reference is not None
            and self._graph.positions_geometry
            and self._device_generation == self._graph.generation
            and self._device_generation == evaluator.factorized_graph_generation
            and neighbor_graph.fixed_cell_reuse_holds(
                self._device_reuse_limit,
                reference=reference,
                atomic_numbers=numbers,
                positions=positions,
                cell=cell,
                pbc=pbc,
                cutoff=float(evaluator.r_cut),
                skin=self._graph.neighbor_skin,
            )
        ):
            # The generation binds the device topology and species table.
            # Reading evaluator.atomic_numbers again would synchronize the GPU.
            evaluator._prepare_prepared_factorized_positions(
                np.ascontiguousarray(positions).reshape(-1)
            )
            return replace(self._graph, atoms=atoms)
        if reference is not None:
            reuse = neighbor_topology_reuse(
                reference=reference,
                atomic_numbers=numbers,
                positions=positions,
                cell=cell,
                pbc=pbc,
                cutoff=float(self._handle.evaluator.r_cut),
                skin=self._graph.neighbor_skin,
            )
            if reuse.reusable and not reuse.cell_changed:
                reuse_generation = self._device_generation
        skin = self._graph.neighbor_skin
        if self._skin_policy is not None and reuse_generation is None:
            skin = self._skin_policy.next_width()
        graph = artifacts.prepare_graph(
            self._handle,
            self._pipeline._model_data,
            self._route,
            atoms,
            neighbor_skin=skin,
            neighbor_backend="kokkos",
            reuse_generation=reuse_generation,
        )
        if graph.generation != reuse_generation:
            if self._skin_policy is not None:
                self._skin_policy.built(skin)
            self._device_generation = (
                int(graph.generation) if graph.generation is not None else 0
            )
            self._graph_edges = graph.candidate_edges
            self._set_device_topology(graph)
        return graph

    def _bind_alchemical_weights(
        self, graph: artifacts.CursorGraph, alchemical: artifacts.AlchemicalGraph
    ) -> None:
        """Bind slot weights once per (prepared-graph generation, version)."""

        identity = (graph.generation, graph.alchemical_version)
        # Versions are local to a configuration. Independent mixtures can
        # share a native graph generation and version but assign different slots.
        previous = self._prepared_alchemical
        if (
            identity == self._alchemical_weight_identity
            and previous is not None
            and previous.topology is alchemical.topology
            and previous.slot_weights == alchemical.slot_weights
            and getattr(self._handle.evaluator, "alchemical_weights_active", False)
        ):
            return
        node_weights, edge_weights = alchemical.topology.resolve_weights(
            alchemical.slot_weights
        )
        self._handle.evaluator._set_alchemical_weights(
            graph.generation, node_weights, edge_weights
        )
        self._alchemical_weight_identity = identity

    def _prepare_evaluation(
        self,
        atoms: Any,
        field: np.ndarray | None,
        backend: str,
        alchemical: artifacts.AlchemicalGraph | None,
    ) -> None:
        """Prepare the graph and reuse or replace the cursor for one evaluation."""

        positions = np.asarray(atoms.positions, dtype=np.float64)
        cell = np.asarray(atoms.cell, dtype=np.float64).reshape((3, 3))
        pbc = np.asarray(atoms.pbc, dtype=bool)
        numbers = np.asarray(atoms.numbers, dtype=int)
        same_species_and_pbc = np.array_equal(
            numbers, self._prepared_numbers
        ) and np.array_equal(pbc, self._prepared_pbc)
        if alchemical is not None:
            self._graph_backend = "host"
            graph = artifacts.prepare_graph(
                self._handle,
                self._pipeline._model_data,
                self._route,
                atoms,
                neighbor_skin=self._graph.neighbor_skin,
                alchemical=alchemical,
            )
            self._graph_edges = graph.candidate_edges
            self._bind_alchemical_weights(graph, alchemical)
        else:
            if self._alchemical_weight_identity is not None or bool(
                getattr(self._handle.evaluator, "alchemical_weights_active", False)
            ):
                clear = getattr(
                    self._handle.evaluator, "_clear_alchemical_weights", None
                )
                if callable(clear):
                    clear()
                if getattr(self._handle.evaluator, "alchemical_weights_active", False):
                    raise ValueError(
                        "The prepared graph still carries alchemical weights. "
                        "Prepare a fresh Pipeline session for unweighted evaluation."
                    )
                self._alchemical_weight_identity = None
            if backend == "device":
                self._graph_backend = "device"
                graph = self._prepare_device_graph(atoms, positions, cell, pbc, numbers)
            else:
                self._graph_backend = "host"
                host_graph = self._host_candidate_graph(
                    atoms, positions, cell, pbc, numbers
                )
                graph = artifacts.prepare_graph(
                    self._handle,
                    self._pipeline._model_data,
                    self._route,
                    atoms,
                    neighbor_skin=(
                        self._skin_policy.width
                        if self._skin_policy is not None
                        else self._graph.neighbor_skin
                    ),
                    host_neighbor_graph=host_graph,
                )
                self._graph_edges = graph.candidate_edges
        if getattr(self._handle.evaluator, "use_tiled_execution", False):
            self._cursor = None
            self._carrier = None
            self._cursor_reuse_key = None
        else:
            key = self._make_cursor_key(graph, field)
            if (
                same_species_and_pbc
                and self._cursor is not None
                and key is not None
                and key == self._cursor_reuse_key
            ):
                self._cursor.reset()
                if not graph.positions_geometry:
                    self._cursor.update_geometry(
                        graph.payload["xyz"], graph.payload["radius"]
                    )
            else:
                self._cursor = None
                self._cursor_reuse_key = None
                cursor, carrier = artifacts.make_session_cursor(
                    self._pipeline._entry,
                    self._handle,
                    self._pipeline._model_data,
                    graph,
                    precision=self._pipeline.precision,
                    field=field,
                )
                for request in self._stage_swaps.values():
                    cursor._swap_stage(request)
                self._cursor, self._carrier = cursor, carrier
                self._cursor_reuse_key = key
        self._graph = graph
        self._prepared_positions = np.array(positions, dtype=np.float64, copy=True)
        self._prepared_cell = np.array(cell, dtype=np.float64, copy=True)
        self._prepared_numbers = np.array(numbers, dtype=int, copy=True)
        self._prepared_pbc = np.array(pbc, dtype=bool, copy=True)
        self._field = field
        self._prepared_backend = backend
        self._prepared_alchemical = alchemical

    def _evaluate_fixed_workspace(self) -> dict[str, Any]:
        """Drive the tiled native walk exactly as the staged route does."""

        graph = self._graph
        evaluator = self._handle.evaluator
        if graph.positions_geometry:
            xyz = radius = np.empty(0, dtype=np.float64)
        else:
            xyz = graph.payload["xyz"]
            radius = graph.payload["radius"]
        reduced = dict(
            native.compute_tiled_foundation_pipeline_evaluation(
                evaluator,
                xyz,
                radius,
                int(
                    getattr(
                        evaluator,
                        "single_layer_workspace_receiver_limit",
                        0,
                    )
                ),
                float(graph.volume),
            )
        )
        reduced["volume"] = float(graph.volume)
        self._final_result = dict(reduced)
        return reduced

    def _capture_observer(self) -> None:
        """Copy the walk's retained fields into the evaluator's observer storage."""

        evaluator = self._handle.evaluator
        if evaluator is None or not getattr(
            evaluator, "factorized_observer_enabled", False
        ):
            return
        view = self._cursor.state_view()
        fields = view["fields"]
        captured = []
        for name in artifacts.FOUNDATION_OBSERVER_FIELDS:
            entry = fields.get(name)
            if entry is None:
                continue
            shape = tuple(int(extent) for extent in entry["shape"])
            # An invalid field is absent from this walk (a one-layer cursor
            # has no R1 slabs); it is published not-ready rather than copied.
            array = (
                self._cursor._state_field(name)
                if entry["valid"]
                else np.empty(0, dtype=np.float32)
            )
            captured.append((name, shape, array))
        evaluator._capture_foundation_pipeline_observer(captured)

    # -- stepping --------------------------------------------------------
    def step(self) -> CheckpointReport:
        """Execute exactly one native transition, or raise ``StopIteration``."""

        with self._operation():
            if self._finished():
                if self._final_result is None:
                    self._publish_final()
                raise StopIteration
            if str(self._cursor.position()) == "initial":
                self._begin_walk()
            try:
                info = self._cursor.step()
            except StopIteration:
                self._publish_final()
                raise
            except Exception as error:
                if "finished" in str(error).lower():
                    self._publish_final()
                    raise StopIteration from None
                self._failure = error
                raise
            if self._finished():
                self._publish_final()
            return CheckpointReport(
                checkpoint=str(info.get("checkpoint", self._cursor.position())),
                executed=bool(info.get("executed", True)),
                memoized=bool(info.get("memoized", False)),
            )

    def _begin_walk(self) -> None:
        """Freeze this walk's tile grid before its first forward stage.

        The tiled carrier chooses one grid per walk from the node count and
        keeps it for the reverse, which reads the same tile sets; an untiled
        walk leaves the grid empty and never enters this path.
        """

        carrier = self._carrier
        workspace = getattr(carrier, "workspace", None)
        if workspace is None or str(workspace.tile_mode) != "tiled":
            return
        workspace.begin_walk(int(self._graph.payload["nodes"]))

    def _record_walk(self) -> None:
        """Hand the walk's native accounting to the carrier it ran on."""

        record = getattr(self._carrier, "record_session_walk", None)
        cursor = self._cursor
        if record is None or cursor is None or not hasattr(cursor, "reverse_report"):
            return
        record(dict(cursor.report()), dict(cursor.reverse_report()))

    def run_until(self, name: str) -> CheckpointReport:
        """Advance through ``name``; refuse every non-forward target first."""

        with self._operation():
            return self._run_until(name)

    def _run_until(self, name: str) -> CheckpointReport:
        """Advance through ``name``; the caller holds the operation lock."""

        names = tuple(self._cursor.checkpoints())
        if name not in names:
            raise ValueError(
                f"unknown pipeline checkpoint {name!r}; checkpoints are "
                f"{', '.join(names)}"
            )
        current = str(self._cursor.position())
        if current == "initial":
            current_index = 0
            self._begin_walk()
        elif current in names:
            current_index = names.index(current) + 1
        else:
            current_index = len(names)
        target_index = names.index(name) + 1
        if target_index <= current_index:
            raise ValueError(
                f"cannot run_until {name!r} from position {current!r}; "
                "checkpoints advance only"
            )
        try:
            self._cursor.run_until(name)
        except Exception as error:
            if "finished" in str(error).lower():
                self._publish_final()
                raise StopIteration from None
            self._failure = error
            raise
        self._record_walk()
        if self._finished():
            self._publish_final()
        return CheckpointReport(checkpoint=name)

    def reset(self) -> None:
        """Return to ``initial`` without recompiling or rebuilding the graph."""

        with self._operation():
            self._cursor.reset()
            self._final_result = None
            self._failure = None

    def swap_stage(
        self,
        name: str,
        *,
        source: str | Path | None = None,
        source_text: str | None = None,
    ) -> dict[str, Any]:
        """Transactionally replace one artifact for its future launches.

        The candidate is compiled and its contract compared against the
        admitted artifact before any native state changes. The native cursor
        then refuses an artifact whose served transition already ran, loads the
        candidate into a temporary module, and commits only after every check
        passed. A successful swap preserves the cursor position, logical state,
        model tables, parameter packs, and every unrelated artifact generation;
        a failed swap preserves the old module and the host-view token.
        """

        with self._operation():
            if (source is None) == (source_text is None):
                raise ValueError(
                    "swap_stage requires exactly one source form: pass "
                    "source=<path> or source_text=<text>, not both or neither"
                )
            artifacts.validate_stage(self._route, name)
            if source is not None:
                path = Path(source).expanduser()
                if not path.is_file():
                    raise ValueError(
                        f"stage {name!r} source path {path} is not a readable file"
                    )
                text = path.read_text(encoding="utf-8")
            else:
                if not isinstance(source_text, str) or not source_text.strip():
                    raise ValueError(
                        f"stage {name!r} source_text must be nonempty text"
                    )
                text = source_text
            cache_root = artifacts.validate_cache_root(
                self._pipeline.cache_root, has_overrides=True
            )
            admitted = self._prepared.full_records[name]
            candidate = artifacts.compile_stage_candidate(
                self._handle,
                self._pipeline._model_data,
                self._route,
                name,
                admitted,
                text,
                target=self._pipeline.target,
                precision=self._pipeline.precision,
                cache_root=cache_root,
            )
            artifacts.validate_swap_contract(self._route, name, admitted, candidate)
            request = artifacts.build_swap_request(self._route, name, candidate)
            self._cursor._swap_stage(request)
            self._stage_swaps[name] = request
            self._prepared.full_records[name] = candidate
            self._prepared.records[name] = artifacts._record_public_stage(candidate)
            self._prepared.generations[name] = (
                int(self._prepared.generations.get(name, 1)) + 1
            )
            return self._artifact_record(name)

    def walk_preparation(self) -> Any:
        """The MH-1 walk preparation this session admitted, or ``None``.

        It is a function of the model and precision alone, so a caller
        preparing another session over the same model can pass it back as
        ``Pipeline(walk_preparation=...)``. ``None`` off the MH-1 route.
        """

        carrier = self._carrier
        if carrier is None:
            return None
        return getattr(carrier, "preparation", None)

    def l0_store(self) -> Any:
        """The prepared layer-0 store this session reads, or ``None``.

        It is keyed by the model identity, species vocabulary, and precision,
        so a session replacing this one over the same model can be handed it
        as ``Pipeline(l0_store=...)``. ``None`` off the MH-1 route; reading it
        never mutates an entry, and a rebuild re-binds, never rewrites, the
        entry it reuses.
        """

        carrier = self._carrier
        if carrier is None:
            return None
        return getattr(carrier, "l0_store", None)

    # -- inspection ------------------------------------------------------
    def autotune_report(self) -> dict[str, dict[str, Any]]:
        """Return tuning diagnostics for the active stage modules."""

        with self._operation():
            if self._route.cursor_family != "foundation":
                return {}
            return read_autotune_report(self._cursor._r1_schedule_records())

    def r1_schedule_report(self) -> dict[str, dict[str, Any]]:
        """Return available R1 schedule diagnostics keyed by stage name."""

        with self._operation():
            if self._route.cursor_family != "foundation":
                return {}
            return read_r1_schedule_report(self._cursor._r1_schedule_records())

    def state_summary(self) -> dict[str, Any]:
        """Checkpoint, valid fields, extents, graph metadata, and generations.

        ``logical_extents.edges`` is the active (within model cutoff) count of
        the current geometry, refreshed by every evaluation. ``graph`` adds the
        model cutoff, the configured skin, the effective candidate cutoff, both
        edge counts, and the candidate graph identity.
        """

        with self._operation():
            view = self._cursor.state_view()
            fields = {
                name: {
                    "dtype": entry["dtype"],
                    "shape": list(entry["shape"]),
                    "active_elements": int(entry["active_elements"]),
                    "valid": bool(entry["valid"]),
                }
                for name, entry in sorted(view["fields"].items())
                if entry["valid"]
            }
            metadata = self._metadata()
            payload = self._graph.payload
            nodes = metadata.get("num_nodes") or payload.get(
                "nodes", len(self._graph.atoms)
            )
            graph = self._graph
            active_edges = int(graph.active_edges)
            # The MH-1 compact stream is rebuilt from the current geometry
            # every evaluation; report its active tail rather than the
            # prepare-time snapshot. `CursorGraph.active_edges` is the
            # identity-bearing candidate metadata and is never mutated.
            if self._route.route == "mh1" and hasattr(self._cursor, "active_edges"):
                active_edges = int(self._cursor.active_edges())
            candidate_edges = int(graph.candidate_edges)
            summary = {
                "checkpoint": str(self._cursor.position()),
                "finished": bool(self._finished()),
                "route": self._route.route,
                "valid_fields": fields,
                "logical_extents": {
                    "nodes": int(nodes),
                    "edges": active_edges,
                    "active_edges": active_edges,
                    "candidate_edges": candidate_edges,
                },
                "graph": {
                    "cutoff": float(graph.cutoff),
                    "neighbor_skin": float(graph.neighbor_skin),
                    "effective_cutoff": float(graph.effective_cutoff),
                    "active_edges": active_edges,
                    "candidate_edges": candidate_edges,
                    "identity": str(graph.identity),
                },
                "fallback": metadata.get("l0_route_reason") or None,
                "generation": {
                    "bundle": int(self._prepared.bundle_generation),
                    "artifacts": dict(self._prepared.generations),
                    "coverage": {
                        stage: list(self._cursor._artifact_coverage(stage))
                        for stage in self._prepared.records
                    },
                },
                "backend": str(view.get("backend", self.target_backend())),
            }
            if self._route.route == "macefield":
                original = artifacts.MACEFIELD_NATIVE_ONLY & set(
                    self._cursor.checkpoints()
                )
                summary["native_only_transitions"] = sorted(original)
            return summary

    def target_backend(self) -> str:
        return self._pipeline.target

    def state_array(self, name: str) -> Any:
        """Return one current field, never a whole-state download.

        On the host, a guarded array-compatible view supports zero-copy
        indexing/slicing, arithmetic, reshaping, and reductions. NumPy
        conversion creates durable storage. The guard rejects access after
        ``step``, ``reset``, or ``run_until`` because that storage is no longer
        the state the caller observed. On device backends the native binding
        synchronizes and copies only this field to an owned read-only host array,
        so that array remains independent of later transitions.
        """

        with self._operation():
            if not isinstance(name, str) or not name:
                raise ValueError("state_array requires a nonempty field name")
            backend = self.target_backend()
            try:
                array = self._cursor._state_field(name)
            except ValueError as error:
                raise ValueError(
                    f"unknown or invalid pipeline state field {name!r}: {error}"
                ) from None
            if backend != "host":
                # The native binding already synchronized and copied this one
                # field to an owned host array; return it without a second copy.
                return np.asarray(array)
            return _GuardedStateArray(
                array,
                weakref.ref(self),
                self._cursor,
                self._cursor._state_field_token(),
            )

    def artifact_info(self, name: str) -> dict[str, Any]:
        """Current provenance and generation for one swappable artifact."""

        with self._operation():
            return self._artifact_record(name)

    def _artifact_record(self, name: str) -> dict[str, Any]:
        if name in self._prepared.records:
            record = dict(self._prepared.records[name])
            record["generation"] = int(self._prepared.generations.get(name, 1))
            try:
                record["coverage"] = list(self._cursor._artifact_coverage(name))
            except (AttributeError, ValueError):
                record["coverage"] = [name]
            return record
        if self._route.route == "macefield" and name in artifacts.MACEFIELD_NATIVE_ONLY:
            raise ValueError(
                f"{name!r} is a native MACEField H1 transition with no "
                "artifact identity; artifact_info accepts only the route's "
                "bundle stages"
            )
        raise ValueError(
            f"unknown pipeline artifact {name!r}; artifacts are "
            f"{', '.join(self._prepared.records)}"
        )

    # -- internals -------------------------------------------------------
    def _metadata(self) -> dict[str, Any]:
        getter = getattr(self._cursor, "state_metadata", None)
        if callable(getter):
            return dict(getter())
        view = self._cursor.state_view()
        return {
            "num_nodes": int(view.get("num_nodes", 0)),
            "num_edges": int(view.get("num_edges", 0)),
        }

    def _finished(self) -> bool:
        value = self._cursor.finished
        return bool(value() if callable(value) else value)

    def _publish_final(self) -> None:
        if self._final_result is not None:
            return
        if self._route.cursor_family == "foundation":
            result = self._cursor.reduce_results(float(self._graph.volume))
            self._final_result = dict(result)
        else:
            self._final_result = {}


class _Operation:
    """Context manager holding the session's nonblocking operation lock."""

    def __init__(self, session: _SessionLifecycle) -> None:
        self.session = session

    def __enter__(self):
        return self.session

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.session._lock.release()
