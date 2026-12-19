"""Production artifact and graph preparation for public pipeline sessions.

The public :mod:`symmetrix.pipeline` objects are thin: this module owns the
model/family resolution, the owner-private override cache policy, compilation
of a complete model-aware artifact set, the graph/model table preparation, and
construction of the native MH1/MH0 cursors.  Nothing here captures or replays
a stage: an override is compiled through the same production entry point the
renderer uses, and an unmodified session loads the same keyed artifacts the
calculator would.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import family_registry
from . import symmetrix as native
from .foundation_pipeline_stages import foundation_stage_order, get_stage_spec
from .mh1_pipeline_topology import mh1_pipeline_artifact_stages
from .pipeline_targets import (
    is_cuda_stage_target,
    is_gfx_stage_target,
)
from .prediction_heads import select_prediction_head

# Native H1 product/field/linear-up transitions on the MACEField route have no
# swappable artifact identity.  They are inspectable checkpoints, never stages.
MACEFIELD_NATIVE_ONLY = frozenset(
    {
        "gemm_h1_product_forward",
        "field_composition",
        "gemm_h1_linear_up_forward",
        "readout_scalar_forward",
        "field_reverse",
        "readout_scalar_adjoint_injection",
        "gemm_h1_product_reverse",
    }
)

# The foundation walk's retained fields an execution observer publishes, in
# the cursor's canonical order: the seven forward slabs and their adjoints.
FOUNDATION_OBSERVER_FIELDS: tuple[str, ...] = (
    "phi0",
    "a0",
    "m0",
    "h1",
    "phi1",
    "a1",
    "m1",
    "phi0_adj",
    "a0_adj",
    "m0_adj",
    "h1_adj",
    "phi1_adj",
    "a1_adj",
    "m1_adj",
)

# The one process-global JIT cache variable the calculator's generated-plan
# path reads; serialized because preparation may run from more than one
# Pipeline in one process.
_CACHE_ENVIRONMENT_LOCK = threading.RLock()


def _loaded_pipeline_target() -> str:
    """Derive the only target admitted by the loaded native backend.

    The CUDA target is the loaded device's own compute capability, the same
    spelling the native bundle admission requires, so sm_120 devices keep
    their historic target.
    """

    backend = str(native._kokkos_default_execution_space())
    if backend == "Cuda":
        if not native._kokkos_is_initialized():
            native._init_kokkos()
        architecture = str(
            native._execution_device_execution_environment().get("architecture", "")
        )
        if not is_cuda_stage_target(architecture):
            raise RuntimeError(
                "the loaded CUDA backend reports no usable device "
                f"architecture (got {architecture!r}); the staged target "
                "derives from the visible device"
            )
        return architecture
    if backend in ("Hip", "HIP"):
        return str(native._backend_build_info()["architecture"])
    return "host"


@dataclass(frozen=True)
class RouteInfo:
    """The model family, route, and model-aware artifact order."""

    family_key: str
    model_type: str
    route: str
    stage_order: tuple[str, ...]
    field_enabled: bool

    @property
    def cursor_family(self) -> str:
        return self.route if self.route in ("polar", "mh1") else "foundation"

    @property
    def is_single_layer(self) -> bool:
        return self.route == "single_layer"


@dataclass
class PreparedArtifacts:
    """One session's compiled records and the native bundle generation."""

    records: dict[str, dict[str, Any]]
    generations: dict[str, int]
    bundle_generation: int
    cache_root: Path | None
    # The complete compiler record of every admitted artifact. A live swap
    # compares a candidate against this record's contract, so the fields the
    # public projection drops (topology, launch, access, stage identity) stay
    # available.
    full_records: dict[str, dict[str, Any]] = field(default_factory=dict)
    precision: str | None = None
    scalar: tuple[int, int] | None = None


@dataclass(frozen=True)
class _Mh1LayerTables:
    preparation: Any
    generation: int
    vocabulary: tuple[int, ...]
    tables: list[dict[str, Any]]


@dataclass
class EvaluatorHandle:
    """An evaluator plus the Python owner that must outlive a session."""

    evaluator: Any
    calculator: Any | None = None
    # Model-type index of the last prepared node list, keyed by the node
    # numbers and the model's species.  The staged route prepares a graph per
    # evaluation on the same cell, so the vectorised gather would otherwise
    # rerun for an unchanged atom list.
    node_type_cache: tuple[tuple[bytes, tuple[int, ...]], np.ndarray] | None = None
    # Only the last vocabulary is retained across cursors. The tables own
    # their host arrays and carry no references to a graph or workspace.
    mh1_layer_tables: _Mh1LayerTables | None = field(default=None, repr=False)


@dataclass
class CursorGraph:
    """The prepared graph arrays a cursor is constructed from.

    ``payload`` carries the arrays and metadata a native cursor consumes; the
    explicit extents keep the candidate/active edge distinction visible to the
    public session summary and to lockstep graph identity.

    ``identity`` is the content digest of the complete candidate graph.  It is
    computed on first read, because only the ``Pipeline`` session summary and
    the lockstep comparison read it; the staged route, which prepares a graph
    per evaluation, never does.

    A device-built graph (``positions_geometry``) carries no host edge arrays:
    the native periodic builder owns its topology and the cursor reads the
    geometry from the evaluator's positions state; ``generation`` is the
    prepared-graph generation that state belongs to.
    """

    atoms: Any
    route: RouteInfo
    volume: float
    payload: dict[str, Any]
    cutoff: float
    neighbor_skin: float
    effective_cutoff: float
    active_edges: int
    candidate_edges: int
    positions_geometry: bool = False
    # The prepared-graph generation the evaluator returned; the staged route
    # keys its alchemical weight upload on (generation, alchemical_version).
    generation: int | None = None
    alchemical_version: int | None = None
    identity_factory: Any = field(default=None, repr=False)
    _identity: str | None = field(default=None, repr=False, compare=False)
    host_neighbor_graph: Any = field(default=None, repr=False)

    @property
    def identity(self) -> str:
        """The candidate graph's content digest, computed on first read."""

        if self._identity is None:
            self._identity = (
                str(self.identity_factory()) if self.identity_factory else ""
            )
        return self._identity


@dataclass(frozen=True)
class AlchemicalGraph:
    """The expanded receiver-major graph an alchemical evaluation runs on.

    ``inputs`` is the eight-tuple the whole-module route builds from its
    neighbor cache (node count, node types, neighbor counts, edge sources,
    edge neighbor types, edge xyz, edge radii, edge receivers); ``topology``
    resolves the slot weights onto those nodes and candidate edges.
    """

    inputs: tuple[Any, ...]
    topology: Any
    slot_weights: tuple[float, ...]
    version: int


def validate_alchemical_graph(route: RouteInfo, alchemical: AlchemicalGraph) -> None:
    if route.route not in ("two_layer", "macefield"):
        raise ValueError(
            f"Pipeline does not support alchemical execution on {route.model_type} "
            f"({route.route}). Use two-layer standard MACE or MACEField."
        )
    if not isinstance(alchemical, AlchemicalGraph):
        raise TypeError(
            "Pipeline requires an expanded AlchemicalGraph for alchemical execution. "
            "Pass mixtures or AlchemicalConfig to Symmetrix instead."
        )


def load_model(
    model: str | Path, *, model_data: Mapping[str, Any] | None = None
) -> tuple[Path, dict[str, Any]]:
    """Read a model file, project the default head, and keep the raw path.

    ``model_data`` supplies an already-parsed payload whose default head is
    already projected, as the calculator's staged bundle admission holds; the
    file is then only named, never read a second time.
    """

    path = Path(model).expanduser()
    if model_data is not None:
        if not isinstance(model_data, dict):
            raise TypeError("model_data must be a dict")
        return path, model_data
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"cannot read pipeline model {path}: {error}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"pipeline model {path} is not valid JSON: {error}") from None
    if not isinstance(raw, dict):
        raise TypeError("a pipeline model JSON document must contain an object")
    return path, select_prediction_head(raw, None)


def resolve_route(model_data: Mapping[str, Any]) -> RouteInfo:
    """Resolve the family and the cursor route a model selects."""

    model_type = str(model_data.get("model_type", "MACE"))
    entry = family_registry.declared_registry().detect(model_type=model_type)
    if entry is None:
        raise ValueError(f"unsupported Symmetrix model_type {model_type!r}")
    field = bool(model_data.get("has_field_coupling", False))
    interactions = model_data.get("num_interactions")
    if model_type == "MACEField" and not field:
        raise ValueError(
            "a MACEField model must declare has_field_coupling=true; the "
            "family and field flags disagree"
        )
    if model_type == "MACE_Nonlinear" and field:
        raise ValueError(
            "MACE_Nonlinear (MH-1) models do not declare field coupling; the "
            "family and field flags disagree"
        )
    if entry.key in ("MACE_Nonlinear", "MACE_Polar"):
        polar = entry.key == "MACE_Polar"
        return RouteInfo(
            family_key=entry.key,
            model_type=model_type,
            route="polar" if polar else "mh1",
            stage_order=tuple(
                mh1_pipeline_artifact_stages(len(model_data["interactions"]))
            ),
            field_enabled=polar,
        )
    if model_type == "MACELES":
        raise ValueError(
            "the MACELES model family has no pipeline-session route; the "
            "staged MACELES contract is the calculator route (Symmetrix "
            "with the explicit mh0-les-foundation-bundle stage request)"
        )
    if entry.key != "MACE":
        raise ValueError(
            f"family {entry.key!r} has no pipeline cursor route; supported routes "
            "are two-layer MH0, single-layer MH0, MACEField, and MH1"
        )
    if field:
        if interactions == 1:
            raise ValueError(
                "single-layer field coupling is not supported by the staged "
                "pipeline route"
            )
        return RouteInfo(
            family_key=entry.key,
            model_type=model_type,
            route="macefield",
            stage_order=tuple(foundation_stage_order(model_data)),
            field_enabled=True,
        )
    if interactions not in (1, 2):
        raise ValueError(
            "the model declares no supported pipeline route: expected "
            "num_interactions=1 (single-layer), num_interactions=2 (two-layer), "
            "has_field_coupling=true (MACEField), or MACE_Nonlinear (MH1)"
        )
    return RouteInfo(
        family_key=entry.key,
        model_type=model_type,
        route="single_layer" if interactions == 1 else "two_layer",
        stage_order=tuple(foundation_stage_order(model_data)),
        field_enabled=False,
    )


def validate_stage(route: RouteInfo, name: str) -> str:
    """Return a validated stage name or fail by name before any compile."""

    if not isinstance(name, str) or not name:
        raise ValueError("a stage override name must be a nonempty string")
    if name in route.stage_order:
        if route.cursor_family == "foundation":
            get_stage_spec(name, route_stage_model(route))
        return name
    if route.route == "macefield" and name in MACEFIELD_NATIVE_ONLY:
        raise ValueError(
            f"stage {name!r} is a native MACEField H1 transition, not a "
            "swappable bundle artifact; override_stage accepts only the "
            "route's artifact stages"
        )
    raise ValueError(
        f"unknown or route-invalid stage {name!r} for the {route.route} route; "
        f"valid stages are {', '.join(route.stage_order)}"
    )


def route_stage_model(route: RouteInfo) -> dict[str, Any]:
    """The minimum model data ``get_stage_spec`` reads for the route."""

    return {
        "num_interactions": 1 if route.is_single_layer else 2,
        "single_layer_readout": route.is_single_layer,
    }


def _refuse_unserved_foundation_fp64(
    model_type: str, target: str, precision: str
) -> None:
    """Refuse an FP64 foundation staged request the native seam does not serve.

    The one admission rule both admission surfaces call: the native FP64
    stage seam serves the standard ``MACE`` family on the host target and
    CUDA ``sm_<arch>`` devices, so every other family or target keeps its
    named refusal here, before any evaluator, compiler, or output. ``target``
    is the requested label -- the pipeline target from the route validator,
    the backend from the bundle prepare engine -- and the served labels
    are ``host``, any CUDA ``sm_<arch>`` target, and the ``cuda`` backend key
    that resolves to it.
    """

    if precision == "float32":
        return
    if target not in ("host", "cuda") and not is_cuda_stage_target(target):
        raise ValueError(
            "MH0 foundation stage bundle requires precision='float32'; got "
            f"{precision!r} on target {target!r}: the FP64 staged route "
            "runs on the host and CUDA targets only"
        )
    if model_type != "MACE":
        raise ValueError(
            "MH0 foundation stage bundle requires precision='float32'; got "
            f"{precision!r}: model_type {model_type!r} has no FP64 staged "
            "route"
        )


def validate_target_precision(
    route: RouteInfo, target: str, precision: str
) -> tuple[str, str]:
    """Validate target/precision against the route and the loaded backend."""

    if (
        target != "host"
        and not is_cuda_stage_target(target)
        and not is_gfx_stage_target(target)
    ):
        raise ValueError(
            f"unknown pipeline target {target!r}; expected 'host', a CUDA "
            "'sm_<arch>' target, or a HIP 'gfx<arch>' target"
        )
    if precision not in ("float32", "float64"):
        raise ValueError(
            f"unknown pipeline precision {precision!r}; expected 'float32' or 'float64'"
        )
    if route.cursor_family == "foundation":
        # The native FP64 stage seam serves the standard MACE family on the
        # host target and the sm_120 device; every other family or target
        # keeps its named refusal here, before any evaluator, compiler, or
        # output.
        _refuse_unserved_foundation_fp64(route.model_type, target, precision)
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    backend = str(native._kokkos_default_execution_space())
    expected = _loaded_pipeline_target()
    if target != expected:
        raise ValueError(
            f"pipeline target {target!r} does not match the loaded backend "
            f"{backend!r}; use target {expected!r}"
        )
    return target, precision


def validate_field(route: RouteInfo, electric_field: Any) -> np.ndarray | None:
    """Return the immutable global field vector, or ``None`` for field-free."""

    if not route.field_enabled:
        if electric_field is not None:
            raise ValueError(
                f"the {route.route} route is field-free and rejects a global "
                "electric_field; only MACEField accepts it"
            )
        return None
    if electric_field is None:
        value = np.zeros(3, dtype=np.float64)
    else:
        array = np.asarray(electric_field)
        if array.dtype != np.float64:
            raise ValueError(
                "electric_field must be a float64 vector of shape (3,); got "
                f"dtype {array.dtype}"
            )
        if array.ndim != 1 or array.shape != (3,):
            if array.ndim == 2 and array.shape[1:] == (3,):
                raise ValueError(
                    "electric_field must be one global vector of shape (3,); "
                    "per-node fields are not supported by the staged route"
                )
            raise ValueError(
                "electric_field must be a vector of shape (3,); got shape "
                f"{array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("electric_field must contain only finite values")
        value = np.array(array, dtype=np.float64, copy=True)
    value.flags.writeable = False
    return value


def validate_cache_root(
    cache_root: str | Path | None, *, has_overrides: bool
) -> Path | None:
    """Validate the owner-private override cache and refuse production roots."""

    if cache_root is None:
        if has_overrides:
            raise ValueError(
                "a pipeline with a stage override requires an explicit "
                "owner-private cache_root"
            )
        return None
    root = Path(cache_root).expanduser()
    from .jit import default_jit_cache_root

    resolved = root.resolve()
    production = default_jit_cache_root().expanduser().resolve()
    if resolved == production or production in resolved.parents:
        raise ValueError(
            "a stage override may not compile into the production cache root "
            f"{production} (requested {resolved}); pass an owner-private "
            "task cache_root"
        )
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    mode = stat.S_IMODE(root.stat().st_mode)
    if mode & 0o077:
        raise ValueError(
            f"pipeline cache_root {root} must be owner-private (mode 0700); "
            f"got {mode:04o}"
        )
    if root.stat().st_uid != os.getuid():
        raise ValueError(f"pipeline cache_root {root} is not owned by the current user")
    return root


@contextlib.contextmanager
def _private_jit_cache(root: Path | None):
    """Point the calculator's global JIT cache at the private root while preparing."""

    if root is None:
        yield
        return
    with _CACHE_ENVIRONMENT_LOCK:
        previous = os.environ.get("SYMMETRIX_JIT_CACHE")
        os.environ["SYMMETRIX_JIT_CACHE"] = str(root)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("SYMMETRIX_JIT_CACHE", None)
            else:
                os.environ["SYMMETRIX_JIT_CACHE"] = previous


def _evaluator_class(model_data: Mapping[str, Any], precision: str):
    return family_registry.resolve_model_evaluator_class(
        model_type=str(model_data.get("model_type", "MACE")),
        dtype=precision,
        native=native,
    )


def make_evaluator(
    model_path: Path,
    model_data: Mapping[str, Any],
    route: RouteInfo,
    *,
    target: str,
    precision: str,
    cache_root: Path | None,
) -> EvaluatorHandle:
    """Construct one independent evaluator with its production plan loaded."""

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if route.cursor_family == "mh1":
        evaluator = _evaluator_class(model_data, precision)(str(model_path))
        return EvaluatorHandle(evaluator=evaluator)
    from .calculator import Symmetrix

    with _private_jit_cache(cache_root):
        calculator = Symmetrix(
            str(model_path),
            dtype=precision,
            streamed_edges="direct",
            execution_profile="capacity",
            _defer_direct_jit=True,
        )
        evaluator = calculator.evaluator
        evaluator._set_direct_foundation(True)
        evaluator._set_direct_foundation_pipeline(True)
        evaluator.set_streamed_edges("direct")
        calculator.low_memory_request = True
        calculator.configure_direct_jit()
        request = getattr(evaluator, "_set_execution_plan_request", None)
        if callable(request):
            request("direct", "capacity", "mh0-direct-capacity-retained")
    return EvaluatorHandle(evaluator=evaluator, calculator=calculator)


def evaluator_precision(evaluator: Any) -> str:
    """The scalar precision a native evaluator's family declaration carries.

    The family registry is the one declaration of evaluator classes, so the
    reverse read -- the class of a live evaluator back to its precision --
    walks the same table instead of a second class-name convention. The
    stage bundle a route prepares is the evaluator's precision by
    construction, so a request that disagrees fails at the native loader's
    scalar check rather than loading a silently narrower stage set.
    """

    class_name = type(evaluator).__name__
    precisions = {
        variant.precision
        for entry in family_registry.declared_registry().entries
        for variant in entry.evaluators
        if variant.class_name == class_name
    }
    if len(precisions) != 1:
        raise ValueError(
            f"the family registry declares {len(precisions)} precisions for "
            f"evaluator {class_name!r}; expected exactly one"
        )
    return precisions.pop()


def _override_text(record: Any) -> str:
    if record.source_text is not None:
        return record.source_text
    return Path(record.source_path).read_text(encoding="utf-8")


def _bundle_generation(records: Mapping[str, Mapping[str, Any]]) -> int:
    """The baseline admission generation.

    Task 7 owns per-artifact replacement generations; preparation itself
    admits one complete set, so every stage starts at generation 1 regardless
    of the candidate body.
    """

    del records
    return 1


def admitted_mh1_artifacts(
    stage_order: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
    *,
    cache_root: Path | None,
) -> PreparedArtifacts:
    """Project one admitted MH-1 stage set into session-ready artifacts.

    A caller that admits the bundle itself - the staged calculator - holds the
    same stage records the session needs; this projection keeps both callers on
    one definition of the public records and the bundle generation.
    """

    complete = {
        stage: dict(records[stage]) for stage in stage_order if stage in records
    }
    missing = [stage for stage in stage_order if stage not in complete]
    if missing:
        raise ValueError(
            "the admitted MH-1 stage set is incomplete; missing " + ", ".join(missing)
        )
    for stage, record in complete.items():
        record.setdefault(
            "artifact_sha256", record.get("so_sha256") or record.get("cubin_sha256")
        )
        record.setdefault("stage", stage)
    generation = _bundle_generation(complete)
    return PreparedArtifacts(
        records={stage: _record_public_stage(complete[stage]) for stage in stage_order},
        generations={stage: generation for stage in stage_order},
        bundle_generation=generation,
        cache_root=cache_root,
        full_records={stage: dict(complete[stage]) for stage in stage_order},
    )


def _record_public_stage(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "stage": str(record["stage"]),
        "source_origin": str(record.get("source_origin", "renderer")),
        "source_sha256": str(
            record.get("source_sha256")
            or record.get("full_sha256")
            or record.get("native_source_content_sha256")
            or ""
        ),
        "artifact_sha256": str(
            record.get("so_sha256")
            or record.get("cubin_sha256")
            or record.get("artifact_sha256")
            or ""
        ),
        "variant": str(record.get("variant", "")),
        "target": str(record.get("target", "")),
        "cache_key": str(record.get("cache_key", "")),
        "path": str(record.get("path", "")),
    }


# The fields a live-swapped candidate must preserve. Model identity, stage
# identity, topology/access/launch contract, and the native build identity are
# compared before the candidate can reach the native cursor; a source body is
# the only thing a swap may change.
_SWAP_CONTRACT_KEYS = {
    "mh1": (
        "stage",
        "kind",
        "layer",
        "direction",
        "stage_code",
        "variant",
        "layout",
        "target",
        "model_sha256",
        "model_file_sha256",
        "stage_fingerprint",
        "topology",
        "access",
        "access_sha256",
        "native_source_content_sha256",
    ),
    "foundation": (
        "stage",
        "variant",
        "layout",
        "target",
        "model_sha256",
        "model_file_sha256",
        "stage_fingerprint",
        "access",
        "access_sha256",
        "launch",
        "profile",
        "native_source_content_sha256",
    ),
}


def _contract_value(value: Any) -> Any:
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.dumps(
                    json.loads(stripped), sort_keys=True, separators=(",", ":")
                )
            except (TypeError, ValueError):
                pass
    return value


def validate_swap_contract(
    route: RouteInfo,
    stage: str,
    admitted: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> None:
    """Refuse a candidate that would change the admitted artifact contract."""

    family = route.cursor_family
    for key in _SWAP_CONTRACT_KEYS[family]:
        # Generic ABI3 is the default profile and is omitted from renderer
        # records; native swap-request normalization applies the same default.
        if key == "profile":
            before = _contract_value(admitted.get(key) or "generic_abi3")
            after = _contract_value(candidate.get(key) or "generic_abi3")
        else:
            if key not in admitted and key not in candidate:
                continue
            before = _contract_value(admitted.get(key))
            after = _contract_value(candidate.get(key))
        if before != after:
            raise ValueError(
                f"stage {stage!r} candidate changes the artifact contract "
                f"field {key!r} ({before!r} != {after!r}); swap_stage "
                "preserves the route, access, topology, and precision of the "
                "admitted artifact (create a new session for a contract change)"
            )


def compile_stage_candidate(
    handle: EvaluatorHandle,
    model_data: Mapping[str, Any],
    route: RouteInfo,
    stage: str,
    admitted: Mapping[str, Any],
    source_text: str,
    *,
    target: str,
    precision: str,
    cache_root: Path | None,
) -> dict[str, Any]:
    """Compile one replacement artifact with the stage's existing identity.

    The variant and stage fingerprint come from the admitted record, so the
    candidate differs from the production artifact only in its source body.
    Nothing is admitted or committed here.
    """

    if route.cursor_family == "mh1":
        from .mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact

        return prepare_mh1_pipeline_stage_artifact(
            model_data,
            stage,
            variant=str(admitted["variant"]),
            cache_root=cache_root,
            target=target,
            evaluator=handle.evaluator,
            precision=precision,
            source_override=source_text,
            _stage_fingerprint=str(admitted["stage_fingerprint"]),
            model_file_sha256=admitted.get("model_file_sha256"),
        )
    from .foundation_pipeline_artifact import prepare_foundation_stage_artifact
    from .foundation_pipeline_source import load_foundation_stage_registry

    launch = admitted.get("launch") or {}
    return prepare_foundation_stage_artifact(
        handle.evaluator,
        model_data,
        stage,
        variant=str(admitted["variant"]),
        cache_root=cache_root,
        registry=load_foundation_stage_registry(None),
        target=target,
        source_override=source_text,
        _stage_fingerprint=str(admitted["stage_fingerprint"]),
        profile=admitted.get("profile") or "generic_abi3",
        edge_tile=int(launch.get("edge_tile", 64)),
    )


def build_swap_request(
    route: RouteInfo, stage: str, record: Mapping[str, Any]
) -> dict[str, Any]:
    """Project one compiled candidate onto the native swap request."""

    artifact_sha256 = str(
        record.get("so_sha256")
        or record.get("cubin_sha256")
        or record.get("artifact_sha256")
        or ""
    )
    if route.cursor_family == "mh1":
        topology = record.get("topology") or {}
        if not isinstance(topology, str):
            topology = json.dumps(
                topology, ensure_ascii=True, separators=(",", ":"), sort_keys=True
            )
        return {
            "stage": stage,
            "path": str(record["path"]),
            "artifact_id": str(record["artifact_id"]),
            "stage_fingerprint": str(record["stage_fingerprint"]),
            "cache_key": str(record["cache_key"]),
            "artifact_sha256": artifact_sha256,
            "target": str(record["target"]),
            "variant": str(record["variant"]),
            "topology": topology,
            "access": str(record["access"]),
            "access_sha256": str(record["access_sha256"]),
            "stage_code": int(record["stage_code"]),
            "source_free": bool(record.get("source_free", False)),
        }
    return {
        "stage": stage,
        "path": str(record["path"]),
        "artifact_id": str(record["artifact_id"]),
        "stage_fingerprint": str(record["stage_fingerprint"]),
        "cache_key": str(record["cache_key"]),
        "cubin_sha256": artifact_sha256,
        "target": str(record["target"]),
        "variant": str(record["variant"]),
        "access": str(record["access"]),
        "access_sha256": str(record["access_sha256"]),
        "profile": str(record.get("profile") or "generic_abi3"),
        "model_file_sha256": str(record.get("model_file_sha256", "")),
        "native_source_content_sha256": str(
            record.get("native_source_content_sha256", "")
        ),
        "source_free": bool(record.get("source_free", False)),
    }


def prepare_foundation_artifacts(
    handle: EvaluatorHandle,
    model_path: Path,
    model_data: dict[str, Any],
    route: RouteInfo,
    *,
    target: str,
    cache_root: Path | None,
    overrides: Mapping[str, Any],
    stage_variants: Mapping[str, Any] | None = None,
    compile_policy: str | None = "prepare-on-miss",
    policy_cell: str | None = None,
    deterministic: bool = False,
    resolve_plan: bool = True,
) -> PreparedArtifacts:
    """Compile and admit the complete MH0 artifact set, applying overrides.

    ``stage_variants``, ``compile_policy``, and ``deterministic`` are the
    admission knobs the family's staged option table publishes: a requested
    variant map is narrowed to the model's declared stages (an unknown stage
    is refused), ``deterministic`` overlays the reverse radial stages, and a
    non-``prepare-on-miss`` policy refuses to compile a missing candidate
    instead of building it.  ``policy_cell`` names the selection cell in that
    refusal.
    """

    from .foundation_pipeline_artifact import (
        _foundation_stage_records,
        prepare_foundation_stage_artifact,
        resolve_foundation_stage_set,
        validate_foundation_pipeline_model,
    )
    from .foundation_pipeline_contract import validate_foundation_pipeline
    from .foundation_pipeline_source import load_foundation_stage_registry
    from .foundation_pipeline_stages import (
        _scalar_policy,
        apply_precision_aware_r1_reverse_default,
    )

    payload = model_data.get("foundation_pipeline")
    if payload is None:
        raise ValueError(
            "Foundation pipeline metadata is missing; re-export the MACE checkpoint."
        )
    model_data = dict(model_data)
    model_data["foundation_pipeline"] = validate_foundation_pipeline(
        payload, model=model_data
    )
    validate_foundation_pipeline_model(model_data)
    registry = load_foundation_stage_registry(None)
    variants = dict(
        registry.HOST_STAGE_VARIANTS
        if target == "host"
        else registry.DEFAULT_STAGE_VARIANTS
    )
    # Precision-aware device default for the R1 reverse stage; this
    # resolver takes no variant overrides, so its whole map is the default.
    apply_precision_aware_r1_reverse_default(
        variants,
        device_target=target != "host",
        precision=evaluator_precision(handle.evaluator),
        explicit=False,
    )
    # Narrow a requested map to this model's declared stages, exactly as the
    # bundle loader does: a single-layer model rejects two-layer slots, and a
    # stage the family never declares is refused before any preparation.
    declared = set(route.stage_order)
    if stage_variants is not None:
        if not isinstance(stage_variants, Mapping):
            raise ValueError(
                "stage_variants must be a mapping of stage names to variants"
            )
        unknown = sorted(set(stage_variants) - set(registry.STAGE_ORDER))
        if unknown:
            raise ValueError(f"unknown foundation stages: {unknown}")
        variants.update(
            {
                stage: variant
                for stage, variant in stage_variants.items()
                if stage in declared
            }
        )
    if deterministic:
        variants.update(
            {
                stage: "deterministic"
                for stage in ("r0_reverse", "r1_reverse")
                if stage in declared
            }
        )
    resolved_compile_policy = compile_policy or "prepare-on-miss"
    selection = resolve_foundation_stage_set(
        handle.evaluator,
        model_data,
        variants=variants,
        cache_root=cache_root,
        registry=registry,
        target=target,
        compile_policy=resolved_compile_policy,
    )
    if selection["status"] != "ready":
        reason = selection.get("reason") or "Foundation stage compilation failed."
        if resolved_compile_policy != "prepare-on-miss" and policy_cell is not None:
            from .jit import stage_package_roots
            from .policy import PolicyAdmissionError

            roots = ", ".join(str(root) for root in stage_package_roots()) or "none"
            raise PolicyAdmissionError(
                f"selection policy cell {policy_cell}: no source-keyed foundation "
                f"stage artifacts for target {target!r} in the package roots "
                f"({roots}) and the cell's compile policy is {resolved_compile_policy!r}. "
                "Install a pre-specialized stage package and point "
                "SYMMETRIX_STAGE_PACKAGE_ROOTS at that root, or select a cell "
                f"whose compile policy is 'prepare-on-miss'. Lookup: {reason}"
            )
        if policy_cell is None:
            # A Pipeline session names no selection cell, so the refusal keeps
            # the pre-existing text instead of inventing an unresolved one.
            raise RuntimeError(reason)
        raise RuntimeError(f"selection policy cell {policy_cell}: {reason}")
    records = _foundation_stage_records(selection["lookup"])
    for stage in route.stage_order:
        public = records[stage]
        if stage not in overrides:
            public.setdefault("source_origin", "renderer")
            public.setdefault("source_sha256", public.get("full_sha256", ""))
            continue
        try:
            records[stage] = prepare_foundation_stage_artifact(
                handle.evaluator,
                model_data,
                stage,
                variant=str(public["variant"]),
                cache_root=cache_root,
                registry=registry,
                target=target,
                source_override=_override_text(overrides[stage]),
                _stage_fingerprint=str(public["stage_fingerprint"]),
            )
        except Exception as error:
            raise RuntimeError(
                f"pipeline stage {stage!r} failed to compile: "
                f"{type(error).__name__}: {error}"
            ) from error
    ordered = [records[stage] for stage in route.stage_order]
    handle.evaluator._load_foundation_pipeline_bundle(ordered)
    if resolve_plan:
        resolve = getattr(handle.evaluator, "_resolve_execution_plan", None)
        if callable(resolve):
            resolve()
    public_records = {
        stage: _record_public_stage(records[stage]) for stage in route.stage_order
    }
    generation = _bundle_generation(records)
    resolved_precision = str(
        selection.get("policy", {}).get("precision")
        or evaluator_precision(handle.evaluator)
    )
    return PreparedArtifacts(
        records=public_records,
        generations={stage: generation for stage in route.stage_order},
        bundle_generation=generation,
        cache_root=cache_root,
        full_records={stage: dict(records[stage]) for stage in route.stage_order},
        precision=resolved_precision,
        scalar=_scalar_policy(resolved_precision),
    )


def prepare_mh1_artifacts(
    handle: EvaluatorHandle,
    model_path: Path,
    model_data: dict[str, Any],
    route: RouteInfo,
    *,
    target: str,
    precision: str,
    cache_root: Path | None,
    overrides: Mapping[str, Any],
) -> tuple[PreparedArtifacts, Any]:
    """Compile and admit the complete MH1 artifact set, applying overrides."""

    from .mace_nonlinear_execution_contract import make_execution_mh1_v4_contract
    from .mh1_pipeline_artifact import (
        prepare_mh1_pipeline_stage_artifact,
        resolve_mh1_stage_set_bundle,
    )
    from .mh1_pipeline_topology import (
        load_mh1_pipeline_bundle,
        mh1_model_extents,
        mh1_packet_extents,
        mh1_pipeline_bundle_json,
    )

    contract = make_execution_mh1_v4_contract(model_data)
    packet_extents = mh1_packet_extents(contract)
    model_extents = mh1_model_extents(model_data)
    selection = resolve_mh1_stage_set_bundle(
        model_data,
        evaluator=handle.evaluator,
        target=target,
        compile_policy="prepare-on-miss",
        cache_root=cache_root,
        precision=precision,
    )
    if selection["status"] != "ready":
        raise RuntimeError(
            selection.get("reason") or "the MH1 stage compilation failed."
        )
    records = {
        item["stage"]: dict(item["record"]) for item in selection["lookup"]["outcomes"]
    }
    for stage in route.stage_order:
        record = records[stage]
        record.setdefault(
            "artifact_sha256",
            record.get("so_sha256") or record.get("cubin_sha256"),
        )
        if stage not in overrides:
            record.setdefault("source_origin", "renderer")
            record.setdefault(
                "source_sha256",
                record.get("full_sha256")
                or record.get("native_source_content_sha256")
                or "",
            )
            continue
        try:
            records[stage] = prepare_mh1_pipeline_stage_artifact(
                model_data,
                stage,
                variant=str(record["variant"]),
                cache_root=cache_root,
                target=target,
                evaluator=handle.evaluator,
                precision=precision,
                source_override=_override_text(overrides[stage]),
                _stage_fingerprint=str(record["stage_fingerprint"]),
            )
        except Exception as error:
            raise RuntimeError(
                f"pipeline stage {stage!r} failed to compile: "
                f"{type(error).__name__}: {error}"
            ) from error
        records[stage].setdefault(
            "artifact_sha256",
            records[stage].get("so_sha256") or records[stage].get("cubin_sha256"),
        )
    stage_requests = [dict(records[stage]) for stage in route.stage_order]
    bundle = mh1_pipeline_bundle_json(packet_extents, stage_requests)
    load_mh1_pipeline_bundle(handle.evaluator, bundle, packet_extents, model_extents)
    return (
        admitted_mh1_artifacts(route.stage_order, records, cache_root=cache_root),
        packet_extents,
    )


def resolve_staged_stage_set(
    entry: family_registry.FamilyEntry,
    model_data: Mapping[str, Any],
    *,
    evaluator: Any,
    target: str,
    precision: str | None,
    stage_variants: Mapping[str, Any] | None = None,
    cache_root: Path | None = None,
    compile_policy: str = "prepare-on-miss",
    edge_tile: int = 64,
    profile: str | None = None,
    package_roots: Any = None,
) -> Any:
    """Resolve one family's stage set through the staged surface it declares.

    The family functions stay the implementation; this entry only asks the
    entry which family it is and passes that family the keywords it declares.
    A foundation resolver takes the evaluator positionally and the concrete
    stage-variant map, so ``stage_variants`` is that map and must be supplied;
    an MH-1 resolver takes the evaluator by keyword and treats a missing
    variant map as the empty override set. Neither family sees a keyword the
    other family's resolver does not accept.
    """

    declaration = family_registry.staged_of(entry)
    resolver = family_registry.resolve_symbol(declaration.resolve_stage_set)
    if declaration.cursor_family == "foundation":
        registry = family_registry.resolve_symbol(declaration.stage_specs)(None)
        return resolver(
            evaluator,
            model_data,
            variants=stage_variants,
            cache_root=cache_root,
            edge_tile=edge_tile,
            registry=registry,
            profile=profile,
            target=target,
            precision=precision,
            compile_policy=compile_policy,
            package_roots=package_roots,
        )
    return resolver(
        model_data,
        evaluator=evaluator,
        target=target,
        compile_policy=compile_policy,
        stage_variants=stage_variants,
        cache_root=cache_root,
        precision=precision,
    )


def prepare_staged_artifacts(
    handle: EvaluatorHandle,
    model_path: Path,
    model_data: dict[str, Any],
    route: RouteInfo,
    entry: family_registry.FamilyEntry,
    *,
    target: str,
    precision: str,
    cache_root: Path | None,
    overrides: Mapping[str, Any],
    stage_variants: Mapping[str, Any] | None = None,
    compile_policy: str | None = "prepare-on-miss",
    policy_cell: str | None = None,
    deterministic: bool = False,
    resolve_plan: bool = True,
) -> tuple[PreparedArtifacts, Any]:
    """Prepare one family's admitted artifact set through its declaration.

    The family's own preparation entry stays the implementation, and the
    return is normalized to a pair: a foundation preparation reports no
    packet extents, so its second element is ``None``. The four admission
    knobs belong to the foundation surface alone; a family that does not
    declare them is called without them rather than having them ignored.
    """

    declaration = family_registry.staged_of(entry)
    prepare_artifacts = family_registry.resolve_symbol(declaration.prepare_artifacts)
    if declaration.cursor_family == "foundation":
        prepared = prepare_artifacts(
            handle,
            model_path,
            model_data,
            route,
            target=target,
            cache_root=cache_root,
            overrides=overrides,
            stage_variants=stage_variants,
            compile_policy=compile_policy,
            policy_cell=policy_cell,
            deterministic=deterministic,
            resolve_plan=resolve_plan,
        )
        return prepared, None
    return prepare_artifacts(
        handle,
        model_path,
        model_data,
        route,
        target=target,
        precision=precision,
        cache_root=cache_root,
        overrides=overrides,
    )


def _candidate_graph_identity(
    positions: np.ndarray,
    numbers: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    sources: np.ndarray,
    xyz: np.ndarray,
    radius: np.ndarray,
    effective_cutoff: float,
) -> str:
    """Digest the complete candidate graph, not just its active projection."""

    hasher = hashlib.sha256()
    hasher.update(b"symmetrix-pipeline-candidate-graph-v1")
    for array in (
        positions,
        numbers,
        cell,
        np.asarray(pbc, dtype=np.uint8),
        sources,
        xyz,
        radius,
    ):
        contiguous = np.ascontiguousarray(array)
        hasher.update(str(contiguous.dtype).encode("ascii"))
        hasher.update(repr(tuple(contiguous.shape)).encode("ascii"))
        hasher.update(contiguous.tobytes())
    hasher.update(np.asarray(float(effective_cutoff), dtype=np.float64).tobytes())
    return hasher.hexdigest()


def _candidate_graph_identity_factory(
    positions: np.ndarray,
    numbers: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    sources: np.ndarray,
    xyz: np.ndarray,
    radius: np.ndarray,
    effective_cutoff: float,
):
    """Bind one candidate graph's arrays; its digest is computed on first read.

    Preparing a graph is on the staged route's per-evaluation path, which never
    reads the digest, so the SHA-256 is deferred to the consumers that need a
    content identity (the ``Pipeline`` summary and the lockstep comparison).
    """

    return lambda: _candidate_graph_identity(
        positions, numbers, cell, pbc, sources, xyz, radius, effective_cutoff
    )


def _graph_node_types(handle: EvaluatorHandle, numbers: np.ndarray) -> np.ndarray:
    """Return the model-type index of every node, vectorised and cached.

    A dense lookup over the declared species replaces the per-atom Python
    mapping.  The staged route prepares a graph per evaluation on one cell, so
    the table is cached on the handle and keyed by the node numbers and the
    model species: a reordered cell, a re-species cell, and a changed atom
    count each miss.  The returned array is the cache entry; callers treat it
    as read-only.
    """

    evaluator = handle.evaluator
    species = tuple(int(number) for number in evaluator.atomic_numbers)
    key = (np.ascontiguousarray(numbers, dtype=np.int64).tobytes(), species)
    cached = handle.node_type_cache
    if cached is not None and cached[0] == key:
        return cached[1]
    highest = max(max(species, default=-1), int(numbers.max()) if numbers.size else -1)
    if numbers.size and int(numbers.min()) < 0:
        raise ValueError(
            f"pipeline graph contains element {int(numbers.min())} outside the "
            f"model's atomic_numbers {list(evaluator.atomic_numbers)}"
        )
    lookup = np.full(highest + 1, -1, dtype=np.int32)
    for index, number in enumerate(species):
        if 0 <= number <= highest:
            lookup[number] = index
    table = np.asarray(lookup[numbers], dtype=np.int32)
    outside = table < 0
    if np.any(outside):
        missing = int(numbers[outside][0])
        raise ValueError(
            f"pipeline graph contains element {missing} outside the "
            f"model's atomic_numbers {list(evaluator.atomic_numbers)}"
        )
    node_types = np.ascontiguousarray(table, dtype=np.int32)
    handle.node_type_cache = (key, node_types)
    return node_types


def prepare_graph(
    handle: EvaluatorHandle,
    model_data: Mapping[str, Any],
    route: RouteInfo,
    graph: Any,
    *,
    neighbor_skin: float = 0.0,
    neighbor_backend: str = "host",
    reuse_generation: int | None = None,
    host_neighbor_graph: Any | None = None,
    alchemical: AlchemicalGraph | None = None,
) -> CursorGraph:
    """Prepare one graph and the model-derived tables the cursor reads.

    The host graph is built at the model cutoff plus ``neighbor_skin``.  A
    Foundation cursor retains that candidate topology and compacts active
    edges natively by the model cutoff; an MH1 cursor receives the explicit
    ``radius < cutoff`` active projection.  Neither path changes a numerical
    kernel, and an edge outside the model cutoff never enters a computation.

    ``neighbor_backend="kokkos"`` lets the evaluator's native periodic builder
    own the graph: it constructs the topology, or only refreshes the positions
    when ``reuse_generation`` is still the evaluator's prepared-graph
    generation, and the returned graph carries no host edge arrays.

    ``host_neighbor_graph`` supplies the candidate topology of a host graph the
    caller already holds, so a caller that keeps a topology inside its skin
    prepares the same graph without rebuilding the neighbor list.  The caller
    owns that decision: the edge vectors, radii, and active projection are
    always recomputed from the current geometry here.

    With ``alchemical`` the prepared graph is the expanded receiver-major
    graph the whole-module route built. It is prepared as given and never
    rebuilt here: its candidate edges must keep the order the topology was
    expanded on.
    """

    from .neighbor_graph import build_host_neighbor_graph

    atoms = graph
    try:
        positions = np.asarray(atoms.positions, dtype=np.float64)
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        cell = np.asarray(atoms.cell, dtype=np.float64)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        try:
            volume = float(atoms.get_volume())
        except ValueError:
            # A zero-cell molecule has no ASE volume; the staged consumer
            # substitutes its own effective stress volume.
            volume = 0.0
    except AttributeError as error:
        raise TypeError(
            "Pipeline.prepare(graph) expects an ASE Atoms-like graph with "
            "positions, numbers, cell, pbc, and get_volume()"
        ) from error
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.size == 0:
        raise ValueError("pipeline graph positions must be a nonempty (N, 3)")
    if alchemical is not None:
        validate_alchemical_graph(route, alchemical)
        return _prepare_alchemical_graph(
            handle,
            route,
            atoms,
            alchemical,
            positions=positions,
            cell=cell,
            pbc=pbc,
            volume=volume,
            neighbor_skin=neighbor_skin,
        )
    evaluator = handle.evaluator
    node_types = _graph_node_types(handle, numbers)
    cutoff = float(evaluator.r_cut)
    skin = float(neighbor_skin)
    effective_cutoff = cutoff + skin
    if neighbor_backend == "kokkos":
        return _prepare_device_graph(
            atoms,
            route,
            positions,
            cell,
            node_types,
            volume,
            cutoff=cutoff,
            skin=skin,
            effective_cutoff=effective_cutoff,
            reuse_generation=reuse_generation,
            evaluator=evaluator,
        )
    neighbor_graph = (
        build_host_neighbor_graph(atoms, effective_cutoff)
        if host_neighbor_graph is None
        else host_neighbor_graph
    )
    xyz = neighbor_graph.edge_vectors(positions, cell)
    sources = np.asarray(neighbor_graph.sources, dtype=np.int32)
    radius = np.asarray(np.linalg.norm(xyz, axis=1), dtype=np.float64)
    active = radius < cutoff
    candidate_edges = int(radius.size)
    active_edges = int(np.count_nonzero(active))
    identity_factory = _candidate_graph_identity_factory(
        positions,
        numbers,
        cell,
        pbc,
        neighbor_graph.sources,
        xyz,
        radius,
        effective_cutoff,
    )
    graph_metadata = {
        "graph_cutoff": cutoff,
        "graph_neighbor_skin": skin,
        "graph_effective_cutoff": effective_cutoff,
        "graph_active_edges": active_edges,
        "graph_candidate_edges": candidate_edges,
    }
    if route.route == "mh1":
        candidate_sources = np.ascontiguousarray(sources, dtype=np.int64)
        candidate_receivers = np.ascontiguousarray(
            neighbor_graph.receivers, dtype=np.int64
        )
        candidate_shifts = np.ascontiguousarray(neighbor_graph.shifts, dtype=np.int32)
        candidate_num_neigh = np.asarray(neighbor_graph.num_neigh, dtype=np.int32)
        # The candidate stream and the compact stream are the same edge order,
        # so one gather serves both; the second was a duplicate per call.
        neigh_types = np.ascontiguousarray(node_types[sources], dtype=np.int32)
        candidate_neigh_types = neigh_types
        reference_xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1)
        # The payload stays at the candidate extent: the native positions-
        # mode producer selects the active prefix (radius < cutoff) into the
        # compact stream, and the candidate-indexed reverse publication and
        # directed-force rows stay sized for every in-skin geometry update.
        xyz_flat = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1)
        num_neigh = np.bincount(sources, minlength=len(atoms)).astype(np.int32)
        harmonics = np.asarray(
            evaluator._compute_mh1_pipeline_harmonics(xyz_flat), dtype=np.float32
        ).reshape(candidate_edges, (int(model_data["l_max"]) + 1) ** 2)
        inverse_cell = (
            np.ascontiguousarray(np.linalg.inv(cell), dtype=np.float64)
            if bool(np.any(pbc))
            else np.zeros((3, 3), dtype=np.float64)
        )
        payload = {
            "nodes": len(atoms),
            "edges": int(sources.size),
            "node_types": node_types,
            "neigh_types": neigh_types,
            "num_neigh": num_neigh,
            "sources": np.ascontiguousarray(sources, dtype=np.int64),
            "radius": radius,
            "xyz": xyz_flat,
            "harmonics": harmonics,
            "harmonics_extent": (int(sources.size), harmonics.shape[1]),
            "volume": volume if volume > 0.0 else 1.0,
            "candidate_edges": candidate_edges,
            "candidate_sources": candidate_sources,
            "candidate_receivers": candidate_receivers,
            "candidate_shifts": candidate_shifts,
            "candidate_num_neigh": candidate_num_neigh,
            "candidate_neigh_types": candidate_neigh_types,
            "reference_positions": np.ascontiguousarray(positions, dtype=np.float64),
            "reference_xyz": reference_xyz,
            "cell": np.ascontiguousarray(cell, dtype=np.float64),
            "inverse_cell": inverse_cell,
            "pbc": np.ascontiguousarray(pbc, dtype=np.int32),
            **graph_metadata,
        }
        return CursorGraph(
            atoms=atoms,
            route=route,
            volume=payload["volume"],
            payload=payload,
            cutoff=cutoff,
            neighbor_skin=skin,
            effective_cutoff=effective_cutoff,
            active_edges=active_edges,
            candidate_edges=candidate_edges,
            identity_factory=identity_factory,
        )
    xyz_flat = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1)
    generation = int(
        evaluator._prepare_factorized_graph(
            len(atoms),
            node_types,
            np.asarray(neighbor_graph.num_neigh, dtype=np.int32),
            sources,
            np.asarray(neighbor_graph.neighbor_types(node_types), dtype=np.int32),
        )
    )
    # An indexed substitution can have the same species and connectivity
    # as the plain graph. Native graph reuse then retains its coefficients.
    if getattr(evaluator, "alchemical_weights_active", False):
        raise ValueError(
            "The prepared graph still carries alchemical weights. "
            "Prepare a fresh Pipeline session for unweighted evaluation."
        )
    return CursorGraph(
        atoms=atoms,
        route=route,
        volume=volume if volume > 0.0 else 1.0,
        payload={
            "xyz": xyz_flat,
            "radius": radius,
            "node_types": node_types,
            "sources": np.ascontiguousarray(sources, dtype=np.int32),
            "num_neigh": np.asarray(neighbor_graph.num_neigh, dtype=np.int32),
            **graph_metadata,
        },
        cutoff=cutoff,
        neighbor_skin=skin,
        effective_cutoff=effective_cutoff,
        active_edges=active_edges,
        candidate_edges=candidate_edges,
        identity_factory=identity_factory,
        generation=generation,
        host_neighbor_graph=neighbor_graph,
    )


def _prepare_alchemical_graph(
    handle: EvaluatorHandle,
    route: RouteInfo,
    atoms: Any,
    alchemical: AlchemicalGraph,
    *,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    volume: float,
    neighbor_skin: float,
) -> CursorGraph:
    """Prepare the expanded graph exactly as the whole-module route built it."""

    from .neighbor_graph import validate_graph_cardinality

    evaluator = handle.evaluator
    (
        num_nodes,
        node_types,
        num_neigh,
        edge_sources,
        edge_neighbor_types,
        edge_xyz,
        edge_radius,
        _edge_receivers,
    ) = alchemical.inputs
    cutoff = float(evaluator.r_cut)
    skin = float(neighbor_skin)
    effective_cutoff = cutoff + skin
    node_types = np.ascontiguousarray(node_types, dtype=np.int32)
    sources = np.ascontiguousarray(edge_sources, dtype=np.int32)
    xyz = np.ascontiguousarray(edge_xyz, dtype=np.float64).reshape((-1, 3))
    radius = np.ascontiguousarray(edge_radius, dtype=np.float64)
    validate_graph_cardinality(int(num_nodes), int(sources.size))
    if (
        node_types.shape != (int(num_nodes),)
        or sources.shape != radius.shape
        or xyz.shape != (radius.size, 3)
    ):
        raise ValueError("alchemical graph extents are inconsistent")
    # The neighbor counts must be integer and sum to the edge stream before
    # the int32 cast: a truncated or fractional count would silently
    # reshape the expanded graph the native prepare builds.
    counts = np.asarray(num_neigh)
    if counts.dtype.kind not in "iu":
        raise ValueError(
            "Alchemical graph num_neigh must be an integer array; got dtype "
            f"{counts.dtype}."
        )
    total = int(counts.sum(dtype=np.int64))
    if total != int(sources.size):
        raise ValueError(
            f"Alchemical graph num_neigh sums to {total} but the graph "
            f"carries {int(sources.size)} edges."
        )
    num_neigh = np.ascontiguousarray(counts, dtype=np.int32)
    candidate_edges = int(radius.size)
    active_edges = int(np.count_nonzero(radius < cutoff))
    identity_factory = _candidate_graph_identity_factory(
        positions,
        np.asarray(alchemical.topology.node_atomic_numbers, dtype=np.int64),
        cell,
        pbc,
        sources,
        xyz,
        radius,
        effective_cutoff,
    )
    generation = int(
        evaluator._prepare_factorized_graph(
            int(num_nodes),
            node_types,
            num_neigh,
            sources,
            np.ascontiguousarray(edge_neighbor_types, dtype=np.int32),
        )
    )
    return CursorGraph(
        atoms=atoms,
        route=route,
        volume=volume if volume > 0.0 else 1.0,
        payload={
            "xyz": xyz.reshape(-1),
            "radius": radius,
            "node_types": node_types,
            "sources": sources,
            "num_neigh": num_neigh,
            "graph_cutoff": cutoff,
            "graph_neighbor_skin": skin,
            "graph_effective_cutoff": effective_cutoff,
            "graph_active_edges": active_edges,
            "graph_candidate_edges": candidate_edges,
        },
        cutoff=cutoff,
        neighbor_skin=skin,
        effective_cutoff=effective_cutoff,
        active_edges=active_edges,
        candidate_edges=candidate_edges,
        identity_factory=identity_factory,
        generation=generation,
        alchemical_version=int(alchemical.version),
    )


def _prepare_device_graph(
    atoms,
    route: RouteInfo,
    positions: np.ndarray,
    cell: np.ndarray,
    node_types: np.ndarray,
    volume: float,
    *,
    cutoff: float,
    skin: float,
    effective_cutoff: float,
    reuse_generation: int | None,
    evaluator: Any,
) -> CursorGraph:
    """Prepare the graph the native periodic builder owns.

    The topology is rebuilt unless ``reuse_generation`` is still the
    evaluator's prepared-graph generation.  Either way the positions state is
    refreshed afterwards: the cursor is constructed without edge arrays and
    takes its geometry from that state, which a fresh topology does not carry
    yet.  The builder reports its directed-edge count only when it constructs
    a topology, so a positions-only refresh reports no extent.
    """

    from .neighbor_graph import validate_graph_cardinality

    positions_flat = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1)
    num_edges = 0
    if not (
        reuse_generation is not None
        and reuse_generation == getattr(evaluator, "factorized_graph_generation", None)
    ):
        device_graph = evaluator._prepare_periodic_factorized_graph(
            node_types,
            positions_flat,
            np.ascontiguousarray(cell, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(np.linalg.inv(cell), dtype=np.float64).reshape(-1),
            effective_cutoff,
        )
        num_edges = int(device_graph["num_edges"])
        validate_graph_cardinality(len(atoms), num_edges)
    generation = int(evaluator._prepare_prepared_factorized_positions(positions_flat))
    return CursorGraph(
        atoms=atoms,
        route=route,
        volume=volume if volume > 0.0 else 1.0,
        payload={
            "xyz": np.empty(0, dtype=np.float64),
            "radius": np.empty(0, dtype=np.float64),
            "node_types": node_types,
            "sources": np.empty(0, dtype=np.int32),
            "num_neigh": np.empty(0, dtype=np.int32),
            "graph_cutoff": cutoff,
            "graph_neighbor_skin": skin,
            "graph_effective_cutoff": effective_cutoff,
            "graph_active_edges": num_edges,
            "graph_candidate_edges": num_edges,
        },
        cutoff=cutoff,
        neighbor_skin=skin,
        effective_cutoff=effective_cutoff,
        active_edges=num_edges,
        candidate_edges=num_edges,
        positions_geometry=True,
        generation=generation,
    )


def make_foundation_cursor(
    handle: EvaluatorHandle, graph: CursorGraph, field: np.ndarray | None
):
    """Construct one native MH0 cursor over the prepared graph.

    A device-built graph passes no edge arrays: the cursor takes its geometry
    from the evaluator's positions state.
    """

    if graph.positions_geometry:
        xyz = radius = np.empty(0, dtype=np.float64)
    else:
        xyz = graph.payload["xyz"]
        radius = graph.payload["radius"]
    return native._make_foundation_pipeline_cursor(
        handle.evaluator,
        xyz,
        radius,
        None if field is None else np.asarray(field, dtype=np.float64),
    )


def make_mh1_cursor(
    handle: EvaluatorHandle,
    model_data: dict[str, Any],
    graph: CursorGraph,
    *,
    precision: str,
    packet_extents: Any,
    node_state_policy: str | None = None,
    tile_mode: str | None = None,
    tile_rows: int | None = None,
    l0_route: str = "auto",
    preparation: Any = None,
    l0_store: Any = None,
) -> tuple[Any, Any]:
    """Construct one native MH1 forward/reverse cursor and its carrier.

    ``preparation`` is the bundle's ``Mh1WalkPreparation``: it is a function of
    the model and precision alone, so a caller that already owns one - the
    staged calculator, or a ``Pipeline`` building a second session - passes it
    rather than paying its projection, validation and fingerprinting again.
    ``l0_store`` is likewise model- and species-keyed: a caller rebuilding a
    carrier for a new neighbour graph passes the previous carrier's store so
    the prepared layer-0 entry survives (preparing one costs 3.80 s at 5,000
    atoms).
    """

    from .mh1_pipeline_native import Mh1NativePipeline
    from .mh1_pipeline_walk import prepare_walk

    evaluator = handle.evaluator
    if preparation is None:
        preparation = prepare_walk(model_data, precision=precision)
    elif getattr(preparation, "precision", None) != precision:
        raise ValueError(
            "an MH1 walk preparation must be built at the session's precision: "
            f"preparation precision={getattr(preparation, 'precision', None)!r}, "
            f"session precision={precision!r}"
        )
    carrier = Mh1NativePipeline(
        evaluator,
        preparation,
        model_data,
        packet_extents,
        evaluator.r_cut,
        precision=precision,
        node_state_policy=node_state_policy,
        tile_mode=tile_mode,
        tile_rows=tile_rows,
        l0_route=l0_route,
        l0_store=l0_store,
    )
    payload = graph.payload
    vocabulary = carrier._spline_vocabulary(payload)
    generation = evaluator.mh1_pipeline_table_generation
    retained = handle.mh1_layer_tables
    if (
        retained is not None
        and retained.preparation is preparation
        and retained.generation == generation
        and retained.vocabulary == vocabulary
    ):
        carrier._spline_cache[vocabulary] = retained.tables
    else:
        handle.mh1_layer_tables = None
    carrier.prepare(
        payload, num_nodes=int(payload["nodes"]), num_edges=int(payload["edges"])
    )
    tables = carrier._cached_layer_tables(payload)
    if tables is None:
        raise RuntimeError("MH1 graph preparation did not retain its layer tables")
    program = carrier.embedding_program
    cursor = evaluator._mh1_pipeline_forward_cursor(
        carrier.workspace,
        payload["node_types"],
        payload["num_neigh"],
        payload["neigh_types"],
        payload["sources"],
        payload["radius"],
        payload["harmonics"],
        payload["candidate_sources"],
        payload["candidate_num_neigh"],
        payload["candidate_neigh_types"],
        payload["reference_positions"],
        payload["reference_positions"],
        payload["reference_xyz"],
        payload["cell"],
        payload["inverse_cell"],
        payload["pbc"],
        program["model_indices"],
        program["instructions"],
        program["path_weights"],
        program["weights"],
        program["output_mask"],
        tables,
        None,
        False,
        True,
    )
    evaluator._mh1_pipeline_configure_reverse(
        cursor,
        payload["node_types"],
        payload["num_neigh"],
        payload["neigh_types"],
        payload["sources"],
        payload["radius"],
        payload["xyz"],
        payload["harmonics"],
        tables,
        carrier.fold_instructions,
        carrier.fold_path_weights,
        float(graph.volume),
        False,
    )
    if handle.mh1_layer_tables is None:
        handle.mh1_layer_tables = _Mh1LayerTables(
            preparation, generation, vocabulary, tables
        )
    return cursor, carrier


def make_session_cursor(
    entry: family_registry.FamilyEntry,
    handle: EvaluatorHandle,
    model_data: dict[str, Any],
    graph: CursorGraph,
    *,
    precision: str | None = None,
    packet_extents: Any = None,
    node_state_policy: str | None = None,
    tile_mode: str | None = None,
    tile_rows: int | None = None,
    l0_route: str = "auto",
    preparation: Any = None,
    l0_store: Any = None,
    field: np.ndarray | None = None,
) -> tuple[Any, Any]:
    """Construct one family's session cursor through the declared family.

    The two cursor constructors stay the implementation; this entry asks the
    entry which cursor family it binds to and returns the pair every caller
    consumes. An MH-1 cursor carries its native walk carrier as the second
    element; a foundation cursor has no carrier, so its second element is
    ``None``. ``field`` is the global field a foundation cursor binds and is
    ignored by the MH-1 branch, exactly as the two constructors already
    differ. ``precision`` is the scalar an MH-1 cursor builds its walk at and
    is not part of a foundation cursor at all, so a foundation caller may pass
    none.
    """

    declaration = family_registry.staged_of(entry)
    if declaration.cursor_family == "mh1":
        return make_mh1_cursor(
            handle,
            model_data,
            graph,
            precision=precision,
            packet_extents=packet_extents,
            node_state_policy=node_state_policy,
            tile_mode=tile_mode,
            tile_rows=tile_rows,
            l0_route=l0_route,
            preparation=preparation,
            l0_store=l0_store,
        )
    return make_foundation_cursor(handle, graph, field), None
