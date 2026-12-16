"""Public model-type-dispatching prepare entry point.

``prepare_model`` reads a compact model JSON, validates its top-level
``model_type`` against the schema registry
(``execution_schemas.schema_for``), resolves the pipeline name from
``execution_schemas.PIPELINE_NAMES``, and routes to the existing prepare
machinery for that pipeline:

- ``MACE`` (pipeline ``mh0``): the foundation-stage path
  (``staged_bundle.load_foundation_stage_bundle``), one artifact per registry
  stage.
- ``MACE_Nonlinear`` (pipeline ``mh1``): the whole-module host plugin (the
  target's declared MH-1 host artifact adapter) or, with ``stages=True``, the
  native source-keyed per-stage resolution (sequence v3, every artifact
  slot). MH1 whole-module remains the default in M7-A; the staged route is
  explicit.
- ``MACE_Polar`` (pipeline ``polar``): the family mounts the MH-1 backbone's
  own stage set, so ``stages=True`` resolves the same sequence v3 artifact
  slots from the polar model's projection (its backbone is the MH-1
  backbone). The family has no policy cell, so an unqualified request keeps
  its retained non-staged whole-model route and the staged route is explicit.

- ``MACELES`` (pipeline ``mh0``): generated R1 remains the default; an
  explicit ``stages=True`` request selects its named MH-0 foundation bundle.

``MACEField``, ``MACELES`` and ``MACE_Polar`` keep their existing non-staged
target routes, reported by name before any output, because none of them has a
policy cell: only an explicit ``stages=True`` request selects a bundle, and it
dispatches by that family's own pipeline entry. A staged ``MACEField`` request
dispatches to its FP32 foundation bundle on admitted backends; the field
graph's own admission runs in the artifact gate. D3-configured stage requests are admitted with backbone-only
stage identity; the correction remains external.

Preparation itself is native: the renderers, the cache engine, compiler
discovery, compilation, and publication run in the extension
(``jit_prepare_native`` forwarders), so an embedder can prepare a stage set
with no Python renderer on the path. This module adds dispatch only.

The target's MH-1 whole-module adapter is the one piece whose identity the
caller does not supply for itself: it renders/compiles through
``prepare_mh1_host_artifact`` and reads its host JIT tier from
``SYMMETRIX_JIT_HOST_TARGET``. A caller that declares an explicit tier
therefore applies it to that call only (``_declared_host_target``); nothing
else mutates process state.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The non-staged route each target-only family retains. The vocabulary is
#: deliberately the route's own, never a fabricated stage-bundle outcome. A
#: staged request is not answered from this table: the field family's staged
#: route is the MH-0 foundation bundle, which ``prepare_model`` dispatches to,
#: and the policy's explicit stage-recipe table currently answers it with its
#: named no-admitted-recipe refusal.
_RETAINED_ROUTES = {
    "MACEField": "generated R1 artifact",
    "MACELES": "generated R1 artifact",
    "MACE_Polar": "non-staged whole-model",
}

HOST_TARGET_ENVIRONMENT_VARIABLE = "SYMMETRIX_JIT_HOST_TARGET"


@dataclass
class PrepareReport:
    """Summary of one successful ``prepare_model`` run.

    ``execution_path`` is ``bundle`` for the source-keyed stage set or
    ``whole-module`` for the default R1 artifact or MH1 host plugin.

    ``execution_profile`` and ``artifact_recipe`` are the policy provenance of
    the run: the profile the resolution used (explicit, or the cell
    promotion's when omitted) and the named recipe that profile selected. They
    are reported, never re-derived here.
    """

    model_type: str
    pipeline: str
    stages: list[str] = field(default_factory=list)
    artifacts: list[Path] = field(default_factory=list)
    execution_path: str = "whole-module"
    stage_variants: dict[str, str] = field(default_factory=dict)
    pending_slots: list[dict[str, Any]] = field(default_factory=list)
    execution_profile: str | None = None
    artifact_recipe: str | None = None


def _read_model_json(model_json: Path) -> tuple[Path, dict[str, Any]]:
    model_path = Path(model_json).expanduser().resolve()
    try:
        with model_path.open(encoding="utf-8") as stream:
            model_data = json.load(stream)
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(
            f"could not read compact Symmetrix model JSON {model_path}: {error}"
        ) from error
    if not isinstance(model_data, dict):
        raise ValueError("compact Symmetrix model JSON must contain an object")  # noqa: TRY004
    return model_path, model_data


def _peek_model_type(model_json: Path) -> str | None:
    """The model file's ``model_type``, or ``None`` when it cannot be read.

    Only the deprecated compatibility entry points use this: they must not
    change what an unreadable model does (the adapter's own diagnostic stays
    in charge), so an unreadable file keeps the legacy route.
    """

    try:
        value = json.loads(Path(model_json).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    model_type = value.get("model_type", "MACE")
    return model_type if isinstance(model_type, str) else None


def retained_route_for(model_type: str) -> str | None:
    """The retained non-staged route of a target family, or ``None``.

    Resolution goes through the target family registry, so a model type no
    declared family admits resolves to ``None`` and the caller's own named
    rejection stays in charge.
    """

    from . import family_registry

    route = _RETAINED_ROUTES.get(model_type)
    if route is None:
        return None
    entry = family_registry.declared_registry().detect(model_type=model_type)
    if entry is None:
        return None
    return route


def _retained_route_error(model_type: str, route: str) -> ValueError:
    return ValueError(
        f"model_type {model_type!r} retains its existing {route} route; an "
        "unqualified prepare request does not select a stage bundle for it. A "
        "family whose policy declares an explicit stage recipe prepares that "
        "bundle only when the request asks for stages (--stages), and a family "
        "with no declared recipe has no stage bundle at all"
    )


def _prepare_pipeline(model_type: str, *, stages: bool) -> str:
    """The pipeline a prepare run dispatches to, or the request's named refusal.

    A target-only family answers every non-staged request from its retained
    route. A family the policy describes resolves its prepared pipeline
    directly; an explicit stage request leaves the retained route for that
    family's own pipeline entry where the prepare registry names one
    (``MACELES`` dispatches to ``mh0``, where the policy's explicit
    ``mh0-les-foundation-bundle`` recipe answers it, and ``MACE_Polar`` to
    ``polar`` for its backbone bundle). ``MACEField`` also dispatches to
    ``mh0`` on an explicit stage request, where its own
    ``macefield-foundation-bundle`` recipe answers it. There is no MACEField
    prepare schema; the graph's own admission runs in the artifact gate. A
    model type neither registry claims keeps the schema registry's own named
    rejection.
    """

    from .execution_schemas import PIPELINE_NAMES, schema_for

    route = retained_route_for(model_type)
    if route is None:
        schema_for(model_type)
        return PIPELINE_NAMES[model_type]
    if not stages:
        raise _retained_route_error(model_type, route)
    if model_type in PIPELINE_NAMES:
        schema_for(model_type)
        return PIPELINE_NAMES[model_type]
    return "mh0"


def _foundation_target(backend: str) -> str:
    if backend == "host":
        return "host"
    if backend == "cuda":
        from . import symmetrix as native
        from .pipeline_targets import is_cuda_stage_target

        if not native._kokkos_is_initialized():
            native._init_kokkos()
        architecture = str(
            native._execution_device_execution_environment().get("architecture", "")
        )
        if not is_cuda_stage_target(architecture):
            raise RuntimeError(
                "the cuda prepare backend requires a visible CUDA device; "
                f"the loaded backend reported {architecture!r}"
            )
        return architecture
    if backend == "hip":
        from . import symmetrix as native
        from .pipeline_targets import is_gfx_stage_target

        architecture = str(native._backend_build_info().get("architecture", ""))
        if not is_gfx_stage_target(architecture):
            raise ValueError(
                "the hip prepare backend requires a loaded HIP gfx architecture; "
                f"got {architecture!r}"
            )
        return architecture
    raise ValueError(
        f"unknown prepare backend {backend!r}; expected 'host', 'cuda', or 'hip'"
    )


def _execution_policy(model_type, *, backend, precision, execution_profile):
    """Resolve the prepare run's policy cell, final profile and recipe.

    ``backend`` is the policy backend key (``host``/``cuda``), not the CLI
    prepare backend's target tier. An explicit profile selects the cell's
    corresponding recipe; omitting it selects the cell promotion's profile.
    The profile is a request, never silently substituted: an unmapped literal
    is refused by name.
    """

    from .policy import EXECUTION_PROFILES, resolve_policy

    if execution_profile is not None and execution_profile not in EXECUTION_PROFILES:
        raise ValueError("execution_profile must be 'capacity' or 'speed'.")
    resolution = resolve_policy(
        model_type,
        backend,
        precision,
        execution_profile=execution_profile,
    )
    profile = execution_profile or resolution.promotion.execution_profile
    return resolution, profile


def _require_native_prepare_engine() -> None:
    """Refuse the public prepare API unless the native engine is selected.

    The promise of this API is that no Python renderer takes part: rendering,
    admission, compilation, and publication all run in the shared native
    implementation. ``SYMMETRIX_JIT_PREPARE_BACKEND=python`` would re-enter the
    release branch's legacy Python renderer inside the foundation bundle, so
    the API refuses it by name before constructing an evaluator or touching
    the filesystem.
    """

    from .jit_prepare_native import PREPARE_BACKEND_ENVIRONMENT_VARIABLE, native_enabled

    if native_enabled():
        return
    raise RuntimeError(  # noqa: TRY004
        "the public prepare API requires the native prepare engine "
        f"({PREPARE_BACKEND_ENVIRONMENT_VARIABLE}=cpp, the default); the "
        "selected backend has no faithful stage-bundle request/admission/"
        "publication path, so nothing was built"
    )


def _stage_selection(
    model_type: str,
    backend: str,
    precision: str | None = None,
) -> tuple[str, Mapping[str, str]]:
    """The explicit stage-bundle recipe and its complete concrete map.

    An explicit stage request is the only way to select a bundle recipe: the
    cell's profiles name the execution the runtime uses (whole-module/R1), so
    the bundle is a separately named policy recipe. A family/backend with no
    admitted bundle recipe is refused by name; registry defaults are never
    substituted for a missing recipe. ``precision`` carries the request's
    scalar precision so the device default map stays within the CUDA
    shared-memory window at double scalars; a caller that leaves it unset
    gets the promoted table unchanged.
    """

    from .foundation_pipeline_stages import apply_precision_aware_r1_reverse_default
    from .policy import concrete_stage_variants, explicit_stage_recipe

    recipe = explicit_stage_recipe(model_type, backend)
    if recipe is None:
        raise ValueError(
            f"model_type {model_type!r} on backend {backend!r} has no admitted "
            "stage-bundle recipe; the policy's explicit stage table defines "
            "none for this family/backend, so no stage bundle may be built "
            "(the runtime uses the cell's selected recipe instead)"
        )
    variants = dict(concrete_stage_variants(recipe))
    if not variants:
        raise ValueError(
            f"artifact recipe {recipe.id!r} declares no complete stage-variant "
            "map; an explicit stage request requires a bundle recipe with "
            "concrete stage variants"
        )
    if backend == "host" and recipe.model_type in ("MACE", "MACEField", "MACELES"):
        variants = _host_foundation_variants(recipe.stage_variants)
    if backend != "host":
        # The device map keeps the FP64 R1 reverse default within the CUDA
        # shared-memory window; a recipe's declared r1_reverse override
        # still wins.
        apply_precision_aware_r1_reverse_default(
            variants,
            device_target=True,
            precision=precision,
            explicit="r1_reverse" in recipe.stage_variants,
        )
    return recipe.id, variants


def _host_foundation_variants(variants: Mapping[str, str]) -> dict[str, str]:
    """Resolve an MH0 bundle recipe's explicit overrides onto the host table.

    A host foundation artifact exports one uniform C entry and implements only
    the variants in ``HOST_STAGE_ALLOWED``. The policy's foundation recipe's
    expanded device map carries the promoted device arithmetic variants
    (``warp_float``, ``packed_edge``, ...) and device defaults, which the host
    renderer refuses by name and must not substitute for the host default
    table. A host request therefore starts from ``HOST_STAGE_VARIANTS`` (the
    promoted host defaults) and keeps an explicitly declared recipe override
    only where the host target declares a body for it. Device recipes are
    forwarded verbatim.
    """

    from .foundation_pipeline_stages import HOST_STAGE_ALLOWED, HOST_STAGE_VARIANTS

    selected = dict(HOST_STAGE_VARIANTS)
    for stage, variant in variants.items():
        if variant in HOST_STAGE_ALLOWED.get(stage, ("baseline",)):
            selected[stage] = variant
    return selected


def _prepare_r1_artifact(
    model_path: Path,
    *,
    backend: str,
    precision: str,
) -> tuple[list[str], list[Path]]:
    """Prepare the selected generated R1 artifact for the requested target."""

    if backend == "host":
        from .mace_jit_host_artifact import prepare_jit_host_artifact

        result = prepare_jit_host_artifact(model_path, precision=precision)
    elif backend == "cuda":
        from .mace_jit_device_artifact import prepare_jit_device_artifact

        result = prepare_jit_device_artifact(model_path, precision=precision)
    elif backend == "hip":
        from .mace_jit_device_artifact import prepare_jit_device_artifact

        result = prepare_jit_device_artifact(
            model_path, precision=precision, backend="hip"
        )
    else:
        raise ValueError(
            f"unknown prepare backend {backend!r}; expected 'host', 'cuda', or 'hip'"
        )
    return ["R1"], [Path(result.artifact_path)]


def _whole_module_artifact_recipe():
    """The named recipe a whole-module preparation actually produces."""

    return "mh1-whole-module"


def _foundation_evaluator(model_path: Path, model_type: str, precision: str):
    """The family-declared Kokkos evaluator a foundation preparation needs."""

    from . import family_registry, symmetrix as native

    entry = family_registry.declared_registry().detect(model_type=model_type)
    if entry is None:
        raise RuntimeError(  # noqa: TRY004
            f"the family registry admits no family for model type {model_type!r}"
        )
    evaluator_class = family_registry.resolve_evaluator_class(
        entry, model_type=model_type, dtype=precision, native=native
    )
    return evaluator_class(str(model_path))


def _prepare_foundation_pipeline(
    model_path: Path,
    model_data: dict[str, Any],
    *,
    backend: str,
    precision: str,
    stage_variants: Mapping[str, str] | None = None,
) -> tuple[list[str], list[Path]]:
    """Prepare every foundation stage on the existing foundation-stage path.

    ``stage_variants`` is the explicit bundle recipe's complete concrete map,
    forwarded verbatim to the shared native request.
    """
    from .staged_bundle import load_foundation_stage_bundle

    evaluator = _foundation_evaluator(
        model_path, str(model_data.get("model_type", "MACE")), precision
    )
    # Bundle publication loads the prepared stages through the evaluator, and
    # the native loader requires the direct foundation policies to be enabled
    # first (the pipeline setter itself enforces direct_foundation=True).
    for setter_name in ("_set_direct_foundation", "_set_direct_foundation_pipeline"):
        setter = getattr(evaluator, setter_name, None)
        if not callable(setter):
            raise RuntimeError(  # noqa: TRY004
                "foundation pipeline preparation requires a native evaluator "
                "with direct foundation pipeline support"
            )
        setter(True)
    bundle = load_foundation_stage_bundle(
        evaluator,
        model_data,
        stage_variants=stage_variants,
        target=_foundation_target(backend),
        precision=precision,
    )
    stages = list(bundle["stages"])
    artifacts = [Path(record["path"]) for record in bundle["stages"].values()]
    return stages, artifacts


def _require_matching_jit_generation_version() -> int:
    from . import symmetrix as native_symmetrix
    from .jit import JIT_GENERATION_VERSION

    query = getattr(native_symmetrix, "_required_jit_generation_version", None)
    if not callable(query):
        raise RuntimeError(  # noqa: TRY004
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


@contextlib.contextmanager
def _declared_host_target(host_target: str | None):
    """Apply a package build's declared host tier to one adapter call.

    The target's MH-1 whole-module adapter exposes no tier parameter; it reads
    its host JIT policy from ``SYMMETRIX_JIT_HOST_TARGET`` like every native
    prepare caller. A declared tier is scoped to this call and restored after,
    so the build's cache keys stay reproducible without leaking process state.
    """

    if host_target is None:
        yield
        return
    previous = os.environ.get(HOST_TARGET_ENVIRONMENT_VARIABLE)
    os.environ[HOST_TARGET_ENVIRONMENT_VARIABLE] = host_target
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(HOST_TARGET_ENVIRONMENT_VARIABLE, None)
        else:
            os.environ[HOST_TARGET_ENVIRONMENT_VARIABLE] = previous


def _require_mh1_module_backend(backend: str) -> None:
    if backend != "host":
        raise ValueError(
            "whole-module MH1 preparation supports the host backend only; "
            "request --stages for device artifacts"
        )


def _prepare_mh1_module(
    model_path: Path,
    model_data: dict[str, Any],
    *,
    backend: str,
    precision: str,
    cache_root: str | Path | None = None,
    host_target: str | None = None,
    record: dict[str, Any] | None = None,
) -> tuple[list[str], list[Path]]:
    """Prepare the whole-module MH1 host plugin on the target's adapter.

    ``cache_root`` and ``host_target`` are the package-build seam: the manifest
    build compiles the opt-out plugin into its own explicit cache root under a
    declared host tier, while the runtime prepare keeps the default cache and
    automatic policy. ``record`` (when given) receives the artifact identity so
    the build can publish it beside the model's bundle manifest.
    """

    _require_mh1_module_backend(backend)
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")

    from .mace_nonlinear_execution_contract import MH1_CONTRACT_KEY
    from .mace_nonlinear_jit_artifact import prepare_mh1_host_artifact

    _require_matching_jit_generation_version()
    with _declared_host_target(host_target):
        result = prepare_mh1_host_artifact(
            model_path,
            precision=precision,
            cache_root=cache_root,
        )
    if record is not None:
        artifact = Path(result.artifact_path)
        record.update(
            {
                "path": str(artifact),
                "cache_key": result.cache_key,
                "build_status": result.status,
                "so_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "abi": result.abi,
                "abi_version": result.abi_version,
                "precision": precision,
                "host_target": host_target or "automatic",
            }
        )
    return [MH1_CONTRACT_KEY], [Path(result.artifact_path)]


def _mh1_pending_slots(prepared_stages: set[str]) -> list[dict[str, Any]]:
    """Sequence v3 slots without a prepared artifact, in sequence order.

    The ``e`` slot is a native interlude by design and is reported as
    ``native-interlude``; an artifact slot whose family has no native renderer
    is ``renderer-pending`` (empty for a complete build, but the vocabulary
    stays so a partially registered build reports honestly).
    """

    from .mh1_pipeline_topology import mh1_pipeline_sequence_manifest

    pending: list[dict[str, Any]] = []
    for slot in mh1_pipeline_sequence_manifest()["slots"]:
        if slot["stage"] in prepared_stages:
            continue
        pending.append(
            {
                "stage": slot["stage"],
                "kind": slot["kind"],
                "layer": slot["layer"],
                "direction": slot["direction"],
                "status": (
                    "renderer-pending" if slot["artifact"] else "native-interlude"
                ),
            }
        )
    return pending


def _mh1_stage_evaluator(model_path: Path, precision: str):
    """Native MH1 evaluator, only needed for the sm_120 stage target."""

    from . import symmetrix as native

    evaluator_name = (
        "MACENonlinearKokkos" if precision == "float64" else "MACENonlinearKokkosFloat"
    )
    evaluator_class = getattr(native, evaluator_name, None)
    if evaluator_class is None:
        raise RuntimeError(  # noqa: TRY004
            "this Symmetrix build does not provide the requested MH1 evaluator "
            f"({evaluator_name}); rebuild it with the active source tree"
        )
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return evaluator_class(str(model_path))


def _prepare_mh1_stages(
    model_path: Path,
    model_data: dict[str, Any],
    *,
    backend: str,
    precision: str,
    stage_variants: Mapping[str, str] | None = None,
) -> tuple[list[str], list[Path], dict[str, str], list[dict[str, Any]]]:
    """Resolve and prepare the MH1 stage set on the source-keyed native flow.

    Each stage is resolved independently in requested -> installed package ->
    user cache -> compile-on-miss order; this call compiles misses into the
    user cache. ``stage_variants`` is the selected policy recipe's concrete
    map and is forwarded verbatim, so the resolver requests the recipe the
    policy selected instead of the registry defaults.
    """

    from . import family_registry
    from .pipeline_artifacts import resolve_staged_stage_set

    entry = family_registry.declared_registry().by_key("MACE_Nonlinear")
    staged_decl = family_registry.staged_of(entry)
    stage_order = family_registry.resolve_symbol(staged_decl.stage_sequence)
    evaluator = (
        _mh1_stage_evaluator(model_path, precision)
        if backend in ("cuda", "hip")
        else None
    )
    selection = resolve_staged_stage_set(
        entry,
        model_data,
        evaluator=evaluator,
        target=_foundation_target(backend),
        precision=precision,
        compile_policy="prepare-on-miss",
        stage_variants=stage_variants or None,
    )
    if selection["status"] != "ready":
        raise RuntimeError(selection.get("reason") or "MH1 stage compilation failed.")
    prepared = {
        item["stage"]: dict(item["record"]) for item in selection["lookup"]["outcomes"]
    }
    stages = [stage for stage in stage_order(model_data) if stage in prepared]
    artifacts = [Path(prepared[stage]["path"]) for stage in stages]
    variants = {stage: prepared[stage]["variant"] for stage in stages}
    return stages, artifacts, variants, _mh1_pending_slots(set(stages))


def _plan_prepare(
    model_data: dict[str, Any],
    *,
    backend: str,
    precision: str | None,
    stages: bool,
    execution_profile: str | None,
) -> tuple[str, PrepareReport]:
    """Resolve request admission and artifact slots without preparing artifacts."""
    model_type = str(model_data.get("model_type", "MACE"))
    pipeline = _prepare_pipeline(model_type, stages=stages)
    if backend not in ("host", "cuda", "hip"):
        raise ValueError(
            f"unknown prepare backend {backend!r}; expected 'host', 'cuda', or 'hip'"
        )
    resolved_precision = precision or "float64"
    if resolved_precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")
    _require_native_prepare_engine()
    from .policy import model_type_has_cells

    # A family the policy describes has a runtime default; a retained-route
    # family has no cell at all, so only an explicit stage request can prepare
    # its bundle and it reports no execution profile. The retained-route
    # refusal for an unqualified request is the dispatch seam's, not a second
    # spelling here.
    cell_admits = model_type_has_cells(model_type)
    if not cell_admits and execution_profile is not None:
        raise ValueError(
            f"execution_profile {execution_profile!r} selects a policy "
            f"cell's artifact recipe, and model_type {model_type!r} has no "
            "policy cell; omit the profile to prepare its explicit stage "
            "bundle"
        )
    resolved_cell = (
        _execution_policy(
            model_type,
            backend=backend,
            precision=resolved_precision,
            execution_profile=execution_profile,
        )
        if cell_admits
        else None
    )
    resolution, profile = resolved_cell if resolved_cell is not None else (None, None)
    stage_variants: dict[str, str] = {}
    pending_slots: list[dict[str, Any]] = []
    artifact_recipe = resolution.artifact_recipe if resolution is not None else None
    if stages:
        artifact_recipe, stage_variants = _stage_selection(
            model_type, backend, precision=resolved_precision
        )
        execution_path = "bundle"
        if pipeline == "mh0":
            from .foundation_pipeline_stages import foundation_stage_order
            from .pipeline_artifacts import _refuse_unserved_foundation_fp64

            _refuse_unserved_foundation_fp64(model_type, backend, resolved_precision)
            planned_stages = list(foundation_stage_order(model_data))
            if (
                model_data.get("num_interactions") == 1
                and resolved_precision != "float32"
            ):
                raise ValueError(
                    "Single-layer foundation pipeline requires float32 precision"
                )
        else:
            from .mh1_pipeline_stages import mh1_stage_order

            planned_stages = list(mh1_stage_order(model_data))
            pending_slots = _mh1_pending_slots(set(planned_stages))
        stage_variants = {stage: stage_variants[stage] for stage in planned_stages}
    else:
        execution_path = "whole-module"
        if resolution.pipeline != "whole-module":
            raise ValueError(
                f"selection policy cell {resolution.cell_id} resolves pipeline "
                f"{resolution.pipeline!r} ({resolution.compile_policy}); this engine "
                "prepares compiled R1, whole-module, or explicit stage-bundle "
                "artifacts only"
            )
        if pipeline == "mh0":
            planned_stages = ["R1"]
        else:
            from .mace_nonlinear_execution_contract import MH1_CONTRACT_KEY

            _require_mh1_module_backend(backend)
            planned_stages = [MH1_CONTRACT_KEY]
            artifact_recipe = _whole_module_artifact_recipe()
    return resolved_precision, PrepareReport(
        model_type=model_type,
        pipeline=pipeline,
        stages=planned_stages,
        execution_path=execution_path,
        stage_variants=stage_variants,
        pending_slots=pending_slots,
        execution_profile=profile,
        artifact_recipe=artifact_recipe,
    )


def prepare_model(
    model_json: Path,
    *,
    backend: str = "host",
    precision: str | None = None,
    stages: bool = False,
    execution_profile: str | None = None,
) -> PrepareReport:
    """Validate a model JSON and prepare its pipeline artifacts by model type.

    Dispatch follows the resolved policy pipeline. ``MACE`` host/CUDA cells
    resolve the generated R1 route, so a default call prepares that R1
    artifact. ``MACE_Nonlinear`` host resolves the whole-module plugin (the
    M7-A default) and its CUDA cells resolve whole-module too. ``stages=True``
    is an explicit stage request: it selects the policy's separately named
    stage-bundle recipe (``mh0-foundation-bundle`` for MH0,
    ``mh1-host-bundle`` for MH1) and forwards its complete concrete map; a
    family/backend without an admitted bundle recipe is refused before any
    evaluator, compiler, or output.

    ``execution_profile`` selects the policy cell's named artifact recipe for
    that profile (``capacity``/``speed``); omitted, the cell promotion's
    profile applies. The report records both the profile and the recipe that
    was actually prepared.

    ``MACEField``, ``MACELES`` and ``MACE_Polar`` retain their non-staged
    routes. A family with no policy cell (``MACELES``, ``MACE_Polar``) reports
    no execution profile, and ``stages=True`` selects only its declared stage
    bundle (``mh0-les-foundation-bundle`` for MACELES,
    ``polar-mh1-backbone-bundle`` for MACE_Polar). An explicit stage request
    for ``MACEField`` dispatches to the MH-0 foundation bundle (its only staged
    route) and is answered by the policy's explicit stage-recipe table, with
    the field graph's own admission in the artifact gate. Every refusal names
    the retained route before any filesystem output.
    """

    model_path, model_data = _read_model_json(model_json)
    resolved_precision, report = _plan_prepare(
        model_data,
        backend=backend,
        precision=precision,
        stages=stages,
        execution_profile=execution_profile,
    )
    if stages and report.pipeline == "mh0":
        report.stages, report.artifacts = _prepare_foundation_pipeline(
            model_path,
            model_data,
            backend=backend,
            precision=resolved_precision,
            stage_variants=report.stage_variants,
        )
    elif stages:
        (
            report.stages,
            report.artifacts,
            report.stage_variants,
            report.pending_slots,
        ) = _prepare_mh1_stages(
            model_path,
            model_data,
            backend=backend,
            precision=resolved_precision,
            stage_variants=report.stage_variants,
        )
    elif report.pipeline == "mh0":
        report.stages, report.artifacts = _prepare_r1_artifact(
            model_path, backend=backend, precision=resolved_precision
        )
    else:
        report.stages, report.artifacts = _prepare_mh1_module(
            model_path, model_data, backend=backend, precision=resolved_precision
        )
    return report


# ---------------------------------------------------------------------------
# Deprecated prepare-JIT entry points
# ---------------------------------------------------------------------------

_LEGACY_WARNING = (
    "the prepare-JIT entry points are deprecated; use `symmetrix prepare` "
    "(prepare_model) for the model's selected route"
)


def _warn_legacy_entry_point() -> None:
    warnings.warn(_LEGACY_WARNING, DeprecationWarning, stacklevel=3)


def prepare_legacy_host_artifact(
    model_file,
    *,
    precision: str,
    cache_root=None,
    host_target=None,
    include_low_memory_operators: bool = False,
):
    """Compatibility route for the deprecated host prepare-JIT CLI.

    The wrapper forwards to the route ``prepare_model`` selects for the model's
    family, so the deprecated command and the shared API cannot prepare
    different artifact classes:

    - ``MACE_Nonlinear`` forwards to the selected whole-module host plugin (the
      M7-A default) and returns that adapter's result, whose ``as_dict`` and
      ``artifact_path`` already match the legacy CLI's output contract;
    - ``MACE``, ``MACEField``, and ``MACELES`` keep the generated R1 host
      artifact adapter;
    - ``MACE_Polar`` keeps its retained non-staged behavior explicitly: the
      whole-model evaluator owns it and the R1 adapter's named rejection is
      preserved (never a silently different artifact).
    """

    _warn_legacy_entry_point()
    model_type = _peek_model_type(model_file)
    if model_type == "MACE_Nonlinear":
        if include_low_memory_operators:
            raise ValueError(
                "model_type 'MACE_Nonlinear' has no R1/M0/R0 host pair-style "
                "fragment: its staged route resolves the seventeen MH1 stages "
                "natively and loads no whole-model host artifact. Use "
                "`execution_stage_pipeline staged` without jit_host_artifact."
            )
        from .mace_nonlinear_jit_artifact import prepare_mh1_host_artifact

        with _declared_host_target(host_target):
            return prepare_mh1_host_artifact(
                model_file,
                precision=precision,
                cache_root=cache_root,
            )
    # MACE/MACEField/MACELES: the generated R1 host artifact route. Polar and
    # an unreadable file keep the adapter's own named behavior.
    from .mace_jit_host_artifact import prepare_jit_host_artifact

    return prepare_jit_host_artifact(
        model_file,
        precision=precision,
        cache_root=cache_root,
        host_target=host_target,
        include_low_memory_operators=include_low_memory_operators,
    )


def prepare_legacy_device_artifact(
    model_file,
    *,
    precision: str,
    backend: str = "auto",
    cache_root=None,
    include_low_memory_operators: bool = True,
):
    """Compatibility route for the deprecated device prepare-JIT CLI.

    ``MACE``, ``MACEField``, and ``MACELES`` keep the generated R1 device
    artifact adapter. The MH-1 device route is the staged bundle the policy
    admits on ``cuda``; use ``prepare_model(..., backend="cuda", stages=True)``
    for that bundle, or the calculator's ``execution_pipeline="staged"`` for
    runtime preparation. This deprecated CLI entry point keeps the
    whole-module plugin as its device route. Polar keeps its retained
    non-staged behavior through the R1 adapter's named rejection.
    """

    _warn_legacy_entry_point()
    model_type = _peek_model_type(model_file)
    if model_type == "MACE_Nonlinear":
        raise ValueError(
            "model_type 'MACE_Nonlinear' has no entry point in this deprecated "
            "device CLI: prepare its staged bundle with "
            "`prepare_model(..., backend='cuda', stages=True)`, or select "
            "`execution_pipeline='staged'` on the device calculator. The "
            "whole-module plugin remains the default device route and is "
            "built by the calculator during construction."
        )
    from .mace_jit_device_artifact import prepare_jit_device_artifact

    return prepare_jit_device_artifact(
        model_file,
        precision=precision,
        backend=backend,
        cache_root=cache_root,
        include_low_memory_operators=include_low_memory_operators,
    )


__all__ = [
    "HOST_TARGET_ENVIRONMENT_VARIABLE",
    "PrepareReport",
    "prepare_legacy_device_artifact",
    "prepare_legacy_host_artifact",
    "prepare_model",
    "retained_route_for",
]
