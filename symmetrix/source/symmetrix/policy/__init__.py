"""The versioned, data-driven selection policy (spec M6, architecture
:461-509).

The policy maps a configuration — ``(model_type, backend, precision,
property_set, size_regime)`` — to one cell describing the execution the
calculator selects today: the pipeline, its artifact recipe per execution
profile, the evaluation walk, the compile policy, and the recorded reason. v1
seeded the policy with the current outcomes as data; v2 added the size-regime
bands and admissions; v3 (this schema) replaces the reporting-only
``stage_variants`` outcome labels with named artifact recipes selected by
``execution_profile``.

Each cell also references one **promotion** entry: the pipeline, walk and
execution-policy values the interpreter applies when the caller leaves an
argument at its default, including the default execution profile. Promotion
entries carry their provenance and reason, so changing a default is a data
edit in the JSON, and the interpreter holds no default value or cell name of
its own.

Each cell maps the two execution profiles (``capacity`` and ``speed``) to a
top-level **artifact recipe**. A recipe names its model family, pipeline and
sparse concrete ``stage -> variant`` overrides; resolution expands the
overrides over the selected model pipeline's registered default variants and
records the selected recipe ID plus the complete concrete map. Bundle recipes
therefore resolve a full stage map, while whole-module and R1 recipes resolve
an empty map. Unknown stages or variants fail policy loading,
and an unknown profile fails resolution — there is no default substitution.

Each cell references one **admission** entry: its size-regime state
(``supported``, ``regressed`` or ``forbidden``) with the benchmark evidence
and provenance behind it. The size regime itself is data: ordered bands with
inclusive integer bounds on the atom count and the directed-edge count, plus
the runtime thresholds those bounds implement. A cell keyed on the wildcard
(``any``) applies wherever no band-specific cell exists; a band-specific cell
is reporting-only — the loader refuses one whose execution fields diverge from
its wildcard sibling, so an admission can never become a silent variant
switch.

Admission is strict: an unknown cell raises :class:`UnknownPolicyCellError`
(there is no fallback-to-default), a size that matches no band raises
:class:`UnknownSizeRegimeError`, and a request a cell does not admit raises
:class:`PolicyAdmissionError` naming the cell — the spec's "no silent
downgrade" rule.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

POLICY_SCHEMA = "symmetrix.selection-policy"
POLICY_VERSION = 3
POLICY_FILENAME = "symmetrix-policy-v3.json"
# An out-of-tree policy file (a data edit for a deployment or a test) is
# selected with this variable; no code change is required to move a default.
POLICY_PATH_ENVIRONMENT_VARIABLE = "SYMMETRIX_SELECTION_POLICY"

DEFAULT_PROPERTY_SET = "energy_forces_stress"
# The compile policy states a cell may name (M6 Task 9). ``prepare-on-miss``
# compiles a bundle miss into the user cache; ``package-only`` forbids
# compilation on the node, so a miss is a loud failure that names the cell and
# target with preparation guidance; ``none`` means the cell's execution does
# not reach a compiled bundle path. A literal outside this set is a policy
# defect, not a default.
COMPILE_POLICIES = ("prepare-on-miss", "package-only", "none")
# The size-regime axis value of a cell that applies to every band. It is a
# declared wildcard, not a fallback: the resolution reports both the band it
# derived from the configuration and the cell that answered it.
SIZE_REGIME_WILDCARD = "any"
DEFAULT_SIZE_REGIME = SIZE_REGIME_WILDCARD

KEY_FIELDS = ("model_type", "backend", "precision", "property_set", "size_regime")

# The two execution profiles a cell maps to an artifact recipe. The profile
# axis is data: an explicit profile selects the cell's corresponding recipe,
# and the promotion entry states which profile applies when the caller leaves
# it unset. A literal outside this set is a policy defect or a request error,
# never a silent default.
EXECUTION_PROFILES = ("capacity", "speed")

# Explicit stage-bundle recipes, selected only by an explicit stage request
# (``prepare --stages``), never by an execution profile and never by a cell's
# default. A cell's profiles name the execution the runtime uses; these name
# the artifact set an explicit staged preparation compiles. Keyed by
# ``(model_type, backend)``; a backend with no entry has no admitted stage
# bundle and an explicit stage request refuses. Validation is eager, like the
# recipe table itself.
EXPLICIT_STAGE_RECIPES = MappingProxyType(
    {
        ("MACE", "host"): "mh0-foundation-bundle",
        ("MACE", "cuda"): "mh0-foundation-bundle",
        ("MACE", "hip"): "mh0-foundation-bundle",
        ("MACEField", "host"): "macefield-foundation-bundle",
        ("MACEField", "cuda"): "macefield-foundation-bundle",
        ("MACEField", "hip"): "macefield-foundation-bundle",
        ("MACELES", "host"): "mh0-les-foundation-bundle",
        ("MACELES", "cuda"): "mh0-les-foundation-bundle",
        ("MACELES", "hip"): "mh0-les-foundation-bundle",
        ("MACE_Nonlinear", "host"): "mh1-host-bundle",
        ("MACE_Nonlinear", "cuda"): "mh1-host-bundle",
        ("MACE_Nonlinear", "hip"): "mh1-host-bundle",
        # The polar family's staged route mounts the MH-1 backbone's own stage
        # set: the polar model projects through the shared MH-1 stage
        # projection (the backbone it shares), so the bundle is the MH-1
        # sequence in the MH-1 identity space, and the family's global half
        # stays native tier-1. The bundle is a device-and-host route: the
        # staged target follows the loaded device
        # (``calculator._mh1_pipeline_bundle_target``), and the route is
        # admitted through the shared MH-1 backbone cells, which is why the
        # device entries are admitted exactly as ``MACE_Nonlinear``'s are.
        ("MACE_Polar", "host"): "polar-mh1-backbone-bundle",
        ("MACE_Polar", "cuda"): "polar-mh1-backbone-bundle",
        ("MACE_Polar", "hip"): "polar-mh1-backbone-bundle",
    }
)
# A cell-less family whose explicit stage bundle mounts another family's
# execution cells names that family here, so its backend admission is still
# decided against real cells instead of resting on its recipe alone.
# ``MACELES`` stages the MACE backbone's foundation cells, and the M7
# admission (an artifact only where those cells admit the backend) is
# preserved by that entry. ``MACE_Polar`` stages the MH-1 backbone's cells
# (``MACE_Nonlinear``'s whole-module walk). A family whose bundle mounts a
# stage set rather than a cell family states no backbone and is admitted by
# its explicit recipe alone.
_STAGED_BACKBONE_CELL_MODEL_TYPES = MappingProxyType(
    {"MACELES": "MACE", "MACE_Polar": "MACE_Nonlinear"}
)

# The cell pipelines that admit an explicit stage bundle: a foundation bundle
# or a whole-module artifact. One predicate grades a family's own cells and
# its declared backbone's cells alike.
_ADMITTING_CELL_PIPELINES = frozenset(("bundle", "whole-module"))

# Every promotion entry states the execution defaults a cell applies when the
# caller leaves the corresponding argument unset. All fields are required so
# a cell's defaults are fully described by data. The v2 ``stage_variant``
# outcome label is gone: concrete stage identity now comes from the selected
# artifact recipe.
PROMOTION_FIELDS = (
    "pipeline",
    "bundle_walk",
    "streamed_edges",
    "execution_profile",
    "kernel_launch_policy",
    "m1_polynomial_policy",
    "execution_mh1_node_state_policy",
    "execution_mh1_node_arena_policy",
    "execution_mh0_state_policy",
    "edge_geometry_policy",
)
PROMOTION_STATES = frozenset(("promoted", "carried"))
# Every cell states its size-regime admission as data. ``regressed`` records a
# documented regression that blocks promotion at that band; ``forbidden``
# records a cell that must not run there at all; ``supported`` records no
# defect. The matrix generator consumes these states.
ADMISSION_STATES = frozenset(("supported", "regressed", "forbidden"))
ADMISSION_FIELDS = ("execution", "provenance", "reason")
# The band bounds. Each is optional and inclusive; a band matches when every
# bound it states holds, and the bands are tried in document order.
BAND_BOUND_FIELDS = (
    "min_atoms",
    "max_atoms",
    "min_directed_edges",
    "max_directed_edges",
)
_BAND_FIELDS = ("name", "description", "evidence") + BAND_BOUND_FIELDS
_THRESHOLD_FIELDS = ("band", "bound", "cite")
# The promoted pipeline and bundle-walk vocabularies, per model family. The
# loader rejects an entry whose values cannot apply to the referencing cell,
# so a data edit fails at load time rather than at selection time.
_PROMOTED_PIPELINES = {
    "MACE_Nonlinear": frozenset(("bundle", "whole-module")),
    "MACE": frozenset(("whole-module",)),
    "MACEField": frozenset(("whole-module",)),
}
# The bundle walk is the pair-style ``mh1_walk`` vocabulary. MH-1 admits
# ``whole-module`` as well (the pair keeps the loaded bundle for inspection
# and evaluates through the monolith); MH-0 cells never run a bundle walk and
# keep the host bundle walk.
_PROMOTED_BUNDLE_WALKS = {
    "MACE_Nonlinear": frozenset(("native", "python", "whole-module")),
    "MACE": frozenset(("native", "python")),
    "MACEField": frozenset(("native", "python")),
}
_DEFAULT_PROMOTED_BUNDLE_WALKS = frozenset(("native", "python"))
# The pipelines an artifact recipe may name, per model family. ``bundle`` is
# the compiled stage pipeline; MACE (MH-0), MACEField, and MACELES carry the
# nine-stage foundation registry as their bundle implementation, while MH-1
# carries its seventeen-stage registry. A ``whole-module`` recipe compiles the
# model into one artifact, so it has no stage registry and resolves empty.
_RECIPE_PIPELINES = {
    "MACE_Nonlinear": frozenset(("bundle", "whole-module")),
    "MACE": frozenset(("bundle", "whole-module")),
    "MACELES": frozenset(("bundle",)),
    "MACEField": frozenset(("bundle", "whole-module")),
    # The polar family's only compiled artifact set is its backbone's stage
    # bundle; the family has no policy cells, so it declares no runtime
    # pipeline and no whole-module artifact recipe.
    "MACE_Polar": frozenset(("bundle",)),
}
RECIPE_FIELDS = ("model_type", "pipeline", "stage_variants")


class SelectionPolicyError(RuntimeError):
    """Base class for selection-policy failures."""


class UnknownPolicyCellError(SelectionPolicyError):
    """No cell exists for the requested configuration (no fallback)."""


class UnknownSizeRegimeError(SelectionPolicyError):
    """No declared size band matches the configuration's atom/edge counts."""


class PolicyAdmissionError(SelectionPolicyError):
    """A cell exists but does not admit the requested selection."""


class UnknownExecutionProfileError(SelectionPolicyError):
    """A cell has no artifact recipe for the requested execution profile."""


def cell_id(
    model_type: str,
    backend: str,
    precision: str,
    property_set: str = DEFAULT_PROPERTY_SET,
    size_regime: str = DEFAULT_SIZE_REGIME,
) -> str:
    """The stable identity string of a policy cell."""

    return "/".join((model_type, backend, precision, property_set, size_regime))


@dataclass(frozen=True)
class PromotionRecord:
    """The promoted execution defaults of one cell, as data.

    ``state`` is ``promoted`` when this task records the promotion decision
    (with its provenance) and ``carried`` when v1 merely seeds today's
    outcome. The interpreter applies these values only where the caller left
    the argument unset; an explicit request is admitted or rejected against
    the cell instead.
    """

    id: str
    state: str
    pipeline: str
    bundle_walk: str
    streamed_edges: str
    execution_profile: str
    kernel_launch_policy: str
    m1_polynomial_policy: str
    execution_mh1_node_state_policy: str
    execution_mh1_node_arena_policy: str
    execution_mh0_state_policy: str
    edge_geometry_policy: str
    provenance: str
    reason: str


@dataclass(frozen=True)
class AdmissionRecord:
    """One cell's size-regime admission, as data (with its evidence).

    The record is a promotion statement, never a variant switch: the loader
    requires a band-specific cell to execute exactly as its wildcard sibling,
    so a ``regressed`` state is reported and can block promotion, but cannot
    silently move an evaluation onto another algorithm.
    """

    id: str
    state: str
    execution: str
    evidence: tuple[str, ...]
    provenance: str
    reason: str


@dataclass(frozen=True)
class SizeBand:
    """One declared size band with inclusive integer bounds.

    Bounds are inclusive so a configuration at a boundary compares exactly as
    the runtime threshold it implements (``num_atoms >= 512``,
    ``num_edges >= 40960``): the boundary value belongs to the band that
    states it as a minimum, and to the band that states it as a maximum.
    """

    name: str
    description: str
    evidence: str
    min_atoms: int | None = None
    max_atoms: int | None = None
    min_directed_edges: int | None = None
    max_directed_edges: int | None = None

    def contains(self, num_atoms: int, num_directed_edges: int) -> bool:
        return all(
            lower is None or value >= lower
            for lower, value in (
                (self.min_atoms, num_atoms),
                (self.min_directed_edges, num_directed_edges),
            )
        ) and all(
            upper is None or value <= upper
            for upper, value in (
                (self.max_atoms, num_atoms),
                (self.max_directed_edges, num_directed_edges),
            )
        )

    def bound(self, name: str) -> int:
        value = getattr(self, name)
        if value is None:
            raise SelectionPolicyError(
                f"size band {self.name!r} states no {name!r} bound"
            )
        return value


@dataclass(frozen=True)
class RuntimeThreshold:
    """A runtime size threshold whose value is a declared band bound.

    The value is derived from the band — the policy holds no second copy of
    the number — so an implementation that reads the threshold and a band
    boundary cannot drift apart.
    """

    name: str
    band: str
    bound: str
    value: int
    cite: str


@dataclass(frozen=True)
class ArtifactRecipe:
    """One named artifact recipe: a sparse concrete stage-variant override.

    ``stage_variants`` stores only the overrides the recipe states; resolution
    expands them over the selected pipeline's registered defaults. The recipe
    itself is immutable and is shared by every cell/profile that names it.
    """

    id: str
    model_type: str
    pipeline: str
    stage_variants: Mapping[str, str]


@dataclass(frozen=True)
class PolicyResolution:
    """One immutable, resolved policy cell.

    ``artifact_recipe`` names the recipe the selected execution profile chose;
    ``stage_variants`` is the complete concrete ``stage -> variant`` map that
    recipe resolves to (empty for whole-module and R1 recipes).
    """

    model_type: str
    backend: str
    precision: str
    property_set: str
    size_regime: str
    pipeline: str
    artifact_recipe: str
    stage_variants: Mapping[str, str] = field(compare=False)
    walk: str
    compile_policy: str
    reason: str
    promotion: PromotionRecord = field(compare=False)
    admission: AdmissionRecord = field(compare=False)

    @property
    def cell_id(self) -> str:
        return cell_id(
            self.model_type,
            self.backend,
            self.precision,
            self.property_set,
            self.size_regime,
        )

    @property
    def admission_state(self) -> str:
        return self.admission.state


@dataclass(frozen=True)
class SizeRegimeResolution:
    """One configuration resolved to its size band, cell and admission.

    ``cell.size_regime`` is the identity of the cell that answered (the band's
    name when a band-specific cell exists, otherwise the wildcard), while
    ``band.name`` is the band the configuration derived. ``report`` renders
    the observable state every evaluation logs.
    """

    band: SizeBand
    num_atoms: int
    num_directed_edges: int
    cell: PolicyResolution

    @property
    def state(self) -> str:
        return self.cell.admission_state

    @property
    def cell_id(self) -> str:
        return self.cell.cell_id

    @property
    def band_specific(self) -> bool:
        return self.cell.size_regime == self.band.name

    @property
    def report(self) -> str:
        return (
            f"size regime band {self.band.name} for {self.num_atoms} atoms / "
            f"{self.num_directed_edges} directed edges: cell {self.cell_id} "
            f"admission={self.state} ({self.cell.admission.reason})"
        )


@dataclass(frozen=True)
class PolicyTables:
    """The whole validated policy document: bands, thresholds, cells."""

    wildcard: str
    bands: tuple[SizeBand, ...]
    thresholds: Mapping[str, RuntimeThreshold]
    admissions: Mapping[str, AdmissionRecord]
    artifact_recipes: Mapping[str, ArtifactRecipe]
    explicit_stage_recipes: Mapping[tuple[str, str], str]
    cells: Mapping[tuple[str, ...], dict[str, Any]]

    def band(self, name: str) -> SizeBand | None:
        for band in self.bands:
            if band.name == name:
                return band
        return None


def _stage_registry(
    model_type: str, pipeline: str
) -> tuple[Mapping[str, str], Mapping[str, tuple[str, ...]]] | None:
    """Default variants and declared variants of the recipe's pipeline.

    The registries live with the artifacts they describe and are selected per
    model pipeline, never restated here: the MH-1 bundle reads the MH1 stage
    registry (sequence v3's native artifact slots, the ``e`` interlude
    excluded because it is not an artifact), and the MH-0 MACE bundle reads
    the nine-stage foundation registry. Native interludes are dispatch points,
    never artifact-map entries. A non-bundle pipeline (whole-module, R1) has
    no stage registry and therefore no entries.
    """

    if pipeline != "bundle":
        return None
    if model_type in ("MACE_Nonlinear", "MACE_Polar"):
        # The polar family mounts the backbone's own stage set: the polar model
        # projects through the shared MH-1 stage projection, so its bundle is
        # the MH1 registry in the MH1 identity space, not a second registry.
        from ..mh1_pipeline_stages import DEFAULT_STAGE_VARIANTS, STAGES
    elif model_type in ("MACE", "MACEField", "MACELES"):
        from ..foundation_pipeline_stages import DEFAULT_STAGE_VARIANTS, STAGES
    else:
        return None
    return (
        MappingProxyType(dict(DEFAULT_STAGE_VARIANTS)),
        MappingProxyType({name: tuple(spec.variants) for name, spec in STAGES.items()}),
    )


def _concrete_stage_variants(recipe: ArtifactRecipe) -> Mapping[str, str]:
    """Expand a recipe's sparse overrides over its pipeline's defaults."""

    registry = _stage_registry(recipe.model_type, recipe.pipeline)
    if registry is None:
        return MappingProxyType({})
    defaults, _declared = registry
    concrete = dict(defaults)
    concrete.update(recipe.stage_variants)
    return MappingProxyType(concrete)


def _require_text(
    payload: Mapping[str, Any], name: str, identity: str, path: str
) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value:
        raise SelectionPolicyError(
            f"selection policy {path}: {identity} must define a non-empty {name!r}"
        )
    return value


def _require_count(value: Any, name: str, identity: str, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SelectionPolicyError(
            f"selection policy {path}: {identity} must define {name!r} as a "
            f"non-negative integer; got {value!r}"
        )
    return value


def _reject_unknown_fields(
    payload: Mapping[str, Any], admitted: tuple[str, ...], identity: str, path: str
) -> None:
    unknown = sorted(set(payload) - set(admitted))
    if unknown:
        raise SelectionPolicyError(
            f"selection policy {path}: {identity} defines unknown field(s) "
            f"{unknown}; admitted fields are {sorted(admitted)}"
        )


def _validate_size_regimes(raw: Any, path: str) -> tuple[str, tuple[SizeBand, ...]]:
    if not isinstance(raw, dict):
        raise SelectionPolicyError(
            f"selection policy {path} must define 'size_regimes' as an object"
        )
    _reject_unknown_fields(
        raw, ("wildcard", "description", "bands"), "size_regimes", path
    )
    wildcard = _require_text(raw, "wildcard", "size_regimes", path)
    raw_bands = raw.get("bands")
    if not isinstance(raw_bands, list) or not raw_bands:
        raise SelectionPolicyError(
            f"selection policy {path}: size_regimes must declare a non-empty "
            "'bands' list"
        )
    bands: list[SizeBand] = []
    for index, raw_band in enumerate(raw_bands):
        if not isinstance(raw_band, dict):
            raise SelectionPolicyError(
                f"selection policy {path}: size band {index} must be an object"
            )
        name = raw_band.get("name")
        identity = (
            f"size band {name!r}" if isinstance(name, str) else f"size band {index}"
        )
        _reject_unknown_fields(raw_band, _BAND_FIELDS, identity, path)
        name = _require_text(raw_band, "name", identity, path)
        identity = f"size band {name!r}"
        if name == wildcard:
            raise SelectionPolicyError(
                f"selection policy {path}: size band {name!r} collides with the "
                f"declared wildcard {wildcard!r}"
            )
        if any(band.name == name for band in bands):
            raise SelectionPolicyError(
                f"selection policy {path}: size band {name!r} is declared twice"
            )
        bounds = {
            bound: _require_count(raw_band[bound], bound, identity, path)
            for bound in BAND_BOUND_FIELDS
            if bound in raw_band
        }
        if not bounds:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} states no bound; a band "
                f"must constrain at least one of {list(BAND_BOUND_FIELDS)}"
            )
        for lower, upper in (
            ("min_atoms", "max_atoms"),
            ("min_directed_edges", "max_directed_edges"),
        ):
            if lower in bounds and upper in bounds and bounds[lower] > bounds[upper]:
                raise SelectionPolicyError(
                    f"selection policy {path}: {identity} has {lower} "
                    f"{bounds[lower]} greater than {upper} {bounds[upper]}"
                )
        bands.append(
            SizeBand(
                name=name,
                description=_require_text(raw_band, "description", identity, path),
                evidence=_require_text(raw_band, "evidence", identity, path),
                **bounds,
            )
        )
    return wildcard, tuple(bands)


def _validate_size_regimes_wildcard_uses(
    cells_raw: list[Any], wildcard: str, bands: tuple[SizeBand, ...], path: str
) -> None:
    names = {band.name for band in bands}
    for index, raw in enumerate(cells_raw):
        if not isinstance(raw, dict):
            continue
        regime = raw.get("size_regime")
        if isinstance(regime, str) and regime != wildcard and regime not in names:
            raise SelectionPolicyError(
                f"selection policy {path}: cell {index} names size_regime "
                f"{regime!r}, which is neither the wildcard {wildcard!r} nor a "
                f"declared band {sorted(names)}"
            )


def _validate_thresholds(
    raw: Any, bands: tuple[SizeBand, ...], path: str
) -> dict[str, RuntimeThreshold]:
    if not isinstance(raw, dict) or not raw:
        raise SelectionPolicyError(
            f"selection policy {path} must define a non-empty 'runtime_thresholds' "
            "table"
        )
    by_name = {band.name: band for band in bands}
    thresholds: dict[str, RuntimeThreshold] = {}
    for name, entry in raw.items():
        identity = f"runtime threshold {name!r}"
        if not isinstance(entry, dict):
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} must be an object"
            )
        _reject_unknown_fields(entry, _THRESHOLD_FIELDS, identity, path)
        band_name = _require_text(entry, "band", identity, path)
        bound = _require_text(entry, "bound", identity, path)
        cite = _require_text(entry, "cite", identity, path)
        band = by_name.get(band_name)
        if band is None:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} cites unknown band "
                f"{band_name!r}; declared bands are {sorted(by_name)}"
            )
        if bound not in BAND_BOUND_FIELDS:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} names bound {bound!r}; "
                f"admitted bounds are {list(BAND_BOUND_FIELDS)}"
            )
        thresholds[name] = RuntimeThreshold(
            name=name, band=band_name, bound=bound, value=band.bound(bound), cite=cite
        )
    return thresholds


def _validate_admissions(raw: Any, path: str) -> dict[str, AdmissionRecord]:
    if not isinstance(raw, dict) or not raw:
        raise SelectionPolicyError(
            f"selection policy {path} defines no admissions table"
        )
    admissions: dict[str, AdmissionRecord] = {}
    for admission_id, entry in raw.items():
        identity = f"admission {admission_id!r}"
        if not isinstance(entry, dict):
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} must be an object"
            )
        _reject_unknown_fields(
            entry, ("state", "evidence") + ADMISSION_FIELDS, identity, path
        )
        state = _require_text(entry, "state", identity, path)
        if state not in ADMISSION_STATES:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} must declare state one of "
                f"{sorted(ADMISSION_STATES)}; got {state!r}"
            )
        evidence = entry.get("evidence")
        if (
            not isinstance(evidence, list)
            or not evidence
            or not all(isinstance(item, str) and item for item in evidence)
        ):
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} must list non-empty "
                "evidence strings"
            )
        admissions[admission_id] = AdmissionRecord(
            id=admission_id,
            state=state,
            evidence=tuple(evidence),
            **{
                name: _require_text(entry, name, identity, path)
                for name in ADMISSION_FIELDS
            },
        )
    return admissions


def _validate_artifact_recipes(raw: Any, path: str) -> dict[str, ArtifactRecipe]:
    """Validate the top-level recipe table, including stage/variant identity.

    Validation is eager: an unknown stage or a variant the stage does not
    declare is a policy defect at load time, not a selection-time surprise.
    """

    if not isinstance(raw, dict) or not raw:
        raise SelectionPolicyError(
            f"selection policy {path} defines no artifact recipes table"
        )
    recipes: dict[str, ArtifactRecipe] = {}
    for recipe_id, entry in raw.items():
        identity = f"artifact recipe {recipe_id!r}"
        if not isinstance(entry, dict):
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} must be an object"
            )
        _reject_unknown_fields(entry, RECIPE_FIELDS, identity, path)
        model_type = _require_text(entry, "model_type", identity, path)
        pipelines = _RECIPE_PIPELINES.get(model_type)
        if pipelines is None:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} names model_type "
                f"{model_type!r}, which cannot apply to an artifact recipe; "
                f"admitted model types are {sorted(_RECIPE_PIPELINES)}"
            )
        pipeline = _require_text(entry, "pipeline", identity, path)
        if pipeline not in pipelines:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} names pipeline "
                f"{pipeline!r}, which cannot apply to artifact recipe model "
                f"{model_type!r}; admitted pipelines are {sorted(pipelines)}"
            )
        variants = entry.get("stage_variants")
        if not isinstance(variants, dict) or not all(
            isinstance(stage, str)
            and bool(stage)
            and isinstance(variant, str)
            and bool(variant)
            for stage, variant in variants.items()
        ):
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} must map stage names to "
                "non-empty concrete variant ids"
            )
        registry = _stage_registry(model_type, pipeline) if variants else None
        if variants:
            if registry is None:
                raise SelectionPolicyError(
                    f"selection policy {path}: {identity} names stage "
                    f"overrides {sorted(variants)} but pipeline {pipeline!r} "
                    "has no stage registry; only bundle recipes declare stages"
                )
            defaults, declared = registry
            unknown = sorted(set(variants) - set(defaults))
            if unknown:
                raise SelectionPolicyError(
                    f"selection policy {path}: {identity} names unknown "
                    f"stage(s) {unknown}; the {model_type} {pipeline} registry "
                    f"declares {sorted(defaults)}"
                )
            for stage, variant in variants.items():
                if variant not in declared[stage]:
                    raise SelectionPolicyError(
                        f"selection policy {path}: {identity} selects variant "
                        f"{variant!r} for stage {stage!r}, which does not "
                        f"declare variant {variant!r}; declared variants are "
                        f"{list(declared[stage])}"
                    )
        recipes[recipe_id] = ArtifactRecipe(
            id=recipe_id,
            model_type=model_type,
            pipeline=pipeline,
            stage_variants=MappingProxyType(dict(variants)),
        )
    return recipes


def _validate_cell(
    raw: Any, index: int, path: str
) -> tuple[tuple[str, ...], dict[str, Any]]:
    if not isinstance(raw, dict):
        raise SelectionPolicyError(f"policy cell {index} must be an object")
    key = tuple(str(raw.get(name, "")) for name in KEY_FIELDS)
    if not all(key):
        raise SelectionPolicyError(
            f"policy cell {index} must define all key fields {list(KEY_FIELDS)}"
        )
    _reject_unknown_fields(
        raw,
        KEY_FIELDS
        + (
            "pipeline",
            "walk",
            "compile_policy",
            "reason",
            "promotion",
            "admission",
            "artifact_recipes",
        ),
        f"policy cell {cell_id(*key)}",
        path,
    )
    for name in ("pipeline", "walk", "compile_policy", "reason"):
        if not isinstance(raw.get(name), str) or not raw[name]:
            raise SelectionPolicyError(
                f"policy cell {cell_id(*key)} must define a non-empty {name!r}"
            )
    if raw["compile_policy"] not in COMPILE_POLICIES:
        raise SelectionPolicyError(
            f"policy cell {cell_id(*key)} names compile_policy "
            f"{raw['compile_policy']!r}; the states are " + ", ".join(COMPILE_POLICIES)
        )
    profile_recipes = raw.get("artifact_recipes")
    if not isinstance(profile_recipes, dict):
        raise SelectionPolicyError(
            f"policy cell {cell_id(*key)} must map execution profiles to "
            f"artifact recipe ids; admitted profiles are {list(EXECUTION_PROFILES)}"
        )
    missing = [
        profile for profile in EXECUTION_PROFILES if profile not in profile_recipes
    ]
    unknown = sorted(set(profile_recipes) - set(EXECUTION_PROFILES))
    if missing or unknown:
        raise SelectionPolicyError(
            f"policy cell {cell_id(*key)} must map every execution profile to "
            f"an artifact recipe; admitted profiles are {list(EXECUTION_PROFILES)}"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown execution profile(s) {unknown}" if unknown else "")
        )
    for profile, recipe_id in profile_recipes.items():
        if not isinstance(recipe_id, str) or not recipe_id:
            raise SelectionPolicyError(
                f"policy cell {cell_id(*key)} profile {profile!r} must name a "
                "non-empty artifact recipe id"
            )
    return key, {
        "pipeline": raw["pipeline"],
        "artifact_recipes": dict(profile_recipes),
        "walk": raw["walk"],
        "compile_policy": raw["compile_policy"],
        "reason": raw["reason"],
    }


def _require_band_cell_matches_wildcard(
    key: tuple[str, ...],
    cell: dict[str, Any],
    cells: Mapping[tuple[str, ...], dict[str, Any]],
    wildcard: str,
    path: str,
) -> None:
    """A band-specific cell is reporting-only: it may not move execution.

    The configuration is resolved at construction before any structure is
    known, so a band-specific cell that changed the pipeline, walk or
    promotion would be a silent variant choice at an unannounced moment —
    exactly what the admission must never be. Keeping the two identical makes
    the band cell an admission record with a cell identity.
    """

    if key[-1] == wildcard:
        return
    sibling = cells.get(key[:-1] + (wildcard,))
    if sibling is None:
        raise SelectionPolicyError(
            f"selection policy {path}: band cell {cell_id(*key)} has no "
            f"wildcard sibling {cell_id(*(key[:-1] + (wildcard,)))}; a band "
            "cell only records the band's admission"
        )
    for name in ("pipeline", "walk", "compile_policy", "artifact_recipes"):
        if cell[name] != sibling[name]:
            raise SelectionPolicyError(
                f"selection policy {path}: band cell {cell_id(*key)} diverges "
                f"from its wildcard sibling in {name!r}; a band cell may only "
                "change its admission, never its execution"
            )
    if cell["promotion"] != sibling["promotion"]:
        raise SelectionPolicyError(
            f"selection policy {path}: band cell {cell_id(*key)} names promotion "
            f"{cell['promotion'].id!r} but its wildcard sibling names "
            f"{sibling['promotion'].id!r}; a band cell may only change its "
            "admission, never its execution"
        )


def _validate_promotion(promotion_id: str, raw: Any, path: str) -> PromotionRecord:
    if not isinstance(raw, dict):
        raise SelectionPolicyError(
            f"selection policy {path}: promotion {promotion_id!r} must be an object"
        )
    _reject_unknown_fields(
        raw,
        PROMOTION_FIELDS + ("state", "provenance", "reason"),
        f"promotion {promotion_id!r}",
        path,
    )
    for name in PROMOTION_FIELDS + ("state", "provenance", "reason"):
        if not isinstance(raw.get(name), str) or not raw[name]:
            raise SelectionPolicyError(
                f"selection policy {path}: promotion {promotion_id!r} must "
                f"define a non-empty {name!r}"
            )
    if raw["state"] not in PROMOTION_STATES:
        raise SelectionPolicyError(
            f"selection policy {path}: promotion {promotion_id!r} must declare "
            f"state one of {sorted(PROMOTION_STATES)}"
        )
    if raw["execution_profile"] not in EXECUTION_PROFILES:
        raise SelectionPolicyError(
            f"selection policy {path}: promotion {promotion_id!r} must declare "
            f"execution_profile one of {list(EXECUTION_PROFILES)}; got "
            f"{raw['execution_profile']!r}"
        )
    return PromotionRecord(
        id=promotion_id,
        state=raw["state"],
        provenance=raw["provenance"],
        reason=raw["reason"],
        **{name: raw[name] for name in PROMOTION_FIELDS},
    )


def _admit_promotion_for_cell(
    key: tuple[str, ...], promotion: PromotionRecord, path: str
) -> None:
    """Reject a promotion whose values cannot apply to its referencing cell.

    This is load-time data validation, not a runtime admission rule: it keeps
    a data edit honest (a MACE cell cannot inherit an MH1 pipeline).
    """

    model_type, backend = key[0], key[1]
    # Serial cells never run a compiled pipeline, whatever the model family.
    pipelines = (
        frozenset(("not-applicable",))
        if backend == "serial"
        else _PROMOTED_PIPELINES.get(model_type)
    )
    if pipelines is not None and promotion.pipeline not in pipelines:
        raise SelectionPolicyError(
            f"selection policy {path}: promotion {promotion.id!r} names "
            f"pipeline {promotion.pipeline!r}, which cannot apply to cell "
            f"{cell_id(*key)}; admitted pipelines are {sorted(pipelines)}"
        )
    walks = _PROMOTED_BUNDLE_WALKS.get(model_type, _DEFAULT_PROMOTED_BUNDLE_WALKS)
    if promotion.bundle_walk not in walks:
        raise SelectionPolicyError(
            f"selection policy {path}: promotion {promotion.id!r} names "
            f"bundle_walk {promotion.bundle_walk!r}, which cannot apply to "
            f"cell {cell_id(*key)}; admitted walks are {sorted(walks)}"
        )


def _admits_explicit_stage(
    cells: Mapping[tuple[str, ...], dict[str, Any]],
    model_type: str,
    backend: str,
    wildcard: str,
) -> bool:
    """Whether one of ``model_type``'s own cells admits an explicit stage bundle."""

    return any(
        key[0] == model_type
        and key[1] == backend
        and key[4] == wildcard
        and cell["pipeline"] in _ADMITTING_CELL_PIPELINES
        for key, cell in cells.items()
    )


def _validate_explicit_stage_recipes(
    recipes: Mapping[str, ArtifactRecipe],
    cells: Mapping[tuple[str, ...], dict[str, Any]],
    wildcard: str,
    path: str,
) -> dict[tuple[str, str], str]:
    """Validate the explicit stage-recipe table against cells and recipes.

    An explicit stage request must name a bundle recipe that exists and belongs
    to the requested family and pipeline. Backend admission is then decided
    against real cells, in this order: a family with cells of its own must have
    one of them admit the backend; a cell-less family with a declared backbone
    must have the backbone's cells admit it by the same predicate; a family
    with neither is admitted by its explicit recipe alone. A typo or a
    non-bundle recipe is a load-time defect.
    """

    selected: dict[tuple[str, str], str] = {}
    for (model_type, backend), recipe_id in EXPLICIT_STAGE_RECIPES.items():
        identity = f"explicit stage recipe {model_type}/{backend}"
        recipe = recipes.get(recipe_id)
        if recipe is None:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} references unknown artifact "
                f"recipe {recipe_id!r}; the artifact_recipes table defines "
                f"{sorted(recipes)}"
            )
        if recipe.pipeline != "bundle":
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} names recipe {recipe_id!r} "
                f"with pipeline {recipe.pipeline!r}; explicit stage preparation "
                "requires a bundle recipe"
            )
        if recipe.model_type != model_type:
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} names recipe {recipe_id!r} "
                f"for model_type {recipe.model_type!r}"
            )
        # Backend admission is decided against real cells in every case: the
        # family's own cells when it has any, otherwise the cells of the
        # backbone its bundle mounts, and only a family that declares neither
        # rests on its explicit recipe alone.
        if any(key[0] == model_type for key in cells):
            admitters, what = model_type, "wildcard cell"
        else:
            admitters = _STAGED_BACKBONE_CELL_MODEL_TYPES.get(model_type)
            what = f"{admitters} backbone cell"
        if admitters is not None and not _admits_explicit_stage(
            cells, admitters, backend, wildcard
        ):
            raise SelectionPolicyError(
                f"selection policy {path}: {identity} has no admitting {what} "
                "for its backend"
            )
        selected[(model_type, backend)] = recipe_id
    return selected


@lru_cache(maxsize=4)
def _load_policy(path: str) -> PolicyTables:
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise SelectionPolicyError(
            f"cannot read selection policy {path}: {error}"
        ) from error
    if not isinstance(document, dict):
        raise SelectionPolicyError(f"selection policy {path} must be an object")
    if document.get("schema") != POLICY_SCHEMA or document.get("version") != (
        POLICY_VERSION
    ):
        raise SelectionPolicyError(
            f"selection policy {path} must declare schema {POLICY_SCHEMA!r} "
            f"version {POLICY_VERSION}"
        )
    wildcard, bands = _validate_size_regimes(document.get("size_regimes"), path)
    thresholds = _validate_thresholds(document.get("runtime_thresholds"), bands, path)
    admissions = _validate_admissions(document.get("admissions"), path)
    artifact_recipes = _validate_artifact_recipes(
        document.get("artifact_recipes"), path
    )
    raw_promotions = document.get("promotions")
    if not isinstance(raw_promotions, dict) or not raw_promotions:
        raise SelectionPolicyError(
            f"selection policy {path} defines no promotions table"
        )
    promotions: dict[str, PromotionRecord] = {}
    for promotion_id, raw in raw_promotions.items():
        promotions[promotion_id] = _validate_promotion(promotion_id, raw, path)
    raw_cells = document.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise SelectionPolicyError(f"selection policy {path} defines no cells")
    _validate_size_regimes_wildcard_uses(raw_cells, wildcard, bands, path)
    cells: dict[tuple[str, ...], dict[str, Any]] = {}
    for index, raw in enumerate(raw_cells):
        key, cell = _validate_cell(raw, index, path)
        if key in cells:
            raise SelectionPolicyError(
                f"selection policy {path} defines cell {cell_id(*key)} twice"
            )
        promotion_id = raw.get("promotion")
        if not isinstance(promotion_id, str) or not promotion_id:
            raise SelectionPolicyError(
                f"policy cell {cell_id(*key)} must name its promotion entry"
            )
        promotion = promotions.get(promotion_id)
        if promotion is None:
            raise SelectionPolicyError(
                f"policy cell {cell_id(*key)} references unknown promotion "
                f"{promotion_id!r}; the promotions table defines "
                f"{sorted(promotions)}"
            )
        _admit_promotion_for_cell(key, promotion, path)
        cell["promotion"] = promotion
        resolved_recipes = {}
        for profile, recipe_id in cell["artifact_recipes"].items():
            recipe = artifact_recipes.get(recipe_id)
            if recipe is None:
                raise SelectionPolicyError(
                    f"selection policy {path}: policy cell {cell_id(*key)} "
                    f"references unknown artifact recipe {recipe_id!r} for "
                    f"execution profile {profile!r}; the artifact_recipes "
                    f"table defines {sorted(artifact_recipes)}"
                )
            if recipe.model_type != key[0] or recipe.pipeline != cell["pipeline"]:
                raise SelectionPolicyError(
                    f"selection policy {path}: artifact recipe {recipe_id!r} "
                    f"(model_type {recipe.model_type!r}, pipeline "
                    f"{recipe.pipeline!r}) cannot apply to cell "
                    f"{cell_id(*key)} (pipeline {cell['pipeline']!r})"
                )
            resolved_recipes[profile] = recipe
        cell["artifact_recipes"] = MappingProxyType(resolved_recipes)
        admission_id = raw.get("admission")
        if not isinstance(admission_id, str) or not admission_id:
            raise SelectionPolicyError(
                f"policy cell {cell_id(*key)} must name its admission entry"
            )
        admission = admissions.get(admission_id)
        if admission is None:
            raise SelectionPolicyError(
                f"policy cell {cell_id(*key)} references unknown admission "
                f"{admission_id!r}; the admissions table defines "
                f"{sorted(admissions)}"
            )
        if key[-1] == wildcard and admission.state != "supported":
            raise SelectionPolicyError(
                f"policy cell {cell_id(*key)} is the wildcard cell but names "
                f"admission {admission_id!r} with state {admission.state!r}; a "
                "defect is band-specific — key it on a declared band"
            )
        cell["admission"] = admission
        cells[key] = cell
    for key, cell in cells.items():
        _require_band_cell_matches_wildcard(key, cell, cells, wildcard, path)
    explicit_stage_recipes = _validate_explicit_stage_recipes(
        artifact_recipes, cells, wildcard, path
    )
    return PolicyTables(
        wildcard=wildcard,
        bands=bands,
        thresholds=MappingProxyType(thresholds),
        admissions=MappingProxyType(admissions),
        artifact_recipes=MappingProxyType(artifact_recipes),
        explicit_stage_recipes=MappingProxyType(explicit_stage_recipes),
        cells=MappingProxyType(cells),
    )


def explicit_stage_recipe(
    model_type: str,
    backend: str,
    path: str | Path | None = None,
) -> ArtifactRecipe | None:
    """The named bundle recipe an explicit stage request selects, if admitted.

    ``None`` means the policy admits no stage bundle for this family/backend;
    the caller refuses by name rather than falling back to registry defaults.
    """

    tables = _load_policy(_resolve_path(path))
    recipe_id = tables.explicit_stage_recipes.get((model_type, backend))
    if recipe_id is None:
        return None
    return tables.artifact_recipes[recipe_id]


def concrete_stage_variants(recipe: ArtifactRecipe) -> Mapping[str, str]:
    """The complete concrete ``stage -> variant`` map a recipe resolves to."""

    return _concrete_stage_variants(recipe)


def model_type_has_cells(model_type: str, path: str | Path | None = None) -> bool:
    """Whether the policy describes this family's runtime at all.

    A family with no cell has no runtime default to select: its execution keeps
    the engine's retained route, and its only prepare-time policy statement is
    an explicit stage recipe (when the table declares one).
    """

    tables = _load_policy(_resolve_path(path))
    return any(key[0] == model_type for key in tables.cells)


def _resolve_path(path: str | Path | None) -> str:
    if path is None:
        path = os.environ.get(POLICY_PATH_ENVIRONMENT_VARIABLE)
    resolved = (
        Path(path) if path is not None else Path(__file__).with_name(POLICY_FILENAME)
    )
    return str(resolved)


def load_policy_tables(path: str | Path | None = None) -> PolicyTables:
    """Load (and cache) the whole validated policy document."""

    return _load_policy(_resolve_path(path))


def resolved_policy_path(path: str | Path | None = None) -> str:
    """The policy document a resolution was (or will be) read from.

    A resolved configuration keeps this path so every later lookup (the size
    band, its admission) reads the same document the cell came from, even if
    the environment variable changes later.
    """

    return _resolve_path(path)


def load_selection_policy(
    path: str | Path | None = None,
) -> dict[tuple[str, ...], dict[str, Any]]:
    """Load (and cache) the validated cell table keyed by the full tuple."""

    return dict(_load_policy(_resolve_path(path)).cells)


def size_bands(path: str | Path | None = None) -> tuple[SizeBand, ...]:
    """The declared size bands, in match order."""

    return _load_policy(_resolve_path(path)).bands


def resolve_size_band(
    num_atoms: int,
    num_directed_edges: int,
    path: str | Path | None = None,
) -> SizeBand:
    """The first declared band whose bounds the counts satisfy, or name the gap.

    A count that matches no band is a data gap, not a license to default: the
    error names the counts and every declared band.
    """

    for name, value in (
        ("num_atoms", num_atoms),
        ("num_directed_edges", num_directed_edges),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    tables = _load_policy(_resolve_path(path))
    for band in tables.bands:
        if band.contains(num_atoms, num_directed_edges):
            return band
    raise UnknownSizeRegimeError(
        f"no size band admits {num_atoms} atoms / {num_directed_edges} "
        f"directed edges; the policy declares "
        + ", ".join(band.name for band in tables.bands)
        + f" — extend {POLICY_FILENAME} rather than defaulting silently"
    )


def runtime_threshold(name: str, path: str | Path | None = None) -> RuntimeThreshold:
    """One runtime size threshold, with the band bound that supplies its value."""

    tables = _load_policy(_resolve_path(path))
    threshold = tables.thresholds.get(name)
    if threshold is None:
        raise SelectionPolicyError(
            f"selection policy declares no runtime threshold {name!r}; the "
            f"table defines {sorted(tables.thresholds)}"
        )
    return threshold


def _select_artifact_recipe(
    cell: Mapping[str, Any],
    key: tuple[str, ...],
    execution_profile: str | None,
) -> ArtifactRecipe:
    """The cell's recipe for the requested (or promoted) profile.

    An explicit profile is admitted by the cell's mapping; an explicit literal
    the cell does not map is a request error, never a silent fallback to the
    promotion's profile.
    """

    recipes = cell["artifact_recipes"]
    profile = (
        cell["promotion"].execution_profile
        if execution_profile is None
        else execution_profile
    )
    recipe = recipes.get(profile)
    if recipe is None:
        raise UnknownExecutionProfileError(
            f"selection policy cell {cell_id(*key)} has no artifact recipe for "
            f"execution profile {profile!r}; mapped profiles are "
            f"{sorted(recipes)}"
        )
    return recipe


def _resolution(
    tables: PolicyTables,
    key: tuple[str, ...],
    execution_profile: str | None = None,
) -> PolicyResolution:
    cell = tables.cells[key]
    recipe = _select_artifact_recipe(cell, key, execution_profile)
    return PolicyResolution(
        model_type=key[0],
        backend=key[1],
        precision=key[2],
        property_set=key[3],
        size_regime=key[4],
        pipeline=cell["pipeline"],
        artifact_recipe=recipe.id,
        stage_variants=_concrete_stage_variants(recipe),
        walk=cell["walk"],
        compile_policy=cell["compile_policy"],
        reason=cell["reason"],
        promotion=cell["promotion"],
        admission=cell["admission"],
    )


def resolve_policy(
    model_type: str,
    backend: str,
    precision: str,
    property_set: str = DEFAULT_PROPERTY_SET,
    size_regime: str = DEFAULT_SIZE_REGIME,
    execution_profile: str | None = None,
    path: str | Path | None = None,
) -> PolicyResolution:
    """Resolve one configuration to its immutable cell, or name the gap.

    ``execution_profile`` defaults to the cell promotion's profile; an
    explicit profile selects the cell's corresponding artifact recipe and an
    unknown profile is a named error with no default substitution.
    """

    tables = _load_policy(_resolve_path(path))
    key = (model_type, backend, precision, property_set, size_regime)
    if key not in tables.cells:
        raise UnknownPolicyCellError(
            f"no selection policy cell for {cell_id(*key)}; the v{POLICY_VERSION} "
            f"policy admits {len(tables.cells)} cells — extend {POLICY_FILENAME} "
            "rather than falling back to an unlisted default"
        )
    return _resolution(tables, key, execution_profile)


def resolve_size_regime(
    model_type: str,
    backend: str,
    precision: str,
    num_atoms: int,
    num_directed_edges: int,
    property_set: str = DEFAULT_PROPERTY_SET,
    execution_profile: str | None = None,
    path: str | Path | None = None,
) -> SizeRegimeResolution:
    """Resolve a configuration *and its size* to band, cell and admission.

    The band-specific cell answers when the policy declares one for the band;
    otherwise the declared wildcard cell answers. Both are reported, so the
    caller can tell a band admission from an unbanded cell. The execution
    profile is resolved on the answering cell exactly as :func:`resolve_policy`
    does, so a size-regime resolution carries the selected recipe and map.
    """

    band = resolve_size_band(num_atoms, num_directed_edges, path)
    tables = _load_policy(_resolve_path(path))
    for regime in (band.name, tables.wildcard):
        key = (model_type, backend, precision, property_set, regime)
        if key in tables.cells:
            return SizeRegimeResolution(
                band=band,
                num_atoms=int(num_atoms),
                num_directed_edges=int(num_directed_edges),
                cell=_resolution(tables, key, execution_profile),
            )
    raise UnknownPolicyCellError(
        f"no selection policy cell for {cell_id(model_type, backend, precision, property_set, band.name)} "
        f"nor for its wildcard {tables.wildcard!r} sibling; the "
        f"v{POLICY_VERSION} policy admits {len(tables.cells)} cells"
    )
