"""Lockstep comparison of two public pipeline sessions.

``compare_state`` is a stateless difference of the two sessions' *current*
checkpoint: it validates their immutable identity, resolves one numerical
policy per field, and returns a bounded :class:`ComparisonReport`.

``LockstepComparison`` owns run-level state around the same primitive.  It
advances both caller-owned sessions to each agreed checkpoint, verifies that
the transition that just ran did not mutate a field its artifact declares
read-only, records compact per-checkpoint summaries, and keeps the first
bitwise drift separate from the first policy failure.  A failed comparison is
a numerical result: it pauses the run and requires ``continue_after_failure``
before another runner step, while manual session stepping stays available.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np

from .pipeline import PipelineSession

__all__ = [
    "CheckpointComparisonReport",
    "ComparisonReport",
    "LockstepComparison",
    "LockstepHaltedError",
    "LockstepReport",
    "common_checkpoints",
    "compare_state",
]

# Numeric role for one field in one transition.  `unused` is kept so a route
# declaration that names a field is still distinguishable from a field the
# route never mentions.
_ACCESS_ROLE = {
    "read_only": "read_only",
    "overwrite": "writable",
    "read_modify_write": "read_modify_write",
    "unused": "unused",
}
_ACCESS_PRIORITY = {
    "unused": 0,
    "read_only": 1,
    "writable": 2,
    "read_modify_write": 3,
}

# Session identity is immutable after preparation: the model, route, graph,
# global field, target, and precision cannot change for a live session.  A
# compact digest cache keeps `compare_state` free of graph-sized work without
# retaining any state array.
_IDENTITY_CACHE: weakref.WeakKeyDictionary[PipelineSession, _SessionIdentity] = (
    weakref.WeakKeyDictionary()
)
_IDENTITY_LOCK = threading.Lock()


def _check_session(session: Any, label: str) -> PipelineSession:
    if not isinstance(session, PipelineSession):
        raise TypeError(
            f"{label} must be a symmetrix.pipeline.PipelineSession; got "
            f"{type(session).__name__}"
        )
    if session._closed:
        raise RuntimeError(f"{label} PipelineSession is closed")
    session._check_thread()
    return session


def _cursor(session: PipelineSession) -> Any:
    cursor = session._cursor
    if cursor is None:
        raise RuntimeError("PipelineSession is closed")
    return cursor


def _state_view(session: PipelineSession) -> dict[str, Any]:
    return dict(_cursor(session).state_view())


def _session_mh0_state_policy(session: PipelineSession) -> str | None:
    """The session evaluator's effective MH-0 state policy, if it has one."""

    evaluator = getattr(getattr(session, "_handle", None), "evaluator", None)
    policy = getattr(evaluator, "mh0_state_policy", None)
    return None if policy is None else str(policy)


def _checkpoint_names(source: Any) -> tuple[str, ...]:
    if isinstance(source, (str, bytes)):
        raise TypeError("checkpoints must be a session or a sequence of names")
    if hasattr(source, "checkpoints"):
        names = tuple(source.checkpoints)
    else:
        try:
            names = tuple(source)
        except TypeError:
            raise TypeError(
                "checkpoints must be a session or a sequence of names"
            ) from None
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError("every checkpoint name must be a nonempty string")
    if len(set(names)) != len(names):
        raise ValueError("checkpoint names must be unique")
    return names


def common_checkpoints(reference: Any, development: Any) -> tuple[str, ...]:
    """The ordered semantic intersection, or fail on incompatible order.

    ``reference`` and ``development`` are sessions or checkpoint sequences.
    The result follows the reference order and requires the shared names to
    appear in the same relative order in both sequences; built-in routes never
    reorder a shared checkpoint, and a contradictory pair must not be
    silently reconciled.
    """

    reference_names = _checkpoint_names(reference)
    development_names = _checkpoint_names(development)
    development_position = {name: index for index, name in enumerate(development_names)}
    shared = [name for name in reference_names if name in development_position]
    positions = [development_position[name] for name in shared]
    if any(right <= left for left, right in itertools.pairwise(positions)):
        raise ValueError(
            "incompatible checkpoint order between the reference and "
            f"development sessions: {', '.join(shared)}"
        )
    return tuple(shared)


def _plan_checkpoints(
    reference_names: Sequence[str],
    development_names: Sequence[str],
    requested: Sequence[str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """Resolve strict full coverage or an explicit ordered reduced subset."""

    reference = tuple(reference_names)
    development = tuple(development_names)
    if not reference:
        raise ValueError("the reference session exposes no live checkpoints")
    development_set = set(development)
    if requested is None:
        common_checkpoints(reference, development)
        missing = [name for name in reference if name not in development_set]
        if missing:
            raise ValueError(
                "strict lockstep coverage requires the development session to "
                "expose every live reference checkpoint; development is missing "
                f"{', '.join(missing)}"
            )
        return reference, (), False
    if isinstance(requested, (str, bytes)):
        raise TypeError("checkpoints must be a sequence of checkpoint names")
    planned = tuple(requested)
    if not planned:
        raise ValueError("checkpoints must name at least one checkpoint")
    for name in planned:
        if not isinstance(name, str) or not name:
            raise ValueError("every checkpoint name must be a nonempty string")
    if len(set(planned)) != len(planned):
        raise ValueError("explicit checkpoints must not contain duplicate names")
    reference_index = {name: index for index, name in enumerate(reference)}
    unknown = [name for name in planned if name not in reference_index]
    if unknown:
        raise ValueError(
            "explicit checkpoints must be live reference checkpoints; unknown "
            f"names are {', '.join(unknown)}"
        )
    missing = [name for name in planned if name not in development_set]
    if missing:
        raise ValueError(
            "the development session does not expose the requested checkpoints "
            f"{', '.join(missing)}"
        )
    reference_positions = [reference_index[name] for name in planned]
    if reference_positions != sorted(reference_positions):
        raise ValueError(
            "explicit checkpoints must follow the reference execution order"
        )
    development_index = {name: index for index, name in enumerate(development)}
    development_positions = [development_index[name] for name in planned]
    if development_positions != sorted(development_positions):
        raise ValueError(
            "explicit checkpoints are incompatible with the development "
            "execution order"
        )
    omitted = tuple(name for name in reference if name not in set(planned))
    return planned, omitted, planned != reference


# -- field policy ----------------------------------------------------------


def _scalar_tolerance(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"{label} must be a finite nonnegative number") from None
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return number


def _normalize_policy_spec(spec: Any, field: str | None = None) -> dict[str, Any]:
    label = f"output tolerance for {field!r}" if field else "output tolerance"
    if isinstance(spec, Mapping):
        if "atol" not in spec or "rtol" not in spec:
            raise ValueError(f"{label} requires both atol and rtol")
        policy: dict[str, Any] = {
            "atol": _scalar_tolerance(spec["atol"], f"{label} atol"),
            "rtol": _scalar_tolerance(spec["rtol"], f"{label} rtol"),
        }
        if spec.get("max_ulp") is not None:
            policy["max_ulp"] = _scalar_tolerance(spec["max_ulp"], f"{label} max_ulp")
        if "ulp_advisory" in spec:
            policy["ulp_advisory"] = bool(spec["ulp_advisory"])
        return policy
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        values = tuple(spec)
        if len(values) != 2:
            raise ValueError(f"{label} must be (atol, rtol)")
        return {
            "atol": _scalar_tolerance(values[0], f"{label} atol"),
            "rtol": _scalar_tolerance(values[1], f"{label} rtol"),
        }
    raise TypeError(
        f"{label} must be an (atol, rtol) pair or a mapping with atol and rtol"
    )


def _normalize_output_tolerances(value: Any) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("output_tolerances must be a mapping of field to policy")
    policies: dict[str, dict[str, Any]] = {}
    for name, spec in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError("output_tolerances keys must be nonempty field names")
        policies[name] = _normalize_policy_spec(spec, name)
    return policies


def _normalize_fields(
    fields: Any,
    reference_fields: Mapping[str, Any],
    development_fields: Mapping[str, Any],
) -> tuple[str, ...] | None:
    if fields is None:
        return None
    if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence of field names")
    selected = tuple(fields)
    if not selected:
        raise ValueError("fields must name at least one state field")
    for name in selected:
        if not isinstance(name, str) or not name:
            raise ValueError("every field name must be a nonempty string")
    if len(set(selected)) != len(selected):
        raise ValueError("fields must not contain duplicate names")
    known = set(reference_fields) | set(development_fields)
    unknown = [name for name in selected if name not in known]
    if unknown:
        raise ValueError(f"unknown pipeline state fields: {', '.join(unknown)}")
    return selected


def _resolve_field_policy(
    field: Mapping[str, Any],
    backend: str,
    tolerance: float,
    rtol: float,
    override: Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve one field: caller override, route declaration, scalar fallback.

    comparison (``None`` means "let the native route declaration decide").  A
    device ``atomic``/``atomic_dependent`` field is a schema obligation: its
    declared policy must exist and be nonzero even when a caller override
    supplies the numerical values.
    """

    determinism = str(field.get("determinism", "deterministic"))
    declared = field.get("declared_policies") or {}
    declared_policy = declared.get(backend)
    if backend != "host" and determinism != "deterministic":
        name = str(field.get("name", "<unknown>"))
        if declared_policy is None:
            raise ValueError(
                f"pipeline field {name!r} is classified {determinism} on {backend} "
                "but declares no absolute/relative policy; the scalar fallback "
                "cannot satisfy an atomic field"
            )
        atol = float(declared_policy.get("atol", 0.0))
        relation = float(declared_policy.get("rtol", 0.0))
        if not (atol > 0.0 or relation > 0.0):
            raise ValueError(
                f"pipeline field {name!r} is classified {determinism} on {backend} "
                "but declares a zero absolute/relative policy"
            )
    if str(field.get("dtype")) == "int32":
        return "exact", None
    if override is not None:
        return "override", dict(override)
    if bool(field.get("exact", False)):
        return "exact", None
    if declared_policy is not None:
        return "declared", None
    return "scalar", {"atol": tolerance, "rtol": rtol}


# -- immutable session identity --------------------------------------------


@dataclass(frozen=True)
class _SessionIdentity:
    model_type: str
    family_key: str
    route: str
    field_enabled: bool
    backend: str
    target: str
    precision: str
    model_sha256: tuple[str, ...]
    model_file_sha256: tuple[str, ...]
    graph_sha256: str
    electric_field: bytes | None
    electric_field_shape: tuple[int, ...]


def _digest_value(hasher: hashlib._Hash, value: Any) -> None:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        hasher.update(str(array.dtype).encode("ascii"))
        hasher.update(repr(tuple(array.shape)).encode("ascii"))
        hasher.update(array.tobytes())
        return
    if isinstance(value, (list, tuple)):
        hasher.update(repr(len(value)).encode("ascii"))
        for item in value:
            _digest_value(hasher, item)
        return
    if isinstance(value, np.generic):
        _digest_value(hasher, value.item())
        return
    if isinstance(value, (str, bytes)):
        hasher.update(value.encode("utf-8") if isinstance(value, str) else value)
        return
    hasher.update(repr(value).encode("utf-8"))


def _graph_digest(session: PipelineSession) -> str:
    graph = session._graph
    payload = graph.payload
    hasher = hashlib.sha256()
    hasher.update(b"symmetrix-lockstep-graph-v1")
    for key in sorted(payload):
        hasher.update(key.encode("utf-8"))
        hasher.update(b"\0")
        _digest_value(hasher, payload[key])
        hasher.update(b"\1")
    _digest_value(hasher, float(graph.volume))
    atoms = graph.atoms
    _digest_value(hasher, np.asarray(atoms.numbers, dtype=np.int64))
    _digest_value(hasher, np.asarray(atoms.cell, dtype=np.float64))
    _digest_value(hasher, np.asarray(atoms.positions, dtype=np.float64))
    return hasher.hexdigest()


def _model_identity(
    session: PipelineSession,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    records = getattr(session._prepared, "full_records", {}) or {}
    digests = {str(record.get("model_sha256") or "") for record in records.values()}
    files = {str(record.get("model_file_sha256") or "") for record in records.values()}
    return tuple(sorted(digests)), tuple(sorted(files))


def _build_identity(
    session: PipelineSession, view: Mapping[str, Any]
) -> _SessionIdentity:
    field = session._field
    if field is None:
        field_bytes = None
        field_shape: tuple[int, ...] = ()
    else:
        array = np.ascontiguousarray(field)
        field_bytes = array.tobytes()
        field_shape = tuple(int(size) for size in array.shape)
    model_sha256, model_file_sha256 = _model_identity(session)
    route = session._route
    return _SessionIdentity(
        model_type=str(route.model_type),
        family_key=str(route.family_key),
        route=str(route.route),
        field_enabled=bool(route.field_enabled),
        backend=str(view.get("backend", "")),
        target=str(session._pipeline.target),
        precision=str(session._pipeline.precision),
        model_sha256=model_sha256,
        model_file_sha256=model_file_sha256,
        graph_sha256=_graph_digest(session),
        electric_field=field_bytes,
        electric_field_shape=field_shape,
    )


def _identity(session: PipelineSession, view: Mapping[str, Any]) -> _SessionIdentity:
    with _IDENTITY_LOCK:
        cached = _IDENTITY_CACHE.get(session)
    if cached is not None and cached.backend == str(view.get("backend", "")):
        return cached
    identity = _build_identity(session, view)
    with _IDENTITY_LOCK:
        _IDENTITY_CACHE[session] = identity
    return identity


def _validate_identity(
    reference: _SessionIdentity, development: _SessionIdentity
) -> None:
    checks = (
        ("model type", reference.model_type, development.model_type),
        ("route", reference.route, development.route),
        ("family", reference.family_key, development.family_key),
        (
            "field-coupling contract",
            reference.field_enabled,
            development.field_enabled,
        ),
        ("model identity", reference.model_sha256, development.model_sha256),
        (
            "model file identity",
            reference.model_file_sha256,
            development.model_file_sha256,
        ),
        ("backend", reference.backend, development.backend),
        ("target", reference.target, development.target),
        ("precision", reference.precision, development.precision),
        ("graph", reference.graph_sha256, development.graph_sha256),
        (
            "global electric_field",
            (reference.electric_field, reference.electric_field_shape),
            (development.electric_field, development.electric_field_shape),
        ),
    )
    for label, left, right in checks:
        if left != right:
            raise ValueError(
                "lockstep comparison requires matching "
                f"{label} ({left!r} != {right!r})"
            )


def _validate_positions(reference_position: str, development_position: str) -> None:
    if reference_position != development_position:
        raise ValueError(
            "lockstep comparison requires both sessions at the same checkpoint; "
            f"reference is {reference_position!r}, development is "
            f"{development_position!r}"
        )


# -- transition mutation diagnostics ---------------------------------------


def _read_only_mutations(
    before: Mapping[str, Any], after: Mapping[str, Any], access: Mapping[str, str]
) -> list[str]:
    """Fields declared read-only for a transition must stay net-unchanged.

    Presence in a signature map means the resource is valid integrity state.
    A resource that was not signed before may become valid during the
    transition (progress, not a violation).  A resource that was signed before
    and disappears lost validity.  Mutation is only meaningful when the
    resource is signed on both sides.
    """

    violations: list[str] = []
    for name, role in access.items():
        if role != "read_only":
            continue
        before_present = name in before
        after_present = name in after
        if before_present and after_present:
            active_keys = ("elements", "sum0", "sum1")
            if any(
                before[name].get(key) != after[name].get(key) for key in active_keys
            ):
                violations.append(f"{name}:read_only_mutation")
        elif before_present and not after_present:
            violations.append(f"{name}:validity")
    return sorted(set(violations))


def _logical_tail_mutations(
    before: Mapping[str, Any], after: Mapping[str, Any], access: Mapping[str, str]
) -> list[str]:
    """Retained tails stay unchanged for every declared non-unused field."""

    violations: list[str] = []
    tail_keys = ("tail_elements", "tail_sum0", "tail_sum1")
    for name, role in access.items():
        if role == "unused" or name not in before or name not in after:
            continue
        if any(
            before[name].get(key, 0) != after[name].get(key, 0) for key in tail_keys
        ):
            violations.append(f"{name}:logical_tail")
    return sorted(set(violations))


def _mh1_logical_fields(stage: str, name: str) -> tuple[str, ...]:
    """Project one MH1 stage-args name onto compare-visible logical fields."""

    scope, separator, argument = name.partition(".")
    if not separator:
        return (name,)
    if stage == "readout":
        if scope != "args":
            return (name,)
        if argument == "layer_output":
            return ("l0.node_program", "l1.node_program")
        if argument == "layer_output_adjoint":
            return ("l0.node_program_adjoint", "l1.node_program_adjoint")
        if argument == "node_energies":
            return ("node_energies",)
        return (name,)

    parts = stage.split("_")
    if (
        len(parts) != 2
        or parts[0] not in {"h0", "h1", "r0", "r1", "m0", "m1", "c0", "c1"}
        or parts[1] not in {"forward", "reverse"}
    ):
        return (name,)
    family = parts[0][0]
    layer = int(parts[0][1])
    direction = parts[1]
    prefix = f"l{layer}."
    layer_input = "node_embeddings" if layer == 0 else "l0.node_program"

    if family == "h":
        fields = {
            "forward": {
                "layer_input": (layer_input,),
                "messages": (prefix + "messages",),
                "node_density": (prefix + "densities",),
                "up": (prefix + "up",),
                "pre_gate": (prefix + "pre_gate",),
                "interaction_output": (prefix + "interaction_output",),
                "layer_output": (prefix + "node_program",),
            },
            "reverse": {
                "messages": (prefix + "messages",),
                "node_density": (prefix + "densities",),
                "layer_output_adjoint": (prefix + "node_program_adjoint",),
                "retained_pre_gate": (prefix + "pre_gate",),
                "retained_interaction_output": (prefix + "interaction_output",),
                "previous_layer_adjoint": (prefix + "previous_adjoint",),
                "message_adjoint": (prefix + "message_adjoint",),
                "up_adjoint": (prefix + "up_adjoint",),
                "density_adjoint": (prefix + "density_adjoint",),
            },
        }
    elif family == "r":
        fields = {
            "forward": {
                "neighbor_features": (layer_input,),
                "node_density": (prefix + "densities",),
                "output": (
                    (prefix + "messages", prefix + "pre_gate")
                    if layer == 0
                    else (prefix + "messages",)
                ),
            },
            "reverse": {
                "output_adjoint": (
                    (prefix + "message_adjoint", "factored.dphi0")
                    if layer == 0
                    else (prefix + "message_adjoint",)
                ),
                "node_density_adjoint": (prefix + "density_adjoint",),
                "source_adjoint": ("reverse.source_adjoint",),
                "directed_forces": ("directed_forces",),
            },
        }
    elif family == "m":
        fields = {
            "forward": {"output": (prefix + "messages",)},
            "reverse": {
                "output_adjoint": (prefix + "message_adjoint",),
                "source_adjoint": ("reverse.source_adjoint",),
            },
        }
    else:
        fields = {
            "forward": {"node_density": (prefix + "densities",)},
            "reverse": {"node_density_adjoint": (prefix + "density_adjoint",)},
        }
    return fields[direction].get(argument, (name,))


def _transition_access_contract(
    session: PipelineSession, checkpoint: str
) -> tuple[dict[str, str], dict[str, frozenset[str]]]:
    """Access roles and declared overwrite alias partners for ``checkpoint``.

    Roles are the priority-union of every artifact serving the checkpoint.
    Alias partners come from the declaring table itself: a read-only entry
    whose same-table alias is declared ``overwrite`` names the field that may
    claim its storage. The partner map is the declaration half of the reuse
    validity exemption; the cursor's before-state view supplies the relation.
    """

    records = getattr(session._prepared, "full_records", {}) or {}
    cursor = _cursor(session)
    access: dict[str, str] = {}
    partners: dict[str, set[str]] = {}
    for stage, record in records.items():
        try:
            coverage = tuple(cursor._artifact_coverage(stage))
        except (AttributeError, RuntimeError, ValueError):
            continue
        if checkpoint not in coverage:
            continue
        text = record.get("access")
        if not isinstance(text, str):
            continue
        try:
            declared = json.loads(text)
        except (TypeError, ValueError):
            continue
        if not isinstance(declared, dict):
            continue
        stage_roles: dict[str, str] = {}
        stage_aliases: dict[str, tuple[str, ...]] = {}
        for name, entry in declared.items():
            if not isinstance(entry, Mapping):
                continue
            kind = entry.get("kind")
            role = _ACCESS_ROLE.get(kind) if isinstance(kind, str) else None
            if role is None:
                continue
            aliases = entry.get("aliases")
            if isinstance(aliases, Sequence) and not isinstance(aliases, str):
                stage_aliases[name] = tuple(str(alias) for alias in aliases)
            for logical_name in _mh1_logical_fields(stage, name):
                stage_roles[logical_name] = role
                previous = _ACCESS_PRIORITY.get(access.get(logical_name, "unused"), -1)
                if _ACCESS_PRIORITY[role] >= previous:
                    access[logical_name] = role
        for name, aliases in stage_aliases.items():
            for logical_name in _mh1_logical_fields(stage, name):
                if stage_roles.get(logical_name) != "read_only":
                    continue
                for alias in aliases:
                    for alias_logical in _mh1_logical_fields(stage, alias):
                        if stage_roles.get(alias_logical) != "writable":
                            continue
                        partners.setdefault(logical_name, set()).add(alias_logical)
    return access, {name: frozenset(names) for name, names in partners.items()}


def _transition_access(session: PipelineSession, checkpoint: str) -> dict[str, str]:
    """Union of the access roles of every artifact serving ``checkpoint``."""

    return _transition_access_contract(session, checkpoint)[0]


def _capture(session: PipelineSession) -> dict[str, Any]:
    cursor = _cursor(session)
    has_native_verifier = hasattr(cursor, "verify_transition")
    return {
        "snapshot": cursor.capture_state() if has_native_verifier else None,
        # Compact integrity state for every valid logical field and for the
        # process-local resources that native snapshots deliberately omit.
        "signatures": dict(cursor.field_signatures()),
        "view": dict(cursor.state_view()),
    }


def _state_transition_access(
    access: Mapping[str, str],
    before_view: Mapping[str, Any],
    after_view: Mapping[str, Any],
) -> dict[str, str]:
    """Select logical fields whose native transition checks can run.

    Read-only checks retain the existing stable-validity rule. Mutable outputs
    may become valid during their owning transition; native verification
    accepts that progress but still rejects validity regressions. Packet or
    proof fields absent from the cursor state are handled by signature-only
    metadata checks instead.
    """

    before_fields = before_view.get("fields") or {}
    after_fields = after_view.get("fields") or {}
    filtered: dict[str, str] = {}
    for name, role in access.items():
        before = before_fields.get(name)
        after = after_fields.get(name)
        if before is None or after is None:
            continue
        before_valid = bool(before.get("valid", True))
        after_valid = bool(after.get("valid", True))
        if role == "read_only":
            if before_valid and after_valid:
                filtered[name] = role
        elif before_valid or after_valid:
            filtered[name] = role
    return filtered


def _alias_overwrite_partner_active(
    name: str,
    before_fields: Mapping[str, Any],
    partners: Mapping[str, frozenset[str]],
) -> bool:
    """Whether a read-only input's declared overwrite alias is active.

    Under ``reuse-adjoints-v1`` the cursor parks an adjoint in its primal's
    storage and marks the pair with one alias group and relation ``exact``;
    the pinned ``full-retention-v1`` layout reports the same names as
    ``disjoint``. The cursor's before-state view is the session-local
    authority for which relation is live.
    """

    field = before_fields.get(name)
    if not isinstance(field, Mapping):
        return False
    group = field.get("alias_group")
    if not group:
        return False
    for partner in partners.get(name, ()):
        entry = before_fields.get(partner)
        if not isinstance(entry, Mapping):
            continue
        if entry.get("alias_relation") != "exact":
            continue
        if entry.get("alias_group") != group:
            continue
        return True
    return False


def _exempt_validity_code(code: str, exempt: set[str]) -> bool:
    name, separator, kind = code.partition(":")
    return bool(separator) and kind == "validity" and name in exempt


def _transition_violations(
    session: PipelineSession,
    checkpoint: str,
    before: Mapping[str, Any],
    access: Mapping[str, str],
    partners: Mapping[str, frozenset[str]],
) -> list[str]:
    """Verify one transition through native descriptors and raw signatures.

    Native ``verify_transition`` covers the logical fields present in state
    views (guards, aliases, validity, logical tails).  Task 8a keeps raw
    process-local resource generations out of compare-visible snapshots but in
    ``field_signatures()``; those resources remain same-session integrity
    inputs, so a declared read-only resource that changes or loses validity is
    reported from the signature maps.

    A read-only input may lose validity when the same transition declares an
    ``overwrite`` alias partner and the before-state view reports the pair as
    an active ``exact`` alias. That handover is the reuse layout, not a
    mutation; content changes and every other read-only field stay strict.
    """

    cursor = _cursor(session)
    after_view = dict(cursor.state_view())
    before_fields = before["view"].get("fields") or {}
    after_fields = after_view.get("fields") or {}
    before_signatures = before["signatures"]
    after_signatures = dict(cursor.field_signatures())
    exempt_validity = {
        name
        for name, role in access.items()
        if role == "read_only"
        and _alias_overwrite_partner_active(name, before_fields, partners)
    }
    violations: set[str] = set()
    for name, role in access.items():
        if role != "read_only":
            continue
        previous = before_fields.get(name)
        current = after_fields.get(name)
        if previous is None or current is None:
            continue
        if bool(previous.get("valid", True)) and not bool(current.get("valid", True)):
            violations.add(f"{name}:validity")
    enforced = _state_transition_access(access, before["view"], after_view)
    read_only = {name: role for name, role in enforced.items() if role == "read_only"}
    if read_only:
        violations.update(
            _read_only_mutations(before_signatures, after_signatures, read_only)
        )
    verifier = getattr(cursor, "verify_transition", None)
    has_native_verifier = verifier is not None and before["snapshot"] is not None
    if enforced and not has_native_verifier:
        violations.update(
            _logical_tail_mutations(before_signatures, after_signatures, enforced)
        )
    if has_native_verifier:
        after = cursor.capture_state()
        violations.update(
            str(code)
            for code in verifier(before["snapshot"], after, checkpoint, dict(enforced))
        )
    signed_names = set(before_signatures) | set(after_signatures)
    state_names = set(before_fields) | set(after_fields)
    metadata_only = {
        name: role
        for name, role in access.items()
        if role == "read_only" and name not in state_names and name in signed_names
    }
    if metadata_only:
        violations.update(
            _read_only_mutations(before_signatures, after_signatures, metadata_only)
        )
    return sorted(
        code for code in violations if not _exempt_validity_code(code, exempt_validity)
    )


# -- stateless comparison --------------------------------------------------


@dataclass(frozen=True)
class ComparisonReport:
    """One stateless comparison of two sessions at a shared checkpoint."""

    backend: str
    checkpoint: str
    ok: bool
    coverage_reduced: bool
    selected_fields: tuple[str, ...] | None
    fields: dict[str, dict[str, Any]]
    structural_errors: tuple[str, ...]
    failing_fields: tuple[str, ...]
    device_to_host_payload_bytes: int = 0
    device_to_host_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "checkpoint": self.checkpoint,
            "ok": self.ok,
            "coverage_reduced": self.coverage_reduced,
            "selected_fields": (
                None if self.selected_fields is None else list(self.selected_fields)
            ),
            "fields": {name: dict(entry) for name, entry in self.fields.items()},
            "structural_errors": list(self.structural_errors),
            "failing_fields": list(self.failing_fields),
            "device_to_host_payload_bytes": self.device_to_host_payload_bytes,
            "device_to_host_bytes": self.device_to_host_bytes,
        }


def _compare_policies(
    reference: PipelineSession,
    development: PipelineSession,
    names: Sequence[str],
    reference_fields: Mapping[str, Any],
    development_fields: Mapping[str, Any],
    backend: str,
    tolerance: float,
    rtol: float,
    overrides: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], set[str], set[str], int, int]:
    groups: dict[tuple[Any, ...], list[str]] = {}
    for name in names:
        field = reference_fields.get(name) or development_fields[name]
        source, policy = _resolve_field_policy(
            field, backend, tolerance, rtol, overrides.get(name)
        )
        key: tuple[Any, ...]
        if policy is None:
            key = ("native",)
        else:
            key = (
                source,
                policy["atol"],
                policy["rtol"],
                policy.get("max_ulp"),
                policy.get("ulp_advisory", True),
            )
        groups.setdefault(key, []).append(name)
    fields: dict[str, dict[str, Any]] = {}
    structural: set[str] = set()
    failing: set[str] = set()
    payload_bytes = 0
    summary_bytes = 0
    for key, group in groups.items():
        source = key[0]
        policy: dict[str, Any] | None
        if source == "native":
            policy = None
        else:
            policy = {"atol": key[1], "rtol": key[2]}
            if key[3] is not None:
                policy["max_ulp"] = key[3]
            policy["ulp_advisory"] = key[4]
        result = _cursor(development).compare(
            _cursor(reference).capture_state(),
            policy,
            sorted(group),
        )
        structural.update(str(code) for code in result["structural_errors"])
        failing.update(str(name) for name in result["failing_fields"])
        payload_bytes += int(result.get("device_to_host_payload_bytes", 0))
        summary_bytes += int(result.get("device_to_host_bytes", 0))
        for name, entry in result["fields"].items():
            entry = dict(entry)
            if source == "scalar" and entry.get("policy_source") == "override":
                entry["policy_source"] = "scalar"
            fields[str(name)] = entry
    ordered = {name: fields[name] for name in sorted(fields)}
    return ordered, structural, failing, payload_bytes, summary_bytes


def compare_state(
    reference: PipelineSession,
    development: PipelineSession,
    *,
    tolerance: float = 0.0,
    rtol: float = 0.0,
    output_tolerances: Any = None,
    fields: Any = None,
) -> ComparisonReport:
    """Compare two sessions at their current, matching checkpoint.

    Stateless: no signatures, run history, or stop-on-failure state belongs to
    this call.  ``fields`` narrows only this comparison and is reported as
    reduced coverage; it never approves checkpoint coverage for a run.
    """

    reference = _check_session(reference, "reference")
    development = _check_session(development, "development")
    tolerance = _scalar_tolerance(tolerance, "tolerance")
    rtol = _scalar_tolerance(rtol, "rtol")
    reference_view = _state_view(reference)
    development_view = _state_view(development)
    _validate_identity(
        _identity(reference, reference_view),
        _identity(development, development_view),
    )
    reference_position = str(reference.position)
    development_position = str(development.position)
    _validate_positions(reference_position, development_position)
    backend = str(reference_view.get("backend", ""))
    if str(development_view.get("backend", "")) != backend:
        raise ValueError(
            "lockstep comparison requires matching backend "
            f"({backend!r} != {development_view.get('backend')!r})"
        )
    reference_fields = dict(reference_view.get("fields") or {})
    development_fields = dict(development_view.get("fields") or {})
    overrides = _normalize_output_tolerances(output_tolerances)
    selected = _normalize_fields(fields, reference_fields, development_fields)
    names = sorted(set(reference_fields) | set(development_fields))
    if selected is not None:
        selected_set = set(selected)
        names = [name for name in names if name in selected_set]
    compared, structural, failing, payload_bytes, summary_bytes = _compare_policies(
        reference,
        development,
        names,
        reference_fields,
        development_fields,
        backend,
        tolerance,
        rtol,
        overrides,
    )
    # Reuse and retention agree numerically by design, so a pair that mixes
    # the two MH-0 state policies is a structural mismatch that must fail
    # the comparison instead of surfacing as tolerance drift.
    reference_policy = _session_mh0_state_policy(reference)
    development_policy = _session_mh0_state_policy(development)
    if (
        reference_policy is not None
        and development_policy is not None
        and reference_policy != development_policy
    ):
        structural = {
            *structural,
            (
                "mh0_state_policy mismatch: reference "
                f"{reference_policy!r} != development {development_policy!r}"
            ),
        }
    return ComparisonReport(
        backend=backend,
        checkpoint=reference_position,
        ok=not structural and not failing,
        coverage_reduced=selected is not None,
        selected_fields=selected,
        fields=compared,
        structural_errors=tuple(sorted(structural)),
        failing_fields=tuple(sorted(failing)),
        device_to_host_payload_bytes=payload_bytes,
        device_to_host_bytes=summary_bytes,
    )


# -- stateful run ----------------------------------------------------------


class LockstepHaltedError(RuntimeError):
    """The runner is paused after a failed comparison; continue explicitly."""


@dataclass(frozen=True)
class CheckpointComparisonReport:
    """One compared checkpoint plus the transitions that reached it."""

    checkpoint: str
    ok: bool
    comparison: ComparisonReport
    mutations: dict[str, tuple[str, ...]]
    transitions: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "ok": self.ok,
            "comparison": self.comparison.to_dict(),
            "mutations": {side: list(codes) for side, codes in self.mutations.items()},
            "transitions": [dict(record) for record in self.transitions],
        }


@dataclass(frozen=True)
class LockstepReport:
    """A bounded, JSON-ready snapshot of a lockstep run."""

    checkpoints: tuple[str, ...]
    omitted_checkpoints: tuple[str, ...]
    reduced_coverage: bool
    tolerance: float
    rtol: float
    halted: bool
    position: str
    development_position: str
    finished: bool
    first_drift: dict[str, Any] | None
    first_failure: dict[str, Any] | None
    steps: tuple[CheckpointComparisonReport, ...]
    final: dict[str, Any] | None

    @property
    def ok(self) -> bool:
        return self.first_failure is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoints": list(self.checkpoints),
            "omitted_checkpoints": list(self.omitted_checkpoints),
            "reduced_coverage": self.reduced_coverage,
            "tolerance": self.tolerance,
            "rtol": self.rtol,
            "halted": self.halted,
            "position": self.position,
            "development_position": self.development_position,
            "finished": self.finished,
            "ok": self.ok,
            "first_drift": (
                None if self.first_drift is None else dict(self.first_drift)
            ),
            "first_failure": (
                None if self.first_failure is None else dict(self.first_failure)
            ),
            "steps": [step.to_dict() for step in self.steps],
            "final": None if self.final is None else dict(self.final),
        }


def _next_checkpoint_index(names: Sequence[str], position: str) -> int:
    if position == "initial":
        return 0
    if position in names:
        return names.index(position) + 1
    return len(names)


def _validate_plan_ahead(
    planned: Sequence[str],
    reference_names: Sequence[str],
    development_names: Sequence[str],
    reference_position: str,
    development_position: str,
) -> None:
    for label, names, position in (
        ("reference", reference_names, reference_position),
        ("development", development_names, development_position),
    ):
        next_index = _next_checkpoint_index(names, position)
        for name in planned:
            if names.index(name) < next_index:
                raise ValueError(
                    f"checkpoint {name!r} is already at or before the current "
                    f"{label} position {position!r}; a lockstep run advances "
                    "only to future checkpoints"
                )


class LockstepComparison:
    """Advance two caller-owned sessions through agreed checkpoints.

    ``checkpoints=None`` requires the development session to expose every live
    reference checkpoint.  Only an explicit ordered subset approves reduced
    stage coverage, and the omitted reference checkpoints are reported.
    """

    def __init__(
        self,
        reference: PipelineSession,
        development: PipelineSession,
        *,
        checkpoints: Sequence[str] | None = None,
        tolerance: float = 0.0,
        rtol: float = 0.0,
        output_tolerances: Any = None,
    ) -> None:
        self._reference = _check_session(reference, "reference")
        self._development = _check_session(development, "development")
        if self._reference is self._development:
            raise ValueError(
                "a lockstep run requires two independent sessions; the same "
                "session cannot be both reference and development"
            )
        self._tolerance = _scalar_tolerance(tolerance, "tolerance")
        self._rtol = _scalar_tolerance(rtol, "rtol")
        self._output_tolerances = _normalize_output_tolerances(output_tolerances)
        reference_view = _state_view(self._reference)
        development_view = _state_view(self._development)
        _validate_identity(
            _identity(self._reference, reference_view),
            _identity(self._development, development_view),
        )
        reference_position = str(self._reference.position)
        development_position = str(self._development.position)
        _validate_positions(reference_position, development_position)
        self._reference_checkpoints = tuple(self._reference.checkpoints)
        self._development_checkpoints = tuple(self._development.checkpoints)
        planned, omitted, reduced = _plan_checkpoints(
            self._reference_checkpoints,
            self._development_checkpoints,
            checkpoints,
        )
        _validate_plan_ahead(
            planned,
            self._reference_checkpoints,
            self._development_checkpoints,
            reference_position,
            development_position,
        )
        self._planned = planned
        self._omitted = omitted
        self._reduced = reduced
        self._index = 0
        self._steps: list[CheckpointComparisonReport] = []
        self._first_drift: dict[str, Any] | None = None
        self._first_failure: dict[str, Any] | None = None
        self._halted = False
        self._failed_checkpoint: str | None = None
        self._closed = False
        self._access_cache: dict[
            tuple[str, str], tuple[dict[str, str], dict[str, frozenset[str]]]
        ] = {}

    # -- lifecycle -----------------------------------------------------
    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Release runner metadata; the caller's sessions are untouched."""

        if self._closed:
            return
        self._closed = True
        self._steps.clear()
        self._access_cache.clear()
        self._first_drift = None
        self._first_failure = None
        self._failed_checkpoint = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("this LockstepComparison is closed")

    # -- coverage ------------------------------------------------------
    @property
    def checkpoints(self) -> tuple[str, ...]:
        return self._planned

    @property
    def omitted_checkpoints(self) -> tuple[str, ...]:
        return self._omitted

    @property
    def reduced_coverage(self) -> bool:
        return self._reduced

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def position(self) -> str:
        return str(self._reference.position)

    @property
    def finished(self) -> bool:
        return self._index >= len(self._planned) and not self._halted

    # -- stepping --------------------------------------------------------
    def _access_for(
        self, side: str, session: PipelineSession, checkpoint: str
    ) -> tuple[dict[str, str], dict[str, frozenset[str]]]:
        key = (side, checkpoint)
        cached = self._access_cache.get(key)
        if cached is None:
            cached = _transition_access_contract(session, checkpoint)
            self._access_cache[key] = cached
        return cached

    def _advance_to(self, target: str) -> list[dict[str, Any]]:
        """Advance each session through its own transitions to ``target``.

        The two routes may expose different intermediate checkpoints (for
        example a development-only checkpoint between two shared targets);
        stepping them strictly in lockstep would pair unrelated transitions.
        Every side is advanced through its own sequence, all side transitions
        are verified and recorded compactly, and the cross-pipeline comparison
        happens only after both sides reach the shared target.
        """

        transitions: list[dict[str, Any]] = []
        while True:
            reference_position = str(self._reference.position)
            development_position = str(self._development.position)
            if reference_position == target and development_position == target:
                return transitions
            step_reference = reference_position != target
            step_development = development_position != target
            before_reference = _capture(self._reference) if step_reference else None
            before_development = (
                _capture(self._development) if step_development else None
            )
            try:
                if step_reference:
                    self._reference.step()
                if step_development:
                    self._development.step()
            except StopIteration:
                raise RuntimeError(
                    f"lockstep checkpoint {target!r} is unreachable from "
                    f"reference {reference_position!r} / development "
                    f"{development_position!r}"
                ) from None
            if step_reference:
                reached = str(self._reference.position)
                access, partners = self._access_for(
                    "reference", self._reference, reached
                )
                transitions.append(
                    {
                        "side": "reference",
                        "checkpoint": reached,
                        "mutations": _transition_violations(
                            self._reference,
                            reached,
                            before_reference,
                            access,
                            partners,
                        ),
                    }
                )
            if step_development:
                reached = str(self._development.position)
                access, partners = self._access_for(
                    "development", self._development, reached
                )
                transitions.append(
                    {
                        "side": "development",
                        "checkpoint": reached,
                        "mutations": _transition_violations(
                            self._development,
                            reached,
                            before_development,
                            access,
                            partners,
                        ),
                    }
                )

    def _record(
        self,
        target: str,
        comparison: ComparisonReport,
        transitions: list[dict[str, Any]],
    ) -> CheckpointComparisonReport:
        reference_mutations: set[str] = set()
        development_mutations: set[str] = set()
        for transition in transitions:
            if transition["side"] == "reference":
                reference_mutations.update(transition["mutations"])
            else:
                development_mutations.update(transition["mutations"])
        mutations = {
            "reference": tuple(sorted(reference_mutations)),
            "development": tuple(sorted(development_mutations)),
        }
        if self._first_drift is None:
            for name in sorted(comparison.fields):
                entry = comparison.fields[name]
                if (
                    entry.get("bitwise_drift")
                    and int(entry.get("first_bitwise_drift_index", -1)) >= 0
                ):
                    # Task-1 first_reference/first_candidate describe
                    # first_mismatch_index, not the drift index; publishing
                    # them here would fabricate accepted-drift values.
                    self._first_drift = {
                        "checkpoint": target,
                        "field": name,
                        "index": int(entry.get("first_bitwise_drift_index", -1)),
                        "bitwise_drift_count": int(entry.get("bitwise_drift_count", 0)),
                    }
                    break
        ok = comparison.ok and not reference_mutations and not development_mutations
        if not ok and self._first_failure is None:
            self._first_failure = _failure_record(target, comparison, mutations)
        step = CheckpointComparisonReport(
            checkpoint=target,
            ok=ok,
            comparison=comparison,
            mutations=mutations,
            transitions=tuple(transitions),
        )
        self._steps.append(step)
        return step

    def step(self) -> CheckpointComparisonReport:
        """Advance both sessions to the next planned checkpoint and compare."""

        self._require_open()
        if self._halted:
            raise LockstepHaltedError(
                "the lockstep run is halted after a failed comparison at "
                f"{self._failed_checkpoint!r}; call continue_after_failure() "
                "to proceed"
            )
        if self._index >= len(self._planned):
            raise StopIteration
        target = self._planned[self._index]
        reference_position = str(self._reference.position)
        development_position = str(self._development.position)
        _validate_positions(reference_position, development_position)
        _validate_plan_ahead(
            self._planned[self._index :],
            self._reference_checkpoints,
            self._development_checkpoints,
            reference_position,
            development_position,
        )
        transitions = self._advance_to(target)
        comparison = compare_state(
            self._reference,
            self._development,
            tolerance=self._tolerance,
            rtol=self._rtol,
            output_tolerances=self._output_tolerances,
        )
        step = self._record(target, comparison, transitions)
        self._index += 1
        if not step.ok:
            self._halted = True
            self._failed_checkpoint = target
        return step

    def run(self) -> LockstepReport:
        """Step to completion or the first failure; never raise for numbers."""

        self._require_open()
        if self._halted:
            raise LockstepHaltedError(
                "the lockstep run is halted after a failed comparison at "
                f"{self._failed_checkpoint!r}; call continue_after_failure() "
                "to proceed"
            )
        while self._index < len(self._planned):
            try:
                step = self.step()
            except StopIteration:
                break
            if not step.ok:
                break
        return self.report

    def continue_after_failure(self) -> bool:
        """Clear one failure halt; the sessions are never stepped here."""

        self._require_open()
        was_halted = self._halted
        self._halted = False
        self._failed_checkpoint = None
        return was_halted

    # -- reporting -------------------------------------------------------
    def _safe_position(self, session: PipelineSession, fallback: str) -> str:
        try:
            return str(session.position)
        except RuntimeError:
            return fallback

    def _safe_finished(self, session: PipelineSession) -> bool | None:
        try:
            return bool(session.finished)
        except RuntimeError:
            return None

    def _final_summary(self) -> dict[str, Any] | None:
        if not self._steps:
            return None
        last = self._steps[-1]
        fields = {
            name: {
                "determinism": str(entry.get("determinism", "")),
                "policy_source": str(entry.get("policy_source", "")),
                "compared_elements": int(entry.get("compared_elements", 0)),
                "max_abs_error": float(entry.get("max_abs_error", 0.0)),
                "max_abs_reference": float(entry.get("max_abs_reference", 0.0)),
                "max_rel_error": float(entry.get("max_rel_error", 0.0)),
                "max_ulp_distance": float(entry.get("max_ulp_distance", 0.0)),
                "mismatch_count": int(entry.get("mismatch_count", 0)),
                "bitwise_drift": bool(entry.get("bitwise_drift", False)),
                "bitwise_drift_count": int(entry.get("bitwise_drift_count", 0)),
                "first_bitwise_drift_index": int(
                    entry.get("first_bitwise_drift_index", -1)
                ),
                "policy_failed": bool(entry.get("policy_failed", False)),
            }
            for name, entry in last.comparison.fields.items()
        }
        return {
            "checkpoint": last.checkpoint,
            "ok": last.ok,
            "finished": {
                "reference": self._safe_finished(self._reference),
                "development": self._safe_finished(self._development),
            },
            "failing_fields": list(last.comparison.failing_fields),
            "structural_errors": list(last.comparison.structural_errors),
            "fields": fields,
        }

    @property
    def report(self) -> LockstepReport:
        fallback = self._steps[-1].checkpoint if self._steps else "initial"
        if self._closed:
            return LockstepReport(
                checkpoints=(),
                omitted_checkpoints=(),
                reduced_coverage=False,
                tolerance=self._tolerance,
                rtol=self._rtol,
                halted=False,
                position=fallback,
                development_position=fallback,
                finished=False,
                first_drift=None,
                first_failure=None,
                steps=(),
                final=None,
            )
        return LockstepReport(
            checkpoints=self._planned,
            omitted_checkpoints=self._omitted,
            reduced_coverage=self._reduced,
            tolerance=self._tolerance,
            rtol=self._rtol,
            halted=self._halted,
            position=self._safe_position(self._reference, fallback),
            development_position=self._safe_position(self._development, fallback),
            finished=self.finished,
            first_drift=self._first_drift,
            first_failure=self._first_failure,
            steps=tuple(self._steps),
            final=self._final_summary(),
        )


def _failure_record(
    checkpoint: str,
    comparison: ComparisonReport,
    mutations: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    for name in comparison.failing_fields:
        entry = comparison.fields.get(name, {})
        return {
            "checkpoint": checkpoint,
            "kind": "policy",
            "field": name,
            "index": int(entry.get("first_mismatch_index", -1)),
            "reference": float(entry.get("first_reference", 0.0)),
            "candidate": float(entry.get("first_candidate", 0.0)),
            "atol": float(entry.get("atol", 0.0)),
            "rtol": float(entry.get("rtol", 0.0)),
            "details": [f"{name}:policy"],
        }
    if comparison.structural_errors:
        return {
            "checkpoint": checkpoint,
            "kind": "structural",
            "field": None,
            "index": -1,
            "details": list(comparison.structural_errors),
        }
    for side in ("reference", "development"):
        codes = tuple(mutations.get(side, ()))
        if codes:
            return {
                "checkpoint": checkpoint,
                "kind": "mutation",
                "field": None,
                "index": -1,
                "details": [f"{side}:{code}" for code in codes],
            }
    return {
        "checkpoint": checkpoint,
        "kind": "unknown",
        "field": None,
        "index": -1,
        "details": [],
    }
