"""Foundation-pipeline shape, program, and identity helpers.

These are the non-renderer Python helpers the registry, the CLI capture
tools, and the model-identity fingerprints share.  They were migrated from
the Python stage renderers at the C++ cutover (the rendered stage bodies
now come from the native ``symmetrix._render_stage_source`` binding); the
shape rules here must stay in lockstep with the C++ renderer ports in
``libsymmetrix/source/jit_stage_render_*.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

_MACE_HARMONIC_NORMALIZATION = 3.5449077018110318

# Sphericart-orthonormal constants for lm = 0..15 (solid-harmonic sh_norm).
_SH_NORM = (
    0.28209479177387814,
    0.4886025119029199,
    0.4886025119029199,
    0.4886025119029199,
    1.0925484305920792,
    1.0925484305920792,
    0.31539156525252,
    1.0925484305920792,
    0.5462742152960396,
    0.5900435899266435,
    2.8906114426405543,
    0.4570457994644657,
    0.3731763325901154,
    0.4570457994644657,
    1.4453057213202771,
    0.5900435899266435,
)

# Raw solid-harmonic gradient terms (lm, shuffled axis, mp, coefficient):
# d solid_lm / d x_shuf_axis = sum(coefficient * solid_mp).  Shared with the
# precontracted R0 reverse tensor.
_GRAD_TERMS = (
    (1, 1, 0, 1),
    (2, 2, 0, 1),
    (3, 0, 0, 1),
    (4, 0, 1, 1),
    (4, 1, 3, 1),
    (5, 1, 2, 1),
    (5, 2, 1, 1),
    (6, 0, 3, -2),
    (6, 1, 1, -2),
    (6, 2, 2, 4),
    (7, 0, 2, 1),
    (7, 2, 3, 1),
    (8, 0, 3, 2),
    (8, 1, 1, -2),
    (9, 0, 4, 6),
    (9, 1, 8, 3),
    (10, 0, 5, 1),
    (10, 1, 7, 1),
    (10, 2, 4, 1),
    (11, 0, 4, -2),
    (11, 1, 6, 2),
    (11, 1, 8, 1),
    (11, 2, 5, 8),
    (12, 0, 7, -6),
    (12, 1, 5, -6),
    (12, 2, 6, 3),
    (13, 0, 6, 2),
    (13, 0, 8, -1),
    (13, 1, 4, -2),
    (13, 2, 7, 8),
    (14, 0, 7, 2),
    (14, 1, 5, -2),
    (14, 2, 8, 1),
    (15, 0, 8, 3),
    (15, 1, 4, -6),
)


def _r1_contract(model_data: Mapping[str, Any]) -> Mapping[str, Any]:
    """Extract an R1 contract from either a model JSON or a direct contract."""

    for key in ("execution_contract", "execution_contracts"):
        contracts = model_data.get(key)
        if isinstance(contracts, Mapping):
            if isinstance(contracts.get("R1"), Mapping):
                return contracts["R1"]
            if contracts.get("interaction") == "R1":
                return contracts
    pipeline = model_data.get("foundation_pipeline")
    if isinstance(pipeline, Mapping):
        r1 = pipeline.get("R1", pipeline.get("r1"))
        if isinstance(r1, Mapping):
            nested = r1.get("contract")
            if isinstance(nested, Mapping):
                return nested
            return r1
    return model_data


def foundation_r1_model_identity(model_data: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical R1 contract fields that define generated source."""

    contract = _r1_contract(model_data)
    if not isinstance(contract, dict):
        return {}
    keys = (
        "channels",
        "edge_harmonics",
        "source_harmonics",
        "paths",
        "groups",
        "sparse_coupling",
    )
    identity = {"contract": {key: contract[key] for key in keys if key in contract}}
    if isinstance(model_data.get("compact_radial"), Mapping):
        identity["compact_grid"] = {"num_spline_points": _r1_spline_points(model_data)}
    return identity


def _require_int(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"foundation R1 {name} must be an integer >= {minimum}")
    return value


def _r1_l_max_rule(name: str, l_max: Any, maximum: int) -> None:
    """Reject a harmonic l_max outside the rendered-kernel bounds.

    ``foundation_pipeline_stages._derived_topology`` and ``_static_program``
    both route their l_max rejects through this helper (the ``_r0_shape``
    pattern), so the manifest topology rules and the rendered kernel rules
    cannot diverge.  Bools are not integers, negative shells are not
    admitted, and values above ``maximum`` exceed the rendered kernel
    arithmetic; in-range values derive the staged harmonic counts.
    """
    if isinstance(l_max, bool) or not isinstance(l_max, int) or l_max < 0:
        raise ValueError(
            f"foundation R1 {name}.l_max must be an integer >= 0, "
            f"got {name}.l_max: {l_max!r}"
        )
    if l_max > maximum:
        raise ValueError(
            f"foundation R1 kernel arithmetic requires {name}.l_max at most "
            f"{maximum}, got {name}.l_max: {l_max!r}"
        )


def _r1_spline_points(model_data: Mapping[str, Any]) -> int:
    compact = model_data.get("compact_radial")
    if not isinstance(compact, Mapping):
        raise ValueError("foundation R1 render requires compact_radial")
    points = compact.get("num_spline_points")
    if isinstance(points, bool) or not isinstance(points, int) or points < 4:
        raise ValueError(
            "foundation R1 render requires compact_radial.num_spline_points >= 4"
        )
    overrides = compact.get("num_spline_points_by_interaction", {})
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping):
        raise ValueError(
            "foundation R1 render requires an interaction spline-point mapping"
        )
    points = overrides.get("1", points)
    if isinstance(points, bool) or not isinstance(points, int) or points < 4:
        raise ValueError(
            "foundation R1 render requires an interaction-1 spline count >= 4"
        )
    return points


def _static_program(model_data: Mapping[str, Any]) -> dict[str, Any]:
    contract = _r1_contract(model_data)
    channels = _require_int(contract.get("channels"), "channels", 1)
    # The manifest topology (``foundation_pipeline.channels``) and the R1
    # kernel contract must declare the same channel count: the manifest
    # feeds the native expected-topology checks while the contract feeds
    # the rendered kernel arithmetic, so a disagreement would pair a
    # 96-channel expectation with a differently-shaped kernel.
    pipeline = (
        model_data.get("foundation_pipeline")
        if isinstance(model_data, Mapping)
        else None
    )
    if isinstance(pipeline, Mapping):
        payload_channels = pipeline.get("channels")
        if (
            isinstance(payload_channels, int)
            and not isinstance(payload_channels, bool)
            and payload_channels != channels
        ):
            raise ValueError(
                f"foundation R1 contract channels: {channels} != "
                f"foundation_pipeline.channels: {payload_channels}"
            )
    edge_harmonics = contract.get("edge_harmonics")
    source_harmonics = contract.get("source_harmonics")
    if not isinstance(edge_harmonics, Mapping) or not isinstance(
        source_harmonics, Mapping
    ):
        raise ValueError("foundation R1 contract must define edge/source harmonics")
    # Channel count is contract-derived topology: the R1 emission threads
    # ``pipeline_r1_channels`` from the contract, so no literal channel count
    # is arithmetic-required here.  The edge/source harmonic counts derive
    # from the contract l_max values: every staging loop and table index in
    # the emitted kernels is bounded by these counts.
    edge_l_max = _require_int(edge_harmonics.get("l_max"), "edge l_max")
    source_l_max = _require_int(source_harmonics.get("l_max"), "source l_max")
    _r1_l_max_rule("edge_harmonics", edge_l_max, 3)
    _r1_l_max_rule("source_harmonics", source_l_max, 2)
    edge_count = (edge_l_max + 1) ** 2
    source_count = (source_l_max + 1) ** 2
    # One channel per thread at the fixed 128-thread launch bound, and the
    # reverse schedule issues full-mask warp shuffles and lane atomics, so
    # every warp must be complete.
    if channels > 128:
        raise ValueError(
            f"foundation R1 channels: {channels} exceeds the 128-thread "
            "stage launch bound (one channel per thread)"
        )
    if channels % 32 != 0:
        raise ValueError(
            f"foundation R1 channels: {channels} must be a multiple of 32 "
            "(the reverse force reduction issues full-mask warp shuffles "
            "that require complete warps)"
        )

    paths = contract.get("paths")
    groups = contract.get("groups")
    sparse = contract.get("sparse_coupling")
    if not isinstance(paths, list) or not paths:
        raise ValueError("foundation R1 contract must define paths")
    if not isinstance(groups, list) or not groups:
        raise ValueError("foundation R1 contract must define groups")
    if not isinstance(sparse, Mapping) or not isinstance(sparse.get("terms"), list):
        raise ValueError("foundation R1 contract must define sparse coupling terms")

    path_specs: list[dict[str, int]] = []
    for index, path in enumerate(paths):
        if not isinstance(path, Mapping):
            raise ValueError(f"foundation R1 path {index} is not an object")
        path_index = _require_int(path.get("index"), f"paths[{index}].index")
        if path_index != index:
            raise ValueError("foundation R1 paths must have dense indices")
        path_specs.append(
            {
                "index": index,
                "output_l": _require_int(path.get("output_l"), "path output_l"),
                "edge_l": _require_int(path.get("edge_l"), "path edge_l"),
                "source_l": _require_int(path.get("source_l"), "path source_l"),
            }
        )

    output_components: list[tuple[int, int, int, int]] = []
    for group in groups:
        if not isinstance(group, Mapping):
            raise ValueError("foundation R1 groups must be objects")
        l_value = _require_int(group.get("l"), "group l")
        path_indices = group.get("path_indices")
        if not isinstance(path_indices, list):
            raise ValueError("foundation R1 group path_indices must be a list")
        for magnetic in range(2 * l_value + 1):
            for local_path, path_index in enumerate(path_indices):
                path_index = _require_int(path_index, "group path index")
                if path_index >= len(path_specs):
                    raise ValueError("foundation R1 group path index is out of range")
                output_components.append((l_value, magnetic, path_index, local_path))

    path_for_row: list[int] = []
    path_row_offsets = [0]
    for path in path_specs:
        path_row_offsets.append(
            path_row_offsets[-1] + (2 * path["edge_l"] + 1) * (2 * path["source_l"] + 1)
        )
    for term in sparse["terms"]:
        if not isinstance(term, Mapping):
            raise ValueError("foundation R1 sparse terms must be objects")
        row = _require_int(term.get("row"), "term row")
        path_index = term.get("path")
        if path_index is None:
            path_index = next(
                (
                    candidate
                    for candidate in range(len(path_specs))
                    if path_row_offsets[candidate]
                    <= row
                    < path_row_offsets[candidate + 1]
                ),
                None,
            )
        path_index = _require_int(path_index, "term path")
        if path_index >= len(path_specs):
            raise ValueError("foundation R1 term path is out of range")
        if len(path_for_row) <= row:
            path_for_row.extend([-1] * (row + 1 - len(path_for_row)))
        path_for_row[row] = path_index

    terms: list[dict[str, Any]] = []
    for index, term in enumerate(sparse["terms"]):
        lme = _require_int(term.get("lme"), f"term {index} lme")
        lm1 = _require_int(term.get("lm1"), f"term {index} lm1")
        lm2 = _require_int(term.get("lm2"), f"term {index} lm2")
        row = _require_int(term.get("row"), f"term {index} row")
        path_index = term.get("path")
        if path_index is None and row < len(path_for_row):
            path_index = path_for_row[row]
        path_index = _require_int(path_index, f"term {index} path")
        coefficient = term.get("coefficient", term.get("cg"))
        if isinstance(coefficient, bool) or not isinstance(coefficient, (int, float)):
            raise ValueError(f"foundation R1 term {index} coefficient is not numeric")
        if not math.isfinite(float(coefficient)):
            raise ValueError(f"foundation R1 term {index} coefficient is not finite")
        if lme >= len(output_components) or lm1 >= edge_count:
            raise ValueError(f"foundation R1 term {index} exceeds output layout")
        if lm2 >= source_count:
            raise ValueError(f"foundation R1 term {index} exceeds source layout")
        terms.append(
            {
                "lme": lme,
                "lm1": lm1,
                "lm2": lm2,
                "path": path_index,
                "coefficient": float(coefficient),
            }
        )

    terms_by_lme = [[] for _ in output_components]
    for term in terms:
        terms_by_lme[term["lme"]].append(term)
    used_source = sorted({term["lm2"] for term in terms})
    used_paths = sorted({term["path"] for term in terms})
    return {
        "channels": channels,
        "paths": path_specs,
        "outputs": output_components,
        "terms": terms,
        "terms_by_lme": terms_by_lme,
        "used_source": used_source,
        "used_paths": used_paths,
    }


def _r0_shape(model_data: Mapping[str, Any]) -> tuple[int, int]:
    """Return (basis_width, harmonics) derived from the R0 execution contract.

    The harmonic count derives from the contract edge l_max (one full shell
    per degree); the solid-harmonic staging, gradient table, and per-l sum
    emission truncate to it.  l_max above 3 (16 harmonics) exceeds the
    rendered tables and is rejected by name.  The basis width is contract
    topology (``radial_embedding``); the qualified C128 default applies only
    when no contract is present.  A present contract without a valid
    ``radial_embedding`` is a named reject — silently rendering at 64 could
    pair a narrower kernel with 64-wide basis tables.
    """
    default_basis = 64
    if not isinstance(model_data, Mapping):
        return default_basis, 16
    contracts = model_data.get("execution_contracts")
    contract = None
    if isinstance(contracts, Mapping) and isinstance(contracts.get("R0"), Mapping):
        contract = contracts["R0"]
    else:
        single = model_data.get("execution_contract")
        if isinstance(single, Mapping) and single.get("interaction") == "R0":
            contract = single
    if contract is None:
        return default_basis, 16
    harmonics = 16
    edge = contract.get("edge_harmonics")
    if isinstance(edge, Mapping) and "l_max" in edge:
        l_max = edge["l_max"]
        if isinstance(l_max, bool) or not isinstance(l_max, int):
            raise ValueError(
                "foundation R0 contract edge_harmonics.l_max must be an "
                f"integer, got edge_harmonics.l_max: {l_max!r}"
            )
        if l_max < 0:
            raise ValueError(
                "foundation R0 kernel arithmetic requires edge_harmonics.l_max "
                f"at least 0, got edge_harmonics.l_max: {l_max}"
            )
        if l_max > 3:
            raise ValueError(
                "foundation R0 kernel arithmetic requires edge_harmonics.l_max "
                "at most 3 (16 harmonics), got edge_harmonics.l_max: "
                f"{l_max}"
            )
        harmonics = (l_max + 1) ** 2
    radial = contract.get("radial_embedding")
    if isinstance(radial, int) and not isinstance(radial, bool) and radial >= 1:
        return radial, harmonics
    raise ValueError(
        "foundation R0 contract must declare radial_embedding (the basis "
        f"width); got radial_embedding: {radial!r}"
    )
