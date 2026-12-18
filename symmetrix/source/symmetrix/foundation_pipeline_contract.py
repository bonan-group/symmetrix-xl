"""Validation for the optional upstream-style foundation pipeline payload.

This module deliberately contains no Torch, e3nn, or model imports.  The
payload is a declarative polynomial tree that can be checked before native
execution or artifact loading.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any


FOUNDATION_PIPELINE_VERSION = 1
FOUNDATION_PIPELINE_STAGES = ("M0", "M1")

# Renderer specialisation bounds for the staged MH0 hidden widths. A width
# is a compile-time constant of its stage source; 256 caps compile time and
# register pressure and is a feasibility bound, not a qualification claim.
# The native stage registry declares the same bounds.
R0_BASIS_MAX = 256
READOUT_HIDDEN_MAX = 256


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _fingerprint(value: Any) -> str:
    return (
        "sha256:" + hashlib.sha256(_canonical_json(value).encode("ascii")).hexdigest()
    )


def _require_int(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bounded_int(value: Any, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer in 1..{maximum}")
    if value < 1 or value > maximum:
        raise ValueError(f"{name} must be in 1..{maximum} (got {value})")
    return value


def validate_r0_basis_width(value: Any) -> int:
    """Return the compact R0 hidden width, or raise ``ValueError``."""

    return _require_bounded_int(value, "compact R0 hidden width", R0_BASIS_MAX)


def validate_readout_hidden_width(value: Any) -> int:
    """Return the scalar readout hidden width, or raise ``ValueError``."""

    return _require_bounded_int(
        value, "scalar readout hidden width", READOUT_HIDDEN_MAX
    )


def _validate_stage(
    stage: Any,
    name: str,
    species_count: int,
    channels: int,
    *,
    allow_missing_fingerprint: bool = False,
    allow_plan_order: bool = False,
) -> dict[str, Any]:
    if not isinstance(stage, Mapping):
        raise ValueError(f"foundation_pipeline.stages.{name} must be an object")
    expected = {
        "input_components",
        "output_components",
        "value_count",
        "products",
        "coefficients",
        "basis",
        "weights",
        "input_irreps",
        "output_irreps",
        "fingerprint",
    }
    # ``fingerprint`` and ``plan_order`` are optional on a bare stage: the
    # full pipeline payload always carries the fingerprint, while a staged
    # projection validates its tree payload before a pipeline fingerprint
    # exists. ``plan_order`` is the explicit statement that the product list
    # is data order (``upstream-tables-v1``) rather than a destination-sorted
    # export; the validator never re-sorts either way.
    allowed = expected | ({"plan_order"} if allow_plan_order else set())
    required = expected - ({"fingerprint"} if allow_missing_fingerprint else set())
    if not required <= set(stage) or set(stage) - allowed:
        missing = sorted(required - set(stage))
        extra = sorted(set(stage) - allowed)
        detail = []
        if missing:
            detail.append(f"missing {missing}")
        if extra:
            detail.append(f"unexpected {extra}")
        raise ValueError(
            f"foundation_pipeline.stages.{name} keys are invalid ({', '.join(detail)})"
        )

    plan_order = None
    if "plan_order" in stage:
        plan_order = _require_string(stage["plan_order"], f"{name}.plan_order")
        if plan_order not in ("destination", "upstream-tables-v1"):
            raise ValueError(
                f"{name}.plan order must be 'destination' or "
                f"'upstream-tables-v1'; got {plan_order!r}"
            )

    input_components = _require_int(
        stage["input_components"], f"{name}.input_components", 1
    )
    output_components = _require_int(
        stage["output_components"], f"{name}.output_components", 1
    )
    value_count = _require_int(
        stage["value_count"], f"{name}.value_count", input_components
    )
    products = stage["products"]
    coefficients = stage["coefficients"]
    basis = stage["basis"]
    weights = stage["weights"]
    if not isinstance(products, list) or not isinstance(coefficients, list):
        raise ValueError(f"{name}.products and coefficients must be lists")
    if len(products) != len(coefficients):
        raise ValueError(f"{name}.products and coefficients must have equal lengths")
    normalized_products = []
    previous_destination = input_components
    # The plan is a topological order: an operand must already have been
    # produced by an earlier product (or be an input slot), not merely carry a
    # smaller slot number. This holds for the destination-sorted legacy export
    # and for the upstream plan; it is what lets the decreasing-destination
    # plan be validated without re-sorting.
    defined = set(range(input_components))
    for index, product in enumerate(products):
        if (
            not isinstance(product, list)
            or len(product) != 3
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in product
            )
        ):
            raise ValueError(
                f"{name}.products[{index}] must be [destination, left, right]"
            )
        destination, left, right = product
        if not input_components <= destination < value_count:
            raise ValueError(
                f"{name}.products[{index}] destination is outside value_count"
            )
        if destination < previous_destination and plan_order != "upstream-tables-v1":
            raise ValueError(f"{name}.products must be ordered by destination slot")
        if not 0 <= left < destination or not 0 <= right < destination:
            raise ValueError(
                f"{name}.products[{index}] operands must reference earlier slots"
            )
        if left not in defined or right not in defined:
            raise ValueError(
                f"{name}.products[{index}] operands must be defined before use"
            )
        normalized_products.append([destination, left, right])
        defined.add(destination)
        previous_destination = destination
    normalized_coefficients = [
        _require_finite_float(value, f"{name}.coefficients[{index}]")
        for index, value in enumerate(coefficients)
    ]

    if not isinstance(basis, list) or not basis:
        raise ValueError(f"{name}.basis must be a non-empty list")
    normalized_basis = []
    covered = [False] * output_components
    for index, entry in enumerate(basis):
        if (
            not isinstance(entry, list)
            or len(entry) != 3
            or any(
                isinstance(value, bool) or not isinstance(value, int) for value in entry
            )
        ):
            raise ValueError(
                f"{name}.basis[{index}] must be [output_start, value_start, width]"
            )
        output_start, value_start, width = entry
        if width < 1 or output_start < 0 or output_start + width > output_components:
            raise ValueError(f"{name}.basis[{index}] output range is invalid")
        if value_start < 0 or value_start + width > value_count:
            raise ValueError(f"{name}.basis[{index}] value range is invalid")
        for component in range(output_start, output_start + width):
            covered[component] = True
        normalized_basis.append([output_start, value_start, width])
    if not all(covered):
        raise ValueError(f"{name}.basis does not cover every output component")

    if not isinstance(weights, list) or len(weights) != species_count:
        raise ValueError(f"{name}.weights must contain one row per atomic number")
    normalized_weights = []
    basis_count = len(normalized_basis)
    for species_index, species_weights in enumerate(weights):
        if not isinstance(species_weights, list) or len(species_weights) != basis_count:
            raise ValueError(
                f"{name}.weights[{species_index}] must contain one row per basis function"
            )
        rows = []
        for basis_index, row in enumerate(species_weights):
            if not isinstance(row, list) or len(row) != channels:
                raise ValueError(
                    f"{name}.weights[{species_index}][{basis_index}] must contain "
                    f"{channels} channels"
                )
            rows.append(
                [
                    _require_finite_float(
                        value,
                        f"{name}.weights[{species_index}][{basis_index}][{channel}]",
                    )
                    for channel, value in enumerate(row)
                ]
            )
        normalized_weights.append(rows)

    normalized = {
        "input_components": input_components,
        "output_components": output_components,
        "value_count": value_count,
        "products": normalized_products,
        "coefficients": normalized_coefficients,
        "basis": normalized_basis,
        "weights": normalized_weights,
        "input_irreps": _require_string(stage["input_irreps"], f"{name}.input_irreps"),
        "output_irreps": _require_string(
            stage["output_irreps"], f"{name}.output_irreps"
        ),
    }
    if plan_order is not None:
        normalized["plan_order"] = plan_order
    expected_fingerprint = _fingerprint(normalized)
    if "fingerprint" in stage and stage["fingerprint"] != expected_fingerprint:
        raise ValueError(f"{name}.fingerprint does not match the stage payload")
    normalized["fingerprint"] = expected_fingerprint
    return normalized


def validate_product_tree_payload(
    payload: Mapping[str, Any], *, channels: int, species_count: int
) -> dict[str, Any]:
    """Validate one MH0-shaped product-tree stage payload.

    The staged MH-1 tree contract reuses the upstream five-array shape
    (``products``/``coefficients``/``basis``/``weights`` plus component
    counts). ``num_values`` is the upstream spelling of the value-slot count;
    the shared validator's ``value_count`` names the same axis. The payload
    must declare ``plan_order == "upstream-tables-v1"`` so the product list is
    consumed in upstream ``Tables`` order rather than destination-sorted, and
    the validator returns it in exactly the order supplied.
    """

    if not isinstance(payload, Mapping):
        raise ValueError("product tree payload must be an object")
    required = {
        "input_components",
        "output_components",
        "num_values",
        "products",
        "coefficients",
        "basis",
        "weights",
        "input_irreps",
        "output_irreps",
        "plan_order",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"product tree payload is missing {missing}")
    stage = {
        "input_components": payload["input_components"],
        "output_components": payload["output_components"],
        "value_count": payload["num_values"],
        "products": payload["products"],
        "coefficients": payload["coefficients"],
        "basis": payload["basis"],
        "weights": payload["weights"],
        "input_irreps": payload["input_irreps"],
        "output_irreps": payload["output_irreps"],
        "plan_order": payload["plan_order"],
    }
    normalized = _validate_stage(
        stage,
        "product_tree",
        species_count,
        channels,
        allow_missing_fingerprint=True,
        allow_plan_order=True,
    )
    if normalized.get("plan_order") != "upstream-tables-v1":
        raise ValueError(
            "product_tree.plan order must be 'upstream-tables-v1' for the "
            "staged raw-tree payload"
        )
    return normalized


def _expanded_stage_polynomials(
    stage: Mapping[str, Any], species_index: int, channel: int
):
    polynomials = [{} for _ in range(stage["value_count"])]
    for index in range(stage["input_components"]):
        polynomials[index][(index,)] = 1.0
    for (destination, left, right), coefficient in zip(
        stage["products"], stage["coefficients"]
    ):
        product = {}
        for left_monomial, left_coefficient in polynomials[left].items():
            for right_monomial, right_coefficient in polynomials[right].items():
                monomial = tuple(sorted(left_monomial + right_monomial))
                product[monomial] = product.get(monomial, 0.0) + (
                    left_coefficient * right_coefficient
                )
        for monomial, value in product.items():
            polynomials[destination][monomial] = (
                polynomials[destination].get(monomial, 0.0) + coefficient * value
            )
    result = [{} for _ in range(stage["output_components"])]
    for basis_index, (output_start, value_start, width) in enumerate(stage["basis"]):
        weight = stage["weights"][species_index][basis_index][channel]
        for offset in range(width):
            for monomial, value in polynomials[value_start + offset].items():
                result[output_start + offset][monomial] = (
                    result[output_start + offset].get(monomial, 0.0) + weight * value
                )
    return result


def _compare_expanded(
    stage_name: str,
    stage: Mapping[str, Any],
    expanded: Mapping[str, Any],
    species_count: int,
    channels: int,
) -> None:
    weight_key = f"{stage_name}_weights"
    monomial_key = f"{stage_name}_monomials"
    if weight_key not in expanded or monomial_key not in expanded:
        raise ValueError(f"expanded model is missing {weight_key}/{monomial_key}")
    expanded_weights = expanded[weight_key]
    expanded_monomials = expanded[monomial_key]
    if not isinstance(expanded_weights, Mapping) or not isinstance(
        expanded_monomials, (Mapping, list)
    ):
        raise ValueError(f"expanded model {stage_name} polynomial payload is malformed")

    def get_mapping(value, key):
        if isinstance(value, Mapping):
            if key in value:
                return value[key]
            return value[str(key)]
        return value[key]

    if stage_name == "M0":
        monomial_for_output = {
            int(output): [tuple(int(component) for component in term) for term in terms]
            for output, terms in expanded_monomials.items()
        }
        for species in range(species_count):
            species_weights = get_mapping(expanded_weights, species)
            for output in range(stage["output_components"]):
                terms = monomial_for_output.get(output)
                if terms is None:
                    raise ValueError(
                        f"expanded M0 payload is missing output component {output}"
                    )
                expected = _expanded_stage_polynomials(stage, species, 0)[output]
                output_weights = get_mapping(species_weights, output)
                actual = {
                    term: float(value)
                    for term, value in zip(terms, get_mapping(output_weights, 0))
                }
                _assert_polynomial_close(expected, actual, stage_name)
            for channel in range(1, channels):
                for output in range(stage["output_components"]):
                    expected = _expanded_stage_polynomials(stage, species, channel)[
                        output
                    ]
                    output_weights = get_mapping(species_weights, output)
                    actual = {
                        term: float(value)
                        for term, value in zip(
                            monomial_for_output[output],
                            get_mapping(output_weights, channel),
                        )
                    }
                    _assert_polynomial_close(expected, actual, stage_name)
    else:
        terms = [
            tuple(int(component) for component in term) for term in expanded_monomials
        ]
        for species in range(species_count):
            species_weights = get_mapping(expanded_weights, species)
            for channel in range(channels):
                expected = _expanded_stage_polynomials(stage, species, channel)[0]
                actual = {
                    term: float(value)
                    for term, value in zip(terms, get_mapping(species_weights, channel))
                }
                _assert_polynomial_close(expected, actual, stage_name)


def _assert_polynomial_close(
    expected: Mapping[tuple[int, ...], float],
    actual: Mapping[tuple[int, ...], float],
    stage_name: str,
) -> None:
    keys = set(expected) | set(actual)
    for key in keys:
        # Expanded checkpoint weights are frequently float32-origin: their
        # rounding (~1e-7) is the floor of any exact reconstruction, so the
        # comparison gates on float32 accuracy rather than float64.
        if not math.isclose(
            expected.get(key, 0.0),
            actual.get(key, 0.0),
            rel_tol=1e-5,
            abs_tol=1e-6,
        ):
            raise ValueError(
                f"{stage_name} coupled coefficients do not match expanded coefficients"
            )


def validate_foundation_pipeline(
    payload: Mapping[str, Any], *, model: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Validate and canonicalize a foundation pipeline payload.

    ``model`` is the already-exported expanded Symmetrix payload.  Keeping the
    parity check at this boundary avoids importing Torch or e3nn in inference.
    """

    if not isinstance(payload, Mapping):
        raise ValueError("foundation_pipeline must be an object")
    expected = {
        "version",
        "atomic_numbers",
        "channels",
        "correlation",
        "stages",
        "fingerprint",
    }
    # The scalar readout hidden width rides beside the fingerprinted keys.
    if set(payload) not in (expected, expected | {"readout_hidden"}):
        raise ValueError("foundation_pipeline keys do not match schema version 1")
    if payload["version"] != FOUNDATION_PIPELINE_VERSION:
        raise ValueError("foundation_pipeline.version must be 1")
    atomic_numbers = payload["atomic_numbers"]
    if (
        not isinstance(atomic_numbers, list)
        or not atomic_numbers
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in atomic_numbers
        )
        or len(set(atomic_numbers)) != len(atomic_numbers)
    ):
        raise ValueError(
            "foundation_pipeline.atomic_numbers must be unique positive integers"
        )
    channels = _require_int(payload["channels"], "foundation_pipeline.channels", 1)
    correlation = _require_int(
        payload["correlation"], "foundation_pipeline.correlation", 1
    )
    stages = payload["stages"]
    if not isinstance(stages, Mapping) or set(stages) != set(
        FOUNDATION_PIPELINE_STAGES
    ):
        raise ValueError("foundation_pipeline.stages must contain exactly M0 and M1")
    normalized_stages = {
        name: _validate_stage(stages[name], name, len(atomic_numbers), channels)
        for name in FOUNDATION_PIPELINE_STAGES
    }
    normalized = {
        "version": FOUNDATION_PIPELINE_VERSION,
        "atomic_numbers": list(atomic_numbers),
        "channels": channels,
        "correlation": correlation,
        "stages": normalized_stages,
    }
    expected_fingerprint = _fingerprint(normalized)
    if payload["fingerprint"] != expected_fingerprint:
        raise ValueError("foundation_pipeline.fingerprint does not match the payload")
    normalized["fingerprint"] = expected_fingerprint
    if "readout_hidden" in payload:
        # The scalar readout hidden width is model state, not payload
        # identity: it rides beside the fingerprint so the native payload
        # gate can compare it with the model-derived topology.
        readout_hidden = validate_readout_hidden_width(payload["readout_hidden"])
        if (
            model is not None
            and isinstance(model, Mapping)
            and "readout_2_hidden_size" in model
            and int(model["readout_2_hidden_size"]) != readout_hidden
        ):
            raise ValueError(
                "foundation_pipeline.readout_hidden does not match model "
                "readout_2_hidden_size"
            )
        normalized["readout_hidden"] = readout_hidden
    if model is not None:
        if not isinstance(model, Mapping):
            raise ValueError("expanded model contract must be an object")
        if "atomic_numbers" in model:
            model_atomic_numbers = model["atomic_numbers"]
            if list(model_atomic_numbers) != atomic_numbers:
                raise ValueError(
                    "foundation_pipeline.atomic_numbers do not match the model contract"
                )
        for field in ("channels", "num_channels"):
            if field in model and int(model[field]) != channels:
                raise ValueError(
                    f"foundation_pipeline.channels does not match model {field}"
                )
        for field in ("correlation", "M0_correlation", "foundation_correlation"):
            if field in model and int(model[field]) != correlation:
                raise ValueError(
                    f"foundation_pipeline.correlation does not match model {field}"
                )
        if model.get("num_interactions") == 1 and model.get("L_max", 1) in (0, 1, 2):
            num_lm = model.get("num_LM")
            if num_lm is None and isinstance(model.get("L_max"), int):
                num_lm = (model["L_max"] + 1) ** 2
            m1_inputs = normalized_stages["M1"]["input_components"]
            if m1_inputs != num_lm:
                raise ValueError(
                    "foundation_pipeline.stages.M1.input_components "
                    f"({m1_inputs}) must match single-layer num_LM ({num_lm!r})"
                )
        for name in FOUNDATION_PIPELINE_STAGES:
            _compare_expanded(
                name, normalized_stages[name], model, len(atomic_numbers), channels
            )
    return normalized


def foundation_pipeline_fingerprint(payload: Mapping[str, Any]) -> str:
    """Return the canonical payload fingerprint after validation."""

    return validate_foundation_pipeline(payload)["fingerprint"]
