"""MH1 product-tree payload: native weights, upstream plan order, bit identity.

Tree-contract Task 1 (fix round 1). The staged product payload carries the MH0
five-array shape in the upstream ``Tables<1>``/``Tables<0>`` plan order. It is
built from a **native** stage payload (the upstream v0.3.0 tables or the repo
exporter's foundation stage); the projection only re-orders the product list
and copies the weights bit-for-bit. There is no least-squares re-solve: the
contraction-tensor fold targets the composed polynomial, whose solution is not
unique at the float32-origin floor and was measured 3×1 ULP + 7 signed zeros
away from the native L0 weights.

The committed ``data/mh1_product_tree_native.npz`` is the Task 0 extraction of
the upstream export's ``M0_weights``/``M1_weights`` (one species row; the
product is agnostic). Every weight assertion is raw ``uint32`` equality, never
a numeric tolerance: ``np.array_equal`` cannot see signed zeros and an ``eps``
bound is 16 ULP at 0.09.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from symmetrix.foundation_pipeline_contract import validate_product_tree_payload
from symmetrix.mh1_pipeline_projection import (
    MH1_NATIVE_TREE_STAGE_CARRIER,
    MH1_NATIVE_TREE_STAGE_SCHEMA,
    MH1_NATIVE_TREE_STAGE_VERSION,
    MH1_PRODUCT_TREE_PLAN_ORDER,
    MH1_PRODUCT_TREE_SCHEMA,
    MH1_PRODUCT_TREE_VERSION,
    native_tree_arrays_digest,
    native_tree_source_digest,
    project_product_tree,
)

DATA = Path(__file__).resolve().parent / "data"
PLAN = json.loads((DATA / "mh1_product_tree_plan.json").read_text())
NATIVE = np.load(DATA / "mh1_product_tree_native.npz")

# Task 0 extraction of the upstream export (one species row per layer).
NATIVE_SHA256 = {
    "M0": "213a829fe20039628a3ae4373a3d6d98f7bbe31ede4c5de3318a96691a373d6b",
    "M1": "00f897e5ccdd7e2c9b6327a147a1d14f613109a4de42401b5f555ecef3dfb861",
}
PLAN_SHA256 = {
    "M0": "59e0d33a0d9947d007a4b16d05ea6373caf426b81aa2b9bf3b5c648744778436",
    "M1": "3251aea8785406aa68038d3a7547fc3fa272967b65b6840ed84c30301d73d3d9",
}
INPUT_SIGNATURE = "+".join(
    f"{{channels}}x{level}{'e' if level % 2 == 0 else 'o'}" for level in range(4)
)


def _signature(channels: int, layer: int) -> str:
    outputs = (0, 1) if layer == 0 else (0,)
    return "+".join(
        f"{channels}x{level}{'e' if level % 2 == 0 else 'o'}" for level in outputs
    )


def _stage(name: str, weights) -> dict:
    stage = PLAN["stages"][name]
    return {
        "products": stage["products"],
        "coefficients": stage["coefficients"],
        "basis": stage["basis"],
        "weights": np.asarray(weights, dtype=np.float32),
    }


def _model(
    *,
    channels: int,
    species: int,
    carrier: str = "upstream",
    weights=None,
    destination_sorted: bool = False,
    **overrides,
) -> dict:
    """A model carrying a native tree stage in one of the accepted forms."""

    model = {
        "atomic_numbers": list(range(1, species + 1)),
        "model_indices": list(range(species)),
        "products": [
            {
                "symmetric_contractions": {
                    "irreps_in": INPUT_SIGNATURE.format(channels=channels),
                    "irreps_out": _signature(channels, layer),
                }
            }
            for layer in (0, 1)
        ],
    }
    for layer, name in ((0, "M0"), (1, "M1")):
        if weights is None:
            rng = np.random.default_rng(1701 + layer + channels)
            layer_weights = rng.standard_normal(
                (species, PLAN["stages"][name]["num_m"], channels)
            ).astype(np.float32)
        else:
            layer_weights = weights[name]
        stage = _stage(name, layer_weights)
        if destination_sorted:
            order = sorted(
                range(len(stage["products"])),
                key=lambda index: (
                    stage["products"][index][0],
                    stage["products"][index][1],
                    stage["products"][index][2],
                ),
            )
            stage["products"] = [stage["products"][index] for index in order]
            stage["coefficients"] = [stage["coefficients"][index] for index in order]
        if carrier == "upstream":
            model[f"B{layer}_spec"] = stage["products"]
            model[f"B{layer}_coefficients"] = stage["coefficients"]
            model[f"M{layer}_spec"] = stage["basis"]
            model[f"M{layer}_weights"] = stage["weights"]
        elif carrier == "foundation":
            model.setdefault("foundation_pipeline", {"stages": {}})["stages"][name] = (
                stage
            )
        elif carrier == "declared":
            declared = model.setdefault(
                "native_tree_stage",
                {
                    "schema": MH1_NATIVE_TREE_STAGE_SCHEMA,
                    "version": MH1_NATIVE_TREE_STAGE_VERSION,
                    "plan_order": MH1_PRODUCT_TREE_PLAN_ORDER,
                    "carrier": MH1_NATIVE_TREE_STAGE_CARRIER,
                    "source": "native_checkpoint",
                    "stages": {},
                },
            )
            declared["stages"][name] = stage
        else:
            raise ValueError(f"unknown carrier {carrier!r}")
    model.update(overrides)
    if carrier == "declared":
        _stamp_declared(model, channels)
    return model


def _stamp_declared(model: dict, channels: int) -> None:
    """Fill a declared block's metadata and digests from its host model."""

    declaration = model["native_tree_stage"]
    rows = [len(stage["weights"]) for stage in declaration["stages"].values()]
    declaration["species_agnostic"] = all(row == 1 for row in rows)
    for layer, name in ((0, "M0"), (1, "M1")):
        stage = declaration["stages"][name]
        product = model["products"][layer]["symmetric_contractions"]
        stage["num_b"] = len(stage["products"])
        stage["num_m"] = len(stage["basis"])
        stage["num_values"] = PLAN["stages"][name]["num_values"]
        stage["channels"] = channels
        stage["input_components"] = 16
        stage["output_components"] = 4 if layer == 0 else 1
        stage["input_irreps"] = product["irreps_in"]
        stage["output_irreps"] = product["irreps_out"]
        stage["weights"] = np.asarray(stage["weights"], dtype=np.float32).tolist()
        stage["source_digest"] = native_tree_source_digest(model, layer)
        stage["arrays_digest"] = native_tree_arrays_digest(stage)


def _words(payload, row=0):
    return np.asarray(payload["weights"][row], dtype=np.float32).view(np.uint32)


@pytest.mark.parametrize("layer", [0, 1])
def test_projection_preserves_the_upstream_plan_order(layer):
    model = _model(channels=4, species=2)
    stage = PLAN["stages"][f"M{layer}"]

    payload = project_product_tree(model, layer)

    assert payload["identity"] == MH1_PRODUCT_TREE_SCHEMA
    assert payload["version"] == MH1_PRODUCT_TREE_VERSION
    assert payload["plan_order"] == MH1_PRODUCT_TREE_PLAN_ORDER
    assert payload["products"] == stage["products"]
    assert payload["coefficients"] == [
        float(np.float32(value)) for value in stage["coefficients"]
    ]
    assert payload["basis"] == stage["basis"]
    assert payload["num_values"] == stage["num_values"]
    assert payload["num_b"] == stage["num_b"]
    assert payload["num_m"] == stage["num_m"]
    assert payload["input_components"] == 16
    assert payload["output_components"] == (4 if layer == 0 else 1)
    assert payload["channels"] == 4
    # The upstream plan is a topological, not destination-sorted, order.
    destinations = [product[0] for product in payload["products"]]
    assert any(second < first for first, second in zip(destinations, destinations[1:]))


@pytest.mark.parametrize("carrier", ["declared", "upstream", "foundation"])
@pytest.mark.parametrize("layer", [0, 1])
def test_projection_reorders_a_destination_sorted_native_stage(carrier, layer):
    model = _model(channels=4, species=2, carrier=carrier, destination_sorted=True)

    payload = project_product_tree(model, layer)

    stage = PLAN["stages"][f"M{layer}"]
    assert payload["products"] == stage["products"]
    assert payload["coefficients"] == [
        float(np.float32(value)) for value in stage["coefficients"]
    ]


def test_projection_consumes_the_versioned_declared_stage():
    model = _model(channels=4, species=2, carrier="declared")
    declaration = model["native_tree_stage"]

    assert declaration["schema"] == MH1_NATIVE_TREE_STAGE_SCHEMA
    assert declaration["version"] == MH1_NATIVE_TREE_STAGE_VERSION
    assert declaration["plan_order"] == MH1_PRODUCT_TREE_PLAN_ORDER
    assert declaration["carrier"] == MH1_NATIVE_TREE_STAGE_CARRIER
    assert declaration["species_agnostic"] is False
    assert set(declaration["stages"]) == {"M0", "M1"}
    for stage in declaration["stages"].values():
        assert len(stage["source_digest"]) == 64
        assert len(stage["arrays_digest"]) == 64
        int(stage["source_digest"], 16)
        int(stage["arrays_digest"], 16)

    payload = project_product_tree(model, 0)

    assert payload["products"] == PLAN["stages"]["M0"]["products"]
    assert payload["weights"] == declaration["stages"]["M0"]["weights"]


def test_declared_digests_ignore_json_formatting():
    model = _model(channels=4, species=2, carrier="declared")
    reformatted = json.loads(json.dumps(model, sort_keys=True, indent=2))

    payload = project_product_tree(reformatted, 0)

    assert payload["products"] == PLAN["stages"]["M0"]["products"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "symmetrix.mh1-native-tree/3"),
        ("version", MH1_NATIVE_TREE_STAGE_VERSION + 1),
        ("plan_order", "destination-sorted"),
        ("carrier", "composed-fold"),
    ],
)
def test_projection_refuses_a_foreign_declared_stage(field, value):
    model = _model(channels=4, species=2, carrier="declared")
    model["native_tree_stage"][field] = value

    with pytest.raises(ValueError, match="native tree stage"):
        project_product_tree(model, 0)


def test_projection_requires_the_declared_layer_stage():
    model = _model(channels=4, species=2, carrier="declared")
    del model["native_tree_stage"]["stages"]["M1"]

    with pytest.raises(ValueError, match=r"stages\.M1 is required"):
        project_product_tree(model, 1)


def test_projection_rejects_a_stale_plan_compatible_stage():
    donor = _model(channels=4, species=2, carrier="declared")
    host = _model(channels=4, species=2, carrier="upstream")
    # Same plan-compatible arrays, different contraction source identity.
    host["products"][0]["symmetric_contractions"]["source_marker"] = "host"
    host["native_tree_stage"] = json.loads(json.dumps(donor["native_tree_stage"]))

    with pytest.raises(ValueError, match="stale"):
        project_product_tree(host, 0)


def test_non_default_head_payload_without_the_block_fails_closed():
    model = _model(channels=4, species=2, carrier="declared")
    block = model.pop("native_tree_stage")
    # The block lives only in the default head's parameter payload; the
    # projected top-level model still has no carrier.
    model["prediction_heads"] = {
        "schema_version": 1,
        "names": ["omat_pbe", "other"],
        "default": "omat_pbe",
        "parameters": {"omat_pbe": block, "other": {}},
    }

    with pytest.raises(ValueError, match="carries no native tree payload"):
        project_product_tree(model, 0)


@pytest.mark.parametrize(
    ("field", "delta", "message"),
    [
        ("num_b", 1, "num_b"),
        ("num_m", 1, "num_m"),
        ("num_values", 1, "num_values"),
        ("channels", 1, "weights"),
        ("input_components", 1, "input_components"),
        ("output_components", 1, "output_components"),
    ],
)
def test_projection_rejects_inconsistent_declared_metadata(field, delta, message):
    model = _model(channels=4, species=2, carrier="declared")
    model["native_tree_stage"]["stages"]["M0"][field] += delta

    with pytest.raises(ValueError, match=message):
        project_product_tree(model, 0)


def test_projection_rejects_agnostic_rows_for_a_species_dependent_block():
    model = _model(channels=4, species=2, carrier="declared")
    model["native_tree_stage"]["species_agnostic"] = True

    with pytest.raises(ValueError, match="agnostic"):
        project_product_tree(model, 0)


def test_projection_rejects_species_rows_for_an_agnostic_block():
    model = _model(
        channels=4,
        species=2,
        carrier="declared",
        weights={
            name: np.zeros((1, PLAN["stages"][name]["num_m"], 4), dtype=np.float32)
            for name in ("M0", "M1")
        },
    )
    model["native_tree_stage"]["species_agnostic"] = False

    with pytest.raises(ValueError, match="species-dependent"):
        project_product_tree(model, 0)


def test_projection_rejects_tampered_declared_arrays():
    model = _model(channels=4, species=2, carrier="declared")
    model["native_tree_stage"]["stages"]["M0"]["weights"][0][0][0] += 1.0

    with pytest.raises(ValueError, match="arrays do not match their digest"):
        project_product_tree(model, 0)


def test_projection_rejects_declared_irreps_for_another_layer():
    model = _model(channels=4, species=2, carrier="declared")
    model["native_tree_stage"]["stages"]["M0"]["input_irreps"] = "4x0e"

    with pytest.raises(ValueError, match="irreps do not match"):
        project_product_tree(model, 0)


@pytest.mark.parametrize("layer", [0, 1])
def test_projection_copies_native_weights_bitwise(layer):
    model = _model(channels=4, species=3)
    source = np.asarray(model[f"M{layer}_weights"], dtype=np.float32)

    payload = project_product_tree(model, layer)

    for species in range(3):
        assert np.array_equal(_words(payload, species), source[species].view(np.uint32))


@pytest.mark.parametrize("layer", [0, 1])
def test_qualified_task0_weights_are_bitwise(layer):
    name = f"M{layer}"
    source = NATIVE[name]
    # The committed golden is the Task 0 extraction's one agnostic species row.
    assert (
        hashlib.sha256(source.view(np.uint32).tobytes()).hexdigest()
        == NATIVE_SHA256[name]
    )
    assert source.size == (14848 if layer == 0 else 6656)
    model = _model(
        channels=512,
        species=3,
        weights={f"M{index}": NATIVE[f"M{index}"][None, ...] for index in (0, 1)},
    )

    payload = project_product_tree(model, layer)

    emitted = np.asarray(payload["weights"][0], dtype=np.float32).view(np.uint32)
    assert np.array_equal(emitted, source.view(np.uint32))
    assert emitted.size == (14848 if layer == 0 else 6656)
    assert hashlib.sha256(emitted.tobytes()).hexdigest() == NATIVE_SHA256[name]


def test_plan_fixture_digest_is_pinned():
    for name, digest in PLAN_SHA256.items():
        stage = PLAN["stages"][name]
        blob = json.dumps(
            [stage["products"], stage["basis"], stage["num_values"]],
            separators=(",", ":"),
        ).encode()
        assert hashlib.sha256(blob).hexdigest() == digest


def test_validator_keeps_the_explicit_plan_order():
    model = _model(channels=4, species=2)
    payload = project_product_tree(model, 0)

    normalized = validate_product_tree_payload(payload, channels=4, species_count=2)

    assert normalized["plan_order"] == MH1_PRODUCT_TREE_PLAN_ORDER
    swapped = json.loads(json.dumps(payload))
    counts = {}
    for product in swapped["products"]:
        counts[product[0]] = counts.get(product[0], 0) + 1
    destination = next(key for key, count in counts.items() if count >= 2)
    indices = [
        index
        for index, product in enumerate(swapped["products"])
        if product[0] == destination
    ][:2]
    first, second = indices
    swapped["products"][first], swapped["products"][second] = (
        swapped["products"][second],
        swapped["products"][first],
    )
    swapped["coefficients"][first], swapped["coefficients"][second] = (
        swapped["coefficients"][second],
        swapped["coefficients"][first],
    )
    reordered = validate_product_tree_payload(swapped, channels=4, species_count=2)
    assert reordered["products"] == swapped["products"]
    assert reordered["coefficients"] == swapped["coefficients"]


def test_validator_enforces_def_before_use():
    # Slot 16 is not an input (inputs are 0..15); the first product consumes it
    # before the second product produces it. Every operand is numerically below
    # its destination, so only the produced-so-far set catches the defect.
    payload = {
        "input_components": 16,
        "output_components": 1,
        "num_values": 18,
        "products": [[17, 16, 0], [16, 0, 0]],
        "coefficients": [1.0, 1.0],
        "basis": [[0, 17, 1]],
        "weights": [[[1.0]]],
        "input_irreps": "1x0e+1x1o+1x2e+1x3o",
        "output_irreps": "1x0e",
        "plan_order": MH1_PRODUCT_TREE_PLAN_ORDER,
    }
    with pytest.raises(ValueError, match="defined before use"):
        validate_product_tree_payload(payload, channels=1, species_count=1)


def test_validator_refuses_unknown_plan_order_and_operand_regression():
    model = _model(channels=4, species=2)
    payload = project_product_tree(model, 0)

    unknown = dict(payload, plan_order="destination-sorted")
    with pytest.raises(ValueError, match="plan order"):
        validate_product_tree_payload(unknown, channels=4, species_count=2)

    without = {key: value for key, value in payload.items() if key != "plan_order"}
    with pytest.raises(ValueError, match="missing"):
        validate_product_tree_payload(without, channels=4, species_count=2)

    broken = json.loads(json.dumps(payload))
    destination = broken["products"][0][0]
    broken["products"][0] = [destination, destination, 0]
    with pytest.raises(ValueError, match="operands must reference earlier slots"):
        validate_product_tree_payload(broken, channels=4, species_count=2)


def test_projection_fails_closed_without_a_native_stage():
    model = _model(channels=4, species=2)
    for key in list(model):
        if key.startswith(("B0_", "B1_", "M0_", "M1_")):
            del model[key]

    with pytest.raises(ValueError, match="native tree payload"):
        project_product_tree(model, 0)
    # The tree payload never falls back to the legacy folded table, even though
    # the model still carries the contraction tensors the fold used.
    from symmetrix.mh1_pipeline_walk import product_tree_payload

    with pytest.raises(ValueError, match="native tree payload"):
        product_tree_payload(model, 0)


def test_projection_refuses_a_native_stage_outside_the_plan():
    model = _model(channels=4, species=2)
    model["M0_spec"] = [[0, 0, 1]]
    with pytest.raises(ValueError, match="native tree basis"):
        project_product_tree(model, 0)

    model = _model(channels=4, species=2)
    model["B0_spec"] = model["B0_spec"][:-1]
    model["B0_coefficients"] = model["B0_coefficients"][:-1]
    with pytest.raises(ValueError, match="native tree products"):
        project_product_tree(model, 0)

    model = _model(channels=4, species=2)
    model["B0_spec"] = list(model["B0_spec"]) + [model["B0_spec"][0]]
    model["B0_coefficients"] = list(model["B0_coefficients"]) + [
        model["B0_coefficients"][0]
    ]
    with pytest.raises(ValueError, match="duplicated"):
        project_product_tree(model, 0)


def test_projection_refuses_a_shape_outside_the_qualified_plan():
    model = _model(channels=4, species=2)
    model["products"][0]["symmetric_contractions"]["irreps_in"] = model["products"][0][
        "symmetric_contractions"
    ]["irreps_in"].replace("4x3o", "4x2e")
    with pytest.raises(ValueError, match="upstream tree plan"):
        project_product_tree(model, 0)


def test_folded_coefficients_are_marked_legacy():
    from symmetrix import mh1_pipeline_walk as walk

    assert walk.FOLDED_PRODUCT_COEFFICIENTS_LEGACY == "folded-terms-runtime-v1"
    assert callable(walk.product_tree_payload)
