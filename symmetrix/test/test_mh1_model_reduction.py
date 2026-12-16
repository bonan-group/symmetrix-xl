"""Load-time MH1 reduction and path-weight folding contracts."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from symmetrix import symmetrix as native
from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage
from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation, node_program_pack


TEST_DIRECTORY = Path(__file__).resolve().parent
if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))


_LINEAR_NAMES = ("linear_up", "linear_res", "skip_tp", "linear_1", "linear_2")
_PACK_NAMES = {
    "linear_up": "linear_up",
    "linear_res": "linear_res",
    "skip_tp": "skip",
    "linear_1": "linear_1",
    "linear_2": "linear_2",
}


def _linear(values, path_weights, *, irreps_in=None, irreps_out=None, shape=None):
    # Every synthetic instruction is square unless a layer-0 path shape is
    # declared; distinct path weights make a dropped or repeated fold visible
    # without relying on the implementation.
    if shape is None:
        width = int(np.sqrt(len(values) // len(path_weights)))
        shape = [width, width]
    assert len(values) == len(path_weights) * shape[0] * shape[1]
    instructions = []
    for index, path_weight in enumerate(path_weights):
        instructions.append(
            {
                "i_in": index,
                "i_out": index,
                "path_weight": path_weight,
                "path_shape": list(shape),
            }
        )
    descriptor = {
        "instructions": instructions,
        "weight": {"shape": [len(values)], "values": list(values)},
    }
    if irreps_in is not None:
        descriptor["irreps_in"] = irreps_in
    if irreps_out is not None:
        descriptor["irreps_out"] = irreps_out
    return descriptor


def _reduction_model():
    interactions = []
    products = []
    for layer in range(2):
        interaction = {
            # alpha != 1 on either layer, so a missing or double fold is
            # visible; beta != 0 so the derived scalar is not trivially zero.
            "alpha": 2.0 + 0.5 * layer,
            "beta": 0.25 * (layer + 1),
        }
        for index, name in enumerate(_LINEAR_NAMES):
            values = [
                0.125 * (layer + 1) * (index + 1) * value
                for value in (
                    1.0,
                    -2.0,
                    0.5,
                    3.0,
                    -0.25,
                    1.5,
                    -4.0,
                    0.75,
                    2.0,
                    -1.25,
                    0.375,
                    2.5,
                )
            ]
            interaction[name] = _linear(values, [0.5, -0.25, 2.0])
        interactions.append(interaction)
        products.append(
            {
                "linear": _linear(
                    [0.2, -0.4, 0.8, 1.6, -0.6, 1.2, -2.4, 0.3],
                    [0.5, -1.5],
                )
            }
        )
    # Layer 0 is a schema-valid one-hot stack: the reduced per-element tables
    # compose the embedding with linear_up/skip_tp/linear_res, so those four
    # descriptors carry irreps and instruction path shapes that agree with
    # their weight counts. Layer 1 keeps the generic square descriptors the
    # fold tests use.
    interactions[0]["linear_up"] = _linear(
        [0.125, -0.5, 0.25, 0.75, -1.0, 0.5],
        [0.5],
        irreps_in="2x0e",
        irreps_out="3x0e",
        shape=[2, 3],
    )
    interactions[0]["skip_tp"] = _linear(
        [0.25, -0.5, 1.0, 0.75],
        [0.5],
        irreps_in="2x0e",
        irreps_out="2x0e+2x1o",
        shape=[2, 2],
    )
    interactions[0]["linear_res"] = _linear(
        [
            0.1 * (index + 1) * (value if value % 2 else -value)
            for index, value in enumerate(range(1, 25))
        ],
        [0.25],
        irreps_in="3x0e",
        irreps_out="8x0e+2x1o",
        shape=[3, 8],
    )
    # Layer 1 and both product linears are composed by M2.2, so they declare
    # the multi-level (l = 0, 1) irreps the composition reads. Layer 0 keeps
    # the generic descriptors its own per-element tables fold; its values are
    # unchanged.
    multi = "2x0e+2x1o"
    interactions[1].update(
        {
            "linear_up": _linear(
                [
                    0.25,
                    -0.5,
                    0.75,
                    1.0,
                    -1.25,
                    0.5,
                    0.375,
                    -0.75,
                    0.625,
                    1.5,
                    -0.25,
                    0.875,
                ],
                [0.5, -0.25],
                irreps_in=multi,
                irreps_out="3x0e+3x1o",
                shape=[2, 3],
            ),
            "linear_res": _linear(
                [
                    0.5,
                    -0.25,
                    0.75,
                    1.25,
                    -0.5,
                    0.375,
                    1.5,
                    -0.75,
                    0.625,
                    0.25,
                    -1.0,
                    0.875,
                ],
                [0.5, -0.25],
                irreps_in="3x0e+3x1o",
                irreps_out=multi,
                shape=[3, 2],
            ),
            "skip_tp": _linear(
                [0.5, -0.25, 0.75, 1.25, -0.5, 0.375, 1.5, -0.75],
                [0.5, -0.25],
                irreps_in=multi,
                irreps_out=multi,
                shape=[2, 2],
            ),
            "linear_1": _linear(
                [0.5, -0.25, 0.75, 1.25, -0.5, 0.375, 1.5, -0.75],
                [0.5, -0.25],
                irreps_in=multi,
                irreps_out=multi,
                shape=[2, 2],
            ),
            "linear_2": _linear(
                [0.5, -0.25, 0.75, 1.25, -0.5, 0.375, 1.5, -0.75],
                [0.5, -0.25],
                irreps_in=multi,
                irreps_out=multi,
                shape=[2, 2],
            ),
        }
    )
    for product in products:
        product["linear"] = _linear(
            [0.5, -0.25, 0.75, 1.25, -0.5, 0.375, 1.5, -0.75],
            [0.5, -1.5],
            irreps_in=multi,
            irreps_out=multi,
            shape=[2, 2],
        )
    return {
        "interactions": interactions,
        "products": products,
        "node_embedding": _linear(
            [0.5, -0.25, 1.5, 0.75],
            [1.0],
            irreps_in="2x0e",
            irreps_out="2x0e",
            shape=[2, 2],
        ),
        "readouts": [
            {
                "class": "LinearReadoutBlock",
                "linear": _linear(
                    [0.75, -1.25],
                    [1.0],
                    irreps_in="2x0e+2x1o",
                    irreps_out="1x0e",
                    shape=[2, 1],
                ),
            },
            {
                "class": "NonLinearReadoutBlock",
                "linear_1": _linear(
                    [0.5, -0.5, 1.0, 1.5],
                    [1.0],
                    irreps_in="2x0e+2x1o",
                    irreps_out="2x0e",
                    shape=[2, 2],
                ),
                "linear_2": _linear(
                    [0.25, 0.75],
                    [1.0],
                    irreps_in="2x0e",
                    irreps_out="1x0e",
                    shape=[2, 1],
                ),
                "activation": "silu",
                "activation_constants": [0.5],
            },
        ],
        "scale_shift": {
            "scale": {"shape": [], "values": [1.5]},
            "shift": {"shape": [], "values": [-0.25]},
        },
        "atomic_numbers": [1, 8],
        "model_atomic_numbers": [1, 8],
        "model_indices": [0, 1],
        "num_elements": 2,
    }


def _element_table_keys():
    return {"h0_up", "h0_skip", "h0_residual", "atomic_energy_shift"}


def _composed_table_keys():
    """M2.2's composed tables (covered by test_mh1_m22_composition.py)."""

    return {
        "H1_weights",
        "H1_bias",
        "H2_weights_for_M0",
        "H2_bias",
        "H2_weights_for_M1",
        "readout_1_weights_for_M0",
        "readout_2_weights_1",
        "readout_2_weights_2",
        "readout_2_scale_factor",
        "U",
        "V",
        "B",
        # Flat per-layer arenas for the C++ walk (composed renderer layout).
        "layer_0.readout",
        "layer_1.readout",
    }


def _array_key(layer, name):
    return f"h{layer}.{name}.weights"


def _numpy_reduced_oracle(model):
    result = {}
    for layer, interaction in enumerate(model["interactions"]):
        descriptors = [(name, interaction[name]) for name in _LINEAR_NAMES]
        descriptors.append(("product_linear", model["products"][layer]["linear"]))
        # The M2.4 fold: linear_1 (inside the divide) carries 1/alpha on top
        # of its path weights; the derived scalar is beta/alpha.
        inverse_alpha = 1.0 / np.float64(interaction["alpha"])
        for name, descriptor in descriptors:
            weights = np.asarray(descriptor["weight"]["values"], dtype=np.float64)
            folded = np.empty_like(weights)
            offset = 0
            for instruction in descriptor["instructions"]:
                count = int(np.prod(instruction["path_shape"], dtype=np.int64))
                folded[offset : offset + count] = weights[
                    offset : offset + count
                ] * np.float64(instruction["path_weight"])
                offset += count
            assert offset == weights.size
            if name == "linear_1":
                folded *= inverse_alpha
            result[_array_key(layer, name)] = folded
        result[f"h{layer}.density_scale"] = np.asarray(
            [np.float64(interaction["beta"]) / np.float64(interaction["alpha"])],
            dtype=np.float64,
        )
    return result


def _unreduced_oracle(model):
    result = {}
    for layer, interaction in enumerate(model["interactions"]):
        descriptors = [(name, interaction[name]) for name in _LINEAR_NAMES]
        descriptors.append(("product_linear", model["products"][layer]["linear"]))
        inverse_alpha = 1.0 / np.float64(interaction["alpha"])
        for name, descriptor in descriptors:
            raw = np.asarray(descriptor["weight"]["values"], dtype=np.float64)
            scales = np.concatenate(
                [
                    np.full(
                        int(np.prod(instruction["path_shape"], dtype=np.int64)),
                        instruction["path_weight"],
                        dtype=np.float64,
                    )
                    for instruction in descriptor["instructions"]
                ]
            )
            if name == "linear_1":
                scales = scales * inverse_alpha
            # This is deliberately the runtime algebra: W with a separate
            # path-weight diagonal (and, for linear_1, the fold's 1/alpha),
            # rather than the reducer's packed W'.
            result[_array_key(layer, name)] = raw * scales
        result[f"h{layer}.density_scale"] = np.asarray(
            [np.float64(interaction["beta"]) / np.float64(interaction["alpha"])],
            dtype=np.float64,
        )
    return result


def _assert_arrays_equal(left, right):
    assert left.keys() == right.keys()
    assert int(left["source_sha"]) == int(right["source_sha"])
    for key in left.keys() - {"source_sha"}:
        assert np.asarray(left[key]).dtype == np.float64
        np.testing.assert_array_equal(left[key], right[key])


def test_reducer_matches_numpy_fp64_and_unreduced_oracles():
    model = _reduction_model()
    reduced = native._mh1_reduce_model(json.dumps(model))
    expected = _numpy_reduced_oracle(model)
    unreduced = _unreduced_oracle(model)
    assert reduced.keys() == (
        expected.keys()
        | _element_table_keys()
        | _composed_table_keys()
        | {"source_sha"}
    )
    assert all(
        np.asarray(reduced[key]).dtype == np.float64 for key in _element_table_keys()
    )
    assert all(
        np.asarray(reduced[key]).dtype == np.float64 for key in _composed_table_keys()
    )
    for key, wanted in expected.items():
        actual = np.asarray(reduced[key])
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, wanted, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(actual, unreduced[key], rtol=1e-10, atol=0.0)


def _linear_fold_oracle(interaction, name, inverse_alpha=1.0):
    """One linear's FP64 reduced weights: path weight, then the fold."""

    raw = np.asarray(interaction[name]["weight"]["values"], dtype=np.float64)
    folded = np.empty_like(raw)
    offset = 0
    for instruction in interaction[name]["instructions"]:
        count = int(np.prod(instruction["path_shape"], dtype=np.int64))
        folded[offset : offset + count] = raw[offset : offset + count] * np.float64(
            instruction["path_weight"]
        )
        offset += count
    assert offset == raw.size
    return folded * np.float64(inverse_alpha)


def test_m24_linear_1_is_folded_by_inverse_alpha():
    """M2.4: the reduced linear_1 weights carry 1/alpha (FP64, 1e-12)."""

    model = _reduction_model()
    reduced = native._mh1_reduce_model(json.dumps(model))
    for layer, interaction in enumerate(model["interactions"]):
        alpha = float(interaction["alpha"])
        assert alpha != 1.0, "the fold must be observable"
        actual = np.asarray(reduced[f"h{layer}.linear_1.weights"])
        assert actual.dtype == np.float64
        np.testing.assert_allclose(
            actual,
            _linear_fold_oracle(interaction, "linear_1", 1.0 / alpha),
            rtol=0.0,
            atol=1e-12,
        )
        # Only linear_1 is inside the divide: the residual and skip weights
        # keep their unwarped path weight.
        for name in ("linear_res", "linear_up", "skip_tp", "linear_2"):
            np.testing.assert_allclose(
                np.asarray(reduced[f"h{layer}.{name}.weights"]),
                _linear_fold_oracle(interaction, name),
                rtol=0.0,
                atol=1e-12,
            )


def test_m24_density_scale_is_beta_over_alpha():
    """M2.4: each layer's derived scalar is beta/alpha (FP64, 1e-12)."""

    model = _reduction_model()
    reduced = native._mh1_reduce_model(json.dumps(model))
    for layer, interaction in enumerate(model["interactions"]):
        actual = np.asarray(reduced[f"h{layer}.density_scale"])
        assert actual.dtype == np.float64
        assert actual.shape == (1,)
        wanted = np.float64(interaction["beta"]) / np.float64(interaction["alpha"])
        assert wanted != np.float64(0.0)
        np.testing.assert_allclose(actual, [wanted], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "alpha",
    [0.0, -0.0, float("nan"), float("inf")],
    ids=["zero", "neg-zero", "nan", "inf"],
)
def test_m24_reducer_refuses_a_degenerate_alpha(alpha):
    """A zero or non-finite alpha cannot be folded: refuse it by name."""

    model = _reduction_model()
    model["interactions"][0]["alpha"] = alpha
    with pytest.raises(ValueError, match=r"interactions\[0\]\.alpha"):
        native._mh1_reduce_model(json.dumps(model))


def test_reducer_is_deterministic_in_process_and_fresh_subprocess(tmp_path):
    model = _reduction_model()
    text = json.dumps(model, separators=(",", ":"))
    first = native._mh1_reduce_model(text)
    second = native._mh1_reduce_model(text)
    _assert_arrays_equal(first, second)

    model_path = tmp_path / "reduction-model.json"
    model_path.write_text(text)
    script = """
import json, sys
from symmetrix import symmetrix as native
result = native._mh1_reduce_model(open(sys.argv[1]).read())
print(json.dumps({key: (int(value) if key == 'source_sha' else value.tolist())
                  for key, value in result.items()}, sort_keys=True))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(model_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    fresh = json.loads(completed.stdout)
    assert fresh["source_sha"] == int(first["source_sha"])
    for key, wanted in _numpy_reduced_oracle(model).items():
        np.testing.assert_array_equal(fresh[key], wanted)


@pytest.mark.parametrize(
    ("mutation", "offending_item"),
    [
        (
            lambda model: model["interactions"][0].pop("linear_1"),
            "interactions[0].linear_1",
        ),
        (
            lambda model: model["interactions"][1]["linear_2"]["weight"][
                "values"
            ].__setitem__(0, float("nan")),
            "interactions[1].linear_2.weight",
        ),
        (
            lambda model: model["products"][0]["linear"]["instructions"][0].__setitem__(
                "path_weight", [0.5]
            ),
            "products[0].linear.instructions[0].path_weight",
        ),
    ],
)
def test_reducer_refuses_named_model_defects(mutation, offending_item):
    model = _reduction_model()
    mutation(model)
    with pytest.raises(
        ValueError, match=offending_item.replace("[", r"\[").replace("]", r"\]")
    ):
        native._mh1_reduce_model(json.dumps(model))


@pytest.mark.parametrize(
    ("name", "linear", "offending_item"),
    [
        (
            "nonscalar residual path",
            _linear(
                list(np.linspace(0.125, 1.5, 48)),
                [0.25, -0.5],
                irreps_in="3x0e",
                irreps_out="8x0e+1x1o",
                shape=[3, 8],
            ),
            "interactions[0].linear_res",
        ),
        (
            "over-wide residual scalar block",
            _linear(
                list(np.linspace(0.125, 1.5, 27)),
                [0.25],
                irreps_in="3x0e",
                irreps_out="9x0e",
                shape=[3, 9],
            ),
            "interactions[0].linear_res",
        ),
        (
            "nonscalar leading skip block",
            _linear(
                [0.25, -0.5, 1.0, 0.75],
                [0.5],
                irreps_in="2x0e",
                irreps_out="2x1o",
                shape=[2, 2],
            ),
            "interactions[0].skip_tp",
        ),
        (
            "odd leading skip block",
            _linear(
                [0.25, -0.5, 1.0, 0.75],
                [0.5],
                irreps_in="2x0e",
                irreps_out="2x0o",
                shape=[2, 2],
            ),
            "interactions[0].skip_tp",
        ),
        (
            "over-wide leading skip block",
            _linear(
                [0.25, -0.5, 1.0, 0.75, -1.25, 0.375],
                [0.5],
                irreps_in="2x0e",
                irreps_out="3x0e",
                shape=[2, 3],
            ),
            "interactions[0].skip_tp",
        ),
    ],
)
def test_reducer_refuses_unsupported_h0_output_layouts(name, linear, offending_item):
    """Staged tables must not truncate a nonzero or over-wide output path."""

    model = _reduction_model()
    item = offending_item.rsplit(".", 1)[-1]
    model["interactions"][0][item] = linear
    if name == "nonscalar residual path":
        # _linear's square default cannot describe the second path; give each
        # declared output block its schema-consistent [input, output] shape.
        linear["instructions"][1]["i_in"] = 0
        linear["instructions"][1]["path_shape"] = [3, 1]
        linear["weight"] = {"shape": [27], "values": linear["weight"]["values"][:27]}
    with pytest.raises(ValueError, match=re.escape(offending_item)):
        native._mh1_reduce_model(json.dumps(model))


def test_reducer_admits_exact_zero_overwide_h0_rows():
    """Zero padding beyond the retained prefix carries no staged mathematics."""

    for name, linear in (
        (
            "linear_res",
            _linear(
                np.zeros(27), [0.25], irreps_in="3x0e", irreps_out="9x0e", shape=[3, 9]
            ),
        ),
        (
            "skip_tp",
            _linear(
                np.zeros(6), [0.5], irreps_in="2x0e", irreps_out="3x0e", shape=[2, 3]
            ),
        ),
    ):
        model = _reduction_model()
        model["interactions"][0][name] = linear
        reduced = native._mh1_reduce_model(json.dumps(model))
        key = "h0_residual" if name == "linear_res" else "h0_skip"
        np.testing.assert_array_equal(reduced[key], np.zeros_like(reduced[key]))


def test_reducer_refuses_malformed_json_with_model_name():
    with pytest.raises(ValueError, match="MH1 model"):
        native._mh1_reduce_model('{"interactions": [')


def test_negative_control_double_fold_fails_unreduced_oracle():
    model = _reduction_model()
    reduced = native._mh1_reduce_model(json.dumps(model))
    expected = _unreduced_oracle(model)
    key = "h0.linear_up.weights"
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            np.asarray(reduced[key]) * 0.5,
            expected[key],
            rtol=1e-10,
            atol=0.0,
        )


def _composed_layer_one_up_weights(model):
    """Layer-1 linear_up's pack weights: the composed H1 table (M2.2).

    The up interlude runs `H1_weights[L] = W_lin0[L] @ W_up1[L]` per up path
    (the products[0].linear block whose output block feeds that path), with
    both path weights folded, in the linear_up pack order. It replaces the
    raw linear_up block in place, so the unreduced evaluation oracle for this
    one slot is the two-linear chain, not the raw linear_up weights.
    """
    product = model["products"][0]["linear"]
    up = model["interactions"][1]["linear_up"]
    product_blocks = {}
    offset = 0
    for instruction in product["instructions"]:
        inputs, outputs = map(int, instruction["path_shape"])
        count = inputs * outputs
        product_blocks[int(instruction["i_out"])] = np.asarray(
            product["weight"]["values"], dtype=np.float64
        )[offset : offset + count].reshape(inputs, outputs) * np.float64(
            instruction["path_weight"]
        )
        offset += count
    composed = []
    raw = np.asarray(up["weight"]["values"], dtype=np.float64)
    offset = 0
    for instruction in up["instructions"]:
        inputs, outputs = map(int, instruction["path_shape"])
        count = inputs * outputs
        block = raw[offset : offset + count].reshape(inputs, outputs) * np.float64(
            instruction["path_weight"]
        )
        composed.append((product_blocks[int(instruction["i_in"])] @ block).reshape(-1))
        offset += count
    return np.concatenate(composed)


def test_folded_pack_matches_unreduced_linear_evaluation():
    from test_mh1 import _make_generalized_mh1

    _, model = _make_generalized_mh1((4, 2, 4, 2, []))
    preparation = Mh1WalkPreparation(model, precision="float64")
    rng = np.random.default_rng(20261127)
    for layer, interaction in enumerate(model["interactions"]):
        pack = node_program_pack(model, layer)
        parameters = preparation.layers[layer]["parameters"]
        descriptors = [(name, interaction[name]) for name in _LINEAR_NAMES]
        descriptors.append(("product_linear", model["products"][layer]["linear"]))
        for name, descriptor in descriptors:
            pack_name = (
                "product_linear" if name == "product_linear" else _PACK_NAMES[name]
            )
            entry = (
                pack["product_linear"]
                if pack_name == "product_linear"
                else pack["linears"][pack_name]
            )
            reduced_weights = parameters[
                entry["weight_offset"] : entry["weight_offset"] + entry["weight_count"]
            ]
            raw_weights = np.asarray(descriptor["weight"]["values"], dtype=np.float64)
            composed_up = layer == 1 and name == "linear_up"
            if composed_up:
                raw_weights = _composed_layer_one_up_weights(model)
            # linear_1 sits inside the divide, so its pack carries 1/alpha.
            fold = (
                np.float64(1.0 / float(interaction["alpha"]))
                if name == "linear_1"
                else np.float64(1.0)
            )
            offset = 0
            for instruction in descriptor["instructions"]:
                inputs, outputs = map(int, instruction["path_shape"])
                count = inputs * outputs
                values = rng.normal(size=(inputs, 5))
                # The composed up table already folds both path weights.
                path_weight = (
                    np.float64(1.0)
                    if composed_up
                    else np.float64(instruction["path_weight"])
                )
                unfolded = (
                    path_weight
                    * fold
                    * raw_weights[offset : offset + count].reshape(inputs, outputs)
                ).T @ values
                folded = (
                    reduced_weights[offset : offset + count].reshape(inputs, outputs).T
                    @ values
                )
                np.testing.assert_allclose(folded, unfolded, rtol=1e-10, atol=1e-12)
                offset += count
            assert offset == raw_weights.size
        for linear in (*pack["linears"].values(), pack["product_linear"]):
            assert all(path["path_weight"] == 1.0 for path in linear["instructions"])


def test_arena_and_stage_key_rebuild_on_model_swap_a_b_a():
    from test_mh1 import _make_generalized_mh1

    _, model_a = _make_generalized_mh1((4, 2, 4, 2, []))
    model_b = copy.deepcopy(model_a)
    model_b["interactions"][0]["linear_up"]["weight"]["values"][0] += 0.375
    model_b["interactions"][0]["linear_up"]["instructions"][0]["path_weight"] = 2.0

    def prepare(model):
        preparation = Mh1WalkPreparation(model, precision="float64")
        source = render_mh1_pipeline_stage(
            model,
            "h0_forward",
            variant="baseline",
            artifact_id="h0_forward:baseline",
            target="host",
        )
        return (
            preparation,
            native._stage_source_identity(source)["stage_key"],
            int(preparation.reduced_arrays["source_sha"]),
        )

    prep_a, key_a, source_a = prepare(model_a)
    prep_b, key_b, source_b = prepare(model_b)
    prep_a_again, key_a_again, source_a_again = prepare(model_a)
    arena_a = prep_a.layers[0]["parameters"].copy()
    arena_b = prep_b.layers[0]["parameters"].copy()
    arena_a_again = prep_a_again.layers[0]["parameters"].copy()
    assert not np.array_equal(arena_a, arena_b)
    np.testing.assert_array_equal(arena_a_again, arena_a)
    assert key_a_again == key_a
    assert key_b == key_a
    assert source_b != source_a
    assert source_a_again == source_a
