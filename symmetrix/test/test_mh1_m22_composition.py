"""M2.2 composed reduction tables against an independent FP64 NumPy oracle.

The reducer folds the product linears into the consumers of the product
output (upstream ``extract_mace_nonlinear.py``)::

    H1_weights[L]            = W_lin0[L] @ W_up1[L]
    H1_bias[T]               = sc0[T] @ W_up1[0]
    H2_weights_for_M0        = W_lin0[0] @ W_skip1        (species-invariant)
    H2_bias[T]               = sc0[T] @ W_skip1
    H2_weights_for_M1        = W_lin1[0]
    readout_1_weights_for_M0 = scale * (W_lin0[0] @ readout_1)[:, 0]
    readout_2_weights_1      = block(readouts[1].linear_1, 0, 0)^T
    readout_2_weights_2      = scale * block(readouts[1].linear_2, 0, 0)
    readout_2_scale_factor   = c                        (SiLU constant)
    U                        = readout_2_weights_1 @ H2_weights_for_M0^T
    V                        = readout_2_weights_1 @ H2_weights_for_M1^T
    B[T]                     = readout_2_weights_1 @ H2_bias[T]

Every serialized block is a row-major ``[input][output]`` mul-ir matrix, so
the composed matrices act directly on the pre-product-linear features.  This
file evaluates the same formulas in NumPy from the model JSON alone: it never
reads the reducer's own output to build its expectation.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from symmetrix import symmetrix as native


TEST_DIRECTORY = Path(__file__).resolve().parent
if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))


COMPOSED_KEYS = (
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
)


# ---------------------------------------------------------------------------
# Independent mul-ir evaluation.
# ---------------------------------------------------------------------------


def _irreps(signature):
    """``[(multiplicity, l, components, offset)]`` for a compact signature."""

    blocks = []
    offset = 0
    for part in signature.replace(" ", "").split("+"):
        multiplicity, irrep = part.split("x")
        l = int(irrep[0])
        components = 2 * l + 1
        blocks.append(
            {
                "multiplicity": int(multiplicity),
                "l": l,
                "components": components,
                "offset": offset,
            }
        )
        offset += int(multiplicity) * components
    return blocks


def _dimension(blocks):
    return blocks[-1]["offset"] + blocks[-1]["multiplicity"] * blocks[-1]["components"]


def _folded(linear):
    values = np.asarray(linear["weight"]["values"], dtype=np.float64)
    folded = values.copy()
    offset = 0
    for instruction in linear["instructions"]:
        count = int(np.prod(instruction["path_shape"], dtype=np.int64))
        folded[offset : offset + count] *= np.float64(instruction["path_weight"])
        offset += count
    assert offset == values.size
    return folded


def _paths(linear):
    """``(i_in, i_out, [input][output] folded block)`` in serialization order."""

    inputs = _irreps(linear["irreps_in"])
    outputs = _irreps(linear["irreps_out"])
    folded = _folded(linear)
    entries = []
    offset = 0
    for instruction in linear["instructions"]:
        i_in, i_out = int(instruction["i_in"]), int(instruction["i_out"])
        rows = inputs[i_in]["multiplicity"]
        columns = outputs[i_out]["multiplicity"]
        assert list(instruction["path_shape"]) == [rows, columns]
        count = rows * columns
        entries.append(
            (i_in, i_out, folded[offset : offset + count].reshape(rows, columns))
        )
        offset += count
    assert offset == folded.size
    return entries


def _block(linear, i_in, i_out):
    matches = [matrix for a, b, matrix in _paths(linear) if a == i_in and b == i_out]
    assert len(matches) == 1, (i_in, i_out, len(matches))
    return matches[0]


def _apply(linear, vector):
    inputs = _irreps(linear["irreps_in"])
    outputs = _irreps(linear["irreps_out"])
    result = np.zeros(_dimension(outputs), dtype=np.float64)
    for i_in, i_out, matrix in _paths(linear):
        in_block, out_block = inputs[i_in], outputs[i_out]
        assert in_block["l"] == out_block["l"]
        for component in range(in_block["components"]):
            source = vector[
                in_block["offset"] + component * in_block["multiplicity"] : in_block[
                    "offset"
                ]
                + (component + 1) * in_block["multiplicity"]
            ]
            target = slice(
                out_block["offset"] + component * out_block["multiplicity"],
                out_block["offset"] + (component + 1) * out_block["multiplicity"],
            )
            result[target] += source @ matrix
    return result


def _sc0_rows(model, channels):
    """M2.1's ``sc0``: the layer-0 skip of each exported one-hot species."""

    embedding = model["node_embedding"]
    skip = model["interactions"][0]["skip_tp"]
    rows = []
    for element in range(len(model["model_indices"])):
        attributes = np.zeros(
            _dimension(_irreps(embedding["irreps_in"])), dtype=np.float64
        )
        attributes[element] = 1.0
        rows.append(_apply(skip, _apply(embedding, attributes))[:channels])
    return np.stack(rows)


def _oracle(model):
    """The composed tables, evaluated from the module graph in FP64."""

    scale = np.float64(model["scale_shift"]["scale"]["values"][0])
    channels = _irreps(model["node_embedding"]["irreps_out"])[0]["multiplicity"]
    sc0 = _sc0_rows(model, channels)

    w_lin0 = model["products"][0]["linear"]
    w_up1 = model["interactions"][1]["linear_up"]
    w_skip1 = model["interactions"][1]["skip_tp"]

    # H1_weights: one composed block per layer-1 linear_up path, in the
    # linear_up pack order, so the result is a drop-in for that slot.
    h1_weights = []
    for i_in, _, up_block in _paths(w_up1):
        matches = [matrix for _, b, matrix in _paths(w_lin0) if b == i_in]
        assert len(matches) == 1
        h1_weights.append(matches[0] @ up_block)
    h1_bias = sc0 @ _block(w_up1, 0, 0)

    lin0_scalar = _block(w_lin0, 0, 0)
    skip_scalar = _block(w_skip1, 0, 0)
    h2_weights_for_m0 = lin0_scalar @ skip_scalar
    h2_bias = sc0 @ skip_scalar
    h2_weights_for_m1 = _block(model["products"][1]["linear"], 0, 0)

    readout_1 = _block(model["readouts"][0]["linear"], 0, 0)[:, 0]
    readout_1_weights_for_m0 = scale * (lin0_scalar @ readout_1)

    readout_2_w_1 = _block(model["readouts"][1]["linear_1"], 0, 0).T
    readout_2_w_2 = scale * _block(model["readouts"][1]["linear_2"], 0, 0)[:, 0]
    constant = np.float64(model["readouts"][1]["activation_constants"][0])

    return {
        "H1_weights": np.concatenate([block.reshape(-1) for block in h1_weights]),
        "H1_bias": h1_bias.reshape(-1),
        "H2_weights_for_M0": h2_weights_for_m0.reshape(-1),
        "H2_bias": h2_bias.reshape(-1),
        "H2_weights_for_M1": h2_weights_for_m1.reshape(-1),
        "readout_1_weights_for_M0": readout_1_weights_for_m0,
        "readout_2_weights_1": readout_2_w_1.reshape(-1),
        "readout_2_weights_2": readout_2_w_2,
        "readout_2_scale_factor": np.asarray([constant], dtype=np.float64),
        # Serialized linears act as ``out = in @ W``. The readout therefore
        # sees ``z = M0 @ H2_M0 @ W1 + M1 @ H2_M1 @ W1 + bias @ W1``;
        # transposing the serialized H2 factors is required when the composed
        # table is stored in the foundation's ``[hidden][channel]`` order.
        "U": (readout_2_w_1 @ h2_weights_for_m0.T).reshape(-1),
        "V": (readout_2_w_1 @ h2_weights_for_m1.T).reshape(-1),
        "B": (h2_bias @ readout_2_w_1.T).reshape(-1),
    }


# ---------------------------------------------------------------------------
# A multi-level synthetic model (l = 0, 1) with distinct block widths.
# ---------------------------------------------------------------------------


def _bias(dimension):
    return {"shape": [dimension], "values": [0.0] * dimension}


def _written_output_mask(irreps_out, blocks):
    """The extractor's mask spelling: 1 on every output block a path writes.

    e3nn serializes a zero for each output element no instruction covers; that
    zero is structural (the block finalises to zero with a zero bias) and the
    real extractor emits it on e.g. the layer-0 ``skip_tp``/``linear_res``.
    """

    outputs = _irreps(irreps_out)
    mask = [0.0] * _dimension(outputs)
    for _, i_out, _ in blocks:
        block = outputs[i_out]
        for component in range(block["components"]):
            base = block["offset"] + component * block["multiplicity"]
            for target in range(block["multiplicity"]):
                mask[base + target] = 1.0
    return {"shape": [len(mask)], "values": mask}


def _linear(irreps_in, irreps_out, blocks, seed):
    inputs = _irreps(irreps_in)
    outputs = _irreps(irreps_out)
    rng = np.random.default_rng(seed)
    instructions = []
    values = []
    for i_in, i_out, path_weight in blocks:
        rows = inputs[i_in]["multiplicity"]
        columns = outputs[i_out]["multiplicity"]
        instructions.append(
            {
                "i_in": i_in,
                "i_out": i_out,
                "path_weight": path_weight,
                "path_shape": [rows, columns],
            }
        )
        values.extend((0.5 * rng.normal(size=(rows, columns))).reshape(-1).tolist())
    return {
        "irreps_in": irreps_in,
        "irreps_out": irreps_out,
        "instructions": instructions,
        "weight": {"shape": [len(values)], "values": values},
        "bias": _bias(_dimension(outputs)),
        "output_mask": _written_output_mask(irreps_out, blocks),
    }


def _composition_model(*, scale=1.5, shift=-0.25, constant=0.625):
    channels, up, hidden = 3, 4, 2
    scalar = f"{channels}x0e"
    hidden_irreps = f"{channels}x0e+{channels}x1o"
    up_irreps = f"{up}x0e+{up}x1o"
    levels = ((0, 0, 0.5), (1, 1, -0.25))

    interactions = []
    products = []
    for layer in range(2):
        if layer == 0:
            interaction = {
                "alpha": 2.0,
                "beta": 0.5,
                "linear_up": _linear(scalar, up_irreps, [(0, 0, 0.5)], 100),
                "linear_res": _linear(
                    up_irreps, f"{4 * channels}x0e", [(0, 0, 0.5)], 101
                ),
                "skip_tp": _linear(scalar, hidden_irreps, [(0, 0, 0.5)], 102),
                "linear_1": _linear(hidden_irreps, hidden_irreps, levels, 103),
                "linear_2": _linear(hidden_irreps, hidden_irreps, levels, 104),
            }
        else:
            interaction = {
                "alpha": 2.5,
                "beta": 0.75,
                "linear_up": _linear(hidden_irreps, up_irreps, levels, 110),
                "linear_res": _linear(up_irreps, hidden_irreps, levels, 111),
                "skip_tp": _linear(hidden_irreps, hidden_irreps, levels, 112),
                "linear_1": _linear(hidden_irreps, hidden_irreps, levels, 113),
                "linear_2": _linear(hidden_irreps, hidden_irreps, levels, 114),
            }
        interactions.append(interaction)
        products.append(
            {"linear": _linear(hidden_irreps, hidden_irreps, levels, 120 + layer)}
        )
    return {
        "interactions": interactions,
        "products": products,
        "node_embedding": _linear(scalar, scalar, [(0, 0, 1.0)], 130),
        "readouts": [
            {
                "class": "LinearReadoutBlock",
                "linear": _linear(hidden_irreps, "1x0e", [(0, 0, 0.5)], 140),
            },
            {
                "class": "NonLinearReadoutBlock",
                "linear_1": _linear(hidden_irreps, f"{hidden}x0e", [(0, 0, 0.5)], 141),
                "linear_2": _linear(f"{hidden}x0e", "1x0e", [(0, 0, 0.75)], 142),
                "activation": "silu",
                "activation_constants": [constant],
            },
        ],
        "scale_shift": {
            "scale": {"shape": [], "values": [scale]},
            "shift": {"shape": [], "values": [shift]},
        },
        "atomic_numbers": [1, 8, 11],
        "model_atomic_numbers": [1, 8, 11],
        "model_indices": [0, 1, 2],
        "num_elements": 3,
    }


def _reduce(model):
    return native._mh1_reduce_model(json.dumps(model, separators=(",", ":")))


def _generalized_model():
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1((4, 2, 4, 2, []))
    return copy.deepcopy(data)


# ---------------------------------------------------------------------------
# Tables vs the independent oracle.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_factory", [_composition_model, _generalized_model], ids=["synthetic", "mace"]
)
def test_composed_tables_match_the_numpy_fp64_oracle(model_factory):
    model = model_factory()
    reduced = _reduce(model)
    expected = _oracle(model)
    assert set(expected) <= set(reduced)
    for key, wanted in expected.items():
        actual = np.asarray(reduced[key])
        assert actual.dtype == np.float64, key
        np.testing.assert_allclose(
            actual.reshape(-1), wanted.reshape(-1), rtol=1e-12, atol=1e-12
        )


def test_composed_tables_carry_the_declared_shapes():
    model = _composition_model()
    reduced = _reduce(model)
    channels = 3
    up = 4
    hidden = 2
    species = len(model["model_indices"])

    assert np.asarray(reduced["H1_weights"]).size == 2 * channels * up
    assert np.asarray(reduced["H1_bias"]).size == species * up
    # One species-invariant composition, not a [T] slab of copies.
    assert np.asarray(reduced["H2_weights_for_M0"]).size == channels * channels
    assert np.asarray(reduced["H2_bias"]).size == species * channels
    assert np.asarray(reduced["H2_weights_for_M1"]).size == channels * channels
    assert np.asarray(reduced["readout_1_weights_for_M0"]).size == channels
    assert np.asarray(reduced["readout_2_weights_1"]).size == hidden * channels
    assert np.asarray(reduced["readout_2_weights_2"]).size == hidden
    assert np.asarray(reduced["readout_2_scale_factor"]).size == 1
    # U/V are emitted once each; B is the only per-species composed table.
    assert np.asarray(reduced["U"]).size == hidden * channels
    assert np.asarray(reduced["V"]).size == hidden * channels
    assert np.asarray(reduced["B"]).size == species * hidden


@pytest.mark.parametrize(
    "model_factory", [_composition_model, _generalized_model], ids=["synthetic", "mace"]
)
def test_flat_readout_arena_matches_the_composed_renderer_layout(model_factory):
    """The flat per-layer arenas the C++ walk consumes are the composed pack.

    Layer 0 is exactly ``q`` ``[CN]``; layer 1 is ``U^T`` ``[CN][H]``, then
    ``V^T`` ``[CN][H]``, ``B`` ``[T][H]``, ``w2`` ``[H]`` and the bare SiLU
    constant ``c`` ``[1]``. The expectation is rebuilt from the independent
    NumPy oracle, never from the reducer's own flat output, so a raw linear
    pack (weights + bias) or an untransposed U/V cannot pass.
    """

    model = model_factory()
    reduced = _reduce(model)
    oracle = _oracle(model)
    channels = oracle["readout_1_weights_for_M0"].size
    hidden = oracle["readout_2_weights_2"].size
    species = len(model["model_indices"])

    layer0 = np.asarray(reduced["layer_0.readout"])
    assert layer0.dtype == np.float64
    assert layer0.shape == (channels,)
    np.testing.assert_allclose(
        layer0, oracle["readout_1_weights_for_M0"], rtol=1e-12, atol=1e-12
    )

    def transposed(key):
        return oracle[key].reshape(hidden, channels).T.reshape(-1)

    expected = np.concatenate(
        (
            transposed("U"),
            transposed("V"),
            oracle["B"],
            oracle["readout_2_weights_2"],
            oracle["readout_2_scale_factor"],
        )
    )
    assert expected.size == 2 * channels * hidden + species * hidden + hidden + 1
    layer1 = np.asarray(reduced["layer_1.readout"])
    assert layer1.dtype == np.float64
    assert layer1.shape == expected.shape
    np.testing.assert_allclose(layer1, expected, rtol=1e-12, atol=1e-12)
    # The raw nonlinear pack (linear_1 then linear_2, biases included) is a
    # different length: the composed arena must not silently be that pack.
    raw = (
        _folded(model["readouts"][1]["linear_1"]).size
        + _folded(model["readouts"][1]["linear_2"]).size
    )
    assert layer1.size != raw


def test_readout_2_weights_1_is_the_transposed_block():
    model = _composition_model()
    reduced = _reduce(model)
    hidden = 2
    channels = 3
    block = _block(model["readouts"][1]["linear_1"], 0, 0)
    assert block.shape == (channels, hidden)
    actual = np.asarray(reduced["readout_2_weights_1"]).reshape(hidden, channels)
    np.testing.assert_allclose(actual, block.T, rtol=0.0, atol=1e-15)


def test_U_V_B_are_the_composition_of_the_emitted_factors():
    """The emitted factors compose exactly once into the emitted tables."""

    model = _composition_model()
    reduced = _reduce(model)
    hidden = 2
    channels = 3
    species = len(model["model_indices"])
    w_1 = np.asarray(reduced["readout_2_weights_1"]).reshape(hidden, channels)
    h2_m0 = np.asarray(reduced["H2_weights_for_M0"]).reshape(channels, channels)
    h2_m1 = np.asarray(reduced["H2_weights_for_M1"]).reshape(channels, channels)
    h2_bias = np.asarray(reduced["H2_bias"]).reshape(species, channels)
    np.testing.assert_allclose(
        np.asarray(reduced["U"]).reshape(hidden, channels),
        w_1 @ h2_m0.T,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(reduced["V"]).reshape(hidden, channels),
        w_1 @ h2_m1.T,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(reduced["B"]).reshape(species, hidden),
        h2_bias @ w_1.T,
        rtol=1e-12,
        atol=1e-12,
    )


def test_composed_readout_matches_the_original_two_readout_fp64_chain():
    """q/U/V/B/w2/c reproduce the raw readouts on identical M0/M1 inputs.

    This is deliberately not a composition of the reducer's emitted factors:
    the original chain applies the serialized product/skip/readout blocks in
    sequence (``out = in @ W``), including the per-species skip bias. The
    composed hidden pre-activation, scaled node energy, and both readout
    adjoint seeds must match that chain. In particular, U and V need the
    transpose of the serialized H2 factors: ``R1 @ H2`` is a different matrix
    from the original chain's ``(H2 @ W1)^T`` whenever H2 is non-symmetric.
    """

    model = _composition_model()
    reduced = _reduce(model)
    channels, hidden = 3, 2
    species_count = len(model["model_indices"])
    scale = np.float64(model["scale_shift"]["scale"]["values"][0])
    constant = np.float64(model["readouts"][1]["activation_constants"][0])

    lin0 = _block(model["products"][0]["linear"], 0, 0)
    skip = _block(model["interactions"][1]["skip_tp"], 0, 0)
    product1 = _block(model["products"][1]["linear"], 0, 0)
    readout0 = _block(model["readouts"][0]["linear"], 0, 0)
    readout1 = _block(model["readouts"][1]["linear_1"], 0, 0)
    readout2 = _block(model["readouts"][1]["linear_2"], 0, 0)
    sc0 = _sc0_rows(model, channels)
    h2_bias = sc0 @ skip

    q = np.asarray(reduced["readout_1_weights_for_M0"])
    u = np.asarray(reduced["U"]).reshape(hidden, channels)
    v = np.asarray(reduced["V"]).reshape(hidden, channels)
    b = np.asarray(reduced["B"]).reshape(species_count, hidden)
    w2 = np.asarray(reduced["readout_2_weights_2"])
    assert np.asarray(reduced["readout_2_scale_factor"]).item() == constant

    rng = np.random.default_rng(20261128)
    for node in range(6):
        species = node % species_count
        m0 = rng.normal(size=channels)
        m1 = rng.normal(size=channels)

        # Original FP64 chain, with no composed table involved.
        layer0_output = m0 @ lin0
        h2 = layer0_output @ skip + m1 @ product1 + h2_bias[species]
        z_original = h2 @ readout1
        energy_original = scale * float(layer0_output @ readout0[:, 0])
        energy_original += scale * float(
            np.sum(constant * z_original / (1.0 + np.exp(-z_original)) * readout2[:, 0])
        )

        z_composed = u @ m0 + v @ m1 + b[species]
        energy_composed = float(q @ m0) + float(
            np.sum(w2 * constant * z_composed / (1.0 + np.exp(-z_composed)))
        )
        np.testing.assert_allclose(z_composed, z_original, rtol=1e-12, atol=1e-12)
        assert energy_composed == pytest.approx(energy_original, abs=1e-12)

        # Reverse seed against the same original chain (the composed q/w2
        # already carry scale, so there is no second seed scale).
        sigmoid = 1.0 / (1.0 + np.exp(-z_original))
        gz = (
            scale
            * readout2[:, 0]
            * constant
            * sigmoid
            * (1.0 + z_original * (1.0 - sigmoid))
        )
        m0_adjoint_original = q + (lin0 @ skip @ readout1) @ gz
        m1_adjoint_original = (product1 @ readout1) @ gz
        np.testing.assert_allclose(
            q + u.T @ gz, m0_adjoint_original, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            v.T @ gz, m1_adjoint_original, rtol=1e-12, atol=1e-12
        )


def test_scale_is_carried_once_by_the_two_scaled_tables():
    model = _composition_model()
    reduced = _reduce(model)
    rescaled = copy.deepcopy(model)
    rescaled["scale_shift"]["scale"]["values"] = [2.5]
    other = _reduce(rescaled)
    scale = np.float64(model["scale_shift"]["scale"]["values"][0])
    ratio = np.float64(2.5) / scale
    assert ratio != 1.0

    # The two scale-carrying tables move with the model scale.
    for key in ("readout_1_weights_for_M0", "readout_2_weights_2"):
        np.testing.assert_allclose(
            np.asarray(other[key]),
            ratio * np.asarray(reduced[key]),
            rtol=1e-12,
            atol=1e-12,
        )
        assert np.any(np.asarray(reduced[key]) != 0.0)
    # ... and are exactly the scaled upstream products, never scaled twice.
    lin0_scalar = _block(model["products"][0]["linear"], 0, 0)
    readout_1 = _block(model["readouts"][0]["linear"], 0, 0)[:, 0]
    np.testing.assert_allclose(
        np.asarray(reduced["readout_1_weights_for_M0"]),
        scale * (lin0_scalar @ readout_1),
        rtol=1e-14,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(reduced["readout_2_weights_2"]),
        scale * _block(model["readouts"][1]["linear_2"], 0, 0)[:, 0],
        rtol=1e-14,
        atol=0.0,
    )
    # The composition itself is scale-free: only the readout-2 tail scales.
    for key in (
        "H1_weights",
        "H1_bias",
        "H2_weights_for_M0",
        "H2_bias",
        "H2_weights_for_M1",
        "readout_2_weights_1",
        "U",
        "V",
        "B",
    ):
        np.testing.assert_array_equal(np.asarray(other[key]), np.asarray(reduced[key]))
    assert np.asarray(reduced["readout_2_scale_factor"]).tolist() == [
        model["readouts"][1]["activation_constants"][0]
    ]


def test_bias_rows_follow_the_exported_species_order():
    model = _composition_model()
    base = _reduce(model)
    reordered = copy.deepcopy(model)
    reordered["model_indices"] = list(reversed(model["model_indices"]))
    reordered["atomic_numbers"] = list(reversed(model["atomic_numbers"]))
    moved = _reduce(reordered)

    species = len(model["model_indices"])
    up = 4
    channels = 3
    hidden = 2
    for key, width in (
        ("H1_bias", up),
        ("H2_bias", channels),
        ("B", hidden),
    ):
        rows = np.asarray(base[key]).reshape(species, width)
        moved_rows = np.asarray(moved[key]).reshape(species, width)
        np.testing.assert_array_equal(moved_rows, rows[::-1])
        # The reversed model must move real rows, not a constant table.
        assert not np.array_equal(rows[0], rows[-1])
    for key in ("H2_weights_for_M0", "H2_weights_for_M1", "U", "V"):
        np.testing.assert_array_equal(np.asarray(moved[key]), np.asarray(base[key]))


def test_sc0_rows_match_the_m21_skip_table():
    """The composed biases consume the same ``sc0`` M2.1 emits."""

    model = _composition_model()
    reduced = _reduce(model)
    channels = 3
    skip = np.asarray(reduced["h0_skip"]).reshape(len(model["model_indices"]), channels)
    np.testing.assert_allclose(skip, _sc0_rows(model, channels), rtol=1e-12, atol=1e-15)


def test_composed_tables_are_deterministic_in_a_fresh_process(tmp_path):
    model = _composition_model()
    text = json.dumps(model, separators=(",", ":"))
    first = _reduce(model)
    second = _reduce(model)
    for key in COMPOSED_KEYS:
        np.testing.assert_array_equal(np.asarray(first[key]), np.asarray(second[key]))

    model_path = tmp_path / "composition-model.json"
    model_path.write_text(text)
    script = """
import json, sys
from symmetrix import symmetrix as native
result = native._mh1_reduce_model(open(sys.argv[1]).read())
print(json.dumps({key: value.tolist() for key, value in result.items() if key != "source_sha"}, sort_keys=True))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(model_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    fresh = json.loads(completed.stdout)
    for key in COMPOSED_KEYS:
        np.testing.assert_array_equal(fresh[key], np.asarray(first[key]))


# ---------------------------------------------------------------------------
# Refusals name the offending item.
# ---------------------------------------------------------------------------


def _reject(model, item):
    with pytest.raises(ValueError, match=item.replace("[", r"\[").replace("]", r"\]")):
        _reduce(model)


@pytest.mark.parametrize(
    ("path", "offending_item"),
    [
        (("interactions", 0, "linear_1"), "interactions[0].linear_1.bias"),
        (("interactions", 1, "linear_up"), "interactions[1].linear_up.bias"),
        (("interactions", 1, "linear_res"), "interactions[1].linear_res.bias"),
        (("interactions", 1, "skip_tp"), "interactions[1].skip_tp.bias"),
        (("interactions", 1, "linear_2"), "interactions[1].linear_2.bias"),
        (("products", 0, "linear"), "products[0].linear.bias"),
        (("products", 1, "linear"), "products[1].linear.bias"),
        (("readouts", 1, "linear_1"), "readouts[1].linear_1.bias"),
        # `readouts[1].linear_2` is not in this list: its output is one even
        # scalar whose bias folds into the per-species atomic-energy shift, so
        # the reducer carries it instead of refusing it (see the bias-class
        # admission below).
    ],
)
def test_refuses_every_uncarried_nonzero_bias_by_item_name(path, offending_item):
    model = _composition_model()
    descriptor = model
    for step in path:
        descriptor = descriptor[step]
    descriptor["bias"]["values"][-1] = 0.375
    _reject(model, offending_item)


def test_accepts_the_bias_readout_variant_and_sizes_its_mid_arena():
    """`NonLinearBiasReadoutBlock` is carried with `Wmid`/`bmid` in the arena.

    The bias class activates twice (`silu(linear_1)`, then `silu(linear_mid)`)
    and the arena stays one contiguous block: `U`, `V`, `B`, then the square
    mid weight `[H×H]` (folded, `[input][output]`), its bias `[H]`, `w2` `[H]`
    and the activation constant.
    A count without that block is the size the whole-module route never packs,
    so the walk would read `w2` out of `Wmid`.
    """

    model = _composition_model()
    readout = model["readouts"][1]
    readout["class"] = "NonLinearBiasReadoutBlock"
    readout["linear_mid"] = _linear("2x0e", "2x0e", [(0, 0, 0.25)], 150)

    reduced = _reduce(model)
    arena = np.asarray(reduced["layer_1.readout"], dtype=np.float64)
    channels, hidden, types = 3, 2, len(model["atomic_numbers"])
    assert (
        arena.size
        == 2 * channels * hidden
        + types * hidden
        + hidden * hidden
        + hidden
        + hidden
        + 1
    )
    after_b = 2 * channels * hidden + types * hidden
    mid = readout["linear_mid"]
    folded = _folded(mid).reshape(hidden, hidden)
    # The arena carries the folded `[input][output]` matrix, the same order and
    # the same `path_weight` fold every other serialized linear gets; the raw
    # e3nn pack would rescale the whole mid product and transpose its product.
    assert not np.allclose(folded, folded.T)
    np.testing.assert_allclose(
        arena[after_b : after_b + hidden * hidden],
        folded.reshape(-1),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        arena[after_b + hidden * hidden : after_b + hidden * hidden + hidden],
        np.asarray(mid["bias"]["values"], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_refuses_a_middle_readout_linear_by_item_name():
    model = _composition_model()
    readout = model["readouts"][1]
    readout["linear_mid"] = copy.deepcopy(readout["linear_2"])
    _reject(model, "readouts[1].linear_mid")


def test_refuses_a_non_silu_composed_readout_by_item_name():
    model = _composition_model()
    model["readouts"][1]["activation"] = "tanh"
    _reject(model, "readouts[1].activation")


def test_refuses_a_missing_composed_activation_constant_by_item_name():
    model = _composition_model()
    model["readouts"][1].pop("activation_constants")
    _reject(model, "readouts[1].activation_constants")


def test_refuses_a_missing_layer_one_readout_by_item_name():
    model = _composition_model()
    model["readouts"] = model["readouts"][:1]
    _reject(model, "readouts")


def test_refuses_a_mismatched_skip_width_by_item_name():
    model = _composition_model()
    model["interactions"][1]["skip_tp"] = _linear(
        "4x0e+3x1o", "3x0e+3x1o", [(0, 0, 0.5), (1, 1, -0.25)], 500
    )
    _reject(model, "interactions[1].skip_tp.irreps_in")


def test_refuses_a_mismatched_product_width_by_item_name():
    model = _composition_model()
    model["products"][1]["linear"] = _linear(
        "4x0e+3x1o", "3x0e+3x1o", [(0, 0, 0.5), (1, 1, -0.25)], 501
    )
    _reject(model, "products[1].linear.irreps_in")


def test_refuses_an_up_path_without_a_matching_product_output_by_item_name():
    model = _composition_model()
    model["interactions"][1]["linear_up"] = _linear(
        "4x0e+3x1o", "4x0e+4x1o", [(0, 0, 0.5), (1, 1, -0.25)], 502
    )
    _reject(model, "interactions[1].linear_up.instructions[0]")


def test_refuses_a_malformed_composed_path_shape_by_item_name():
    model = _composition_model()
    linear = model["interactions"][1]["linear_up"]
    linear["instructions"][0]["path_shape"] = [3, 5]
    # Keep the folded weight arity consistent so the refusal is the irrep
    # check, not the fold's own length check.
    linear["weight"]["values"] = linear["weight"]["values"] + [0.125, -0.25, 0.75]
    linear["weight"]["shape"] = [len(linear["weight"]["values"])]
    _reject(model, "interactions[1].linear_up.instructions[0].path_shape")


def _linear_descriptors(model):
    """Every serialized linear descriptor of the synthetic model, by item."""

    descriptors = [("node_embedding", model["node_embedding"])]
    for layer, interaction in enumerate(model["interactions"]):
        for name in ("linear_up", "linear_res", "skip_tp", "linear_1", "linear_2"):
            descriptors.append((f"interactions[{layer}].{name}", interaction[name]))
    for layer, product in enumerate(model["products"]):
        descriptors.append((f"products[{layer}].linear", product["linear"]))
    for name in ("linear", "linear_1", "linear_2"):
        for layer, readout in enumerate(model["readouts"]):
            if readout.get(name) is not None:
                descriptors.append((f"readouts[{layer}].{name}", readout[name]))
    return descriptors


@pytest.mark.parametrize(
    "item",
    [
        # Layer-0 table linears (M2.1) and every composed operand (M2.2) is
        # loaded through the reduction's linear parser, so one gate covers
        # them all.
        "interactions[0].linear_up",
        "interactions[0].skip_tp",
        "interactions[0].linear_res",
        "interactions[1].linear_up",
        "interactions[1].skip_tp",
        "products[0].linear",
        "products[1].linear",
        "readouts[0].linear",
        "readouts[1].linear_1",
        "readouts[1].linear_2",
    ],
)
@pytest.mark.parametrize(
    "masked", [0.0, 0.5, False], ids=["zero", "fractional", "boolean-false"]
)
def test_refuses_a_non_unit_output_mask_on_a_written_output(item, masked):
    """A mask on an output the weights write would rescale the table."""

    model = _composition_model()
    descriptor = dict(_linear_descriptors(model))[item]
    # Index 0 lies in an output block the serialized instructions write.
    descriptor["output_mask"]["values"][0] = masked
    _reject(model, f"{item}.output_mask")


def test_admits_a_mask_on_a_folded_only_linear():
    """Layer-1 linear_1/linear_2/linear_res stay packed weights.

    The node-program pack carries their ``output_mask`` segment, so the
    reduction must keep admitting them; only tables-folded linears lose the
    mask channel.
    """

    model = _composition_model()
    for item in (
        "interactions[1].linear_res",
        "interactions[1].linear_1",
        "interactions[1].linear_2",
    ):
        descriptor = dict(_linear_descriptors(model))[item]
        descriptor["output_mask"]["values"][0] = 0.0
    reduced = _reduce(model)
    baseline = _reduce(_composition_model())
    for key in COMPOSED_KEYS:
        np.testing.assert_array_equal(
            np.asarray(reduced[key]), np.asarray(baseline[key])
        )


def test_refuses_a_mismatched_output_mask_arity_by_item_name():
    model = _composition_model()
    mask = model["products"][0]["linear"]["output_mask"]
    mask["values"].pop()
    mask["shape"] = [len(mask["values"])]
    _reject(model, "products[0].linear.output_mask")


def test_admits_unit_output_masks_and_keeps_the_reduced_values():
    model = _composition_model()
    masked = _reduce(model)
    stripped = copy.deepcopy(model)
    for _, descriptor in _linear_descriptors(stripped):
        descriptor.pop("output_mask")
    unmasked = _reduce(stripped)
    for key in COMPOSED_KEYS:
        np.testing.assert_array_equal(
            np.asarray(masked[key]), np.asarray(unmasked[key])
        )

    # An all-ones mask (in boolean spelling too) is the identity.
    unit = copy.deepcopy(model)
    for _, descriptor in _linear_descriptors(unit):
        values = descriptor["output_mask"]["values"]
        descriptor["output_mask"]["values"] = [True] * len(values)
    unit_reduced = _reduce(unit)
    for key in COMPOSED_KEYS:
        np.testing.assert_array_equal(
            np.asarray(unit_reduced[key]), np.asarray(masked[key])
        )


def test_admits_a_structural_zero_mask_on_an_unwritten_output():
    """The extractor's zero on an uncovered block is not a mask effect."""

    model = _composition_model()
    linear = model["interactions"][0]["linear_up"]
    outputs = _irreps(linear["irreps_out"])
    uncovered = outputs[1]["offset"]
    assert linear["output_mask"]["values"][uncovered] == 0.0
    reduced = _reduce(model)
    stripped = copy.deepcopy(model)
    stripped["interactions"][0]["linear_up"].pop("output_mask")
    np.testing.assert_array_equal(
        np.asarray(reduced["h0_up"]), np.asarray(_reduce(stripped)["h0_up"])
    )


def test_composition_does_not_change_the_m21_or_m24_tables():
    """The M2.1/-4 formulas keep their own exact values."""

    model = _composition_model()
    reduced = _reduce(model)
    for layer, interaction in enumerate(model["interactions"]):
        alpha = float(interaction["alpha"])
        np.testing.assert_array_equal(
            np.asarray(reduced[f"h{layer}.density_scale"]),
            np.asarray([interaction["beta"] / alpha], dtype=np.float64),
        )
        # Only linear_1 is folded by 1/alpha.
        expected = _folded(interaction["linear_1"]) * (1.0 / alpha)
        np.testing.assert_array_equal(
            np.asarray(reduced[f"h{layer}.linear_1.weights"]), expected
        )


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_readout_arenas_match_linear_and_bias_heads_and_product_seeds(depth, precision):
    from symmetrix.mh1_pipeline_walk import packed_readout_parameters

    model = _composition_model()
    if depth == 1:
        for key in ("interactions", "products", "readouts"):
            model[key].pop()
    elif depth == 3:
        signature = "3x0e+3x1o"
        levels = [(0, 0, 0.5), (1, 1, -0.25)]
        model["interactions"].append(copy.deepcopy(model["interactions"][1]))
        model["interactions"][2]["skip_tp"] = _linear(signature, signature, levels, 151)
        model["products"].append({"linear": _linear(signature, signature, levels, 152)})
        model["readouts"].insert(
            1,
            {
                "class": "LinearReadoutBlock",
                "linear": _linear(signature, "1x0e", [(0, 0, 0.25)], 153),
            },
        )
    if depth > 1:
        final = model["readouts"][-1]
        final["class"] = "NonLinearBiasReadoutBlock"
        final["linear_mid"] = _linear("2x0e", "2x0e", [(0, 0, 0.25)], 154)
        final["linear_mid"]["bias"]["values"] = [0.1, -0.2]
        final["linear_2"]["bias"]["values"] = [0.4]

    pack, arenas = packed_readout_parameters(model, precision=precision)
    assert len(arenas) == len(pack["layers"]) == depth
    assert all(arena.dtype == np.dtype(precision) for arena in arenas)
    scale = model["scale_shift"]["scale"]["values"][0]
    shift = model["scale_shift"]["shift"]["values"][0]
    products = np.random.default_rng(1254).normal(size=(depth, 3, 3))
    species = _sc0_rows(model, 3)

    # Evaluate the unfused chain on the three species. Complex-step
    # differentiation checks every product seed without subtractive loss.
    def raw(values):
        state = species
        energy = np.full(3, shift, dtype=values.dtype)
        for i, head in enumerate(model["readouts"]):
            if i:
                state = state @ _block(model["interactions"][i]["skip_tp"], 0, 0)
            state = state + values[i] @ _block(model["products"][i]["linear"], 0, 0)
            if "linear" in head:
                energy += scale * (state @ _block(head["linear"], 0, 0))[:, 0]
            else:
                c = head["activation_constants"][0]
                h = state @ _block(head["linear_1"], 0, 0)
                h = c * h / (1 + np.exp(-h))
                h = h @ _block(head["linear_mid"], 0, 0) + [0.1, -0.2]
                h = c * h / (1 + np.exp(-h))
                energy += scale * ((h @ _block(head["linear_2"], 0, 0))[:, 0] + 0.4)
        return energy

    offsets = _reduce(model)["atomic_energy_shift"]

    def composed(values):
        energy = offsets.astype(values.dtype)
        for i in range(max(1, depth - 1)):
            energy += values[i] @ arenas[i]
        if depth > 1:
            w, b, mid, mid_bias, w2, c = np.split(
                arenas[-1], 6 * depth + np.array([0, 6, 10, 12, 14])
            )
            h = np.einsum("dnc,dch->nh", values, w.reshape(depth, 3, 2)) + b.reshape(
                3, 2
            )
            h = c * h / (1 + np.exp(-h))
            h = h @ mid.reshape(2, 2) + mid_bias
            h = c * h / (1 + np.exp(-h))
            energy += h @ w2
        return energy

    tol = 2e-7 if precision == "float32" else 1e-13
    np.testing.assert_allclose(composed(products), raw(products), atol=tol, rtol=tol)
    for index in np.ndindex(products.shape):
        probe = products.astype(complex)
        probe[index] += 1e-20j
        np.testing.assert_allclose(
            composed(probe).imag / 1e-20, raw(probe).imag / 1e-20, atol=tol, rtol=tol
        )
