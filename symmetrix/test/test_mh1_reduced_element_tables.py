"""M2.1 layer-0 per-element tables, independent FP64 oracle, and refusals.

The reducer emits, once per model, the load-time constants upstream
`symmetrix/extract_mace_nonlinear.py` calls ``H0_weights``, ``sc0``,
``residual_0`` and the ``sc0 @ readout_1`` atomic-energy constant. This file
pins them against a NumPy FP64 oracle written from the module graph itself -
the irreps strings, the serialized instruction list, and the weight tensors -
not from the reducer's C++ arithmetic, so a shared mistake cannot hide.

Species indexing is proven structurally: the oracle re-evaluates each exported
species' one-hot embedding independently, a reordered ``model_indices`` moves
the rows, and a single-species (isolated-atom) graph reads exactly one row.
"""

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

TEST_DIRECTORY = Path(__file__).resolve().parent
if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))


# ---------------------------------------------------------------------------
# Independent oracle: mul-ir layout and path evaluation from the JSON.
# ---------------------------------------------------------------------------


def _irrep_blocks(signature):
    blocks = []
    offset = 0
    for part in re.sub(r"\s+", "", signature).split("+"):
        match = re.fullmatch(r"(\d+)x(\d+)([eo])", part)
        assert match, ("unsupported irrep block", part)
        multiplicity = int(match.group(1))
        degree = int(match.group(2))
        components = 2 * degree + 1
        blocks.append(
            {
                "multiplicity": multiplicity,
                "l": degree,
                "components": components,
                "parity": match.group(3),
                "offset": offset,
            }
        )
        offset += multiplicity * components
    return blocks


def _plain_irrep_weights(linear):
    values = np.asarray(linear["weight"]["values"], dtype=np.float64)
    folded = np.empty_like(values)
    offset = 0
    for instruction in linear["instructions"]:
        count = int(np.prod(instruction["path_shape"], dtype=np.int64))
        folded[offset : offset + count] = values[offset : offset + count] * np.float64(
            instruction["path_weight"]
        )
        offset += count
    assert offset == values.size
    return folded


def _evaluate_linear(linear, vector):
    """One mul-ir forward evaluation: value += x[in, c, s] * W[s, t]."""
    inputs = _irrep_blocks(linear["irreps_in"])
    outputs = _irrep_blocks(linear["irreps_out"])
    weights = _plain_irrep_weights(linear)
    vector = np.asarray(vector, dtype=np.float64)
    output_dimension = sum(b["multiplicity"] * b["components"] for b in outputs)
    result = np.zeros(output_dimension, dtype=np.float64)
    offset = 0
    for instruction in linear["instructions"]:
        in_block = inputs[int(instruction["i_in"])]
        out_block = outputs[int(instruction["i_out"])]
        assert instruction["path_shape"] == [
            in_block["multiplicity"],
            out_block["multiplicity"],
        ]
        # The 0e -> non-0e Clebsch-Gordan block is identically zero; the
        # upstream composition never declares such a path.
        for component in range(in_block["components"]):
            for target in range(out_block["multiplicity"]):
                value = 0.0
                for source in range(in_block["multiplicity"]):
                    value += (
                        vector[
                            in_block["offset"]
                            + component * in_block["multiplicity"]
                            + source
                        ]
                        * weights[offset + source * out_block["multiplicity"] + target]
                    )
                index = (
                    out_block["offset"] + component * out_block["multiplicity"] + target
                )
                result[index] += value
        offset += in_block["multiplicity"] * out_block["multiplicity"]
    return result


def _scalar_channels(linear):
    for block in _irrep_blocks(linear["irreps_out"]):
        if block["l"] == 0:
            return block["multiplicity"]
    raise AssertionError("no 0e output block")


def _oracle_tables(model):
    """The M2.1 tables evaluated from the module graph in FP64."""
    embedding = model["node_embedding"]
    interactions = model["interactions"]
    up_linear = interactions[0]["linear_up"]
    skip_linear = interactions[0]["skip_tp"]
    residual_linear = interactions[0]["linear_res"]
    readout = model["readouts"][0]["linear"]
    scalar_channels = _scalar_channels(embedding)
    model_elements = len(model["model_indices"])

    # The staged consumers read these leading scalar extents. Slicing is valid
    # only after each fully evaluated omitted value is proven exactly zero.
    residual_outputs = _irrep_blocks(residual_linear["irreps_out"])
    assert residual_outputs[0]["l"] == 0, "interactions[0].linear_res"
    residual_dimension = sum(
        block["multiplicity"] * block["components"] for block in residual_outputs
    )
    assert residual_dimension >= 4 * scalar_channels, "interactions[0].linear_res"
    residual_consumed = min(residual_outputs[0]["multiplicity"], 4 * scalar_channels)
    skip_outputs = _irrep_blocks(skip_linear["irreps_out"])
    assert (
        skip_outputs[0]["l"] == 0 and skip_outputs[0]["parity"] == "e"
    ), "interactions[0].skip_tp"
    assert skip_outputs[0]["multiplicity"] >= scalar_channels, "interactions[0].skip_tp"

    up_rows, skip_rows, residual_rows, shift_rows = [], [], [], []
    for element in range(model_elements):
        attributes = np.zeros(
            sum(
                b["multiplicity"] * b["components"]
                for b in _irrep_blocks(embedding["irreps_in"])
            ),
            dtype=np.float64,
        )
        attributes[element] = 1.0
        embedded = _evaluate_linear(embedding, attributes)
        up = _evaluate_linear(up_linear, embedded)
        skip = _evaluate_linear(skip_linear, embedded)
        residual = _evaluate_linear(residual_linear, up)
        assert np.all(skip[scalar_channels:] == 0.0), "interactions[0].skip_tp"
        assert np.all(residual[residual_consumed:] == 0.0), "interactions[0].linear_res"
        up_rows.append(up)
        skip_rows.append(skip)
        residual_rows.append(residual[: 4 * scalar_channels])
        # `_block(readout.linear, 0, 0)[:, 0]` is the readout's scalar column.
        readout_weights = _plain_irrep_weights(readout)
        readout_inputs = _irrep_blocks(readout["irreps_in"])
        readout_outputs = _irrep_blocks(readout["irreps_out"])
        path_offset = 0
        readout_column = None
        for instruction in readout["instructions"]:
            in_block = readout_inputs[int(instruction["i_in"])]
            out_block = readout_outputs[int(instruction["i_out"])]
            if instruction["i_in"] == 0 and instruction["i_out"] == 0:
                assert in_block["l"] == 0 and out_block["l"] == 0
                readout_column = readout_weights[
                    path_offset : path_offset
                    + in_block["multiplicity"] * out_block["multiplicity"]
                ].reshape(in_block["multiplicity"], out_block["multiplicity"])[:, 0]
            path_offset += in_block["multiplicity"] * out_block["multiplicity"]
        assert readout_column is not None
        scale = np.float64(model["scale_shift"]["scale"]["values"][0])
        shift = np.float64(model["scale_shift"]["shift"]["values"][0])
        shift_rows.append(shift + scale * (skip[:scalar_channels] @ readout_column))

    indices = [int(value) for value in model["model_indices"]]
    return {
        "h0_up": np.stack([up_rows[index] for index in indices]),
        "h0_skip": np.stack([skip_rows[index][:scalar_channels] for index in indices]),
        "h0_residual": np.stack([residual_rows[index] for index in indices]),
        "atomic_energy_shift": np.asarray(
            [shift_rows[index] for index in indices], dtype=np.float64
        ),
    }


def _qualified_model(shape=(4, 2, 4, 2, [])):
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(shape)
    return copy.deepcopy(data)


def _reduced(model):
    return native._mh1_reduce_model(json.dumps(model, separators=(",", ":")))


def _assert_table_matches(reduced, expected, key):
    actual = np.asarray(reduced[key], dtype=np.float64)
    assert actual.dtype == np.float64
    assert actual.size == expected.size, (key, actual.size, expected.size)
    np.testing.assert_allclose(
        actual.reshape(-1), expected.reshape(-1), rtol=1e-14, atol=0.0
    )


# ---------------------------------------------------------------------------
# Tables vs the independent oracle.
# ---------------------------------------------------------------------------


def test_reduced_element_tables_match_the_numpy_fp64_oracle():
    model = _qualified_model()
    reduced = _reduced(model)
    expected = _oracle_tables(model)
    assert set(expected) <= set(reduced)
    for key, table in expected.items():
        _assert_table_matches(reduced, table, key)
        assert np.asarray(reduced[key]).dtype == np.float64

    # The production rows are the full per-species constants, not per-node.
    species = len(model["atomic_numbers"])
    assert np.asarray(reduced["h0_up"]).size % species == 0
    assert np.asarray(reduced["h0_skip"]).size == species * _scalar_channels(
        model["node_embedding"]
    )
    assert np.asarray(reduced["atomic_energy_shift"]).size == species


def test_reduced_tables_are_independent_of_model_indices_order():
    model = _qualified_model()
    base = _oracle_tables(model)
    reordered = copy.deepcopy(model)
    reordered["model_indices"] = list(reversed(model["model_indices"]))
    reordered["atomic_numbers"] = list(reversed(model["atomic_numbers"]))
    reduced = _reduced(reordered)
    expected = _oracle_tables(reordered)
    for key in expected:
        _assert_table_matches(reduced, expected[key], key)
    # The reversed model must move the rows, not silently reuse the order.
    assert not np.array_equal(
        np.asarray(reduced["h0_up"]).reshape(base["h0_up"].shape),
        base["h0_up"],
    )


def test_single_species_structure_reads_exactly_one_row():
    """A one-species graph binds one table row, never the compact pair index."""
    from symmetrix.mh1_pipeline_walk import node_species_index

    model = _qualified_model()
    reduced = _reduced(model)
    node_types = np.zeros(5, dtype=np.int32)
    species = node_species_index(model, node_types)
    np.testing.assert_array_equal(species, np.zeros(5, dtype=np.int32))
    rows = np.asarray(reduced["h0_up"]).reshape(len(model["model_indices"]), -1)
    attributes = np.zeros(len(model["model_indices"]), dtype=np.float64)
    attributes[int(model["model_indices"][0])] = 1.0
    expected = _evaluate_linear(
        model["interactions"][0]["linear_up"],
        _evaluate_linear(model["node_embedding"], attributes),
    )
    np.testing.assert_allclose(rows[0], expected, rtol=1e-14, atol=0.0)
    assert np.asarray(reduced["h0_up"]).size == rows[0].size * len(
        model["model_indices"]
    )


def test_isolated_atom_rows_equal_their_own_one_hot_evaluation():
    """Each row is the model's own one-hot evaluation, not an interpolation."""
    model = _qualified_model()
    reduced = _reduced(model)
    up_linear = model["interactions"][0]["linear_up"]
    embedding = model["node_embedding"]
    row_width = np.asarray(reduced["h0_up"]).size // len(model["model_indices"])
    rows = np.asarray(reduced["h0_up"]).reshape(len(model["model_indices"]), row_width)
    for species, model_index in enumerate(model["model_indices"]):
        attributes = np.zeros(len(model["model_indices"]), dtype=np.float64)
        attributes[int(model_index)] = 1.0
        expected = _evaluate_linear(up_linear, _evaluate_linear(embedding, attributes))
        np.testing.assert_allclose(rows[species], expected, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize(
    ("shape", "leading_scalars"),
    [((4, 2, 4, 2, []), 12), ((8, 4, 8, 2, [7, 9]), 24)],
    ids=["N4-leading12", "N8-leading24"],
)
def test_generalized_zero_unconsumed_residual_rows_are_admitted(shape, leading_scalars):
    model = _qualified_model(shape)
    outputs = _irrep_blocks(model["interactions"][0]["linear_res"]["irreps_out"])
    assert outputs[0]["multiplicity"] == leading_scalars
    reduced = _reduced(model)
    expected = _oracle_tables(model)
    for key, table in expected.items():
        _assert_table_matches(reduced, table, key)


# ---------------------------------------------------------------------------
# Refusals name the offending item.
# ---------------------------------------------------------------------------


def _reject(model, item):
    with pytest.raises(ValueError, match=re.escape(item)):
        _reduced(model)


def _add_nonscalar_residual_path(model, values):
    residual = model["interactions"][0]["linear_res"]
    output_blocks = _irrep_blocks(residual["irreps_out"])
    target = next(index for index, block in enumerate(output_blocks) if block["l"] != 0)
    input_multiplicity = residual["instructions"][0]["path_shape"][0]
    output_multiplicity = output_blocks[target]["multiplicity"]
    assert residual["instructions"][0]["i_in"] == 0
    residual["instructions"].append(
        {
            "i_in": 0,
            "i_out": target,
            "path_weight": -0.375,
            "path_shape": [input_multiplicity, output_multiplicity],
        }
    )
    count = input_multiplicity * output_multiplicity
    assert len(values) == count
    residual["weight"]["values"].extend(values)
    residual["weight"]["shape"] = [len(residual["weight"]["values"])]
    block = output_blocks[target]
    mask = residual["output_mask"]
    for index in range(
        block["offset"], block["offset"] + block["multiplicity"] * block["components"]
    ):
        mask["values"][index] = 1.0


def test_nonzero_nonscalar_residual_defers_only_to_staged_admission(tmp_path):
    """Staged admission cannot drop this path; direct refuses it by name."""

    import symmetrix

    model = _qualified_model()
    count = (
        model["interactions"][0]["linear_res"]["instructions"][0]["path_shape"][0]
        * _irrep_blocks(model["interactions"][0]["linear_res"]["irreps_out"])[1][
            "multiplicity"
        ]
    )
    _add_nonscalar_residual_path(
        model, list(np.linspace(0.125, 0.875, count, dtype=np.float64))
    )
    text = json.dumps(model, separators=(",", ":"))
    path = tmp_path / "nonscalar-residual.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"interactions\[0\]\.linear_res"):
        native._mh1_reduce_model(text)

    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation

    with pytest.raises(ValueError, match=r"interactions\[0\]\.linear_res"):
        Mh1WalkPreparation(model)
    # The removed reference route was the only evaluator that admitted this
    # nonscalar residual; the direct JIT must refuse it rather than compute it.
    with pytest.raises(RuntimeError, match="mace-torch"):
        symmetrix.Symmetrix(str(path), dtype="float64", streamed_edges="direct")


def test_exact_zero_nonscalar_residual_is_reduced():
    """A present path is admissible when every omitted FP64 value is zero."""

    model = _qualified_model()
    residual = model["interactions"][0]["linear_res"]
    input_multiplicity = residual["instructions"][0]["path_shape"][0]
    output_multiplicity = _irrep_blocks(residual["irreps_out"])[1]["multiplicity"]
    _add_nonscalar_residual_path(
        model, np.zeros(input_multiplicity * output_multiplicity)
    )
    reduced = _reduced(model)
    expected = _oracle_tables(model)
    for key, table in expected.items():
        _assert_table_matches(reduced, table, key)


def test_refuses_non_one_hot_layer0_node_input_by_item_name():
    model = _qualified_model()
    model["node_embedding"]["irreps_in"] = "1x0e+1x1o"
    _reject(model, "node_embedding.irreps_in")


def test_refuses_uncarried_nonzero_linear_bias_by_item_name():
    model = _qualified_model()
    bias = model["interactions"][0]["linear_up"]["bias"]
    bias["shape"] = [4]
    bias["values"] = [0.0, 0.0, 0.5, 0.0]
    _reject(model, "interactions[0].linear_up.bias")


def test_refuses_non_linear_layer0_readout_by_item_name():
    model = _qualified_model()
    model["readouts"][0]["linear"] = None
    _reject(model, "readouts[0].linear")


def test_refuses_non_scalar_scale_shift_by_item_name():
    model = _qualified_model()
    model["scale_shift"]["scale"]["values"] = [1.0, 2.0]
    _reject(model, "scale_shift")


# ---------------------------------------------------------------------------
# Walk-side species index (the export through model_indices).
# ---------------------------------------------------------------------------


def test_node_species_index_follows_model_indices_and_reordering():
    from symmetrix.mh1_pipeline_walk import node_species_index

    model = _qualified_model()
    node_types = np.asarray([0, 1, 1, 0, 1], dtype=np.int32)
    np.testing.assert_array_equal(
        node_species_index(model, node_types), [0, 1, 1, 0, 1]
    )
    reordered = copy.deepcopy(model)
    reordered["model_indices"] = [1, 0]
    np.testing.assert_array_equal(
        node_species_index(reordered, node_types), [1, 0, 0, 1, 0]
    )
    # A one-species structure binds only that element's row.
    np.testing.assert_array_equal(
        node_species_index(model, np.zeros(3, dtype=np.int32)),
        [0, 0, 0],
    )
    # An out-of-range local type is refused, never clamped.
    with pytest.raises(ValueError, match="node_types"):
        node_species_index(model, np.asarray([2], dtype=np.int32))


def test_artifact_sequence_keeps_seventeen_stages():
    """M2.1 changes bodies and phases, never the sequence's artifact set."""
    from symmetrix.mh1_pipeline_stages import stage_order

    stages = stage_order()
    assert len(stages) == 17
    assert "h0_forward" in stages and "h0_reverse" in stages
    assert "readout" in stages and stages.count("readout") == 1


def test_reduced_tables_are_deterministic_in_a_fresh_process(tmp_path):
    model = _qualified_model()
    text = json.dumps(model, separators=(",", ":"))
    first = _reduced(model)
    path = tmp_path / "element-tables-model.json"
    path.write_text(text)
    script = """
import json, sys
from symmetrix import symmetrix as native
result = native._mh1_reduce_model(open(sys.argv[1]).read())
print(json.dumps({key: result[key].tolist() for key in
                  ("h0_up", "h0_skip", "h0_residual", "atomic_energy_shift")}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    fresh = json.loads(completed.stdout)
    for key, values in fresh.items():
        np.testing.assert_array_equal(np.asarray(values), np.asarray(first[key]))
