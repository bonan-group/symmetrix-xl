"""M4.0 layer-0 active-set tables and independent FP64 reconstruction proof."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from symmetrix import symmetrix as native


@pytest.fixture(scope="module")
def model():
    """A real three-element MH1 export with a non-identity radial prefix."""

    torch = pytest.importorskip("torch")

    # e3nn's installed, trusted constants archive predates weights-only load.
    torch.serialization.add_safe_globals([slice])
    pytest.importorskip("mace")
    from e3nn import o3
    from mace.modules.blocks import RealAgnosticResidualNonLinearInteractionBlock
    from mace.modules.models import ScaleShiftMACE

    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(1727)
        instance = ScaleShiftMACE(
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
            r_max=4.0,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=RealAgnosticResidualNonLinearInteractionBlock,
            interaction_cls_first=RealAgnosticResidualNonLinearInteractionBlock,
            num_interactions=2,
            num_elements=3,
            hidden_irreps=o3.Irreps("4x0e+4x1o"),
            MLP_irreps=o3.Irreps("4x0e"),
            atomic_energies=np.zeros((1, 3)),
            avg_num_neighbors=4.0,
            atomic_numbers=[1, 8, 14],
            correlation=3,
            gate=torch.nn.functional.silu,
            use_agnostic_product=True,
            edge_irreps=o3.Irreps("2x0e+2x1o"),
            use_edge_irreps_first=True,
            radial_MLP=[7, 9],
            heads=["test"],
            apply_cutoff=False,
        )
        return extract_mace_nonlinear_data(instance)
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.fixture(scope="module", autouse=True)
def kokkos():
    if not native._kokkos_is_initialized():
        native._init_kokkos()


def _prepare(model_data, indices):
    return native._mh1_prepare_l0_tables(
        json.dumps(model_data, separators=(",", ":")), list(indices)
    )


def _blocks(signature):
    matches = re.findall(r"(\d+)x(\d+)([eo])", signature.replace(" ", ""))
    assert "+".join(f"{m}x{l}{p}" for m, l, p in matches) == signature.replace(" ", "")
    result = []
    offset = 0
    for multiplicity, level, parity in matches:
        multiplicity, level = int(multiplicity), int(level)
        components = 2 * level + 1
        result.append(
            {
                "multiplicity": multiplicity,
                "l": level,
                "parity": parity,
                "components": components,
                "offset": offset,
            }
        )
        offset += multiplicity * components
    return result


def _one_hot(model_data, model_index):
    result = np.zeros(len(model_data["model_atomic_numbers"]), dtype=np.float64)
    result[model_index] = 1.0
    return result


def _numpy_linear(definition, inputs, *, normalization=1.0):
    """Independent mul-ir e3nn-linear evaluation in serialized block order."""

    input_blocks = _blocks(definition["irreps_in"])
    output_blocks = _blocks(definition["irreps_out"])
    output = np.zeros(
        sum(block["multiplicity"] * block["components"] for block in output_blocks),
        dtype=np.float64,
    )
    weights = np.asarray(definition["weight"]["values"], dtype=np.float64)
    offset = 0
    for instruction in definition["instructions"]:
        source = input_blocks[instruction["i_in"]]
        target = output_blocks[instruction["i_out"]]
        count = math.prod(instruction["path_shape"])
        path_weights = weights[offset : offset + count] * np.float64(
            instruction.get("path_weight", 1.0)
        )
        offset += count
        for component in range(source["components"]):
            for output_channel in range(target["multiplicity"]):
                value = np.float64(0.0)
                for input_channel in range(source["multiplicity"]):
                    value += (
                        path_weights[
                            input_channel * target["multiplicity"] + output_channel
                        ]
                        * inputs[
                            source["offset"]
                            + component * source["multiplicity"]
                            + input_channel
                        ]
                    )
                output[
                    target["offset"]
                    + component * target["multiplicity"]
                    + output_channel
                ] += value
    assert offset == weights.size
    return output * np.float64(normalization)


def _numpy_h0_up(model_data, model_index):
    embedded = _numpy_linear(
        model_data["node_embedding"], _one_hot(model_data, model_index)
    )
    return _numpy_linear(model_data["interactions"][0]["linear_up"], embedded)


def _cutoff(model_data, radius, *, external=True):
    radial = model_data["radial_embedding"]
    power = int(radial["cutoff"]["p"])
    maximum = float(radial["cutoff"]["r_max"])
    x = radius / maximum
    value = (
        1.0
        - 0.5 * (power + 1) * (power + 2) * x**power
        + power * (power + 2) * x ** (power + 1)
        - 0.5 * power * (power + 1) * x ** (power + 2)
    )
    derivative = (
        -0.5 * power * (power + 1) * (power + 2) * x ** (power - 1)
        + power * (power + 1) * (power + 2) * x**power
        - 0.5 * power * (power + 1) * (power + 2) * x ** (power + 1)
    ) / maximum
    if external and radial["apply_cutoff"]:
        return np.float64(1.0), np.float64(0.0)
    return value, derivative


def _radial(model_data, radius):
    radial = model_data["radial_embedding"]
    assert radial["distance_transform"]["type"] == "none"
    weights = np.asarray(radial["basis"]["weights"]["values"], dtype=np.float64)
    prefactor = np.float64(radial["basis"]["prefactor"])
    values = prefactor * np.sin(weights * radius) / radius
    derivatives = (
        prefactor
        * (weights * np.cos(weights * radius) * radius - np.sin(weights * radius))
        / radius**2
    )
    if radial["apply_cutoff"]:
        cutoff, cutoff_derivative = _cutoff(model_data, radius, external=False)
        return values * cutoff, derivatives * cutoff + values * cutoff_derivative
    return values, derivatives


def _numpy_conditioned_mlp(
    model_data, definition_name, source_model, target_model, radius, *, prefix=False
):
    """Conditioned MLP value, radial derivative, and final-prefix activations."""

    definition = model_data["interactions"][0][definition_name]
    radial, radial_derivative = _radial(model_data, radius)
    source = _numpy_linear(
        model_data["interactions"][0]["source_embedding"],
        _one_hot(model_data, source_model),
    )
    target = _numpy_linear(
        model_data["interactions"][0]["target_embedding"],
        _one_hot(model_data, target_model),
    )
    values, derivatives = radial.copy(), radial_derivative.copy()
    prefix_values = prefix_derivatives = None
    for layer_index, layer in enumerate(definition["layers"]):
        if prefix and layer_index == len(definition["layers"]) - 1:
            prefix_values, prefix_derivatives = values.copy(), derivatives.copy()
        if layer["type"] == "linear":
            weight = np.asarray(layer["weight"]["values"], dtype=np.float64).reshape(
                layer["weight"]["shape"]
            )
            active = values.size if layer_index == 0 else weight.shape[1]
            assert (
                active == weight.shape[1] if layer_index else active < weight.shape[1]
            )
            next_values = np.asarray(layer["bias"]["values"], dtype=np.float64).copy()
            next_derivatives = np.zeros(weight.shape[0], dtype=np.float64)
            next_values += weight[:, :active] @ values
            next_derivatives += weight[:, :active] @ derivatives
            if layer_index == 0:
                offset = radial.size
                next_values += weight[:, offset : offset + source.size] @ source
                offset += source.size
                next_values += weight[:, offset : offset + target.size] @ target
            values, derivatives = next_values, next_derivatives
        elif layer["type"] == "layer_norm":
            gamma = np.asarray(layer["weight"]["values"], dtype=np.float64)
            beta = np.asarray(layer["bias"]["values"], dtype=np.float64)
            mean = np.mean(values)
            derivative_mean = np.mean(derivatives)
            centered = values - mean
            centered_derivative = derivatives - derivative_mean
            variance = np.mean(centered**2)
            variance_derivative = np.mean(2.0 * centered * centered_derivative)
            inverse = 1.0 / np.sqrt(variance + np.float64(layer["eps"]))
            inverse_derivative = -0.5 * variance_derivative * inverse**3
            values = centered * inverse * gamma + beta
            derivatives = gamma * (
                centered_derivative * inverse + centered * inverse_derivative
            )
        elif layer["type"] == "silu":
            probability = 1.0 / (1.0 + np.exp(-values))
            derivatives = (
                derivatives * probability * (1.0 + values * (1.0 - probability))
            )
            values = values * probability
        else:
            raise AssertionError(f"unexpected test-fixture layer {layer['type']}")
    if prefix:
        assert prefix_values is not None and prefix_derivatives is not None
        return prefix_values, prefix_derivatives
    return values, derivatives


def _spline(table, source, target, node, column):
    intervals = table["basis"].shape[2]
    interval = min(node, intervals - 1)
    x = table["grid"][node] - (table["x0"] + interval * table["h"])
    coefficients = table["basis"][source, target, interval, :, column]
    value = (
        (coefficients[3] * x + coefficients[2]) * x + coefficients[1]
    ) * x + coefficients[0]
    derivative = (3.0 * coefficients[3] * x + 2.0 * coefficients[2]) * x + coefficients[
        1
    ]
    return value, derivative


def _relative_residual(actual, expected):
    denominator = max(float(np.linalg.norm(expected)), np.finfo(np.float64).tiny)
    return float(np.linalg.norm(np.asarray(actual) - expected) / denominator)


@pytest.mark.parametrize("indices", [[1], [0, 2], [0, 1, 2]], ids=["T1", "T2", "T3"])
def test_active_set_dimensions_mapping_padding_and_density_column(model, indices):
    """Wrong runtime sizing, compact mapping, or padding must fail here."""

    table = _prepare(model, indices)
    assert table["available"], table["unavailable_reason"]
    count = len(indices)
    hidden = model["interactions"][0]["conv_tp_weights"]["layers"][-1]["weight"][
        "shape"
    ][1]
    basis_width = 32
    weight_count = len(
        model["interactions"][0]["conv_tp_weights"]["layers"][-1]["bias"]["values"]
    )
    assert (table["T"], table["H"], table["K"], table["NB"]) == (
        count,
        hidden,
        weight_count,
        basis_width,
    )
    assert table["K0"] == count * basis_width
    assert table["sorted_active_model_indices"].tolist() == indices
    expected_mapping = np.full(len(model["model_atomic_numbers"]), -1, dtype=np.int32)
    expected_mapping[indices] = np.arange(count)
    np.testing.assert_array_equal(table["model_index_to_compact"], expected_mapping)
    assert table["basis"].shape == (
        count,
        count,
        table["intervals"],
        4,
        basis_width + 1,
    )
    assert table["basis"].dtype == np.float64
    np.testing.assert_array_equal(table["basis"][..., hidden + 1 : basis_width], 0.0)
    assert np.any(table["basis"][..., basis_width] != 0.0)
    assert len(table["Q"]) == len(table["Q_transpose"]) == 3
    for level, (q, transpose) in enumerate(zip(table["Q"], table["Q_transpose"])):
        assert q.shape[0] == count * basis_width
        assert transpose.shape == (q.shape[1], q.shape[0])
        np.testing.assert_array_equal(transpose, q.T)
        assert q.shape[1] == sum(
            block["multiplicity"]
            for block in _blocks(model["interactions"][0]["linear_1"]["irreps_out"])
            if block["l"] == level
        )


def test_retained_l0_source_matches_full_model_for_changing_species(model):
    payload = json.dumps(model, separators=(",", ":"))
    arrays, source = native._mh1_reduce_model(payload, with_l0_source=True)
    # The retained source owns its inputs independently of the exposed arrays.
    del arrays
    for active in ([0, 2], [1], [0, 1, 2]):
        expected = native._mh1_prepare_l0_tables(payload, active)
        actual = native._mh1_prepare_l0_tables(source, active)
        assert actual["available"], actual["unavailable_reason"]
        assert actual.keys() == expected.keys()
        for name in expected:
            if name in {"Q", "Q_transpose"}:
                for a, b in zip(actual[name], expected[name], strict=True):
                    np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_equal(actual[name], expected[name])


@pytest.mark.parametrize(
    "evaluator_name, dtype",
    [("MACENonlinearKokkos", np.float64), ("MACENonlinearKokkosFloat", np.float32)],
)
def test_pair_spline_arrays_survive_vocabulary_change(
    model, tmp_path, evaluator_name, dtype
):
    payload = json.dumps(model, separators=(",", ":"))
    path = tmp_path / "model.json"
    path.write_text(payload)
    evaluator = getattr(native, evaluator_name)(str(path))
    _, source = native._mh1_reduce_model(payload, with_l0_source=True)
    types = np.asarray([0, 2], dtype=np.int32)
    evaluator._prepare_mh1_pair_splines(types, types)
    expected = evaluator.mh1_pair_spline_tables()
    evaluator._prepare_mh1_pair_splines(types[:1], types[:1])
    evaluator._prepare_mh1_pair_splines(types, types, source)
    actual = evaluator.mh1_pair_spline_tables(as_arrays=True)
    evaluator._prepare_mh1_pair_splines(types[1:], types[1:], source)
    del evaluator
    for before, after in zip(expected["layers"], actual["layers"], strict=True):
        assert np.isfinite(after["cutoff"])
        assert after["cutoff"] == model["radial_embedding"]["cutoff"]["r_max"]
        coefficients = after.pop("coefficients")
        assert coefficients.dtype == dtype and coefficients.flags.c_contiguous
        assert (
            coefficients.tobytes()
            == np.asarray(before.pop("coefficients"), dtype=dtype).tobytes()
        )
    assert expected == actual


@pytest.mark.parametrize(
    "evaluator_name", ["MACENonlinearKokkos", "MACENonlinearKokkosFloat"]
)
def test_pair_spline_lru_reuses_directed_pairs_and_sets(
    model, tmp_path, evaluator_name
):
    path = tmp_path / "cache_model.json"
    path.write_text(json.dumps(model))
    evaluator = getattr(native, evaluator_name)(str(path))
    evaluator.set_radial_table_cache_limits(max_set_entries=1)

    def prepare(vocabulary):
        types = np.asarray(vocabulary, dtype=np.int32)
        evaluator._prepare_mh1_pair_splines(types, types)
        return evaluator.mh1_pair_spline_tables(as_arrays=True)

    first = prepare([0, 2])
    layers = len(first["layers"])
    report = evaluator.radial_table_cache_report()
    assert report["pair"]["misses"] == 4 * layers
    assert report["pair"]["entries"] == 4 * layers
    second = prepare([1, 2])
    report = evaluator.radial_table_cache_report()
    assert report["pair"]["misses"] == 7 * layers
    assert report["pair"]["hits"] == layers
    assert report["set"]["evictions"] == 1
    returned = prepare([0, 2])
    report = evaluator.radial_table_cache_report()
    assert report["pair"]["misses"] == 7 * layers
    assert report["pair"]["hits"] == 5 * layers
    assert report["set"]["entries"] == 1

    evaluator.set_radial_table_cache_limits(max_set_entries=2)
    prepare([1, 2])
    before = evaluator.radial_table_cache_report()
    reused = prepare([0, 2])
    after = evaluator.radial_table_cache_report()
    assert after["set"]["hits"] == before["set"]["hits"] + 1
    assert after["pair"] == before["pair"]

    evaluator.set_radial_table_cache_limits(
        max_pair_bytes=0, max_pair_entries=0, max_set_bytes=0, max_set_entries=0
    )
    uncached_second = prepare([1, 2])
    uncached_first = prepare([0, 2])
    for expected, candidates in (
        (first, [returned, reused, uncached_first]),
        (second, [uncached_second]),
    ):
        for candidate in candidates:
            assert candidate["global_types"] == expected["global_types"]
            for a, b in zip(expected["layers"], candidate["layers"], strict=True):
                np.testing.assert_array_equal(a["coefficients"], b["coefficients"])
    report = evaluator.radial_table_cache_report()
    for key in ("pair", "set"):
        assert report[key]["entries"] == report[key]["bytes"] == 0


@pytest.mark.parametrize("embed_cutoff", [False, True])
def test_pair_spline_batch_matches_independent_nodes(model, tmp_path, embed_cutoff):
    data = copy.deepcopy(model)
    data["radial_embedding"].update(num_spline_points=19, apply_cutoff=embed_cutoff)
    path = tmp_path / "conditioned.json"
    path.write_text(json.dumps(data))
    evaluator = native.MACENonlinearKokkos(str(path))
    # Include a species seen only in the neighbor list, then change the active set.
    for indices in ([1], [0, 2]):
        evaluator._prepare_mh1_pair_splines(
            np.asarray(indices[:1], dtype=np.int32),
            np.asarray(indices[-1:], dtype=np.int32),
        )
        tables = evaluator.mh1_pair_spline_fixture_tables()
        assert tables["global_types"] == indices
        layer = tables["layers"][0]
        assert layer["intervals"] == 18
        coefficients = np.asarray(layer["coefficients"]).reshape(
            len(indices), len(indices), 18, 4, layer["functions"]
        )
        for i, source in enumerate(indices):
            for j, target in enumerate(indices):
                for node in (1, 8, 17):
                    radius = layer["x0"] + node * layer["h"]
                    cutoff, dc = _cutoff(data, radius)
                    w, dw = _numpy_conditioned_mlp(
                        data, "conv_tp_weights", source, target, radius
                    )
                    rho, drho = _numpy_conditioned_mlp(
                        data, "density_fn", source, target, radius
                    )
                    density = np.tanh(rho**2)
                    value = np.concatenate((w, density))
                    derivative = np.concatenate((dw, (1 - density**2) * 2 * rho * drho))
                    np.testing.assert_allclose(
                        coefficients[i, j, node, :2],
                        [value * cutoff, derivative * cutoff + value * dc],
                        atol=1e-11,
                        rtol=1e-11,
                    )


def test_numpy_value_derivative_density_and_final_affine_proof(model):
    """Dropping a hidden derivative, cutoff derivative, or bias breaks this proof."""

    indices = [0, 2]
    table = _prepare(model, indices)
    assert table["available"], table["unavailable_reason"]
    hidden = table["H"]
    final = model["interactions"][0]["conv_tp_weights"]["layers"][-1]
    final_weight = np.asarray(final["weight"]["values"], dtype=np.float64).reshape(
        final["weight"]["shape"]
    )
    final_bias = np.asarray(final["bias"]["values"], dtype=np.float64)
    for source, source_model in enumerate(indices):
        for target, target_model in enumerate(indices):
            direct_values, direct_derivatives = [], []
            reconstructed_values, reconstructed_derivatives = [], []
            for node, radius in enumerate(table["grid"]):
                prefix, prefix_derivative = _numpy_conditioned_mlp(
                    model,
                    "conv_tp_weights",
                    source_model,
                    target_model,
                    radius,
                    prefix=True,
                )
                cutoff, cutoff_derivative = _cutoff(model, radius)
                expected_basis = np.concatenate((prefix * cutoff, [cutoff]))
                expected_derivative = np.concatenate(
                    (
                        prefix_derivative * cutoff + prefix * cutoff_derivative,
                        [cutoff_derivative],
                    )
                )
                actual_basis = np.asarray(
                    [
                        _spline(table, source, target, node, column)[0]
                        for column in range(hidden + 1)
                    ]
                )
                actual_derivative = np.asarray(
                    [
                        _spline(table, source, target, node, column)[1]
                        for column in range(hidden + 1)
                    ]
                )
                np.testing.assert_allclose(
                    actual_basis, expected_basis, rtol=0.0, atol=2e-11
                )
                np.testing.assert_allclose(
                    actual_derivative, expected_derivative, rtol=0.0, atol=2e-11
                )
                direct, direct_derivative = _numpy_conditioned_mlp(
                    model, "conv_tp_weights", source_model, target_model, radius
                )
                direct_values.append(direct * cutoff)
                direct_derivatives.append(
                    direct_derivative * cutoff + direct * cutoff_derivative
                )
                reconstructed_values.append(
                    actual_basis[:hidden] @ final_weight.T
                    + actual_basis[hidden] * final_bias
                )
                reconstructed_derivatives.append(
                    actual_derivative[:hidden] @ final_weight.T
                    + actual_derivative[hidden] * final_bias
                )
            assert _relative_residual(reconstructed_values, direct_values) <= 1e-10
            assert (
                _relative_residual(reconstructed_derivatives, direct_derivatives)
                <= 1e-10
            )
            for node, radius in enumerate(table["grid"]):
                density, density_derivative = _numpy_conditioned_mlp(
                    model, "density_fn", source_model, target_model, radius
                )
                cutoff, cutoff_derivative = _cutoff(model, radius)
                density_base = np.tanh(density[0] ** 2)
                density_base_derivative = (
                    (1.0 - density_base**2) * 2.0 * density[0] * density_derivative[0]
                )
                actual = _spline(table, source, target, node, table["NB"])
                np.testing.assert_allclose(
                    actual,
                    [
                        density_base * cutoff,
                        density_base_derivative * cutoff
                        + density_base * cutoff_derivative,
                    ],
                    rtol=0.0,
                    atol=2e-11,
                )
    assert table["proof_value_residual"] <= 1e-10
    assert table["proof_derivative_residual"] <= 1e-10
    assert table["proof_final_affine_residual"] <= 1e-10


def test_q_matches_independent_real_descriptor_numpy_reconstruction(model):
    """A receiver-keyed, reweighted, or width-equality Q implementation fails."""

    indices = [0, 2]
    table = _prepare(model, indices)
    assert table["available"], table["unavailable_reason"]
    interaction = model["interactions"][0]
    convolution = interaction["conv_tp"]
    linear = interaction["linear_1"]
    input_blocks = _blocks(convolution["irreps_in1"])
    output_blocks = _blocks(convolution["irreps_out"])
    linear_inputs = _blocks(linear["irreps_in"])
    linear_outputs = _blocks(linear["irreps_out"])
    assert [block["l"] for block in linear_inputs] == [
        block["l"] for block in output_blocks
    ]
    up_width = _numpy_h0_up(model, 0).size
    linear_input_width = sum(
        block["multiplicity"] * block["components"] for block in linear_inputs
    )
    assert up_width != linear_input_width
    final = interaction["conv_tp_weights"]["layers"][-1]
    final_weight = np.asarray(final["weight"]["values"], dtype=np.float64).reshape(
        final["weight"]["shape"]
    )
    final_bias = np.asarray(final["bias"]["values"], dtype=np.float64)
    linear_weights = np.asarray(linear["weight"]["values"], dtype=np.float64)
    up = [_numpy_h0_up(model, model_index) for model_index in indices]
    convolution_offsets = []
    offset = 0
    for path in convolution["instructions"]:
        convolution_offsets.append(offset)
        offset += math.prod(path["path_shape"])
    linear_offsets = []
    offset = 0
    for path in linear["instructions"]:
        linear_offsets.append(offset)
        offset += math.prod(path["path_shape"])
    non_unit_wigner = False
    for level, actual in enumerate(table["Q"]):
        expected = np.zeros_like(actual)
        level_outputs = [block for block in linear_outputs if block["l"] == level]
        for linear_path, linear_offset in zip(linear["instructions"], linear_offsets):
            output_block = linear_outputs[linear_path["i_out"]]
            if output_block["l"] != level:
                continue
            output_column = sum(
                block["multiplicity"]
                for block in level_outputs
                if block["offset"] < output_block["offset"]
            )
            matching_paths = [
                (path, weight_offset)
                for path, weight_offset in zip(
                    convolution["instructions"], convolution_offsets
                )
                if path["i_out"] == linear_path["i_in"]
            ]
            assert matching_paths
            for convolution_path, convolution_offset in matching_paths:
                source_block = input_blocks[convolution_path["i_in1"]]
                assert source_block["l"] == 0
                wigner = np.asarray(
                    convolution_path["wigner_3j"]["values"], dtype=np.float64
                ).reshape(convolution_path["wigner_3j"]["shape"])
                components = 2 * level + 1
                assert wigner.shape == (1, components, components)
                angular = wigner[0]
                np.testing.assert_allclose(
                    angular,
                    np.diag(np.full(components, angular[0, 0])),
                    rtol=0.0,
                    atol=2e-15,
                )
                non_unit_wigner |= bool(angular[0, 0] != 1.0)
                for source_channel in range(source_block["multiplicity"]):
                    radial = convolution_offset + source_channel
                    for target_channel in range(output_block["multiplicity"]):
                        reduced_weight = (
                            linear_weights[
                                linear_offset
                                + source_channel * output_block["multiplicity"]
                                + target_channel
                            ]
                            * np.float64(linear_path["path_weight"])
                            / np.float64(interaction["alpha"])
                        )
                        for source in range(len(indices)):
                            coefficient = (
                                up[source][source_block["offset"] + source_channel]
                                * np.float64(convolution_path["path_weight"])
                                * np.float64(angular[0, 0])
                                * reduced_weight
                            )
                            for hidden in range(table["H"]):
                                expected[
                                    source * table["NB"] + hidden,
                                    output_column + target_channel,
                                ] += coefficient * final_weight[radial, hidden]
                            expected[
                                source * table["NB"] + table["H"],
                                output_column + target_channel,
                            ] += coefficient * final_bias[radial]
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-11)
    assert non_unit_wigner, "the Q oracle must exercise non-unit Wigner diagonals"


def test_reordered_export_preserves_sorted_model_mapping_and_tables(model):
    """Using an exported row as a model index changes Q and is caught here."""

    indices = [0, 1, 2]
    original = _prepare(model, indices)
    reordered_model = copy.deepcopy(model)
    reordered_model["atomic_numbers"] = [14, 1, 8]
    reordered_model["model_indices"] = [2, 0, 1]
    reordered = _prepare(reordered_model, indices)
    for table in (original, reordered):
        assert table["available"], table["unavailable_reason"]
        assert table["sorted_active_model_indices"].tolist() == indices
        np.testing.assert_array_equal(table["model_index_to_compact"], [0, 1, 2])
    np.testing.assert_array_equal(original["basis"], reordered["basis"])
    for left, right in zip(original["Q"], reordered["Q"]):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        (
            lambda data: data["interactions"][0]["conv_tp_weights"]["layers"][-1][
                "weight"
            ]["values"].__setitem__(0, float("nan")),
            "nonfinite",
        ),
        (
            lambda data: data["interactions"][0]["conv_tp_weights"][
                "layers"
            ].__setitem__(-1, {"type": "silu"}),
            "unsupported",
        ),
    ],
    ids=["nonfinite", "unsupported-final-layer"],
)
def test_named_unavailability_does_not_raise(model, mutation, reason):
    data = copy.deepcopy(model)
    mutation(data)
    table = _prepare(data, [0, 1])
    assert table["available"] is False
    assert reason in table["unavailable_reason"]
    assert table["unavailable_reason"] != "unsupported"


def test_unrounded_nb_97_is_named_unavailable(model):
    data = copy.deepcopy(model)
    # Replace the two-hidden-layer network with a valid linear, SiLU, linear
    # chain whose final prefix has H=96, hence H+1=97 and padded NB=128.
    old = data["interactions"][0]["conv_tp_weights"]
    first, final = old["layers"][0], old["layers"][-1]
    rng = np.random.default_rng(991)
    middle_weight = rng.normal(scale=0.02, size=(96, first["weight"]["shape"][0]))
    final_weight = rng.normal(scale=0.02, size=(final["weight"]["shape"][0], 96))
    data["interactions"][0]["conv_tp_weights"]["layers"] = [
        first,
        {
            "type": "linear",
            "weight": {
                "shape": [96, first["weight"]["shape"][0]],
                "values": middle_weight.ravel().tolist(),
            },
            "bias": {"shape": [96], "values": np.zeros(96).tolist()},
        },
        {"type": "silu"},
        {
            "type": "linear",
            "weight": {
                "shape": list(final_weight.shape),
                "values": final_weight.ravel().tolist(),
            },
            "bias": final["bias"],
        },
    ]
    table = _prepare(data, [0])
    assert table["available"] is False
    assert "NB=97" in table["unavailable_reason"]
    assert "96" in table["unavailable_reason"]


def _digest(table):
    digest = hashlib.sha256()
    for key in sorted(table):
        value = table[key]
        if isinstance(value, np.ndarray):
            digest.update(key.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, list):
            digest.update(key.encode())
            for array in value:
                digest.update(np.ascontiguousarray(array).tobytes())
        else:
            digest.update(f"{key}={value}".encode())
    return digest.hexdigest()


@pytest.mark.parametrize("disjoint", [False, True], ids=["same-key", "disjoint-key"])
def test_native_cache_two_worker_prepare_find_pin_evict(disjoint):
    """Two native workers preserve exact cache accounting and pin ownership."""

    query = getattr(native, "_mh1_l0_cache_concurrency_for_testing", None)
    assert callable(query), "the native extension lacks the two-worker cache probe"
    iterations = 2000
    report = dict(query(iterations, disjoint))
    assert report["workers"] == 2
    assert report["iterations"] == iterations
    assert report["worker_iterations"] == [iterations, iterations]
    assert report["hits"] + report["misses"] == 2 * iterations
    assert report["in_use"] == 0
    assert report["max_entries"] == (1 if disjoint else 16)
    assert report["max_bytes"] == 2 * 1024**3
    assert 0 < report["entries"] <= report["max_entries"]
    assert 0 < report["bytes"] <= report["max_bytes"]
    if disjoint:
        assert report["preparations"] >= 2
        assert report["evictions"] > 0
        assert report["preparations"] == report["evictions"] + report["entries"]
    else:
        assert report["misses"] <= 2
        assert report["preparations"] == 1
        assert report["entries"] == 1
        assert report["evictions"] == 0


def test_deterministic_in_process_and_fresh_process(model, tmp_path):
    text = json.dumps(model, separators=(",", ":"))
    first = _prepare(model, [0, 2])
    second = _prepare(model, [0, 2])
    assert _digest(first) == _digest(second)
    path = tmp_path / "l0-model.json"
    path.write_text(text)
    script = """
import hashlib, json, sys
import numpy as np
from symmetrix import symmetrix as native
if not native._kokkos_is_initialized(): native._init_kokkos()
result = native._mh1_prepare_l0_tables(open(sys.argv[1]).read(), [0, 2])
digest = hashlib.sha256()
for key in sorted(result):
    value = result[key]
    if isinstance(value, np.ndarray):
        digest.update(key.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode()); digest.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, list):
        digest.update(key.encode())
        for array in value: digest.update(np.ascontiguousarray(array).tobytes())
    else: digest.update(f'{key}={value}'.encode())
print(digest.hexdigest())
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == _digest(first)


def test_nearly_collinear_prefix_design_preserves_final_affine_identity(model):
    """A free least-squares coefficient fit is ill-posed for this design.

    The official MLP prefix spans only a tiny, correlated part of the node
    design: every conditioned-prefix column is a constant multiple of the
    cutoff column plus a vanishing radial variation. The identity
    ``design @ [final_weight; final_bias] == target`` stays exact, but a free
    least-squares solve recovers coefficients polluted by the design's
    numerical null space. The proof must evaluate the known affine map
    directly instead of only being achievable for well-conditioned designs.
    """

    data = copy.deepcopy(model)
    interaction = data["interactions"][0]
    first = interaction["conv_tp_weights"]["layers"][0]
    radial_size = len(data["radial_embedding"]["basis"]["weights"]["values"])
    weight = np.asarray(first["weight"]["values"], dtype=np.float64).reshape(
        first["weight"]["shape"]
    )
    radial_block = weight[:, :radial_size]
    reference_norm = float(np.linalg.norm(radial_block))
    assert reference_norm > 0.0
    # Keep the radial first-layer weights above the QR rank threshold but far
    # below the conditioning needed to recover every prefix coefficient to
    # 1e-10.
    weight[:, :radial_size] *= 1e-12
    first["weight"]["values"] = weight.ravel().tolist()
    table = _prepare(data, [0, 2])
    assert table["available"], table["unavailable_reason"]
    assert table["proof_value_residual"] <= 1e-10
    assert table["proof_derivative_residual"] <= 1e-10
    assert table["proof_final_affine_residual"] <= 1e-10


def test_canonical_checkpoint_preparation_proof(kokkos):
    """Official M4 checkpoint: three-element active set [7, 21, 37]."""

    path = os.environ.get("SYMMETRIX_MH1_CANONICAL_JSON", "")
    if not path or not os.path.exists(path):
        pytest.skip("set SYMMETRIX_MH1_CANONICAL_JSON to the canonical MH1 export")
    with open(path) as stream:
        data = json.load(stream)
    table = _prepare(data, [7, 21, 37])
    assert table["available"], table["unavailable_reason"]
    assert table["proof_value_residual"] <= 1e-10
    assert table["proof_derivative_residual"] <= 1e-10
    assert table["proof_final_affine_residual"] <= 1e-10
