"""The density oracle's independence backstops: the arena and the gate.

The upstream-MACE density oracle (``mh1_density_oracle_harness.py``) states
the density path in upstream's *shape*, but it reads the arena's own arrays
and scalars: the ``alpha`` in front of its row cancels against the ``alpha``
in its divisor, so the oracle's normalization is algebraically the staged
program's own folded spelling and a wrongly folded ``linear_1`` is invisible
to it (see that module's docstring).

This file holds the two backstops that do see what the oracle cannot.

**The fold.**  The arena the compiled stage consumes is compared, leg by
leg, against **upstream's own** exported parameters:

* ``linear_1`` is the only interaction linear inside the divide, so the
  reduction folds its weights *and* its bias by ``1/alpha``;
* every other interaction linear keeps its exported path weight (no fold
  leakage);
* the arena's two runtime scalars are upstream's ``alpha`` and the derived
  ``beta/alpha``.

The fixture is the generalized upstream MACE model, so the arrays on the
upstream side of every comparison are upstream's own exported weights
(``alpha = 20`` on this fixture) and not a hand-made stand-in.

**The gate's layout.**  The oracle runs upstream's own gate class in the
``ir_mul`` layout the staged rows use, while upstream's own block builds it
in e3nn's ``mul_ir`` layout.  The two carry the same numbers; this file
demonstrates it by running both instantiations on the same physical values.

What certifies the reduction end to end (the whole-model upstream parity)
is ``symmetrix/test/test_mh1.py``; what certifies the fold itself is here.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import test_mh1_node_program_stage_parity as node_parity
from mh1_density_oracle_harness import build_harness, staged_layout_gate
from symmetrix.mh1_pipeline_walk import (
    node_program_pack,
    packed_node_program_parameters,
)

#: The arena's linear name -> the exported upstream linear's name.
_UPSTREAM_NAMES = {"skip": "skip_tp"}

#: The fold legs, per layer.  Layer 1's ``linear_up`` is the composed
#: ``H1_weights`` table (M2.2), not upstream's per-block weights, so it is
#: not a fold leg; every other arena linear is upstream's own array.
_FOLD_LEGS = {
    0: ("linear_up", "linear_res", "skip", "linear_1", "linear_2"),
    1: ("linear_res", "skip", "linear_1", "linear_2"),
}

#: The fold relation's tolerance.  Measured on this fixture over every leg
#: and both layers at float64: every leg deviates by exactly 0.0, so the
#: arena reproduces the expected arrays bit for bit (one float64 ulp of a
#: folded ``linear_1`` weight is 2.7e-20 ... 1.4e-17).  At the default
#: float32 precision the weight legs deviate by 1.9e-09 ... 5.5e-08, above
#: the bound, which is why the ``arena`` fixture pins
#: ``precision="float64"``.  Faults measured through
#: ``assert_fold_relations``, layer 0 / layer 1: ``linear_1`` x 1.01
#: deviates by 6.7e-04 / 5.4e-04, the fold undone (x 20) by 1.3 / 1.0, the
#: fold doubled (x 1/20) by 6.3e-02 / 5.1e-02; ``density_scale`` x 1.01 by
#: 3.9e-05 and a wrong ``alpha`` by 2.0e-01 on both layers -- all rejected.
#: ``linear_1`` x (1 + 1e-13) is not rejected, so the bound is what decides.
_FOLD_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# The fold relation
# ---------------------------------------------------------------------------


def upstream_effective_weights(upstream_linear, *, inverse_alpha=1.0):
    """Upstream's own exported weights, with the export's path weights applied.

    The exported ``weight.values`` are upstream's raw per-path weights, and
    the export's per-instruction ``path_weight`` is the scale upstream's own
    module applies to that path, so the product is upstream's *effective*
    weight.  ``inverse_alpha`` applies the M2.4 fold to ``linear_1``.
    """

    raw = np.asarray(upstream_linear["weight"]["values"], dtype=np.float64)
    effective = np.empty_like(raw)
    offset = 0
    for instruction in upstream_linear["instructions"]:
        count = int(np.prod(instruction["path_shape"], dtype=np.int64))
        effective[offset : offset + count] = raw[offset : offset + count] * float(
            instruction["path_weight"]
        )
        offset += count
    assert offset == raw.size, "the export's path shapes must cover its weights"
    return effective * np.float64(inverse_alpha)


def arena_linear(pack, parameters, name):
    """The arena's weights and bias of one linear, as the stage reads them."""

    linear = pack["linears"][name]
    offset = int(linear["weight_offset"])
    count = int(linear["weight_count"])
    weights = np.asarray(parameters[offset : offset + count], dtype=np.float64)
    bias = None
    if int(linear["bias_count"]):
        bias_offset = int(linear["bias_offset"])
        bias = np.asarray(
            parameters[bias_offset : bias_offset + int(linear["bias_count"])],
            dtype=np.float64,
        )
    return weights, bias


def fold_errors(pack, parameters, interaction, *, legs):
    """The arena's deviation from upstream's own parameters, per leg.

    The returned mapping holds the largest absolute deviation of every
    requested leg: the weight legs, the bias legs (only where the arena and
    the export both carry a bias), and the two runtime scalars.
    """

    alpha = float(interaction["alpha"])
    beta = float(interaction["beta"])
    errors = {}
    for name in legs:
        upstream_linear = interaction[_UPSTREAM_NAMES.get(name, name)]
        inverse_alpha = 1.0 / alpha if name == "linear_1" else 1.0
        expected = upstream_effective_weights(
            upstream_linear, inverse_alpha=inverse_alpha
        )
        actual, bias = arena_linear(pack, parameters, name)
        if actual.size:
            errors[name] = float(np.max(np.abs(actual - expected)))
        upstream_bias = np.asarray(
            upstream_linear.get("bias", {}).get("values", []), dtype=np.float64
        )
        if bias is not None and upstream_bias.size:
            errors[f"{name}.bias"] = float(
                np.max(np.abs(bias - upstream_bias * np.float64(inverse_alpha)))
            )
    offset = int(pack["normalization_offset"])
    errors["alpha"] = abs(float(parameters[offset]) - alpha)
    errors["density_scale"] = abs(float(parameters[offset + 1]) - beta / alpha)
    return errors


def assert_fold_relations(pack, parameters, interaction, *, legs, tolerance=None):
    """The arena must be upstream's own arrays, folded the way upstream folds.

    Returns the per-leg deviations.  Raises ``AssertionError`` naming the
    offending leg when the arena and upstream's own parameters disagree.
    """

    bound = _FOLD_TOLERANCE if tolerance is None else tolerance
    errors = fold_errors(pack, parameters, interaction, legs=legs)
    for leg, error in sorted(errors.items()):
        assert error <= bound, (
            f"the arena's {leg} deviates from upstream's own parameters by "
            f"{error:.3e} (tolerance {bound:.3e})"
        )
    return errors


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def upstream_export():
    """The generalized upstream MACE model and its export (upstream's own arrays).

    Upstream's block initializes its ``beta`` parameter to zero, which would
    make the derived ``beta/alpha`` scalar vacuous, so the model's own beta is
    set to the official omat_pbe value and the model is re-exported: the
    arrays on the upstream side of every comparison below are still upstream's
    own exported parameters.
    """

    node_parity._mace()
    import torch
    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data
    from test_mh1 import _make_generalized_mh1

    model, _data = _make_generalized_mh1(node_parity.QUALIFIED_SHAPE)
    for interaction in model.interactions:
        interaction.beta.data = torch.tensor(
            0.0788, dtype=interaction.beta.dtype, device=interaction.beta.device
        )
    return model, extract_mace_nonlinear_data(model)


@pytest.fixture(scope="module")
def arena(upstream_export):
    """The arena the compiled stage consumes, per layer."""

    _model, data = upstream_export
    arenas = {}
    for layer in (0, 1):
        pack = node_program_pack(data, layer)
        parameters, _product = packed_node_program_parameters(
            data, layer, precision="float64"
        )
        arenas[layer] = (pack, parameters)
    return arenas


# ---------------------------------------------------------------------------
# The backstop
# ---------------------------------------------------------------------------


def test_the_arena_density_path_arrays_are_upstreams_own_folded_arrays(
    arena, upstream_export
):
    """Every fold leg of the arena is upstream's own array, folded once."""

    _model, data = upstream_export
    for layer, legs in _FOLD_LEGS.items():
        pack, parameters = arena[layer]
        interaction = data["interactions"][layer]
        assert (
            float(interaction["alpha"]) != 1.0
        ), "the fixture's fold must be observable"
        errors = assert_fold_relations(pack, parameters, interaction, legs=legs)
        assert errors, "the check must measure something"
        # The fold is not a no-op: the arena's linear_1 is upstream's own
        # linear_1 divided by alpha, not upstream's own linear_1.
        upstream_linear = interaction["linear_1"]
        unfolded = upstream_effective_weights(upstream_linear)
        folded, _bias = arena_linear(pack, parameters, "linear_1")
        assert float(np.max(np.abs(folded - unfolded))) > 1e-3


@pytest.mark.parametrize("layer", (0, 1))
def test_the_fold_check_rejects_a_wrong_fold_factor(arena, upstream_export, layer):
    """A ``linear_1`` folded by another factor is rejected by name."""

    _model, data = upstream_export
    pack, parameters = arena[layer]
    interaction = data["interactions"][layer]
    perturbed = np.array(parameters, dtype=np.float64, copy=True)
    linear = pack["linears"]["linear_1"]
    offset = int(linear["weight_offset"])
    count = int(linear["weight_count"])
    perturbed[offset : offset + count] *= 1.01
    with pytest.raises(AssertionError, match=r"the arena's linear_1 deviates"):
        assert_fold_relations(pack, perturbed, interaction, legs=_FOLD_LEGS[layer])


@pytest.mark.parametrize("layer", (0, 1))
def test_the_fold_check_rejects_a_wrong_density_scale(arena, upstream_export, layer):
    """A ``beta/alpha`` derived from another beta is rejected by name."""

    _model, data = upstream_export
    pack, parameters = arena[layer]
    interaction = data["interactions"][layer]
    perturbed = np.array(parameters, dtype=np.float64, copy=True)
    perturbed[int(pack["normalization_offset"]) + 1] *= 1.01
    with pytest.raises(AssertionError, match=r"the arena's density_scale deviates"):
        assert_fold_relations(pack, perturbed, interaction, legs=_FOLD_LEGS[layer])


def test_the_fold_check_rejects_a_bias_that_was_not_folded():
    """A ``linear_1`` bias outside the divide is rejected by name.

    The MH-1 reduction refuses a nonzero interaction-linear bias, so the
    production fixture has no bias leg to compare; the check's bias leg is
    exercised here on a synthetic arena, where the weights are folded and
    the bias is not.
    """

    alpha = 4.0
    beta = 1.0
    weights = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    bias = np.array([0.5, -0.5], dtype=np.float64)
    pack = {
        "linears": {
            "linear_1": {
                "weight_offset": 0,
                "weight_count": 4,
                "bias_offset": 4,
                "bias_count": 2,
            }
        },
        "normalization_offset": 6,
    }
    interaction = {
        "alpha": alpha,
        "beta": beta,
        "linear_1": {
            "weight": {"values": weights.tolist()},
            "bias": {"values": bias.tolist()},
            "instructions": [{"path_shape": [2, 2], "path_weight": 1.0}],
        },
    }
    folded = np.concatenate(
        [
            weights / alpha,
            bias / alpha,
            [alpha, beta / alpha],
        ]
    )
    errors = assert_fold_relations(pack, folded, interaction, legs=("linear_1",))
    assert "linear_1.bias" in errors

    unfolded_bias = np.concatenate(
        [
            weights / alpha,
            bias,
            [alpha, beta / alpha],
        ]
    )
    with pytest.raises(AssertionError, match="linear_1.bias"):
        assert_fold_relations(pack, unfolded_bias, interaction, legs=("linear_1",))


def test_upstream_states_the_residual_after_the_division():
    """Upstream divides first and adds the residual after the divide.

    The harness states the density path in upstream's order (the residual
    outside the divide), so this pins that order to upstream's own source
    rather than to the harness's memory of it.
    """

    node_parity._mace()
    from mace.modules.blocks import RealAgnosticResidualNonLinearInteractionBlock

    source = inspect.getsource(RealAgnosticResidualNonLinearInteractionBlock.forward)
    division = source.index("self.beta + self.alpha")
    residual = source.index("message = message + node_feats_res")
    gate = source.index("self.equivariant_nonlin")
    assert division < residual < gate, (
        "upstream must divide by the density normalization, then add the "
        "residual, then apply the gate"
    )


# ---------------------------------------------------------------------------
# The gate's two layouts
# ---------------------------------------------------------------------------


def layout_permutation(irreps):
    """The index array that maps an ``ir_mul`` row onto the ``mul_ir`` row.

    Inside one irrep block the ``ir_mul`` order is (components first) and the
    ``mul_ir`` order is (multiplicities first), so the two differ by a
    permutation of the block's elements.  The array is the ``ir_mul`` index
    of every ``mul_ir`` element, so ``mul = ir[permutation]``; the inverse
    maps a ``mul_ir`` row back.
    """

    permutation = []
    offset = 0
    for block in irreps:
        multiplicity = int(block.mul)
        components = int(block.dim) // multiplicity
        for index in range(multiplicity):
            for component in range(components):
                permutation.append(offset + component * multiplicity + index)
        offset += int(block.dim)
    return np.asarray(permutation, dtype=np.int64)


def inverse_permutation(permutation):
    """The index array that maps a ``mul_ir`` row back onto the ``ir_mul`` row."""

    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(permutation.size, dtype=permutation.dtype)
    return inverse


def test_the_gate_layouts_carry_the_same_numbers(upstream_export):
    """Upstream's own gate agrees with itself in the two layouts.

    Upstream's block builds the gate in e3nn's ``mul_ir`` layout; the
    oracle re-instantiates upstream's own class in the ``ir_mul`` layout the
    staged rows use.  The two carry the same numbers, element for element,
    and this runs both so the claim is demonstrated rather than asserted.
    """

    node_parity._mace()
    import torch

    model, _data = upstream_export
    upstream_gate = model.interactions[0].equivariant_nonlin
    staged_gate = staged_layout_gate(upstream_gate)
    generator = np.random.default_rng(20251206)
    row = generator.normal(size=int(staged_gate.irreps_in.dim))
    row_ir = torch.as_tensor(row, dtype=torch.float64).reshape(1, -1)
    row_mul = row_ir[:, layout_permutation(staged_gate.irreps_in)]
    out_ir = staged_gate(row_ir).detach().numpy()
    out_mul = upstream_gate(row_mul).detach().numpy()
    out_from_mul = out_mul[
        :, inverse_permutation(layout_permutation(staged_gate.irreps_out))
    ]
    scale = max(1.0, float(np.max(np.abs(out_ir))))
    np.testing.assert_allclose(out_ir, out_from_mul, rtol=1e-13, atol=1e-13 * scale)


def test_the_ir_mul_gate_lines_up_with_the_staged_row(arena, upstream_export):
    """The gate's ``ir_mul`` input is the staged row, block for block.

    The oracle feeds the staged row to the gate unchanged, so the gate's
    input irreps must be the arena's ``linear_1`` output blocks, in the same
    order and with the same multiplicities.
    """

    model, _data = upstream_export
    staged_gate = staged_layout_gate(model.interactions[0].equivariant_nonlin)
    pack, _parameters = arena[0]
    blocks = pack["linears"]["linear_1"]["output_blocks"]
    gate_blocks = [(int(block.ir.l), int(block.mul)) for block in staged_gate.irreps_in]
    arena_blocks = [(int(block["l"]), int(block["multiplicity"])) for block in blocks]
    assert arena_blocks == gate_blocks
    assert int(staged_gate.irreps_in.dim) == int(
        pack["linears"]["linear_1"]["output_dimension"]
    )


def test_the_arena_parameters_are_not_the_module_registry(upstream_export, arena):
    """The arena's array does not stand in for the module's parameters.

    ``torch.nn.Module`` owns ``_parameters``; an arena array stored there
    breaks ``named_parameters()``, ``state_dict()`` and every attribute that
    falls through to ``nn.Module.__getattr__``.  The harness keeps the
    arena's array under its own name, so the module stays a module.
    """

    model, _data = upstream_export
    pack, parameters = arena[0]
    pack = dict(pack)
    pack["parameters"] = parameters
    harness = build_harness(model, 0, pack)
    assert harness.arena_parameters is parameters
    assert dict(harness.named_parameters()) == {}
    assert dict(harness.state_dict()) == {}
    assert harness._gate is not None
