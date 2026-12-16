"""An upstream-MACE oracle for the MH-1 node program's density adjoint.

The staged node program states its density path in a folded spelling: its
``linear_1`` arena weights and bias already carry ``1/alpha``, and its second
runtime scalar is ``beta/alpha``, so the node program divides by
``1 + (beta/alpha) * density``.  Upstream MACE states the same path as

    message = (linear_1(messages) + bias) / (alpha + beta * density) + residual

with the fold undone.  A torch *transcription* of the staged descriptor cannot
catch a conceptual error in that folding: both sides would compute the same
wrong function.  This harness states the density path in upstream's *shape*
and differentiates it with autograd.

Where the harness gets its independence
---------------------------------------
* The gate is upstream's own ``GatedEquivariantBlock`` (mace-field's
  gate), re-instantiated in the ``ir_mul`` layout the staged node program
  stores its rows in.  Upstream's block builds the same gate in the
  ``mul_ir`` layout; the two layouts carry the same numbers, and the
  ``ir_mul`` one lines up with the staged row element for element.
* The two linear layers are evaluated as plain per-path matrix products
  rather than through the staged emitter's packed ``ir_mul`` machinery.
* The density adjoint is obtained by autograd, so it is not a transcription
  of the rendered reverse bodies.

What the harness does *not* certify
-----------------------------------
The density normalization is upstream's *shape* with the **arena's** scalars,
and the ``alpha`` in front of the row cancels identically against the
``alpha`` in the divisor:

    (alpha * row) / (alpha + (beta/alpha) * alpha * density)
        == row / (1 + (beta/alpha) * density)

which is the staged program's own folded spelling.  The harness and the
compiled stage therefore read the same arena arrays and the same derived
scalar, and a wrongly folded ``linear_1`` (a fold by another factor, a
folded bias that should not be folded, a wrong ``beta/alpha``) is invisible
to it: both sides move together.

So the harness certifies the density path's *formula and gradient as the
emitter spells them* -- upstream's shape, upstream's gate, upstream's
autograd -- and it certifies them *directly*, through the forward
cross-check against the compiled stage's arenas and the adjoint comparison.
It does not certify the reduction's ``1/alpha`` fold.  The fold is certified
against upstream's own parameters by the density-fold backstop
(``symmetrix/test/test_mh1_density_oracle_independence.py``), and the
reduction end to end by the whole-model upstream parity
(``symmetrix/test/test_mh1.py``).

What upstream does *not* expose
-------------------------------
Upstream MACE computes the node density internally: the interaction block
runs ``density_fn`` on the neighbour radial features and scatters the result
onto the receivers, and the block's forward consumes the density in the
normalization above.  There is no upstream seam that accepts a per-node
density tensor, so the density cannot be injected at upstream's own boundary
without reimplementing the radial basis that produces it.  The harness
therefore injects at the lowest level upstream exposes: the normalization
that *consumes* the density.

Upstream's ``forward`` cannot be reused verbatim either: it also computes the
messages (the symmetric contraction) and the density itself, while the staged
node program takes the messages and the density as inputs.  The harness
re-implements that one node-level sequence and calls upstream's own gate for
it.  The staged node program's weights are the arena's *reduced* MH-1
arrays, so the harness evaluates the linear layers against the arrays the
compiled stage uses.  Those arrays are upstream's own exported weights --
each times the export's per-path weight, ``linear_1`` additionally folded
by ``1/alpha`` -- except layer 1's ``linear_up``, which is the composed
``H1_weights`` table (M2.2) and not an upstream per-block array.  The fold
relation is certified by ``test_mh1_density_oracle_independence.py``.

The product tree is the one part that is *not* independent: its plan is model
data that the compiled stage also consumes, so a conceptual error in the tree
plan itself stays outside this harness's reach.  The density path -- the
quantity under test -- does not go through the tree plan, only through the
tree's local derivative.
"""

from __future__ import annotations

import numpy as np
import pytest

try:
    import torch
    from mace.modules.blocks import RealAgnosticResidualNonLinearInteractionBlock
except ImportError as exc:  # pragma: no cover - exercised by the skip path
    torch = None
    # Allow collection without MACE; build_harness checks availability.
    RealAgnosticResidualNonLinearInteractionBlock = object
    mace_import_error = exc
else:
    mace_import_error = None


def require_mace_torch() -> None:
    """Skip the calling test when upstream MACE torch is not importable."""

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _to_torch(values):
    if isinstance(values, torch.Tensor):
        return values.to(torch.float64)
    return torch.as_tensor(np.asarray(values, dtype=np.float64))


# ---------------------------------------------------------------------------
# The linear layers
# ---------------------------------------------------------------------------


def linear_forward(linear, parameters, row):
    """One linear layer of the staged node program, in torch.

    The staged node program stores its rows per irrep as components first and
    multiplicities second, and packs a path's weights as ``(source, target)``.
    This evaluates the same product path by path, without the emitted
    ``ir_mul`` machinery, and stays differentiable in the row.
    """

    row = _to_torch(row)
    total = torch.zeros(
        (row.shape[0], int(linear["output_dimension"])), dtype=torch.float64
    )
    for path in linear["instructions"]:
        input_block = linear["input_blocks"][int(path["input_block"])]
        output_block = linear["output_blocks"][int(path["output_block"])]
        in_mul = int(input_block["multiplicity"])
        out_mul = int(output_block["multiplicity"])
        width = int(input_block["components"])
        in_base = int(input_block["offset"])
        out_base = int(output_block["offset"])
        offset = int(linear["weight_offset"]) + int(path["weight_offset"])
        weights = _to_torch(parameters[offset : offset + in_mul * out_mul]).reshape(
            in_mul, out_mul
        )
        factors = row[:, in_base : in_base + width * in_mul].reshape(
            row.shape[0], width, in_mul
        )
        block = torch.einsum("nwi,io->nwo", factors, weights).reshape(
            row.shape[0], width * out_mul
        )
        index = torch.arange(out_base, out_base + width * out_mul)
        total = total.index_add(1, index, block)
    packed_base = 0
    for block in linear["output_blocks"]:
        multiplicity = int(block["multiplicity"])
        width = int(block["components"])
        base = int(block["offset"])
        index = torch.arange(base, base + multiplicity * width)
        values = total.index_select(1, index)
        if int(linear["bias_count"]) and int(block["l"]) == 0:
            values = values + _packed_table(
                parameters,
                int(linear["bias_offset"]) + packed_base,
                multiplicity,
                width,
            )
        if int(linear["mask_count"]):
            values = values * _packed_table(
                parameters,
                int(linear["mask_offset"]) + packed_base,
                multiplicity,
                width,
            )
        total = total.index_copy(1, index, values)
        packed_base += multiplicity * width
    return total


def _packed_table(parameters, offset, multiplicity, width):
    """One packed bias/mask slab in the emitted element order."""

    values = _to_torch(parameters[offset : offset + multiplicity * width])
    return values.reshape(multiplicity, width).t().reshape(-1)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def staged_layout_gate(gate_module):
    """Upstream's gated nonlinearity in the staged node program's layout.

    Upstream's block builds the gate in e3nn's ``mul_ir`` layout; the staged
    node program stores its rows in ``ir_mul``.  The gate's own numbers are
    the same in both layouts, so the harness re-instantiates upstream's gate
    class with the ``ir_mul`` layout and feeds it the staged row unchanged.
    """

    from mace.modules.gate import GatedEquivariantBlock

    return GatedEquivariantBlock(
        irreps_scalars=gate_module.irreps_scalars,
        act_scalars=[gate_module._act_scalar],
        irreps_gates=gate_module.irreps_gates,
        act_gates=[gate_module._act_gate],
        irreps_gated=gate_module.irreps_gated,
        layout="ir_mul",
    )


# ---------------------------------------------------------------------------
# The product tree
# ---------------------------------------------------------------------------


def product_tree_forward(pack, interaction_output, species=None):
    """The staged node program's product tree, evaluated in torch.

    The tree data is the model's exported symmetric-contraction plan: the
    products, their coefficients, the basis and the per-species weights.  The
    evaluation is a per-channel quadratic form over the interaction output's
    components, weighted by the species' basis rows.
    """

    product = pack["product"]
    tree = pack["product_tree"]
    weights = _to_torch(pack["product_weights"])
    row = interaction_output.reshape(-1, int(product["input_dimension"]))
    if species is None:
        species = np.zeros(row.shape[0], dtype=np.int64)
    species = torch.as_tensor(np.asarray(species, dtype=np.int64)).reshape(-1)
    channels = int(tree["channels"])
    num_values = int(tree["num_values"])
    num_m = int(tree["num_m"])
    output_components = int(tree["output_components"])
    total = torch.zeros(
        (row.shape[0], int(product["output_dimension"])), dtype=torch.float64
    )
    angular_layout = [int(value) for value in product["angular_layout"]]
    for channel in range(channels):
        values = []
        for index in range(int(tree["input_components"])):
            values.append(row[:, angular_layout[index] + channel])
        for index in range(int(tree["input_components"]), num_values):
            values.append(torch.zeros(row.shape[0], dtype=torch.float64))
        for (destination, left, right), coefficient in zip(
            tree["products"], tree["coefficients"], strict=True
        ):
            values[int(destination)] = (
                values[int(destination)]
                + (float(coefficient) * values[int(left)]) * values[int(right)]
            )
        sums = [[] for _ in range(output_components)]
        for entry_index, (output_start, value_start, width) in enumerate(tree["basis"]):
            weight = weights[(species * num_m + entry_index) * channels + channel]
            for offset in range(int(width)):
                sums[int(output_start) + offset].append(
                    weight * values[int(value_start) + offset]
                )
        for component in range(output_components):
            accumulated = torch.zeros(row.shape[0], dtype=torch.float64)
            for term in sums[component]:
                accumulated = accumulated + term
            index = int(product["components"][component]["output_component_offset"]) + (
                channel
            )
            total[:, index] = accumulated
    return total


# ---------------------------------------------------------------------------
# The harness
# ---------------------------------------------------------------------------


class Mh1DensityOracleBlock(RealAgnosticResidualNonLinearInteractionBlock):
    """The upstream MACE interaction block with an injectable node density.

    The instance borrows the upstream block's own gated nonlinearity and adds
    the node-program view of it: the messages and the density arrive as
    inputs, and the three node-program taps come back as tensors.  The
    normalization's scalars come from the *arena*, not from the upstream
    block -- see the module docstring for what that does and does not
    certify.
    """

    def __init__(self, interaction, *, pack, parameters=None):
        torch.nn.Module.__init__(self)
        self.pack = pack
        # Upstream's own gated nonlinearity, in the staged row layout.  The
        # upstream block's own ``linear_1``/``linear_2`` are *not* borrowed:
        # the staged node program runs the reduced MH-1 arrays, which are not
        # upstream's per-block weights.
        self._gate = staged_layout_gate(interaction.equivariant_nonlin)
        self._arena_parameters = parameters

    # -- the arena's parameters -------------------------------------------

    @property
    def arena_parameters(self):
        """The arena's packed parameters (weights, masks, alpha, beta/alpha).

        The name says what it is: the *arena's* array, not this module's
        parameter registry (``torch.nn.Module`` owns ``_parameters``).
        """

        if self._arena_parameters is None:
            packed = self.pack.get("parameters")
            if packed is None:
                raise ValueError(
                    "the harness needs the arena's packed parameters: pass "
                    "parameters=... or carry them in the pack"
                )
            self._arena_parameters = packed
        return self._arena_parameters

    # -- the arena's normalization ---------------------------------------

    @property
    def alpha(self):
        """The arena's ``alpha``: the divisor the reduction folds into the row."""

        offset = int(self.pack["normalization_offset"])
        return float(self.arena_parameters[offset])

    @property
    def density_scale(self):
        """The arena's derived ``beta/alpha`` scalar."""

        offset = int(self.pack["normalization_offset"])
        return float(self.arena_parameters[offset + 1])

    @property
    def beta(self):
        """The arena's ``beta``, recovered from its folded ``beta/alpha``."""

        return self.density_scale * self.alpha

    # -- the node-program forward ----------------------------------------

    def forward(
        self,
        messages,
        density,
        residual=None,
        species=None,
        *,
        residual_inside_division=False,
    ):
        """The node-program forward with an injected ``density``.

        ``messages`` and ``residual`` are staged-layout rows per node; the
        returned taps are the node program's ``gate_input`` (the row the gate
        consumes), ``interaction_output`` (after the second linear) and
        ``layer_output`` (after the product tree).

        ``residual_inside_division`` states the *wrong* spelling -- the
        residual divided with the row instead of added after the divide -- and
        exists only so the can-red gate can show that the forward
        cross-check rejects it.  Upstream's own order is pinned by
        ``test_mh1_density_oracle_independence.py``.
        """

        density = _to_torch(density).reshape(-1)
        rows = _to_torch(messages).reshape(
            -1, int(self.pack["linears"]["linear_1"]["input_dimension"])
        )
        raw = linear_forward(
            self.pack["linears"]["linear_1"], self.arena_parameters, rows
        )
        # Upstream's spelling of the normalization: the row over
        # ``alpha + beta * density``, with the residual added after the
        # divide.  The ``alpha`` in front of the row undoes the reduction's
        # ``1/alpha`` fold -- but it cancels against the ``alpha`` in the
        # divisor, so the expression is the staged program's own folded
        # spelling ``row / (1 + (beta/alpha) * density)``.  The harness
        # therefore states the density path in upstream's *shape* and cannot
        # see a wrong fold; the fold is certified against upstream's own
        # parameters by ``test_mh1_density_oracle_independence.py``.
        normalization = self.alpha + self.beta * density.reshape(-1, 1)
        unfolded = self.alpha * raw
        if residual is not None:
            residual = _to_torch(residual).reshape(density.shape[0], -1)
            residual = torch.nn.functional.pad(
                residual, (0, unfolded.shape[1] - residual.shape[1])
            )
        if residual_inside_division:
            gate_input = (
                unfolded + residual if residual is not None else unfolded
            ) / normalization
        else:
            gate_input = unfolded / normalization
            if residual is not None:
                gate_input = gate_input + residual
        gated = self._gate(gate_input)
        interaction_output = linear_forward(
            self.pack["linears"]["linear_2"], self.arena_parameters, gated
        )
        layer_output = product_tree_forward(self.pack, interaction_output, species)
        return {
            "gate_input": gate_input,
            "interaction_output": interaction_output,
            "layer_output": layer_output,
        }

    def density_adjoint(
        self,
        messages,
        density,
        residual=None,
        species=None,
        *,
        residual_inside_division=False,
    ):
        """``d(sum(layer_output))/d(node_density)`` by torch autograd."""

        density = _to_torch(density).reshape(-1).clone()
        density.requires_grad_(True)
        taps = self.forward(
            messages,
            density,
            residual,
            species,
            residual_inside_division=residual_inside_division,
        )
        (gradient,) = torch.autograd.grad(taps["layer_output"].sum(), density)
        return {
            "density_adjoint": gradient.detach(),
            "gate_input": taps["gate_input"].detach(),
            "interaction_output": taps["interaction_output"].detach(),
            "layer_output": taps["layer_output"].detach(),
        }


def build_harness(model, layer, pack, *, parameters=None):
    """Build the harness for one layer of an upstream MACE model.

    The upstream block supplies the gated nonlinearity; the staged node
    program's reduced arrays (the arena) supply the linear layers, the
    product tree and the normalization's scalars.
    """

    require_mace_torch()
    return Mh1DensityOracleBlock(
        model.interactions[layer], pack=pack, parameters=parameters
    )
