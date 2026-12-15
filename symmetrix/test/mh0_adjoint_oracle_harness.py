"""An upstream-MACE oracle for the MH-0 staged route's arenas and adjoints.

The staged MH-0 route reuses dead forward slabs for adjoint storage
(``execution_mh0_state_policy="reuse-adjoints-v1"``).  The evidence for those
bindings is the lockstep comparison against the native whole-module
evaluator, which is this repository's own code.  This harness states the same
computation on upstream MACE torch instead, so every bound adjoint can be
compared with an autograd gradient of upstream's own modules.

The two-layer route
-------------------
Upstream ``ScaleShiftMACE`` with a ``RealAgnosticInteractionBlock`` first
layer and a ``RealAgnosticResidualInteractionBlock`` second layer.  Measured
on an exported upstream model, the staged arenas are these upstream tensors:

===============  ==========================================================
staged arena     upstream tensor
===============  ==========================================================
``phi0``         per receiver and source species, the sum over incoming
                 edges of the radial MLP's hidden activations times the
                 spherical harmonics
``a0``           ``interactions[0]`` return value, ``(l, m, channel)``
``m0``           ``products[0].symmetric_contractions`` output, before the
                 product's update linear (``h1_affine_mode="m0_composite"``
                 folds that linear into the H1 table)
``h1``           ``interactions[1].linear_up`` applied to ``products[0]``'s
                 full output
``phi1``         ``interactions[1].conv_tp`` output, scattered to the
                 receiver, split by tensor-product instruction
``a1``           ``interactions[1]`` message, ``(l, m, channel)``
``m1``           ``products[1].symmetric_contractions`` output, before the
                 update linear and the self connection
===============  ==========================================================

``node_energies`` is upstream's ``atomic_energies_fn`` plus ``scale_shift``
of the two readouts.

Where the harness gets its independence
---------------------------------------
* Every stage body calls upstream's own modules: ``radial_embedding``,
  ``spherical_harmonics``, ``conv_tp_weights``, ``linear_up``, ``conv_tp``,
  ``linear``, ``skip_tp``, ``reshape_irreps``, ``symmetric_contractions``,
  the readouts, ``atomic_energies_fn`` and the ``scale_shift`` buffers.
* The scalars come from upstream's own parameters (``avg_num_neighbors``,
  ``scale``, ``shift``), never from the staged packet's reduced arenas: a
  scalar recovered from the arena cancels algebraically and checks nothing.
* The adjoints are autograd gradients, not transcriptions of the rendered
  reverse bodies.

What the harness had to borrow
------------------------------
* Upstream's ``forward`` methods have no seam for an intermediate arena, so
  each stage body restates upstream's forward with the seam exposed.  The
  harness tests pin every restated body to the unmodified upstream block.
* ``phi0`` is not an upstream tensor: upstream contracts per edge and then
  scatters, the staged route aggregates first and then contracts.  The
  harness re-associates upstream's own two radial layers into that order
  (``OracleFirstInteraction.a0_from_phi0``).  The re-association is checked
  against the unmodified upstream block, and the staged ``a0`` is compared
  with it directly.
* The staged layouts (slab offsets, ``(m, channel)`` against upstream's
  ``(channel, m)``) are read with explicit index formulas.

Out of reach
------------
* The released density-normalized checkpoints (``mace-mpa-0-medium`` and
  ``mace-omat-0-medium``: ``RealAgnosticDensity*`` blocks, Agnesi distance
  transform, a ZBL term).  Measured on the pinned MPA-0 checkpoint: the
  staged ``a0``/``a1`` arenas are the interaction outputs *before* the
  ``/ (density + 1)`` division, which the M stages apply at their input, and
  ``node_energies`` carries ZBL.  That route needs its own seam set.
* The single-layer and MACEField routes.
* Forces and stress (the harness consumes edge geometry, not positions).
* The spline tabulation of the radial MLP: the staged ``phi0`` carries the
  tabulated activations, the harness evaluates the MLP.
* The fixture is a seeded in-memory checkpoint of the MH-0 architecture.
  The staged R1 kernel requires a channel count that is a multiple of 32,
  which the two-channel models of ``test_extract_mace_data`` are not.
"""

from __future__ import annotations

import numpy as np
import pytest

try:
    import mace  # noqa: F401  (sets e3nn's weights-only policy)
    import torch
    from mace.modules.blocks import (
        EquivariantProductBasisBlock,
        RealAgnosticInteractionBlock,
        RealAgnosticResidualInteractionBlock,
    )
    from mace.modules.utils import scatter_sum
except ImportError as exc:  # pragma: no cover - exercised by the skip path
    torch = None
    # Allow collection without MACE; harness construction checks availability.
    EquivariantProductBasisBlock = object
    RealAgnosticInteractionBlock = object
    RealAgnosticResidualInteractionBlock = object
    scatter_sum = None
    mace_import_error = exc
else:
    mace_import_error = None

#: The forward arenas the staged two-layer route produces, in stage order.
ARENAS = ("phi0", "a0", "m0", "h1", "phi1", "a1", "m1")

#: The adjoints ``visit_foundation_reuse_pairs`` binds on the two-layer route.
BOUND_ADJOINTS = ("phi0_adj", "a0_adj", "a1_adj", "phi1_adj", "h1_adj", "m0_adj")


def require_mace_torch() -> None:
    """Skip the calling test when upstream MACE torch is not importable."""

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


# ---------------------------------------------------------------------------
# The staged layouts
# ---------------------------------------------------------------------------


class StagedLayout:
    """Readers for the staged arenas, in the harness's node-ordered layout."""

    def __init__(
        self,
        *,
        nodes,
        channels,
        active_types,
        basis,
        paths_per_l,
        row_to_node,
        type_to_active,
    ):
        self.nodes = int(nodes)
        self.channels = int(channels)
        self.active_types = int(active_types)
        self.basis = int(basis)
        self.paths_per_l = [int(value) for value in paths_per_l]
        self.row_to_node = np.asarray(row_to_node, dtype=np.int64)
        self.type_to_active = np.asarray(type_to_active, dtype=np.int64)
        if not np.array_equal(self.type_to_active, np.arange(self.active_types)):
            raise ValueError(
                "the oracle reads a model exported for every element; a "
                "species subset is not supported"
            )
        self.node_of_row = np.argsort(self.row_to_node)
        self.paths = int(sum(self.paths_per_l))
        self._path_base = [sum(self.paths_per_l[:l]) for l in range(5)]
        widths = [
            (2 * l + 1) * p * self.channels for l, p in enumerate(self.paths_per_l)
        ]
        self._phi1_slab = np.concatenate([[0], np.cumsum(widths)]) * self.nodes

    def _slab(self, flat, l):
        """One angular slab -> ``[row, 2l+1, channel]``."""

        out = np.zeros((self.nodes, 2 * l + 1, self.channels))
        for row in range(self.nodes):
            for m in range(2 * l + 1):
                base = (
                    self.nodes * l * l * self.channels
                    + (row * (2 * l + 1) + m) * self.channels
                )
                out[row, m] = flat[base : base + self.channels]
        return out

    def _by_node(self, rows):
        return rows[self.node_of_row]

    def read(self, name, flat):
        """One staged arena or adjoint -> the harness layout, node-ordered."""

        flat = np.asarray(flat, dtype=np.float64)
        n, c, s, k = self.nodes, self.channels, self.active_types, self.basis
        if name in ("phi0", "phi0_adj"):
            out = np.zeros((n, 16, s, k))
            for l in range(4):
                for row in range(n):
                    for m in range(2 * l + 1):
                        for species in range(s):
                            base = (
                                n * l * l * s * k
                                + ((row * (2 * l + 1) + m) * s + species) * k
                            )
                            out[row, l * l + m, species] = flat[base : base + k]
            return self._by_node(out)
        if name in ("a0", "a1", "a0_adj", "a1_adj"):
            return self._by_node(
                np.concatenate([self._slab(flat, l) for l in range(4)], axis=1)
            )
        if name in ("m0", "h1", "m0_adj", "h1_adj"):
            return self._by_node(
                np.concatenate([self._slab(flat, l) for l in (0, 1)], axis=1)
            )
        if name in ("phi1", "phi1_adj"):
            out = np.zeros((n, 16, self.paths, c))
            for l, count in enumerate(self.paths_per_l):
                width = count * c
                for row in range(n):
                    for m in range(2 * l + 1):
                        base = self._phi1_slab[l] + (row * (2 * l + 1) + m) * width
                        for p in range(count):
                            path = self._path_base[l] + p
                            out[row, l * l + m, path] = flat[
                                base + p * c : base + (p + 1) * c
                            ]
            return self._by_node(out)
        # The readout's scalar seeds are per node and channel, row-ordered.
        if name in ("m1", "m1_adj", "m0_scalar_adj"):
            return self._by_node(flat.reshape(n, c))
        raise KeyError(f"no staged layout for {name!r}")


# ---------------------------------------------------------------------------
# Layouts: upstream stores ``(l, channel, m)`` per l block and the staged
# route ``(l, m, channel)``; the harness uses the staged order, node-ordered.
# ---------------------------------------------------------------------------


def _upstream_to_lm(flat, ls=(0, 1, 2, 3)):
    """Upstream ``[node, l-blocks]`` -> ``[node, lm, channel]``."""

    nodes = flat.shape[0]
    channels = flat.shape[1] // sum(2 * l + 1 for l in ls)
    blocks = [
        flat[:, l * l * channels : (l + 1) * (l + 1) * channels]
        .reshape(nodes, channels, 2 * l + 1)
        .transpose(1, 2)
        for l in ls
    ]
    return torch.cat(blocks, dim=1)


def _lm_to_upstream(lm, ls=(0, 1, 2, 3)):
    """The inverse of ``_upstream_to_lm``."""

    blocks, base = [], 0
    for l in ls:
        blocks.append(
            lm[:, base : base + 2 * l + 1].transpose(1, 2).reshape(lm.shape[0], -1)
        )
        base += 2 * l + 1
    return torch.cat(blocks, dim=1)


def _adopt(block, subclass, **attachments):
    """An upstream block seen as its oracle subclass, sharing its parameters."""

    view = subclass.__new__(subclass)
    torch.nn.Module.__init__(view)
    view.__dict__.update(block.__dict__)
    for name, module in attachments.items():
        setattr(view, name, module)
    return view


class OracleFirstInteraction(RealAgnosticInteractionBlock):
    """Upstream's first interaction with ``phi0`` as the seam."""

    def bind(self):
        layers = list(self.conv_tp_weights._modules.values())
        if len(layers) != 2 or layers[1].act is not None:
            raise ValueError(
                "the staged R0 route needs a two-layer radial MLP whose last "
                "layer has no activation"
            )
        self.layers = layers
        return self

    def hidden_width(self):
        """The radial MLP's hidden width: the staged ``r0_basis``."""

        return int(self.conv_tp_weights.hs[1])

    def hidden_layer(self, edge_feats):
        """Upstream's first radial layer: the activations ``r0_forward`` tabs."""

        return self.layers[0](edge_feats)

    def aggregate(self, hidden, edge_attrs, edge_index, node_attrs):
        """``phi0[node, lm, species, k] = sum of h_k(r) Y_lm over incoming edges."""

        per_edge = torch.einsum(
            "es,ek,el->elsk", node_attrs[edge_index[0]], hidden, edge_attrs
        )
        shape = (node_attrs.shape[0], edge_attrs.shape[1]) + per_edge.shape[2:]
        return torch.zeros(shape, dtype=hidden.dtype).index_add_(
            0, edge_index[1], per_edge
        )

    def fold_tables(self):
        """The two upstream layers the staged R0 GEMM folds, as matrices.

        Both are upstream layers evaluated on basis vectors, so their own
        variance scalings apply: ``radial[k, o]`` is the second radial layer
        and ``embedding[species, channel]`` is ``linear_up`` composed with the
        node embedding.
        """

        dtype = next(self.parameters()).dtype
        radial = self.layers[1](torch.eye(self.hidden_width(), dtype=dtype))
        elements = self.node_embedding.linear.irreps_in.count("0e")
        embedding = self.linear_up(
            self.node_embedding(torch.eye(elements, dtype=dtype))
        )
        return radial, embedding

    def a0_from_phi0(self, phi0, node_attrs):
        """``a0`` from an injected ``phi0``: upstream's fold, re-associated."""

        radial, embedding = self.fold_tables()
        channels = embedding.shape[1]
        blocks, offset = [], 0
        for l in range(4):
            weight = radial[:, offset : offset + channels]  # [k, channel]
            offset += channels
            slab = phi0[:, l * l : (l + 1) * (l + 1)]  # [node, m, species, k]
            mixed = torch.einsum("nmsk,kc->nmsc", slab, weight)
            blocks.append(
                torch.einsum("nmsc,sc->ncm", mixed, embedding).reshape(
                    phi0.shape[0], -1
                )
            )
        message = self.linear(torch.cat(blocks, dim=1)) / self.avg_num_neighbors
        return _upstream_to_lm(self.skip_tp(message, node_attrs))


class OracleProduct(EquivariantProductBasisBlock):
    """Upstream's product block with the contraction output exposed."""

    def contraction(self, node_feats, node_attrs):
        """Upstream's symmetric contraction: the staged ``m0``/``m1`` arena."""

        return self.symmetric_contractions(node_feats, node_attrs)

    def update(self, contracted, sc):
        """Upstream's update linear plus self connection."""

        out = self.linear(contracted)
        if self.use_sc and sc is not None:
            out = out + sc
        return out


class OracleResidualInteraction(RealAgnosticResidualInteractionBlock):
    """Upstream's residual interaction with the per-path messages exposed."""

    def bind(self):
        conv = self.conv_tp
        self.output_l = [conv.irreps_out[ins.i_out].ir.l for ins in conv.instructions]
        if sorted(ins.i_out for ins in conv.instructions) != list(
            range(len(conv.irreps_out))
        ):
            raise ValueError(
                "the oracle needs one output irrep per tensor-product instruction"
            )
        widths = [
            conv.irreps_out[i].mul * conv.irreps_out[i].ir.dim
            for i in range(len(conv.irreps_out))
        ]
        self.offsets = np.concatenate([[0], np.cumsum(widths)])
        self.channels = int(conv.irreps_out[0].mul)
        self.paths_per_l = [self.output_l.count(l) for l in range(4)]
        # Path index of every instruction: per l, in instruction order.
        seen = {}
        self.path_index = []
        for l in self.output_l:
            self.path_index.append(sum(self.paths_per_l[:l]) + seen.get(l, 0))
            seen[l] = seen.get(l, 0) + 1
        return self

    def skip(self, node_feats, node_attrs):
        return self.skip_tp(node_feats, node_attrs)

    def messages(self, h1, edge_attrs, edge_feats, edge_index, cutoff=None):
        """Upstream's ``conv_tp`` on an injected ``h1``: the per-edge messages."""

        weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            weights = weights * cutoff
        return self.conv_tp(h1[edge_index[0]], edge_attrs, weights)

    def split_paths(self, messages, edge_index, nodes):
        """Scatter the per-edge messages and split by instruction: ``phi1``."""

        aggregated = scatter_sum(messages, edge_index[1], dim=0, dim_size=nodes)
        out = torch.zeros(
            (nodes, 16, len(self.output_l), self.channels), dtype=messages.dtype
        )
        for index, l in enumerate(self.output_l):
            block = aggregated[:, self.offsets[index] : self.offsets[index + 1]]
            out[:, l * l : (l + 1) * (l + 1), self.path_index[index]] = block.reshape(
                nodes, self.channels, 2 * l + 1
            ).transpose(1, 2)
        return out

    def assemble(self, phi1):
        """The inverse of ``split_paths``: ``phi1`` back to upstream's layout."""

        pieces = []
        for index, l in enumerate(self.output_l):
            slab = phi1[:, l * l : (l + 1) * (l + 1), self.path_index[index]]
            pieces.append(slab.transpose(1, 2).reshape(phi1.shape[0], -1))
        return torch.cat(pieces, dim=1)

    def message(self, phi1):
        """Upstream's scatter-then-``linear`` on an injected ``phi1``.

        The scatter is linear, so scattering each instruction's block and
        concatenating the assembled ``phi1`` is the tensor upstream scatters.
        """

        return _upstream_to_lm(
            self.linear(self.assemble(phi1)) / self.avg_num_neighbors
        )


# ---------------------------------------------------------------------------
# The harness
# ---------------------------------------------------------------------------


class Mh0AdjointOracle:
    """The upstream two-layer model with every staged arena as an injection."""

    def __init__(self, model, geometry):
        require_mace_torch()
        if len(model.interactions) != 2:
            raise ValueError("the oracle covers the two-layer MH-0 route only")
        self.model = model
        self.geometry = geometry
        self.first = _adopt(
            model.interactions[0],
            OracleFirstInteraction,
            node_embedding=model.node_embedding,
        ).bind()
        self.second = _adopt(model.interactions[1], OracleResidualInteraction).bind()
        self.products = [_adopt(product, OracleProduct) for product in model.products]
        self.nodes = geometry["node_attrs"].shape[0]
        self.channels = self.second.channels
        self.paths_per_l = self.second.paths_per_l
        self.paths = len(self.second.output_l)

    def forward(self, injections=None):
        """Run the upstream chain; return the arena taps and the leaf inputs.

        ``injections`` maps an arena name to a tensor in the harness layout.
        An injected arena is a leaf, so autograd through the rest of the
        chain is the adjoint of the stage that consumes it.
        """

        injections = {
            name: value
            for name, value in (injections or {}).items()
            if value is not None
        }
        model, geometry = self.model, self.geometry
        node_attrs, edge_index = geometry["node_attrs"], geometry["edge_index"]
        edge_attrs = model.spherical_harmonics(geometry["vectors"])
        edge_feats, cutoff = model.radial_embedding(
            geometry["lengths"], node_attrs, edge_index, model.atomic_numbers
        )
        taps, leaves = {}, {}

        def stage(name, compute):
            if name in injections:
                value = injections[name].detach().clone().requires_grad_(True)
                leaves[name] = value
            else:
                value = compute()
            taps[name] = value
            return value

        hidden = self.first.hidden_layer(edge_feats)
        phi0 = stage(
            "phi0",
            lambda: self.first.aggregate(hidden, edge_attrs, edge_index, node_attrs),
        )
        a0 = stage("a0", lambda: self.first.a0_from_phi0(phi0, node_attrs))
        product0, product1 = self.products
        m0 = stage(
            "m0",
            lambda: _upstream_to_lm(
                product0.contraction(
                    self.first.reshape(_lm_to_upstream(a0)), node_attrs
                ),
                (0, 1),
            ),
        )
        m0_updated = product0.update(_lm_to_upstream(m0, (0, 1)), None)
        h1 = stage(
            "h1",
            lambda: _upstream_to_lm(self.second.linear_up(m0_updated), (0, 1)),
        )
        sc1 = self.second.skip(m0_updated, node_attrs)
        phi1 = stage(
            "phi1",
            lambda: self.second.split_paths(
                self.second.messages(
                    _lm_to_upstream(h1, (0, 1)),
                    edge_attrs,
                    edge_feats,
                    edge_index,
                    cutoff,
                ),
                edge_index,
                self.nodes,
            ),
        )
        a1 = stage("a1", lambda: self.second.message(phi1))
        m1 = stage(
            "m1",
            lambda: product1.contraction(
                self.second.reshape(_lm_to_upstream(a1)), node_attrs
            ).reshape(self.nodes, self.channels),
        )
        m1_updated = product1.update(m1, sc1)
        inter = model.readouts[0](m0_updated) + model.readouts[1](m1_updated)
        # Upstream's energy tail: the atomic baseline plus the scaled, shifted
        # readout sum. The scalars are upstream's own ``scale_shift`` buffers.
        taps["node_energies"] = (
            model.atomic_energies_fn(node_attrs).reshape(self.nodes)
            + model.scale_shift.scale * inter.reshape(self.nodes)
            + model.scale_shift.shift
        )
        return taps, leaves

    def arena_adjoint(self, name, injected):
        """``d(sum node_energies)/d(arena)`` with that arena injected as a leaf."""

        taps, leaves = self.forward({name: injected})
        (gradient,) = torch.autograd.grad(taps["node_energies"].sum(), leaves[name])
        return {"adjoint": gradient.detach(), "taps": taps}

    def m0_adjoints(self, injected):
        """The staged split of ``dE/dm0``: the H1 leg and the readout leg.

        The staged route binds ``m0_adj`` to the H1 leg only; the readout's
        direct dependence on ``m0`` travels separately as ``m0_scalar_adj``
        and joins ``a0_adj`` in ``m0_reverse``.
        """

        taps, leaves = self.forward({"m0": injected})
        leaf = leaves["m0"]
        energy = taps["node_energies"].sum()
        (total,) = torch.autograd.grad(energy, leaf, retain_graph=True)
        (h1_bar,) = torch.autograd.grad(energy, taps["h1"], retain_graph=True)
        (h1_leg,) = torch.autograd.grad(taps["h1"], leaf, h1_bar)
        readout_leg = (total - h1_leg).detach()
        return {
            "h1_leg": h1_leg.detach(),
            "readout_leg": readout_leg,
            # The readouts see scalars only, so this is the leg the staged
            # ``m0_scalar_adj`` carries; its l > 0 components are zero.
            "readout_scalar": readout_leg[:, 0, :],
            "total": total.detach(),
            "taps": taps,
        }


def build_oracle(model, geometry) -> Mh0AdjointOracle:
    """Build the oracle for one upstream two-layer model and one edge graph."""

    require_mace_torch()
    return Mh0AdjointOracle(model, geometry)
