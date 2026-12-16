"""An upstream-mace-field oracle for the foundation models' intermediates.

The staged and whole-module routes are extended to MACE foundation models,
and checking their intermediates needs reference numbers from upstream mace
torch. This harness states the computation through subclasses of mace-field
1.1.0's own classes: each block subclass runs upstream's forward in
upstream's order and records its internal tensors ("taps") alongside.

``adopt`` grafts the subclasses onto a released checkpoint by reusing the
checkpoint's own submodules (``__new__`` + ``Module.__init__`` +
``__dict__.update``), so parameter identity and the scripted e3nn ``Linear``
children are preserved. ``capture`` returns the required taps plus the five
properties as float64 arrays. The pin against the unmodified stock model --
``pin`` for the whole model, ``block_pin`` per layer -- is what makes the
recorded taps upstream truth rather than this harness's own restatement.

``FAULT_VARIANTS`` are test-only wrong spellings of the forward arithmetic.
Each must move the energy or the forces far past ``PIN_TOLERANCE``; a fault
that does not move the pin proves nothing. Only the nonlinear family's
``residual-inside-division`` changes upstream's order (the residual is
divided with the row instead of added after it); the others substitute a
divisor the family does not use, and ``density-on-plain`` builds its density
from the first Bessel channel because the plain family has no ``density_fn``.

The module imports cleanly without torch or mace so the test module collects
in a torch-free environment and every test skips through
``require_mace_field()``.
"""

from __future__ import annotations

import importlib.metadata

import numpy as np
import pytest

from symmetrix.oracle import math_required_tap_names

try:
    import mace  # noqa: F401  (sets e3nn's weights-only policy)
    import torch
    from mace.modules.blocks import (
        EquivariantProductBasisBlock,
        RadialEmbeddingBlock,
        RealAgnosticDensityInteractionBlock,
        RealAgnosticDensityResidualInteractionBlock,
        RealAgnosticInteractionBlock,
        RealAgnosticResidualInteractionBlock,
        RealAgnosticResidualNonLinearInteractionBlock,
    )
    from mace.modules.models import ScaleShiftMACE
    from mace.modules.radial import PolynomialCutoff, ZBLBasis
    from mace.modules.utils import (
        get_atomic_virials_stresses,
        get_outputs,
        prepare_graph,
        safe_double,
    )
    from mace.tools.scatter import scatter_sum
except ImportError as exc:  # pragma: no cover - exercised by the skip path
    # Placeholder bases so the class definitions below still execute without
    # torch or mace; every test skips through require_mace_field() before any
    # of them is used.
    torch = None
    EquivariantProductBasisBlock = object
    RadialEmbeddingBlock = object
    RealAgnosticDensityInteractionBlock = object
    RealAgnosticDensityResidualInteractionBlock = object
    RealAgnosticInteractionBlock = object
    RealAgnosticResidualInteractionBlock = object
    RealAgnosticResidualNonLinearInteractionBlock = object
    ScaleShiftMACE = object
    ZBLBasis = object
    mace_import_error = exc
else:
    mace_import_error = None

#: The upstream package version the taps are defined against.
MACE_FIELD_VERSION = "1.1.0"

#: Test-only wrong spellings; each must break the pin on its own family.
FAULT_VARIANTS = (
    "no-density-division",
    "avg-neighbors-on-density",
    "density-on-plain",
    "no-agnesi",
    "residual-inside-division",
)

#: Every whole-model and per-block maximum absolute difference stays below it.
PIN_TOLERANCE = 1.0e-12

_STOCK_OUTPUT_KEYS = (
    "energy",
    "node_energy",
    "interaction_energy",
    "forces",
    "stress",
    "node_feats",
)


def require_mace_field() -> None:
    """Skip unless mace-field-torch is installed; fail when it is not 1.1.0.

    An absent distribution is an unavailable prerequisite and skips. A
    different version is present and wrong: the taps are defined against
    1.1.0, so running against anything else would compare the corpus to a
    different upstream and must fail rather than pass silently.
    """
    if mace_import_error is not None:
        pytest.skip(f"mace-field-torch is not importable: {mace_import_error}")
    try:
        version = importlib.metadata.version("mace-field-torch")
    except importlib.metadata.PackageNotFoundError as exc:
        pytest.skip(f"mace-field-torch is not installed: {exc}")
    if version != MACE_FIELD_VERSION:
        pytest.fail(
            f"mace-field-torch {version} is installed; "
            f"the math oracle harness pins {MACE_FIELD_VERSION}"
        )


# ---------------------------------------------------------------------------
# The block subclasses
# ---------------------------------------------------------------------------


class OracleRadialEmbedding(RadialEmbeddingBlock):
    """Upstream's radial embedding with the transformed lengths recorded.

    The ``hasattr`` branches mirror upstream exactly: the released OMAT-0 and
    MACE-OFF24 checkpoints carry no ``apply_cutoff`` attribute, so their
    radial embedding folds the cutoff into ``edge_feats`` and returns a
    ``None`` cutoff.
    """

    def forward(
        self,
        edge_lengths: torch.Tensor,  # [n_edges, 1]
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ):
        cutoff = self.cutoff_fn(edge_lengths)  # [n_edges, 1]
        if self.fault != "no-agnesi" and hasattr(self, "distance_transform"):
            edge_lengths = self.distance_transform(
                edge_lengths, node_attrs, edge_index, atomic_numbers
            )
        radial = self.bessel_fn(edge_lengths)  # [n_edges, n_basis]
        self.taps["edge_lengths_radial"] = edge_lengths
        if hasattr(self, "apply_cutoff") and not self.apply_cutoff:
            return radial, cutoff
        return radial * cutoff, None


class OracleZBL(ZBLBasis):
    """Upstream's ZBL pair repulsion with the per-edge energy recorded."""

    def forward(
        self,
        x: torch.Tensor,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        sender = edge_index[0]
        receiver = edge_index[1]
        node_atomic_numbers = atomic_numbers[torch.argmax(node_attrs, dim=1)].unsqueeze(
            -1
        )
        z_u = node_atomic_numbers[sender].to(torch.int64)
        z_v = node_atomic_numbers[receiver].to(torch.int64)
        a = (
            self.a_prefactor
            * 0.529
            / (torch.pow(z_u, self.a_exp) + torch.pow(z_v, self.a_exp))
        )
        r_over_a = x / a
        phi = (
            self.c[0] * torch.exp(-3.2 * r_over_a)
            + self.c[1] * torch.exp(-0.9423 * r_over_a)
            + self.c[2] * torch.exp(-0.4028 * r_over_a)
            + self.c[3] * torch.exp(-0.2016 * r_over_a)
        )
        v_edges = (14.3996 * z_u * z_v) / x * phi
        r_max = self.covalent_radii[z_u] + self.covalent_radii[z_v]
        envelope = PolynomialCutoff.calculate_envelope(x, r_max, self.p)
        v_edges = 0.5 * v_edges * envelope
        self.taps["zbl_edge_energy"] = v_edges
        v_zbl = scatter_sum(v_edges, receiver, dim=0, dim_size=node_attrs.size(0))
        return v_zbl.squeeze(-1)


def _stand_in_density(edge_feats, edge_index, cutoff, num_nodes):
    """A parameter-free density for the plain family's test-only wrong spelling."""

    edge_density = torch.tanh(edge_feats[:, :1] ** 2)
    if cutoff is not None:
        edge_density = edge_density * cutoff
    return scatter_sum(src=edge_density, index=edge_index[1], dim=0, dim_size=num_nodes)


class OracleInteraction(RealAgnosticInteractionBlock):
    """Upstream's plain first interaction with its internals recorded."""

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff=None,
        lammps_natoms=(0, 0),
        lammps_class=None,
        first_layer: bool = False,
    ):
        n_real = lammps_natoms[0] if lammps_class is not None else None
        self.taps[f"_block_input_{self.layer_index}"] = {
            "node_attrs": node_attrs,
            "node_feats": node_feats,
            "edge_attrs": edge_attrs,
            "edge_feats": edge_feats,
            "edge_index": edge_index,
            "cutoff": cutoff,
            "lammps_class": lammps_class,
            "lammps_natoms": lammps_natoms,
            "first_layer": first_layer,
        }
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
        self.taps[f"linear_up_{self.layer_index}"] = node_feats
        self.taps[f"tp_weights_{self.layer_index}"] = tp_weights
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_edges, irreps]
            self.taps[f"mji_{self.layer_index}"] = mji
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
            )
            self.taps[f"message_{self.layer_index}"] = message
        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        linear_message = self.linear(message)
        if self.fault == "density-on-plain":
            message = linear_message / (
                _stand_in_density(edge_feats, edge_index, cutoff, node_feats.shape[0])
                + 1
            )
        else:
            message = linear_message / self.avg_num_neighbors
        self.taps[f"linear_message_{self.layer_index}"] = linear_message
        self.taps[f"normalized_message_{self.layer_index}"] = message
        message = self.skip_tp(message, node_attrs)
        self.taps[f"skip_tp_{self.layer_index}"] = message
        out = (self.reshape(message), None)
        self.taps[f"_block_output_{self.layer_index}"] = out
        return out


class OracleResidualInteraction(RealAgnosticResidualInteractionBlock):
    """Upstream's plain residual interaction with its internals recorded."""

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff=None,
        lammps_class=None,
        lammps_natoms=(0, 0),
        first_layer: bool = False,
    ):
        n_real = lammps_natoms[0] if lammps_class is not None else None
        self.taps[f"_block_input_{self.layer_index}"] = {
            "node_attrs": node_attrs,
            "node_feats": node_feats,
            "edge_attrs": edge_attrs,
            "edge_feats": edge_feats,
            "edge_index": edge_index,
            "cutoff": cutoff,
            "lammps_class": lammps_class,
            "lammps_natoms": lammps_natoms,
            "first_layer": first_layer,
        }
        sc = self.skip_tp(node_feats, node_attrs)
        self.taps[f"skip_tp_{self.layer_index}"] = sc
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
        self.taps[f"linear_up_{self.layer_index}"] = node_feats
        self.taps[f"tp_weights_{self.layer_index}"] = tp_weights
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_edges, irreps]
            self.taps[f"mji_{self.layer_index}"] = mji
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
            )
            self.taps[f"message_{self.layer_index}"] = message
        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        linear_message = self.linear(message)
        if self.fault == "density-on-plain":
            message = linear_message / (
                _stand_in_density(edge_feats, edge_index, cutoff, node_feats.shape[0])
                + 1
            )
        else:
            message = linear_message / self.avg_num_neighbors
        self.taps[f"linear_message_{self.layer_index}"] = linear_message
        self.taps[f"normalized_message_{self.layer_index}"] = message
        out = (self.reshape(message), sc)
        self.taps[f"_block_output_{self.layer_index}"] = out
        return out


class OracleDensityInteraction(RealAgnosticDensityInteractionBlock):
    """Upstream's density-normalized first interaction with internals recorded."""

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff=None,
        lammps_class=None,
        lammps_natoms=(0, 0),
        first_layer: bool = False,
    ):
        receiver = edge_index[1]
        num_nodes = node_feats.shape[0]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        self.taps[f"_block_input_{self.layer_index}"] = {
            "node_attrs": node_attrs,
            "node_feats": node_feats,
            "edge_attrs": edge_attrs,
            "edge_feats": edge_feats,
            "edge_index": edge_index,
            "cutoff": cutoff,
            "lammps_class": lammps_class,
            "lammps_natoms": lammps_natoms,
            "first_layer": first_layer,
        }
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )
        self.taps[f"linear_up_{self.layer_index}"] = node_feats
        self.taps[f"tp_weights_{self.layer_index}"] = tp_weights
        self.taps[f"edge_density_{self.layer_index}"] = edge_density
        self.taps[f"density_{self.layer_index}"] = density
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_edges, irreps]
            self.taps[f"mji_{self.layer_index}"] = mji
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=num_nodes
            )
            self.taps[f"message_{self.layer_index}"] = message
        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        density = self.truncate_ghosts(density, n_real)
        linear_message = self.linear(message)
        if self.fault == "no-density-division":
            message = linear_message
        elif self.fault == "avg-neighbors-on-density":
            message = linear_message / self.avg_num_neighbors
        else:
            message = linear_message / (density + 1)
        self.taps[f"linear_message_{self.layer_index}"] = linear_message
        self.taps[f"normalized_message_{self.layer_index}"] = message
        message = self.skip_tp(message, node_attrs)
        self.taps[f"skip_tp_{self.layer_index}"] = message
        out = (self.reshape(message), None)
        self.taps[f"_block_output_{self.layer_index}"] = out
        return out


class OracleDensityResidualInteraction(RealAgnosticDensityResidualInteractionBlock):
    """Upstream's density-normalized residual interaction with internals recorded."""

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff=None,
        lammps_class=None,
        lammps_natoms=(0, 0),
        first_layer: bool = False,
    ):
        receiver = edge_index[1]
        num_nodes = node_feats.shape[0]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        self.taps[f"_block_input_{self.layer_index}"] = {
            "node_attrs": node_attrs,
            "node_feats": node_feats,
            "edge_attrs": edge_attrs,
            "edge_feats": edge_feats,
            "edge_index": edge_index,
            "cutoff": cutoff,
            "lammps_class": lammps_class,
            "lammps_natoms": lammps_natoms,
            "first_layer": first_layer,
        }
        sc = self.skip_tp(node_feats, node_attrs)
        self.taps[f"skip_tp_{self.layer_index}"] = sc
        node_feats = self.linear_up(node_feats)
        node_feats = self.handle_lammps(
            node_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        tp_weights = self.conv_tp_weights(edge_feats)
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = scatter_sum(
            src=edge_density, index=receiver, dim=0, dim_size=num_nodes
        )
        self.taps[f"linear_up_{self.layer_index}"] = node_feats
        self.taps[f"tp_weights_{self.layer_index}"] = tp_weights
        self.taps[f"edge_density_{self.layer_index}"] = edge_density
        self.taps[f"density_{self.layer_index}"] = density
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_edges, irreps]
            self.taps[f"mji_{self.layer_index}"] = mji
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=num_nodes
            )
            self.taps[f"message_{self.layer_index}"] = message
        message = self.truncate_ghosts(message, n_real)
        node_attrs = self.truncate_ghosts(node_attrs, n_real)
        density = self.truncate_ghosts(density, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        linear_message = self.linear(message)
        if self.fault == "no-density-division":
            message = linear_message
        elif self.fault == "avg-neighbors-on-density":
            message = linear_message / self.avg_num_neighbors
        else:
            message = linear_message / (density + 1)
        self.taps[f"linear_message_{self.layer_index}"] = linear_message
        self.taps[f"normalized_message_{self.layer_index}"] = message
        out = (self.reshape(message), sc)
        self.taps[f"_block_output_{self.layer_index}"] = out
        return out


class OracleResidualNonLinearInteraction(RealAgnosticResidualNonLinearInteractionBlock):
    """Upstream's nonlinear residual interaction with internals recorded.

    The MH-1 family: the row is divided by ``density * beta + alpha`` and the
    ``linear_res`` residual is added after the divide. The
    ``residual-inside-division`` fault moves the residual inside the
    division; the other density faults substitute their divisors here too.
    """

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff=None,
        lammps_class=None,
        lammps_natoms=(0, 0),
        first_layer: bool = False,
    ):
        num_nodes = node_feats.shape[0]
        n_real = lammps_natoms[0] if lammps_class is not None else None
        self.taps[f"_block_input_{self.layer_index}"] = {
            "node_attrs": node_attrs,
            "node_feats": node_feats,
            "edge_attrs": edge_attrs,
            "edge_feats": edge_feats,
            "edge_index": edge_index,
            "cutoff": cutoff,
            "lammps_class": lammps_class,
            "lammps_natoms": lammps_natoms,
            "first_layer": first_layer,
        }
        sc = self.skip_tp(node_feats)
        self.taps[f"sc_{self.layer_index}"] = sc
        node_feats = self.linear_up(node_feats)
        node_feats_res = self.linear_res(node_feats)
        node_feats_attrs = torch.cat(
            [node_feats, node_attrs],
            dim=-1,
        )  # Concatenate features and attributes to do one LAMMPS exchange
        node_feats_attrs = self.handle_lammps(
            node_feats_attrs,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        node_feats = node_feats_attrs[:, : node_feats.shape[-1]]
        node_attrs = node_feats_attrs[:, node_feats.shape[-1] :]
        self.taps[f"linear_up_{self.layer_index}"] = node_feats
        self.taps[f"node_feats_res_{self.layer_index}"] = node_feats_res
        source_embedding = self.source_embedding(node_attrs)
        target_embedding = self.target_embedding(node_attrs)
        self.taps[f"source_embedding_{self.layer_index}"] = source_embedding
        self.taps[f"target_embedding_{self.layer_index}"] = target_embedding
        edge_feats = torch.cat(
            [
                edge_feats,
                source_embedding[edge_index[0]],
                target_embedding[edge_index[1]],
            ],
            dim=-1,
        )
        self.taps[f"block_edge_feats_{self.layer_index}"] = edge_feats
        tp_weights = self.conv_tp_weights(edge_feats)
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = scatter_sum(
            src=edge_density, index=edge_index[1], dim=0, dim_size=num_nodes
        )
        self.taps[f"tp_weights_{self.layer_index}"] = tp_weights
        self.taps[f"edge_density_{self.layer_index}"] = edge_density
        self.taps[f"density_{self.layer_index}"] = density
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(node_feats, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(
                node_feats[edge_index[0]], edge_attrs, tp_weights
            )  # [n_edges, irreps]
            self.taps[f"mji_{self.layer_index}"] = mji
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=num_nodes
            )
            self.taps[f"message_{self.layer_index}"] = message
        message = self.truncate_ghosts(message, n_real)
        density = self.truncate_ghosts(density, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        node_feats_res = self.truncate_ghosts(node_feats_res, n_real)
        linear_1_message = self.linear_1(message)
        if self.fault == "no-density-division":
            message = linear_1_message
        elif self.fault == "avg-neighbors-on-density":
            message = linear_1_message / self.avg_num_neighbors
        elif self.fault == "residual-inside-division":
            message = (linear_1_message + node_feats_res) / (
                density * self.beta + self.alpha
            )
        else:
            message = linear_1_message / (density * self.beta + self.alpha)
        self.taps[f"linear_message_{self.layer_index}"] = linear_1_message
        self.taps[f"linear_1_message_{self.layer_index}"] = linear_1_message
        self.taps[f"normalized_message_{self.layer_index}"] = message
        self.taps[f"alpha_{self.layer_index}"] = self.alpha
        self.taps[f"beta_{self.layer_index}"] = self.beta
        if self.fault != "residual-inside-division":
            message = message + node_feats_res
        self.taps[f"gate_input_{self.layer_index}"] = message
        message = self.equivariant_nonlin(message)
        self.taps[f"gate_output_{self.layer_index}"] = message
        message = self.linear_2(message)
        self.taps[f"linear_2_message_{self.layer_index}"] = message
        out = (self.reshape(message), sc)
        self.taps[f"_block_output_{self.layer_index}"] = out
        return out


class OracleProduct(EquivariantProductBasisBlock):
    """Upstream's product basis with the contraction output recorded."""

    def forward(
        self,
        node_feats: torch.Tensor,
        sc,
        node_attrs: torch.Tensor,
    ) -> torch.Tensor:
        use_cueq = False
        use_cueq_mul_ir = False
        if hasattr(self, "use_agnostic_product"):
            if self.use_agnostic_product:
                node_attrs = torch.ones(
                    (node_feats.shape[0], 1),
                    dtype=node_feats.dtype,
                    device=node_feats.device,
                )
        if hasattr(self, "cueq_config"):
            if self.cueq_config is not None:
                if self.cueq_config.enabled and (
                    self.cueq_config.optimize_all or self.cueq_config.optimize_symmetric
                ):
                    use_cueq = True
                if self.cueq_config.layout_str == "mul_ir":
                    use_cueq_mul_ir = True
        if use_cueq:
            if use_cueq_mul_ir:
                node_feats = torch.transpose(node_feats, 1, 2)
            index_attrs = node_attrs.argmax(dim=-1).int()
            contraction = self.symmetric_contractions(
                node_feats.flatten(1),
                index_attrs,
            )
        else:
            contraction = self.symmetric_contractions(node_feats, node_attrs)
        self.taps[f"contraction_{self.layer_index}"] = contraction
        if self.use_sc and sc is not None:
            out = self.linear(contraction) + sc
        else:
            out = self.linear(contraction)
        self.taps[f"product_output_{self.layer_index}"] = out
        return out


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class MathOracleModel(ScaleShiftMACE):
    """Upstream's ``ScaleShiftMACE`` forward with the taps recorded alongside.

    The body mirrors upstream's forward on the adopted checkpoints' path: no
    LAMMPS exchange and no joint embedding (``adopt`` refuses models with
    either). Every operation is an upstream module call in upstream's order,
    and forces and stress come from upstream's ``get_outputs``. Returns
    upstream's keys plus ``"taps"``; ``node_energies`` -- upstream's scaled
    interaction readout without the atomic reference -- is recorded there
    because the stock forward does not return it.
    """

    def forward(  # pylint: disable=unused-argument
        self,
        data,
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,
        compute_stress: bool = False,
        compute_displacement: bool = False,
        compute_hessian: bool = False,
        compute_edge_forces: bool = False,
        compute_atomic_stresses: bool = False,
        lammps_mliap: bool = False,
        compute_polarization: bool = False,
        compute_becs: bool = False,
        compute_polarizability: bool = False,
        electric_field=None,
    ):
        self.taps.clear()
        ctx = prepare_graph(
            data,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_displacement=compute_displacement,
            lammps_mliap=lammps_mliap,
        )
        num_atoms_arange = ctx.num_atoms_arange.to(torch.int64)
        num_graphs = ctx.num_graphs
        displacement = ctx.displacement
        positions = ctx.positions
        vectors = ctx.vectors
        lengths = ctx.lengths
        cell = ctx.cell
        node_heads = ctx.node_heads.to(torch.int64)
        interaction_kwargs = ctx.interaction_kwargs
        lammps_natoms = interaction_kwargs.lammps_natoms
        lammps_class = interaction_kwargs.lammps_class
        self.taps["edge_vectors"] = vectors
        self.taps["edge_lengths"] = lengths

        # Atomic energies
        node_e0 = self.atomic_energies_fn(data["node_attrs"])[
            num_atoms_arange, node_heads
        ]
        self.taps["node_attrs"] = data["node_attrs"]
        self.taps["node_e0"] = node_e0
        e0 = scatter_sum(
            src=node_e0, index=data["batch"], dim=0, dim_size=num_graphs
        ).to(vectors.dtype)  # [n_graphs, num_heads]

        # Embeddings
        node_feats = self.node_embedding(data["node_attrs"])
        self.taps["node_feats_embedding"] = node_feats
        edge_attrs = self.spherical_harmonics(vectors)
        self.taps["edge_attrs"] = edge_attrs
        edge_feats, cutoff = self.radial_embedding(
            lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
        )
        self.taps["edge_feats"] = edge_feats
        if cutoff is not None:
            self.taps["radial_cutoff"] = cutoff
        else:
            self.taps["radial_cutoff"] = torch.zeros_like(lengths)

        if hasattr(self, "pair_repulsion"):
            pair_node_energy = self.pair_repulsion_fn(
                lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
            )
        else:
            pair_node_energy = torch.zeros_like(node_e0)
        self.taps["pair_node_energy"] = pair_node_energy

        # Interactions
        node_es_list = [pair_node_energy]
        node_feats_list = []

        for i, (interaction, product) in enumerate(
            zip(self.interactions, self.products)
        ):
            node_feats, sc = interaction(
                node_attrs=data["node_attrs"],
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=data["edge_index"],
                cutoff=cutoff,
                first_layer=(i == 0),
                lammps_class=lammps_class,
                lammps_natoms=lammps_natoms,
            )
            self.taps[f"interaction_output_{i}"] = node_feats
            node_feats = product(
                node_feats=node_feats, sc=sc, node_attrs=data["node_attrs"]
            )
            node_feats_list.append(node_feats)

        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es = readout(node_feats_list[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            self.taps[f"readout_output_{i}"] = node_es
            node_es_list.append(node_es)

        node_feats_out = torch.cat(node_feats_list, dim=-1)
        self.taps["node_feats_out"] = node_feats_out
        node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
        node_inter_es = self.scale_shift(node_inter_es, node_heads)
        self.taps["node_energies"] = node_inter_es
        inter_e = scatter_sum(node_inter_es, data["batch"], dim=-1, dim_size=num_graphs)

        total_energy = e0 + inter_e
        node_energy = safe_double(node_e0.clone()) + safe_double(node_inter_es.clone())

        forces, virials, stress, hessian, edge_forces, _ = get_outputs(
            energy=inter_e,
            positions=positions,
            displacement=displacement,
            vectors=vectors,
            cell=cell,
            training=training,
            compute_force=compute_force,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_hessian=compute_hessian,
            hessian_probes=data.get("hessian_probes"),
            compute_edge_forces=compute_edge_forces or compute_atomic_stresses,
        )

        atomic_virials = None
        atomic_stresses = None
        if compute_atomic_stresses and edge_forces is not None:
            atomic_virials, atomic_stresses = get_atomic_virials_stresses(
                edge_forces=edge_forces,
                edge_index=data["edge_index"],
                vectors=vectors,
                num_atoms=positions.shape[0],
                batch=data["batch"],
                cell=cell,
            )
        return {
            "energy": total_energy,
            "node_energy": node_energy,
            "interaction_energy": inter_e,
            "forces": forces,
            "edge_forces": edge_forces,
            "virials": virials,
            "stress": stress,
            "atomic_virials": atomic_virials,
            "atomic_stresses": atomic_stresses,
            "hessian": hessian,
            "displacement": displacement,
            "node_feats": node_feats_out,
            "taps": dict(self.taps),
        }


# ---------------------------------------------------------------------------
# Adoption
# ---------------------------------------------------------------------------


_INTERACTION_SUBCLASSES = {
    RealAgnosticInteractionBlock: OracleInteraction,
    RealAgnosticResidualInteractionBlock: OracleResidualInteraction,
    RealAgnosticDensityInteractionBlock: OracleDensityInteraction,
    RealAgnosticDensityResidualInteractionBlock: OracleDensityResidualInteraction,
    RealAgnosticResidualNonLinearInteractionBlock: OracleResidualNonLinearInteraction,
}


def _adopt_block(block, subclass, **attachments):
    """An upstream block seen as its oracle subclass, sharing its parameters.

    The module dictionary is the view's own copy, as in ``_adopt_model``: the
    child objects stay identical, but replacing a child on the view cannot
    contaminate the stock block the pins compare against.
    """

    view = subclass.__new__(subclass)
    torch.nn.Module.__init__(view)
    view.__dict__.update(block.__dict__)
    view._modules = dict(block._modules)
    for name, value in attachments.items():
        setattr(view, name, value)
    return view


def _adopt_model(model, subclass):
    """The stock model seen as its oracle subclass with a fresh module tree.

    Parameters and buffers are shared by reference; the module dictionary
    stays the view's own so replacing children cannot contaminate the stock
    model.
    """

    view = subclass.__new__(subclass)
    torch.nn.Module.__init__(view)
    for key, value in model.__dict__.items():
        if key != "_modules":
            view.__dict__[key] = value
    view._modules.update(model._modules)
    return view


def _architecture(model):
    """The block-family name the loader's required tap sets are keyed by."""

    classes = {type(block) for block in model.interactions}
    if RealAgnosticResidualNonLinearInteractionBlock in classes:
        return "nonlinear"
    if classes & {
        RealAgnosticDensityInteractionBlock,
        RealAgnosticDensityResidualInteractionBlock,
    }:
        return "density"
    return "plain"


def _assert_shared_parameters(oracle, model):
    stock = dict(model.named_parameters())
    adopted = dict(oracle.named_parameters())
    if adopted.keys() != stock.keys():
        raise ValueError("adopted model parameter names diverge from the stock model")
    for name, parameter in stock.items():
        if adopted[name] is not parameter:
            raise ValueError(
                f"adopted model re-created parameter {name!r} instead of sharing it"
            )


def adopt(model):
    """The stock checkpoint model as the oracle, sharing its parameters."""

    if getattr(model, "lammps_mliap", False):
        raise ValueError("the math oracle does not mirror upstream's LAMMPS path")
    if hasattr(model, "joint_embedding"):
        raise ValueError("the math oracle does not mirror upstream's joint embedding")
    oracle = _adopt_model(model, MathOracleModel)
    taps = {}
    oracle.taps = taps
    interactions = torch.nn.ModuleList()
    for i, block in enumerate(model.interactions):
        subclass = _INTERACTION_SUBCLASSES.get(type(block))
        if subclass is None:
            raise ValueError(f"unsupported interaction block: {type(block).__name__}")
        interactions.append(
            _adopt_block(block, subclass, taps=taps, fault="correct", layer_index=i)
        )
    oracle.interactions = interactions
    products = torch.nn.ModuleList()
    for i, block in enumerate(model.products):
        if type(block) is not EquivariantProductBasisBlock:
            raise ValueError(f"unsupported product block: {type(block).__name__}")
        products.append(
            _adopt_block(
                block, OracleProduct, taps=taps, fault="correct", layer_index=i
            )
        )
    oracle.products = products
    oracle.radial_embedding = _adopt_block(
        model.radial_embedding, OracleRadialEmbedding, taps=taps, fault="correct"
    )
    if hasattr(model, "pair_repulsion_fn"):
        oracle.pair_repulsion_fn = _adopt_block(
            model.pair_repulsion_fn, OracleZBL, taps=taps, fault="correct"
        )
    oracle.architecture = _architecture(model)
    _assert_shared_parameters(oracle, model)
    return oracle


def _set_fault(oracle, fault):
    """Point every adopted block at one spelling of the forward arithmetic."""

    if fault != "correct" and fault not in FAULT_VARIANTS:
        raise ValueError(f"unknown fault variant: {fault!r}")
    oracle.radial_embedding.fault = fault
    for block in oracle.interactions:
        block.fault = fault
    for block in oracle.products:
        block.fault = fault
    if hasattr(oracle, "pair_repulsion_fn"):
        oracle.pair_repulsion_fn.fault = fault


# ---------------------------------------------------------------------------
# Capture and the pin
# ---------------------------------------------------------------------------


def _to_numpy(value):
    """A float64 ndarray from a torch tensor, a numpy array or a scalar."""

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(value, dtype=np.float64)


def _max_abs(left, right):
    """The maximum absolute difference of two tensors as a float."""

    return float(np.max(np.abs(_to_numpy(left) - _to_numpy(right))))


def capture(oracle, data, *, compute_force=True, compute_stress=True, fault="correct"):
    """The oracle's required taps plus the five properties, as float64 arrays.

    The properties are batch-squeezed: ``energy`` is a scalar, ``stress`` is
    ``(3, 3)``. ``pin`` and ``stock_outputs`` compare the raw outputs on both
    sides before any squeeze, so the pin never compares a squeezed array
    against an unsqueezed one.
    """

    _set_fault(oracle, fault)
    out = oracle(data, compute_force=compute_force, compute_stress=compute_stress)
    required = math_required_tap_names(oracle.architecture)
    missing = [name for name in required if name not in oracle.taps]
    if missing:
        raise RuntimeError(f"the oracle did not record required taps: {missing}")
    arrays = {name: _to_numpy(oracle.taps[name]) for name in required}
    arrays["energy"] = _to_numpy(out["energy"]).reshape(())
    arrays["energies"] = _to_numpy(out["node_energy"])
    arrays["node_energies"] = _to_numpy(oracle.taps["node_energies"])
    if out["forces"] is not None:
        arrays["forces"] = _to_numpy(out["forces"])
    if out["stress"] is not None:
        arrays["stress"] = _to_numpy(out["stress"]).reshape((3, 3))
    return arrays


def stock_outputs(model, data, *, compute_force=True, compute_stress=True):
    """The stock model's raw forward outputs, unsqueezed, as float64 arrays."""

    out = model(data, compute_force=compute_force, compute_stress=compute_stress)
    return {
        key: _to_numpy(out[key])
        for key in _STOCK_OUTPUT_KEYS
        if out.get(key) is not None
    }


def pin(oracle_arrays, stock_arrays):
    """The maximum absolute difference per key present in both arrays.

    Both sides must be raw forward outputs; a squeezed array must never be
    compared against an unsqueezed one.
    """

    return {
        key: float(np.max(np.abs(oracle_arrays[key] - stock_arrays[key])))
        for key in stock_arrays
        if key in oracle_arrays
    }


def block_pin(oracle, model, data):
    """Per layer, the oracle block's output against the stock block's output.

    The oracle runs once on ``data``; the stock blocks are then called on the
    identical recorded inputs. The oracle's blocks are compared exactly as
    configured -- set the fault back to ``"correct"`` for a clean comparison.
    """

    oracle(data)
    values = {}
    for i, stock_block in enumerate(model.interactions):
        inputs = oracle.taps[f"_block_input_{i}"]
        stock_out = stock_block(**inputs)
        oracle_out = oracle.taps[f"_block_output_{i}"]
        values[f"interaction_{i}"] = _max_abs(stock_out[0], oracle_out[0])
        if stock_out[1] is not None or oracle_out[1] is not None:
            values[f"interaction_{i}_sc"] = _max_abs(stock_out[1], oracle_out[1])
        stock_product = model.products[i](
            node_feats=stock_out[0], sc=stock_out[1], node_attrs=inputs["node_attrs"]
        )
        values[f"product_{i}"] = _max_abs(
            stock_product, oracle.taps[f"product_output_{i}"]
        )
    return values
