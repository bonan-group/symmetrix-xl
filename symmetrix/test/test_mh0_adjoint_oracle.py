"""Upstream-MACE oracle for the MH-0 staged route's arenas and bound adjoints.

The staged two-layer route reuses dead forward slabs for adjoint storage
(``execution_mh0_state_policy="reuse-adjoints-v1"``).  This file checks every
arena that reuse binds against upstream MACE torch: each forward arena against
the compiled stage's output for the same edge graph, and each bound adjoint
against an autograd gradient of upstream's own modules.

The oracle is ``mh0_adjoint_oracle_harness.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from mh0_adjoint_oracle_harness import (
    ARENAS,
    BOUND_ADJOINTS,
    StagedLayout,
    _lm_to_upstream,
    _upstream_to_lm,
    build_oracle,
    require_mace_torch,
)

# Every comparison is scaled by the oracle's own maximum magnitude.
#
# Measured on the fixture (five-atom C/O/H cluster, 20 directed edges, 32
# channels, float64 upstream against the float32 staged route), maximum
# relative error over the whole arena:
#
#   forward   phi0   7.2e-06    adjoint   phi0_adj   6.4e-07
#             a0     2.9e-06              a0_adj     7.5e-07
#             m0     6.5e-06              h1_adj     4.3e-06
#             h1     5.0e-06              phi1_adj   3.8e-07
#             phi1   7.4e-06              a1_adj     1.8e-07
#             a1     6.2e-06              m0_adj     4.2e-06
#             m1     1.5e-05
#             energy 3.7e-07
#
# The residual is the staged route's float32 arithmetic and the export's
# spline tabulation of the radial MLP; the oracle runs upstream in float64.
# The bounds leave at least 13x margin over the worst measurement.  A wrong
# adjoint moves the arena by O(1) relative: scaling by two is a 100% error and
# a sign flip 200%, four orders of magnitude above the bound, which is what
# the can-red gates below demonstrate.
_FORWARD_TOLERANCE = 2.0e-4
_ADJOINT_TOLERANCE = 1.0e-4
_ENERGY_TOLERANCE = 1.0e-5


def _relative_error(reference, candidate):
    """``max|candidate - reference| / max|reference|``; ``reference`` is the oracle."""

    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape:
        raise AssertionError(f"shapes differ: {reference.shape} vs {candidate.shape}")
    scale = np.max(np.abs(reference))
    if not np.isfinite(scale) or scale == 0.0:
        raise AssertionError("the oracle arena must be finite and nonzero")
    return float(np.max(np.abs(candidate - reference)) / scale)


def _assert_matches(reference, candidate, tolerance, label):
    error = _relative_error(reference, candidate)
    assert (
        error < tolerance
    ), f"{label}: maximum relative error {error:.3e} is not below {tolerance:.1e}"
    return error


def _assert_rejects(reference, candidate, tolerance, label):
    error = _relative_error(reference, candidate)
    assert error >= tolerance, (
        f"{label}: the fault moved the arena by only {error:.3e} relative; "
        f"the {tolerance:.1e} bound did not reject it"
    )
    return error


# ---------------------------------------------------------------------------
# The fixture: an upstream model, exported and run on the staged route
# ---------------------------------------------------------------------------


def _two_layer_model():
    """A small upstream two-layer ``ScaleShiftMACE``, the MH-0 architecture."""

    import torch
    from e3nn import o3
    from mace import modules

    torch.manual_seed(11)
    model = modules.ScaleShiftMACE(
        r_max=4.0,
        num_bessel=4,
        num_polynomial_cutoff=5,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticInteractionBlock"
        ],
        num_interactions=2,
        num_elements=3,
        hidden_irreps=o3.Irreps("32x0e+32x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([-1.1, -2.2, -3.3]),
        avg_num_neighbors=3.0,
        atomic_numbers=[1, 6, 8],
        correlation=3,
        radial_type="bessel",
        atomic_inter_shift=0.1,
        atomic_inter_scale=1.3,
        radial_MLP=[64],
    )
    return model.eval()


def _cluster():
    """A non-planar five-atom cell: no harmonic component is identically zero."""

    from ase import Atoms

    return Atoms(
        "COHHO",
        positions=[
            [0.0, 0.0, 0.0],
            [1.21, 0.05, -0.03],
            [-0.62, 0.91, 0.12],
            [-0.58, -0.94, 0.21],
            [2.3, 1.1, 0.6],
        ],
        cell=[14.0, 14.0, 14.0],
        pbc=True,
    )


_GRAPH_FIELDS = (
    "row_to_node",
    "source_rows",
    "neighbor_offsets",
    "geometry",
    "node_types",
    "type_to_active",
    "inverse_density0",
    "inverse_density1",
)
_FORWARD_FIELDS = (*ARENAS, "node_energies")
_REVERSE_FIELDS = (*BOUND_ADJOINTS, "m1_adj", "m0_scalar_adj")


def _run_staged(model_data, atoms, root):
    """One staged session; the forward arenas at ``readout``, the adjoints at the end."""

    from symmetrix import symmetrix as native
    from symmetrix.pipeline import Pipeline

    if not hasattr(native, "_make_foundation_pipeline_cursor"):
        pytest.skip("requires the native public pipeline cursor bindings")
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    path = root / "model.json"
    path.write_text(json.dumps(model_data, separators=(",", ":")))
    import symmetrix.pipeline_artifacts as artifacts

    pipeline = Pipeline(
        path,
        target=artifacts._loaded_pipeline_target(),
        precision="float32",
        cache_root=root / "cache",
    )
    session = pipeline.prepare(atoms)
    try:
        if session.target_backend() != "host":
            pytest.skip(f"the MH-0 oracle is host-only, not {session.target_backend()}")
        while session.position != "readout":
            session.step()
        forward = {
            name: np.array(session.state_array(name))
            for name in (*_GRAPH_FIELDS, *_FORWARD_FIELDS)
        }
        view = session._cursor.state_view()["fields"]
        relations = {
            name: view[name]["alias_relation"]
            for name in _REVERSE_FIELDS
            if name in view
        }
        while not session.finished:
            session.step()
        reverse = {
            name: np.array(session.state_array(name)) for name in _REVERSE_FIELDS
        }
        return forward, reverse, relations
    finally:
        session.close()
        pipeline.close()


@pytest.fixture(scope="module")
def oracle_case(tmp_path_factory):
    """The staged capture, the upstream oracle on the same edge graph, and the readers."""

    require_mace_torch()
    import torch
    from symmetrix.extract_mace_data import _extract_single_head_data

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = _two_layer_model()
        model_data = _extract_single_head_data(
            model, num_spline_points=64, r1_num_spline_points=64
        )
    finally:
        torch.set_default_dtype(previous)
    if list(model_data["atomic_numbers"]) != list(model.atomic_numbers):
        pytest.skip("the oracle reads a model exported for every element")
    forward, reverse, relations = _run_staged(
        model_data, _cluster(), tmp_path_factory.mktemp("mh0-adjoint-oracle")
    )

    species = len(model.atomic_numbers)
    graph, row_to_node = forward, forward["row_to_node"]
    nodes = len(forward["node_types"])
    receivers = np.concatenate(
        [
            np.full(
                graph["neighbor_offsets"][row * (species + 1) + s + 1]
                - graph["neighbor_offsets"][row * (species + 1) + s],
                row,
                dtype=int,
            )
            for row in range(nodes)
            for s in range(species)
        ]
    )
    geometry = {
        "edge_index": torch.stack(
            [
                torch.as_tensor(row_to_node[graph["source_rows"]].copy()),
                torch.as_tensor(row_to_node[receivers].copy()),
            ]
        ).long(),
        "vectors": torch.as_tensor(
            graph["geometry"].reshape(-1, 4)[:, :3].astype(np.float64)
        ),
        "lengths": torch.as_tensor(
            graph["geometry"].reshape(-1, 4)[:, 3:].astype(np.float64)
        ),
        "node_attrs": torch.nn.functional.one_hot(
            torch.as_tensor(graph["node_types"].astype(np.int64)), species
        ).to(torch.float64),
    }
    oracle = build_oracle(model, geometry)
    layout = StagedLayout(
        nodes=nodes,
        channels=oracle.channels,
        active_types=species,
        basis=oracle.first.hidden_width(),
        paths_per_l=oracle.paths_per_l,
        row_to_node=row_to_node,
        type_to_active=graph["type_to_active"],
    )

    def as_torch(name, flat):
        return torch.as_tensor(layout.read(name, flat))

    return {
        "model": model,
        "model_data": model_data,
        "oracle": oracle,
        "forward": forward,
        "reverse": reverse,
        "relations": relations,
        "staged_forward": {name: as_torch(name, forward[name]) for name in ARENAS},
        "staged_adjoint": {
            name: as_torch(name, reverse[name])
            for name in (*BOUND_ADJOINTS, "m1_adj", "m0_scalar_adj")
        },
    }


def _oracle_adjoint(case, adjoint):
    """The oracle's adjoint for one staged adjoint name, on the staged arena."""

    oracle, staged = case["oracle"], case["staged_forward"]
    if adjoint == "m0_adj":
        return oracle.m0_adjoints(staged["m0"])["h1_leg"].numpy()
    arena = adjoint.removesuffix("_adj")
    return oracle.arena_adjoint(arena, staged[arena])["adjoint"].numpy()


# ---------------------------------------------------------------------------
# The oracle is upstream
# ---------------------------------------------------------------------------


def test_oracle_blocks_are_subclasses_sharing_the_upstream_parameters(oracle_case):
    """The oracle's blocks are the upstream block objects, seen as subclasses."""

    from mace.modules.blocks import (
        EquivariantProductBasisBlock,
        RealAgnosticInteractionBlock,
        RealAgnosticResidualInteractionBlock,
    )

    model, oracle = oracle_case["model"], oracle_case["oracle"]
    assert isinstance(oracle.first, RealAgnosticInteractionBlock)
    assert isinstance(oracle.second, RealAgnosticResidualInteractionBlock)
    assert all(
        isinstance(product, EquivariantProductBasisBlock) for product in oracle.products
    )
    for view, block in (
        (oracle.first, model.interactions[0]),
        (oracle.second, model.interactions[1]),
        (oracle.products[0], model.products[0]),
        (oracle.products[1], model.products[1]),
    ):
        assert {id(parameter) for parameter in view.parameters()} == {
            id(parameter) for parameter in block.parameters()
        }
    assert oracle.first.conv_tp_weights is model.interactions[0].conv_tp_weights
    assert oracle.second.conv_tp is model.interactions[1].conv_tp


def test_seamed_chain_equals_the_unmodified_upstream_blocks(oracle_case):
    """Every restated stage body reproduces the stock upstream forward.

    Upstream has no seam for ``phi0``, the pre-linear contraction or the
    per-path messages, so the harness restates the forward bodies around its
    seams.  This pins those bodies to the blocks upstream ships.
    """

    model, oracle = oracle_case["model"], oracle_case["oracle"]
    geometry = oracle.geometry
    node_attrs, edge_index = geometry["node_attrs"], geometry["edge_index"]
    edge_attrs = model.spherical_harmonics(geometry["vectors"])
    edge_feats = model.radial_embedding(
        geometry["lengths"], node_attrs, edge_index, model.atomic_numbers
    )[0]
    taps, _ = oracle.forward()

    out0, _ = model.interactions[0](
        node_attrs=node_attrs,
        node_feats=model.node_embedding(node_attrs),
        edge_attrs=edge_attrs,
        edge_feats=edge_feats,
        edge_index=edge_index,
    )
    m0 = model.products[0](node_feats=out0, sc=None, node_attrs=node_attrs)
    out1, sc1 = model.interactions[1](
        node_attrs=node_attrs,
        node_feats=m0,
        edge_attrs=edge_attrs,
        edge_feats=edge_feats,
        edge_index=edge_index,
    )
    m1 = model.products[1](node_feats=out1, sc=sc1, node_attrs=node_attrs)
    readouts = model.readouts[0](m0) + model.readouts[1](m1)
    energy = model.atomic_energies_fn(node_attrs).reshape(-1)
    energy = energy + model.scale_shift.scale * readouts.reshape(-1)
    energy = energy + model.scale_shift.shift
    stock = {
        # Upstream's blocks return ``[node, channel, lm]``.
        "a0": out0.transpose(1, 2),
        "a1": out1.transpose(1, 2),
        "h1": _upstream_to_lm(model.interactions[1].linear_up(m0), (0, 1)),
        "node_energies": energy,
    }
    for name, reference in stock.items():
        np.testing.assert_allclose(
            taps[name].detach().numpy(),
            reference.detach().numpy(),
            rtol=0,
            atol=1e-12,
            err_msg=name,
        )
    np.testing.assert_allclose(
        oracle.products[0]
        .update(_lm_to_upstream(taps["m0"], (0, 1)), None)
        .detach()
        .numpy(),
        m0.detach().numpy(),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        oracle.products[1].update(taps["m1"], sc1).detach().numpy(),
        m1.detach().numpy(),
        rtol=0,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# The forward cross-check
# ---------------------------------------------------------------------------


def _forward_errors(oracle_case):
    """``name -> relative error`` of every staged arena against the oracle."""

    taps, _ = oracle_case["oracle"].forward()
    errors = {}
    for name in (*ARENAS, "node_energies"):
        reference = taps[name].detach().numpy()
        staged = (
            oracle_case["forward"][name].astype(np.float64)
            if name == "node_energies"
            else oracle_case["staged_forward"][name].numpy()
        )
        errors[name] = _relative_error(reference, staged)
    return errors


_FORWARD_TOLERANCES = {name: _FORWARD_TOLERANCE for name in ARENAS}
_FORWARD_TOLERANCES["node_energies"] = _ENERGY_TOLERANCE


def test_every_arena_matches_the_staged_stage(oracle_case):
    """Each oracle arena equals the compiled stage's output for the same graph."""

    errors = _forward_errors(oracle_case)
    failing = {
        name: error
        for name, error in errors.items()
        if error >= _FORWARD_TOLERANCES[name]
    }
    assert not failing, f"arenas above tolerance: {failing}"


def test_forward_cross_check_rejects_a_wrong_arena(oracle_case):
    """The forward cross-check can red: a scaled or sign-flipped arena is rejected.

    ``conftest`` keeps one parametrized case per function in the default
    profile, so the gates loop and report every arena at once.
    """

    taps, _ = oracle_case["oracle"].forward()
    reference = {name: taps[name].detach().numpy() for name in ARENAS}
    staged = {name: oracle_case["staged_forward"][name].numpy() for name in ARENAS}
    for name in ARENAS:
        assert _relative_error(reference[name], staged[name]) < _FORWARD_TOLERANCE
    scaled = {
        name: _relative_error(reference[name], 2.0 * staged[name]) for name in ARENAS
    }
    negated = {name: _relative_error(reference[name], -staged[name]) for name in ARENAS}
    assert min(scaled.values()) > 0.99, scaled
    assert min(negated.values()) > 1.99, negated


# ---------------------------------------------------------------------------
# The bound adjoints
# ---------------------------------------------------------------------------


def test_session_ran_under_adjoint_reuse(oracle_case):
    """The adjoints under test are the reuse policy's: every bound pair aliases."""

    relations = oracle_case["relations"]
    for adjoint in BOUND_ADJOINTS:
        assert relations[adjoint] == "exact", (adjoint, relations)
    # ``m1_adj`` is deliberately not bound: it aliases ``m1`` in the readout.
    assert relations["m1_adj"] == "disjoint"


def _adjoint_errors(oracle_case, adjoints=BOUND_ADJOINTS, scale=1.0):
    """``adjoint -> relative error`` of the staged adjoint (times ``scale``)."""

    errors = {}
    for adjoint in adjoints:
        reference = _oracle_adjoint(oracle_case, adjoint)
        assert np.max(np.abs(reference)) > 0.0, f"{adjoint}: the oracle adjoint is zero"
        errors[adjoint] = _relative_error(
            reference, scale * oracle_case["staged_adjoint"][adjoint].numpy()
        )
    return errors


def test_every_bound_adjoint_matches_upstream_autograd(oracle_case):
    """Each adjoint the reuse policy binds is an autograd gradient of upstream."""

    errors = _adjoint_errors(oracle_case)
    failing = {
        adjoint: error
        for adjoint, error in errors.items()
        if error >= _ADJOINT_TOLERANCE
    }
    assert not failing, f"adjoints above tolerance: {failing}"


def test_adjoint_comparison_rejects_a_wrong_adjoint(oracle_case):
    """The adjoint comparison can red: a scaled or sign-flipped adjoint is rejected."""

    assert max(_adjoint_errors(oracle_case).values()) < _ADJOINT_TOLERANCE
    scaled = _adjoint_errors(oracle_case, scale=2.0)
    negated = _adjoint_errors(oracle_case, scale=-1.0)
    assert min(scaled.values()) > 0.99, scaled
    assert min(negated.values()) > 1.99, negated


def test_unbound_scalar_seeds_match_upstream_autograd(oracle_case):
    """The two unbound seeds are checked too; reuse simply does not bind them."""

    oracle, staged = oracle_case["oracle"], oracle_case["staged_forward"]
    legs = oracle.m0_adjoints(staged["m0"])
    # The readouts are scalar: the readout leg has no l = 1 component.
    assert legs["readout_leg"][:, 1:, :].abs().max().item() == 0.0
    reference = {
        "m1_adj": oracle.arena_adjoint("m1", staged["m1"])["adjoint"].numpy(),
        "m0_scalar_adj": legs["readout_scalar"].numpy(),
    }
    for adjoint, expected in reference.items():
        _assert_matches(
            expected,
            oracle_case["staged_adjoint"][adjoint].numpy(),
            _ADJOINT_TOLERANCE,
            adjoint,
        )


def test_m0_legs_recompose_the_total_adjoint(oracle_case):
    """The staged split of ``dE/dm0`` is a split: the two legs are the total."""

    oracle = oracle_case["oracle"]
    result = oracle.m0_adjoints(oracle_case["staged_forward"]["m0"])
    recomposed = result["h1_leg"] + result["readout_leg"]
    np.testing.assert_allclose(
        recomposed.numpy(), result["total"].numpy(), rtol=0, atol=1e-15
    )


# ---------------------------------------------------------------------------
# Liveness and the origin of the scalars
# ---------------------------------------------------------------------------


def test_injected_arenas_are_live(oracle_case):
    """Perturbing an injected arena moves the downstream tap; its adjoint is nonzero."""

    import torch

    oracle = oracle_case["oracle"]
    downstream_of = dict(zip(ARENAS, (*ARENAS[1:], "node_energies"), strict=True))
    for name in ARENAS:
        staged = oracle_case["staged_forward"][name]
        taps, leaves = oracle.forward({name: staged})
        step = 1e-3 * staged.abs().max().item()
        moved = oracle.forward({name: staged + step})[0]
        downstream = downstream_of[name]
        assert (
            moved[downstream] - taps[downstream]
        ).abs().max().item() > 0.0, f"injecting {name} does not reach {downstream}"
        (gradient,) = torch.autograd.grad(taps["node_energies"].sum(), leaves[name])
        assert gradient.abs().max().item() > 0.0, f"{name} has a zero adjoint"


def test_normalization_comes_from_upstream_not_from_the_arena(oracle_case):
    """The staged inverse densities are one; the normalization lives upstream.

    On this route the exporter folds ``1 / avg_num_neighbors`` into the gemm
    tables, so the staged ``inverse_density`` arenas carry ``1.0``.  A harness
    that took its scalar from that arena would cancel the fold and check
    nothing.  The oracle takes it from upstream's own parameter, and the
    parameter is live.
    """

    import copy

    forward, oracle = oracle_case["forward"], oracle_case["oracle"]
    assert np.all(forward["inverse_density0"] == 1.0)
    assert np.all(forward["inverse_density1"] == 1.0)
    doubled = copy.deepcopy(oracle.model)
    doubled.interactions[0].avg_num_neighbors = (
        2.0 * oracle.model.interactions[0].avg_num_neighbors
    )
    moved = build_oracle(doubled, oracle.geometry).forward()[0]["a0"]
    base = oracle.forward()[0]["a0"]
    np.testing.assert_allclose(
        moved.detach().numpy(),
        0.5 * base.detach().numpy(),
        rtol=1e-12,
        atol=0.0,
    )


def test_a_harness_normalized_by_the_arena_scalar_is_rejected(oracle_case):
    """The forward cross-check bites only because the scalar is upstream's.

    A harness that took the normalization from the staged ``inverse_density``
    slab (``1.0`` on this route) instead of upstream's ``avg_num_neighbors``
    is a wrong statement of the model.  The forward cross-check must reject
    it: that is what "take scalars from upstream's own parameters" buys.
    """

    import copy

    forward, oracle = oracle_case["forward"], oracle_case["oracle"]
    from_arena = copy.deepcopy(oracle.model)
    for index, name in enumerate(("inverse_density0", "inverse_density1")):
        # ``dE/dmessage`` is scaled by ``1 / avg_num_neighbors`` upstream, so
        # an arena-derived harness divides by ``1 / inverse_density``.
        from_arena.interactions[index].avg_num_neighbors = 1.0 / float(forward[name][0])
    a0 = build_oracle(from_arena, oracle.geometry).forward()[0]["a0"]
    _assert_rejects(
        a0.detach().numpy(),
        oracle_case["staged_forward"]["a0"].numpy(),
        _FORWARD_TOLERANCE,
        "a0 with the normalization taken from the arena",
    )


def test_skip_without_mace_torch(monkeypatch):
    """The skip path names the import error."""

    import mh0_adjoint_oracle_harness as harness

    monkeypatch.setattr(harness, "mace_import_error", ImportError("no mace"))
    with pytest.raises(pytest.skip.Exception, match="mace-torch is not available"):
        harness.require_mace_torch()
