"""MH0 staged-shape matrix: deterministic fixtures and staged qualification.

The matrix enumerates channels ``C=32n`` (``n=1..4``), edge ``l_max`` 0..3, and
hidden ``L_max`` 0..2 for two-interaction models (48 channel/angular
combinations) plus the applicable single-layer shell layouts.  Every table,
contract, and fingerprint is derived from the declared shape
(``foundation_shape_matrix``); no C128/L1 table is relabeled.

The projected R0 radial width is ``(edge_l_max + 1) * C`` (e0 -> C, e1 -> 2C,
e2 -> 3C, e3 -> 4C); ``E == (edge_l_max + 1)^2`` is the M0 harmonic input
width, not an R0 width.

Fixture-integrity and negative tests run green on this base.  The
payload/contract fixture builders and Python model-level admission cover
every matrix shape; the native staged integration (the R0/R1/registry
staged install) remains pending beyond the promoted shapes.  The shape
classes observed green under ``--runxfail`` (two-layer e1..e3-L1/L2,
single-layer e1..e3-L1/e1..e3-L2) run as unmarked regression tests; every
other staged integration item keeps its strict-xfail mark.  An xpass
under ``strict`` is a failure on purpose: an xfail is not qualification
evidence, and promotion is evidenced only by a green ``--runxfail`` run:

    pytest symmetrix/test/test_foundation_pipeline_shape_matrix.py --runxfail

Under ``--runxfail`` every remaining staged refusal FAILS instead of
recording xfail, so that run is the per-case promotion command.
"""

from __future__ import annotations

import gc
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import symmetrix
from foundation_shape_matrix import (
    MATRIX_POLICIES,
    PENDING_CORE_INTEGRATION_REASON,
    assert_case_topology,
    case_by_id,
    case_payload_fingerprint,
    make_shape_model,
    qualification_node_ids,
    shape_cases,
    single_layer_shape_cases,
)

# Established numerical gates.  Do not loosen these for new shapes.
ENERGY_REL = 1e-5
ENERGY_ABS = 1e-6  # source: test_foundation_pipeline_second_shape.py staged-vs-direct energy gate
FORCES_RTOL = 1e-4
FORCES_ATOL = 1e-5  # same source, staged-vs-direct forces gate
STRESS_ABS_FLOOR = 2.0e-7
STRESS_REL = 2.0e-4  # source: test_symmetrix_calc.py per-element stress tolerance gate


def _admitted_at_base(case) -> bool:
    """Minimal base-support predicate, used ONLY for representative ordering.

    It mirrors nothing: its agreement with the production validator is pinned
    for every included case by
    ``test_model_level_base_admission_matches_the_production_validator``.
    This predicate is ordering input, never admission evidence.

    The landed standard-MACE gate admits the whole declared matrix (edge
    l_max 0..3, hidden L_max 0..2, the C=32n grid), so every included case
    orders as base-admitted.
    """

    return (
        case.edge_l_max in (0, 1, 2, 3)
        and case.hidden_l_max in (0, 1, 2)
        and 0 < case.channels <= 128
        and case.channels % 32 == 0
    )


def _ordered_cases(cases):
    """Deterministic representative ordering (base-supported first, then
    channels, then angular axes).

    The first item is the default-profile representative; every integration
    item carries the same strict-xfail mark on this base, so the ordering is
    about stable selection, not admission state.
    """

    return sorted(
        cases,
        key=lambda case: (
            not _admitted_at_base(case),
            case.channels,
            case.edge_l_max,
            case.hidden_l_max,
        ),
    )


def _integration_params(cases):
    """Mark only the not-yet-promoted matrix integration items strict-xfail.

    The payload/contract fixture builders and Python model-level admission
    cover every matrix shape.  The promoted shapes (observed green under
    ``--runxfail``, both checkpoint tests and both memory policies) run
    unmarked as regression tests; the native staged gates still refuse every
    other shape by construction (the hidden-L rule: two-layer L_max=0 and
    single-layer L_max=0, with the single-layer L_max at (1, 2)),
    so those items keep the strict-xfail mark with the
    pending-native reason.  An xpass after the integration generalizes is
    a hard failure that forces per-case promotion through a green
    ``--runxfail`` run (see the module docstring).
    """

    return [
        pytest.param(
            case.case_id,
            marks=(
                ()
                if case.case_id in PROMOTED_CASE_IDS
                else (
                    pytest.mark.xfail(
                        strict=True, reason=PENDING_CORE_INTEGRATION_REASON
                    ),
                )
            ),
            id=case.case_id,
        )
        for case in _ordered_cases(cases)
    ]


# Fixture-integrity tests cover both routes: included two-layer cases first,
# then the same grid at num_interactions=1 (40 + 40 = 80 ids).
_ALL_INCLUDED_CASES = tuple(case for case in shape_cases() if case.included) + tuple(
    case for case in single_layer_shape_cases() if case.included
)

# Shapes observed green under --runxfail on this branch: both checkpoint
# tests, both memory policies, all four nodes per id (192 integration nodes
# over 48 shapes).  Every other included shape keeps the strict-xfail mark.
# Never add an id here without its green --runxfail run as evidence.
PROMOTED_CASE_IDS = frozenset(
    {
        # Two-layer e1..e3-L1: the staged gate's two-interaction admission
        # class; e1/e2 reached numerical comparison once the capture extents
        # and admission shape derived from the declared topology.
        # Two-layer e1..e3-L2: admitted 2026-12-06 once the R1 admission
        # topology derives source_harmonics from the model's hidden L_max
        # (the staged R1 record/expectation disagreement refused every
        # two-layer L2 node at stage load before that fix); green
        # --runxfail run over all 48 nodes on this branch.
        "C32-e1-L1-2l",
        "C64-e1-L1-2l",
        "C96-e1-L1-2l",
        "C128-e1-L1-2l",
        "C32-e2-L1-2l",
        "C64-e2-L1-2l",
        "C96-e2-L1-2l",
        "C128-e2-L1-2l",
        "C32-e3-L1-2l",
        "C64-e3-L1-2l",
        "C96-e3-L1-2l",
        "C128-e3-L1-2l",
        "C32-e1-L2-2l",
        "C64-e1-L2-2l",
        "C96-e1-L2-2l",
        "C128-e1-L2-2l",
        "C32-e2-L2-2l",
        "C64-e2-L2-2l",
        "C96-e2-L2-2l",
        "C128-e2-L2-2l",
        "C32-e3-L2-2l",
        "C64-e3-L2-2l",
        "C96-e3-L2-2l",
        "C128-e3-L2-2l",
        # Single-layer e1..e3-L1 and e1..e3-L2: the single-layer admission
        # class.
        "C32-e1-L1-1l",
        "C64-e1-L1-1l",
        "C96-e1-L1-1l",
        "C128-e1-L1-1l",
        "C32-e2-L1-1l",
        "C64-e2-L1-1l",
        "C96-e2-L1-1l",
        "C128-e2-L1-1l",
        "C32-e3-L1-1l",
        "C64-e3-L1-1l",
        "C96-e3-L1-1l",
        "C128-e3-L1-1l",
        "C32-e1-L2-1l",
        "C64-e1-L2-1l",
        "C96-e1-L2-1l",
        "C128-e1-L2-1l",
        "C32-e2-L2-1l",
        "C64-e2-L2-1l",
        "C96-e2-L2-1l",
        "C128-e2-L2-1l",
        "C32-e3-L2-1l",
        "C64-e3-L2-1l",
        "C96-e3-L2-1l",
        "C128-e3-L2-1l",
    }
)


# ---------------------------------------------------------------------------
# Matrix enumeration and fixture integrity (must pass on this base).
# ---------------------------------------------------------------------------


def test_shape_matrix_enumerates_all_48_combinations_deterministically():
    cases = shape_cases()
    assert len(cases) == 48
    grid = {(case.channels, case.edge_l_max, case.hidden_l_max) for case in cases}
    assert grid == set(itertools.product((32, 64, 96, 128), (0, 1, 2, 3), (0, 1, 2)))
    assert len({case.case_id for case in cases}) == 48
    # Deterministic: a second enumeration is identical.
    assert shape_cases() == cases
    # Explicit exclusions, never silent drops.
    excluded = [case for case in cases if not case.included]
    assert excluded, "the matrix must name its physically meaningless corners"
    assert all(case.exclusion_reason for case in excluded)
    assert all(case.edge_l_max == 0 and case.hidden_l_max > 0 for case in excluded)
    # Retention-versus-adjoint-reuse is a policy axis, not a case axis: both
    # policies qualify the same cases through the same entry point.  The
    # emitted node ids themselves are pinned against a real pytest collection
    # by test_qualification_node_ids_exist_in_pytest_collection.
    assert tuple(MATRIX_POLICIES) == ("full-retention-v1", "reuse-adjoints-v1")


def test_qualification_node_ids_exist_in_pytest_collection():
    """Every emitted qualification id is a real, collectable pytest node.

    Behavioral contract for the qualification entry point: the ids are
    checked against an actual ``pytest --collect-only`` run in a fresh
    subprocess, not against this module's own dictionaries.  Two-layer tests
    must carry ``-2l`` case ids and single-layer tests ``-1l`` ids, and the
    integration collection must be exactly the emitted qualification set.
    """

    module_path = str(Path(__file__))
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", module_path],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
    )
    prefix = "test_foundation_pipeline_shape_matrix.py::"
    collected = {
        line.split(prefix, 1)[1]
        for line in completed.stdout.splitlines()
        if prefix in line
    }
    # Compare per-test node ids: the emitted ids carry the module name, the
    # collect-only output carries the rootdir-relative path.
    emitted = {
        node_id.split("::", 1)[1]
        for ids in qualification_node_ids().values()
        for node_id in ids
    }
    assert emitted, "the qualification entry point emitted no node ids"
    assert emitted <= collected, sorted(emitted - collected)
    integration_tests = {
        "test_staged_two_layer_numerical_parity",
        "test_staged_single_layer_numerical_parity",
        "test_staged_two_layer_reverse_checkpoints",
        "test_staged_single_layer_reverse_checkpoints",
    }
    collected_integration = {
        node for node in collected if node.split("[", 1)[0] in integration_tests
    }
    assert collected_integration == emitted, sorted(collected_integration ^ emitted)


def test_single_layer_shells_share_the_grid_and_exclusions():
    single = single_layer_shape_cases()
    two = shape_cases()
    assert len(single) == len(two) == 48
    assert [case.included for case in single] == [case.included for case in two]
    assert all(case.num_interactions == 1 for case in single)
    for case in single:
        assert case.edge_components == (case.edge_l_max + 1) ** 2
        assert case.hidden_components == (case.hidden_l_max + 1) ** 2


@pytest.mark.parametrize(
    ("edge_l_max", "hidden_l_max"),
    [(0, 0), (1, 1), (2, 2), (3, 1)],
)
def test_r0_projected_width_follows_edge_l_max_not_the_m0_harmonic_width(
    edge_l_max, hidden_l_max
):
    """R0 width is (edge_l_max+1)*C at C=32; E=(edge_l_max+1)^2 is M0-only.

    e0 -> C, e1 -> 2C, e2 -> 3C, e3 -> 4C, with one A0 block per edge
    harmonic order and an M0 harmonic input of 1/4/9/16.  Both competing
    readings -- a fixed 4C and E*C -- are wrong below edge l_max 3
    (compact_r1_model.foundation_r1_test_model: A0 has l_max+1 blocks and
    R0 is radial_network((edge_l_max+1)*channels)).
    """

    channels = 32
    model = make_shape_model(channels, edge_l_max, hidden_l_max, 2)
    assert (
        model["compact_radial"]["networks"]["R0"]["shape"][-1]
        == (edge_l_max + 1) * channels
    )
    assert len(model["A0_weights"][0]) == edge_l_max + 1
    assert (
        model["execution_contracts"]["M0"]["input_components"] == (edge_l_max + 1) ** 2
    )
    assert (
        model["foundation_pipeline"]["stages"]["M0"]["input_components"]
        == (edge_l_max + 1) ** 2
    )


@pytest.mark.parametrize(
    "case_id",
    [pytest.param(case.case_id, id=case.case_id) for case in _ALL_INCLUDED_CASES],
)
def test_built_model_declares_the_requested_shape(case_id):
    case = case_by_id(case_id)
    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    assert_case_topology(model, case)


@pytest.mark.parametrize(
    "case_id",
    [pytest.param(case.case_id, id=case.case_id) for case in _ALL_INCLUDED_CASES],
)
def test_fixture_contracts_pass_production_validation(case_id):
    """Production validators accept every included fixture (real oracle)."""

    from symmetrix.foundation_pipeline_contract import validate_foundation_pipeline
    from symmetrix.mace_execution_contract import (
        normalize_jit_r1_contract,
        normalize_standard_m0_contract,
        normalize_standard_r0_contract,
    )

    case = case_by_id(case_id)
    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    # Round-trip through the production normalizers: the contracts must be
    # canonical, not merely self-agreeing.
    normalize_jit_r1_contract(model["execution_contracts"]["R1"])
    normalize_standard_r0_contract(model["execution_contracts"]["R0"])
    normalize_standard_m0_contract(model["execution_contracts"]["M0"])
    # The payload validates against the expanded model tables (fingerprint
    # recomputation and coupled-coefficient parity included).
    validate_foundation_pipeline(model["foundation_pipeline"], model=model)


@pytest.mark.parametrize(
    "case_id",
    [pytest.param(case.case_id, id=case.case_id) for case in _ALL_INCLUDED_CASES],
)
def test_radial_embedding_equals_the_radial_network_penultimate_width(case_id):
    """Production rule: radial_embedding is the radial network's penultimate dim.

    The extractor reads the R0 contract's radial_embedding from
    ``compact_radial.networks.R0.shape[-2]`` (extract_mace_data), the compact
    radial model materializes its embedding width from that same axis
    (compact_radial.cpp), and the staged topology/loader compare the contract
    against it.  A declared constant that disagrees with the rebuilt network
    topology describes a different model than the fixture ships.
    """

    case = case_by_id(case_id)
    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    networks = model["compact_radial"]["networks"]
    assert (
        model["execution_contracts"]["R0"]["radial_embedding"]
        == networks["R0"]["shape"][-2]
    ), case_id
    if case.num_interactions == 2:
        assert (
            model["execution_contracts"]["R1"]["radial_embedding"]
            == networks["R1"]["shape"][-2]
        ), case_id


@pytest.mark.parametrize(
    "case_id",
    [
        pytest.param(case.case_id, id=case.case_id)
        for case in shape_cases()
        if case.included
    ],
)
def test_r1_paths_stay_inside_the_model_l_max(case_id):
    """Production rule: R1 path output l is truncated to the model l_max.

    The extractor takes Phi1_l from the second interaction's ``irreps_out``
    (bounded by l_max), and the staged lifecycle refuses a path with
    ``l < 0 or l > l_max``; an untruncated triangle enumeration leaks
    l > edge_l_max as soon as the hidden shell is wider than the edge shell.
    """

    case = case_by_id(case_id)
    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    paths = model["execution_contracts"]["R1"]["paths"]
    for path in paths:
        assert abs(path["edge_l"] - path["source_l"]) <= path["output_l"], (
            case_id,
            path,
        )
        assert path["output_l"] <= case.edge_l_max, (case_id, path)
    assert model["Phi1_l"] == [path["output_l"] for path in paths]


@pytest.mark.parametrize(
    "case_id",
    [pytest.param(case.case_id, id=case.case_id) for case in _ALL_INCLUDED_CASES],
)
def test_m0_correlation_equals_the_expanded_monomial_degree(case_id):
    """Production rule: the M0 correlation is the expanded monomials' max degree.

    The runtime derives the correlation from the monomial table
    (mace_kokkos_model) and ``add_standard_base_contracts`` passes the same
    derivation; a declared correlation above the table's degree contradicts
    the plugin manifest extents at load time.
    """

    case = case_by_id(case_id)
    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    derived = max(
        len(term) for terms in model["M0_monomials"].values() for term in terms
    )
    assert model["foundation_pipeline"]["correlation"] == derived, case_id
    assert model["execution_contracts"]["M0"]["correlation"] == derived, case_id


def _base_admission_outcome(case):
    """(admitted, refusal_message) from the production model validator."""

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    try:
        validate_foundation_pipeline_model(model)
    except ValueError as refusal:
        return False, str(refusal)
    return True, None


@pytest.mark.parametrize(
    "case_id",
    [pytest.param(case.case_id, id=case.case_id) for case in _ALL_INCLUDED_CASES],
)
def test_model_level_base_admission_matches_the_production_validator(case_id):
    """Green model-level admission for every included case, both routes.

    The production ``validate_foundation_pipeline_model`` is the source of
    truth.  The landed standard-MACE gate admits every included case (edge
    l_max 0..3, hidden L_max 0..2, the C=32n grid); the remaining pending
    refusals are the native staged install's (single-layer L_max gate,
    fixed M0 input/logical extent), not model-level admission.  The
    minimal ordering predicate must agree with every validator outcome.
    """

    case = case_by_id(case_id)
    admitted, refusal = _base_admission_outcome(case)
    assert admitted, (case_id, refusal)
    assert _admitted_at_base(case)


def test_every_table_is_derived_from_the_declared_shape_not_relabeled():
    """Narrow shapes must show their own widths, not C128/e3/L1 tables."""

    narrow = make_shape_model(32, 1, 1, 2)
    # A relabeled C128/e3 model would keep a 4*C radial output width and 4 A0
    # blocks; the declared e1 shape derives 2*C and 2 blocks.
    assert narrow["compact_radial"]["networks"]["R0"]["shape"][-1] == 2 * 32
    assert len(narrow["A0_weights"][0]) == 2
    assert narrow["execution_contracts"]["R1"]["channels"] == 32
    # Within each interaction route, every included case owns a distinct
    # payload fingerprint: two shapes of one route never share a payload
    # identity, so a relabeled table cannot hide.  Across routes the payload
    # legitimately coincides when the coupled graph coincides (E == H corners
    # e0-L0, e1-L1, e2-L2); the model-level identity still differs there.
    for route_cases in (shape_cases(), single_layer_shape_cases()):
        fingerprints = {}
        for case in route_cases:
            if not case.included:
                continue
            model = make_shape_model(
                case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
            )
            fingerprints[case.case_id] = case_payload_fingerprint(model)
        assert len(set(fingerprints.values())) == len(fingerprints)
    # The C32-e3-L1 and C128-e3-L1 payloads disagree although the stage basis
    # design is the same canonical diagonal+chain: identity is shape-scoped.
    two_layer = {
        case.case_id: make_shape_model(
            case.channels, case.edge_l_max, case.hidden_l_max, 2
        )
        for case in shape_cases()
        if case.included
    }
    assert case_payload_fingerprint(
        two_layer["C32-e3-L1-2l"]
    ) != case_payload_fingerprint(two_layer["C128-e3-L1-2l"])
    # The E==H corner: same payload, different declared graph.  The model
    # identity must still separate the routes.
    corner_two = make_shape_model(64, 1, 1, 2)
    corner_single = make_shape_model(64, 1, 1, 1)
    assert case_payload_fingerprint(corner_two) == case_payload_fingerprint(
        corner_single
    )
    assert corner_two["num_interactions"] != corner_single["num_interactions"]
    assert corner_two["Phi1_l"] and not corner_single["Phi1_l"]


def test_expanded_m0_weights_follow_the_declared_formula():
    """Expanded M0 weights reproduce this case's payload expansion exactly.

    A table copied from another case would not reproduce the per-case weight
    formula applied to this case's basis rows.
    """

    from symmetrix.foundation_pipeline_contract import _expanded_stage_polynomials

    case = case_by_id("C64-e2-L2-2l")
    model = make_shape_model(64, 2, 2, 2)
    stage = model["foundation_pipeline"]["stages"]["M0"]
    for species in (0, 1):
        for channel in (0, 17):
            expansion = _expanded_stage_polynomials(stage, species, channel)
            for output in range(case.hidden_components):
                monomials = model["M0_monomials"][str(output)]
                weights = model["M0_weights"][str(species)][str(output)][str(channel)]
                assert len(weights) == len(monomials)
                for term, value in zip(monomials, weights):
                    expected = expansion[output].get(tuple(term), 0.0)
                    assert math.isclose(expected, value, rel_tol=1e-5, abs_tol=1e-6), (
                        species,
                        channel,
                        output,
                        term,
                    )


def test_wigner_tables_match_sympy_when_available():
    """The test-local Racah CG table agrees with sympy's standard Wigner 3j.

    e3nn (0.4.4 and 0.6.0) stores a nonstandard m-indexing/sign convention in
    this environment, so the authoritative standard-convention oracle here is
    sympy.physics.wigner.
    """

    sympy_wigner = pytest.importorskip(
        "sympy.physics.wigner", reason="sympy Wigner 3j oracle unavailable"
    ).wigner_3j

    from foundation_shape_matrix import wigner_3j as fixture_wigner

    for l_edge in range(4):
        for l_source in range(3):
            for l_out in range(abs(l_edge - l_source), l_edge + l_source + 1):
                for m1 in range(-l_edge, l_edge + 1):
                    for m2 in range(-l_source, l_source + 1):
                        m3 = -(m1 + m2)
                        expected = float(
                            sympy_wigner(l_edge, l_source, l_out, m1, m2, m3)
                        )
                        actual = fixture_wigner(l_edge, l_source, l_out, m1, m2, m3)
                        assert abs(actual - expected) < 1e-12, (
                            l_edge,
                            l_source,
                            l_out,
                            m1,
                            m2,
                            m3,
                        )


def test_upstream_mace_constructs_single_layer_e3_l2_representative():
    """One known constructible shape is upstream-realizable: mace constructs it.

    The construction cross-check is the load-bearing oracle (an invalid
    declared shape fails upstream irreps parsing before any weights exist),
    and ``max_ell`` follows the EDGE harmonic ceiling, not the hidden shell
    width.  The claim is deliberately one representative -- C32/e3/L2
    single-layer -- not the matrix: upstream construction of the remaining
    shapes under the pinned (mace 0.3.17, e3nn 0.4.4, torch 2.5) triple, and
    any mace forward/numerical reference, stay part of the pending native
    integration record.  The proven construction pattern for further
    single-layer shells is ``_extracted_single_layer_model``
    (test_single_layer_foundation_pipeline.py).
    """

    pytest.importorskip("torch")
    mace_modules = pytest.importorskip("mace.modules")
    model_class = getattr(mace_modules, "MACE", None)
    if model_class is None:
        pytest.skip("upstream mace.modules.MACE unavailable")
    try:
        import torch
        from e3nn import o3
    except ImportError as exc:  # pragma: no cover - depends on mace-torch
        pytest.skip(f"mace-torch data tooling unavailable: {exc}")

    channels, edge_l_max, hidden_l_max, interactions = (32, 3, 2, 1)
    hidden_irreps = "+".join(
        f"{channels}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(hidden_l_max + 1)
    )
    edge_irreps = "+".join(
        f"1x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(edge_l_max + 1)
    )
    try:
        interaction_cls = mace_modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ]
        # mace 0.3.17 registers no linear first block; the agnostic residual
        # block is a valid first interaction for a shape-realizability probe.
        interaction_cls_first = interaction_cls
    except KeyError as exc:  # pragma: no cover - depends on mace-torch
        pytest.skip(f"mace-torch interaction blocks unavailable: {exc}")

    model = model_class(
        r_max=4.5,
        num_bessel=8,
        num_polynomial_cutoff=5,
        # The interaction output angular ceiling is the edge harmonics
        # (l_max), not the hidden shell width (L_max).
        max_ell=edge_l_max,
        interaction_cls=interaction_cls,
        interaction_cls_first=interaction_cls_first,
        num_interactions=interactions,
        num_elements=2,
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=torch.zeros(2),
        avg_num_neighbors=8.0,
        atomic_numbers=torch.tensor([1, 8]),
        correlation=3,
        gate=torch.nn.functional.silu,
        edge_irreps=edge_irreps,
    )
    # Construction is the assert: o3.Irreps parsing and the interaction
    # block build reject an invalid declared shape before any weights.
    assert model is not None


# ---------------------------------------------------------------------------
# Negative tests (stable before and after the core lands).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channels", "reason_fragment"),
    [
        (72, "multiple of the 32-lane"),
        (100, "multiple of the 32-lane"),
        (160, "exceeds the qualified"),
    ],
)
def test_out_of_matrix_channel_counts_are_refused(channels, reason_fragment):
    with pytest.raises(ValueError, match=reason_fragment):
        make_shape_model(channels, 3, 1, 2)


def test_edge_l_max_4_is_out_of_matrix_scope():
    with pytest.raises(ValueError, match="outside the matrix"):
        make_shape_model(128, 4, 1, 2)
    # The production topology helper keeps refusing l_max 4 after the core
    # generalizes 0..3; the unrolled harmonic tables stay arithmetic-required.
    from symmetrix.foundation_pipeline_shape import _static_program

    with pytest.raises(ValueError, match=r"edge_harmonics\.l_max: 4"):
        _static_program(
            {
                "channels": 128,
                "edge_harmonics": {"l_max": 4},
                "source_harmonics": {"l_max": 1},
            }
        )


def test_native_renderer_refuses_unserviceable_channel_counts():
    """Renderer arithmetic: non-multiples of 32 and C>128 refuse, 32n<=128 serve."""

    for channels in (72, 100):
        with pytest.raises(ValueError, match="must be a multiple of 32"):
            symmetrix._render_stage_source(
                "readout",
                "warp_float",
                {"foundation_pipeline": {"channels": channels, "readout_hidden": 16}},
                "sm_120",
            )
    with pytest.raises(ValueError, match="exceeds the 128-thread"):
        symmetrix._render_stage_source(
            "readout",
            "baseline",
            {"foundation_pipeline": {"channels": 160, "readout_hidden": 16}},
            "sm_120",
        )
    # The matrix's own channel axis renders cleanly at every qualified width.
    for channels in (32, 64, 96, 128):
        source = symmetrix._render_stage_source(
            "readout",
            "baseline",
            {"foundation_pipeline": {"channels": channels, "readout_hidden": 16}},
            "sm_120",
        )
        assert f"channel >= {channels}" in source


def test_excluded_combinations_are_refused_with_a_reason():
    for case in shape_cases():
        if case.included:
            continue
        with pytest.raises(ValueError, match="excluded from the matrix"):
            make_shape_model(case.channels, case.edge_l_max, case.hidden_l_max, 2)
        with pytest.raises(ValueError, match="excluded from the matrix"):
            make_shape_model(case.channels, case.edge_l_max, case.hidden_l_max, 1)


# ---------------------------------------------------------------------------
# Staged integration: strict-xfail until the core lands.
# ---------------------------------------------------------------------------


def _jit_cache(tmp_path, monkeypatch):
    cache = tmp_path / "jit-cache"
    cache.mkdir()
    cache.chmod(0o700)
    cache.parent.chmod(0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    return cache


def _write_model(tmp_path, case):
    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    path = tmp_path / f"{case.case_id}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


def _water_atoms():
    from foundation_stage_test_utils import _water_atoms as _atoms

    return _atoms()


def _reference_on_direct_route(model_path):
    """Whole-module direct route on the identical synthetic tables.

    An unsupported whole-module route must never act as a false oracle: a
    route refusal fails the item (strict-xfail captures it pre-core) and
    names the MACE-torch reference as the pending integration.  A skip here
    would mask a post-core preparation failure.
    """

    from symmetrix import Symmetrix

    reference = Symmetrix(model_path, dtype="float32", streamed_edges="direct")
    atoms = _water_atoms()
    try:
        reference.get_potential_energy(atoms)
    except Exception as exc:
        message = (
            f"whole-module route cannot evaluate {model_path.name} ({exc}); "
            "the MACE-torch reference for this shape is pending integration"
        )
        _close([reference])
        pytest.fail(message, pytrace=False)
    return reference, atoms


def _staged_calculator(model_path, policy):
    from foundation_stage_test_utils import _calculator

    calculator = _calculator(model_path)
    calculator.evaluator._set_mh0_state_policy(policy)
    return calculator


def _close(calculators):
    for calculator in calculators:
        calculator.evaluator = None
    gc.collect()


def _assert_staged_parity(tmp_path, monkeypatch, case_id, policy):
    """Staged route equals the whole-module route on all four quantities."""

    case = case_by_id(case_id)
    _jit_cache(tmp_path, monkeypatch)
    model_path = _write_model(tmp_path, case)
    reference, atoms = _reference_on_direct_route(model_path)
    staged = None
    try:
        reference_energy = reference.get_potential_energy(atoms)
        reference_forces = np.array(reference.get_forces(atoms))
        reference_stress = np.array(reference.get_stress(atoms))
        reference_energies = np.array(reference.results["energies"])

        staged = _staged_calculator(model_path, policy)
        energy = staged.get_potential_energy(atoms)
        forces = np.array(staged.get_forces(atoms))
        stress = np.array(staged.get_stress(atoms))
        energies = np.array(staged.results["energies"])
    finally:
        _close([reference] + ([staged] if staged is not None else []))

    assert energy == pytest.approx(reference_energy, rel=ENERGY_REL, abs=ENERGY_ABS)
    assert energies.shape == reference_energies.shape == (len(atoms),)
    np.testing.assert_allclose(
        energies, reference_energies, rtol=FORCES_RTOL, atol=FORCES_ATOL
    )
    np.testing.assert_allclose(
        forces, reference_forces, rtol=FORCES_RTOL, atol=FORCES_ATOL
    )
    stress_gate = STRESS_ABS_FLOOR + STRESS_REL * np.abs(reference_stress)
    assert np.all(np.abs(stress - reference_stress) <= stress_gate)


TWO_LAYER_CASES = _integration_params([case for case in shape_cases() if case.included])
SINGLE_LAYER_CASES = _integration_params(
    [case for case in single_layer_shape_cases() if case.included]
)


def test_integration_items_are_strict_xfail_pending_native_integration():
    """Promoted shapes run unmarked; every other shape is strict-xfail.

    Promotion evidence is a green ``pytest <module> --runxfail`` run per
    node (both checkpoint tests, both memory policies); an xpass is still a
    hard failure for the shapes that remain marked, forcing per-case
    promotion through a green ``--runxfail`` run.  The pending reason must
    name the native R0/R1/registry surfaces without claiming staged support.
    """

    assert "pending native" in PENDING_CORE_INTEGRATION_REASON
    for surface in ("R0", "R1", "registry"):
        assert surface in PENDING_CORE_INTEGRATION_REASON
    assert "not claimed" in PENDING_CORE_INTEGRATION_REASON
    for pending in ("16", "R0 projected width", "A0 block count", "single-layer"):
        assert pending in PENDING_CORE_INTEGRATION_REASON
    # A typo in a promoted id silently de-promotes that shape: the
    # misspelled id matches no parametrized item, so the real id falls
    # back to strict-xfail and only a --runxfail run would notice.
    # Every promoted id must name a parametrized integration item.
    parametrized_ids = {param.id for param in (*TWO_LAYER_CASES, *SINGLE_LAYER_CASES)}
    unparametrized = PROMOTED_CASE_IDS - parametrized_ids
    assert not unparametrized, sorted(unparametrized)
    for param in (*TWO_LAYER_CASES, *SINGLE_LAYER_CASES):
        xfails = [mark for mark in param.marks if mark.mark.name == "xfail"]
        if param.id in PROMOTED_CASE_IDS:
            assert not xfails, param.id
            assert case_by_id(param.id).included, param.id
            continue
        assert len(xfails) == 1, param.id
        (mark,) = xfails
        assert mark.mark.kwargs.get("strict") is True
        assert mark.mark.kwargs.get("reason") == PENDING_CORE_INTEGRATION_REASON


def _refuse_model_admission_and_assert_no_leak(tmp_path, native):
    """Arm 1: model prevalidation refuses before any native evaluator exists.

    A prior test in the same worker can leave an uncollected reference cycle
    holding a live native evaluator, so the baseline is taken after a
    collection: the durable count is the only admissible baseline.
    """

    gc.collect()
    baseline = native._kokkos_live_object_count()
    model = make_shape_model(32, 3, 1, 2)
    model["num_channels"] = 48
    model_path = tmp_path / "C48-e3-L1-2l.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    with pytest.raises(
        ValueError, match="Standard field-free MACE staged admission requires"
    ) as excinfo:
        _staged_calculator(model_path, "reuse-adjoints-v1")
    # excinfo keeps the refusal frames alive exactly as a retained report
    # does.
    gc.collect()
    live = native._kokkos_live_object_count()
    assert live == baseline, (
        "model-refused fixture leaked a native evaluator through the "
        f"retained traceback: {live} live objects vs baseline {baseline}"
    )
    del excinfo
    gc.collect()
    live = native._kokkos_live_object_count()
    assert live == baseline, (
        "model-refused fixture leaked a native evaluator after the "
        f"traceback was dropped: {live} live objects vs baseline {baseline}"
    )


def test_lifetime_baseline_ignores_an_uncollected_native_cycle(tmp_path, monkeypatch):
    """A worker's leftover native cycle must not read as a refusal leak.

    An earlier test can drop a native evaluator into an uncollected
    reference cycle.  The refusal cell must collect that cycle before it
    takes its baseline; otherwise the baseline counts the collectable
    object, the refusal's own collection drops it, and a clean refusal
    reads as a leak.
    """

    native = symmetrix.load_backend()
    _jit_cache(tmp_path, monkeypatch)
    model_path = _write_model(tmp_path, case_by_id("C32-e3-L1-2l"))
    atoms = _water_atoms()
    calculator = _staged_calculator(model_path, "reuse-adjoints-v1")
    atoms.calc = calculator
    calculator.atoms = atoms
    del atoms, calculator
    assert native._kokkos_live_object_count() >= 1
    _refuse_model_admission_and_assert_no_leak(tmp_path, native)


def test_refused_staged_install_leaves_no_live_native_evaluator(tmp_path, monkeypatch):
    """A refused staged install leaks no persistent native evaluator.

    Two defenses keep the leak closed, and both arms are exercised here.

    Arm 1 (model-refused fixture): the landed standard-MACE gate admits the
    whole declared matrix grid, so the arm mutates one declared field off
    the 32-lane tiling; ``validate_foundation_pipeline_model`` refuses by
    name BEFORE any native evaluator exists, so nothing half-built exists
    to survive in the refusal's traceback.  Without that defense, the
    retained traceback kept the half-built calculator alive, conftest's
    session-finalization gate failed with a live-evaluator RuntimeError,
    and pytest 9 converted that into a second wasxfail teardown report on
    the marked item.  (The fixture pinned on the pre-integration base,
    C128-e3-L0-1l, is now admitted at model level; its refusal moved to
    the native gate, which is arm 2's surface.)

    Arm 2 (admitted fixture, C32-e3-L0-1l): prevalidation passes, the
    evaluator is created, and the native gate still refuses single-layer
    L_max=0 by name ("L_max in (1, 2)") inside the
    enable_foundation_pipeline/configure_direct_jit block, so the
    except-BaseException cleanup runs and drops the evaluator before
    re-raising.  While the refusal traceback is alive a production frame
    local (in install_foundation_staged_bundle) may keep the evaluator
    rooted (Python 3.12 frame-local writes cannot reach it), which is a
    documented residual; the enforceable contract is that nothing survives
    the traceback -- a dropped report's state -- and the count returns to
    the pre-call baseline.  A Symmetrix constructor failure has no
    calculator handle at all, so that residual stays documented in
    _calculator.
    """

    native = symmetrix.load_backend()
    # An earlier test's uncollected reference cycle can hold a live native
    # evaluator; take the baseline after a collection so the count is the
    # durable one, not an object this cell's own collection drops.
    gc.collect()
    baseline = native._kokkos_live_object_count()

    # Arm 1: prevalidation refuses by name before any evaluator exists.
    _refuse_model_admission_and_assert_no_leak(tmp_path, native)
    _jit_cache(tmp_path, monkeypatch)

    # Arm 2: admitted model, install refuses after the evaluator exists.
    # The native gate still requires single-layer L_max in (1, 2) on this
    # tree; hit that named refusal rather than the JIT-required gate by
    # restoring the default policy after the cache isolation.
    monkeypatch.delenv("SYMMETRIX_JIT_POLICY", raising=False)
    model_path = _write_model(tmp_path, case_by_id("C32-e3-L0-1l"))
    with pytest.raises(ValueError, match=r"L_max in \(1, 2\)") as excinfo:
        _staged_calculator(model_path, "reuse-adjoints-v1")
    # While excinfo is alive a production frame local may legitimately keep
    # the evaluator rooted (baseline+1); only the post-traceback count is
    # the contract.
    gc.collect()
    del excinfo
    gc.collect()
    live = native._kokkos_live_object_count()
    assert live == baseline, (
        "admitted-model staged install leaked a native evaluator past the "
        f"refusal traceback: {live} live objects vs baseline {baseline}"
    )


def test_retained_refusal_traceback_keeps_no_evaluator_alive(tmp_path, monkeypatch):
    """A retained strict-xfail traceback must not keep the evaluator alive.

    Pytest holds a strict-xfail failure's traceback until session
    finalization.  A helper that re-raises the original exception with its
    traceback lets production frame locals along the install path (for
    example install_foundation_staged_bundle's evaluator handle) root the
    evaluator: conftest's finalization gate then raises and pytest records
    a second wasxfail at teardown -- the flaky duplicate xfail.  The helper
    must reduce the refusal to text and drop the exception frames before
    re-raising, so even this retained state -- the exception, traceback
    included, held across a full collection -- returns the live count to
    the pre-call baseline.
    """

    native = symmetrix.load_backend()
    baseline = native._kokkos_live_object_count()
    _jit_cache(tmp_path, monkeypatch)
    # Default JIT policy: the refusal must be the named native gate raised
    # after the evaluator exists, not a JIT-policy refusal.
    monkeypatch.delenv("SYMMETRIX_JIT_POLICY", raising=False)
    model_path = _write_model(tmp_path, case_by_id("C32-e3-L0-1l"))
    held = None
    try:
        _staged_calculator(model_path, "reuse-adjoints-v1")
    except BaseException as caught:  # retained-report shape, not handling
        held = caught
    assert held is not None, "the staged install was expected to refuse"
    gc.collect()
    live = native._kokkos_live_object_count()
    assert live == baseline, (
        "a retained refusal traceback kept a native evaluator alive: "
        f"{live} live objects vs baseline {baseline}; refusal was "
        f"{type(held).__name__}: {held}"
    )


def test_prevalidation_judges_the_head_selected_projection(monkeypatch):
    """Prevalidation judges the same post-head-selection projection install uses.

    ``enable_foundation_pipeline`` installs
    ``select_prediction_head(model_data, calculator.head)``, so the
    helper's model-level prevalidation must validate that projected object,
    never the raw file JSON.  The matrix fixtures are legacy single-head
    JSON, and no small multi-head fixture exists in this tree, so this test
    synthesizes the minimal two-head section to pin the projection contract;
    building a real multi-head checkpoint fixture remains open machinery.
    """

    from foundation_stage_test_utils import _prevalidate_model_projection

    model = make_shape_model(32, 3, 1, 2)
    head_fields = {
        "atomic_energies": model["atomic_energies"],
        "readout_1_weights": model["readout_1_weights"],
        "readout_2_weights_1": model["readout_2_weights_1"],
        "readout_2_weights_2": model["readout_2_weights_2"],
    }
    model["prediction_heads"] = {
        "schema_version": 1,
        "names": ["energy", "forces"],
        "default": "energy",
        "parameters": {
            "energy": head_fields,
            "forces": {
                "atomic_energies": [-3.0, -4.0],
                "readout_1_weights": model["readout_1_weights"],
                "readout_2_weights_1": model["readout_2_weights_1"],
                "readout_2_weights_2": model["readout_2_weights_2"],
            },
        },
    }
    seen = {}

    def spy(model_data):
        seen["model"] = model_data

    monkeypatch.setattr(
        "symmetrix.foundation_pipeline_artifact.validate_foundation_pipeline_model",
        spy,
    )
    projected = _prevalidate_model_projection(model, head="forces")
    validated = seen["model"]
    assert validated is projected
    assert validated is not model
    assert validated["head"] == "forces"
    assert validated["selected_head"] == "forces"
    assert validated["available_heads"] == ["energy", "forces"]
    assert validated["atomic_energies"] == [-3.0, -4.0]


@pytest.mark.parametrize("policy", MATRIX_POLICIES)
@pytest.mark.parametrize("case_id", TWO_LAYER_CASES)
def test_staged_two_layer_numerical_parity(tmp_path, monkeypatch, case_id, policy):
    _assert_staged_parity(tmp_path, monkeypatch, case_id, policy)


@pytest.mark.parametrize("policy", MATRIX_POLICIES)
@pytest.mark.parametrize("case_id", SINGLE_LAYER_CASES)
def test_staged_single_layer_numerical_parity(tmp_path, monkeypatch, case_id, policy):
    _assert_staged_parity(tmp_path, monkeypatch, case_id, policy)


@pytest.mark.parametrize("policy", MATRIX_POLICIES)
@pytest.mark.parametrize("case_id", TWO_LAYER_CASES)
def test_staged_two_layer_reverse_checkpoints(tmp_path, monkeypatch, case_id, policy):
    """Reverse cursor checkpoints match retained evaluation under the policy."""

    from test_foundation_pipeline_cursor import (
        FORWARD_FIELDS,
        RESULT_FIELDS,
        REVERSE_FIELDS,
        TWO_LAYER_CHECKPOINTS,
        TWO_LAYER_REVERSE_CHECKPOINTS,
        _assert_compare,
        _cursor,
        _final_retained,
        _prepare_graph,
        _stepped_cursor,
    )

    case = case_by_id(case_id)
    _jit_cache(tmp_path, monkeypatch)
    model_path = _write_model(tmp_path, case)
    from foundation_stage_test_utils import _calculator

    full = stepped = None
    try:
        # Construction sits inside the try: a second-calculator failure must
        # not leak the first.
        atoms = _water_atoms()
        full = _calculator(model_path)
        stepped = _calculator(model_path)
        for calculator in (full, stepped):
            calculator.evaluator._set_mh0_state_policy(policy)
        full.get_potential_energy(atoms)
        _prepare_graph(stepped.evaluator, atoms)
        full.get_forces(atoms)
        full.get_stress(atoms)
        reference = _final_retained(_cursor(full.evaluator, atoms), atoms)
        cursor = _stepped_cursor(stepped.evaluator, atoms)
        assert tuple(cursor.checkpoints()) == (
            TWO_LAYER_CHECKPOINTS + TWO_LAYER_REVERSE_CHECKPOINTS
        )
        cursor.run_until("readout")
        for checkpoint, field in (
            ("reverse_begin", "h1_adj"),
            ("m1_reverse", "a1_adj"),
            ("gemm_a1_reverse", "phi1_adj"),
            ("r1_reverse", "h1_adj"),
            ("gemm_h1_reverse", "m0_adj"),
            ("m0_reverse", "a0_adj"),
            ("gemm_r0_reverse", "phi0_adj"),
            ("r0_reverse", "directed_forces"),
            ("finalize", "directed_forces"),
        ):
            cursor.run_until(checkpoint)
            assert cursor.state_view()["fields"][field]["valid"], (checkpoint, field)
        result = cursor.reduce_results(float(atoms.get_volume()))
        assert np.asarray(result["atom_forces"]).shape == (3 * len(atoms),)
        report = _assert_compare(
            cursor, reference, FORWARD_FIELDS + REVERSE_FIELDS + RESULT_FIELDS
        )
        assert report["ok"] is True
    finally:
        _close([calculator for calculator in (full, stepped) if calculator is not None])


@pytest.mark.parametrize("policy", MATRIX_POLICIES)
@pytest.mark.parametrize("case_id", SINGLE_LAYER_CASES)
def test_staged_single_layer_reverse_checkpoints(
    tmp_path, monkeypatch, case_id, policy
):
    """Single-layer reverse: five-stage chain under both memory policies."""

    from test_foundation_pipeline_cursor import (
        FORWARD_FIELDS,
        RESULT_FIELDS,
        REVERSE_FIELDS,
        SINGLE_LAYER_CHECKPOINTS,
        SINGLE_LAYER_REVERSE_CHECKPOINTS,
        _assert_compare,
        _cursor,
        _final_retained,
        _prepare_graph,
        _stepped_cursor,
    )

    case = case_by_id(case_id)
    _jit_cache(tmp_path, monkeypatch)
    model_path = _write_model(tmp_path, case)
    from foundation_stage_test_utils import _calculator

    full = stepped = None
    try:
        # Construction sits inside the try: a second-calculator failure must
        # not leak the first.
        atoms = _water_atoms()
        full = _calculator(model_path)
        stepped = _calculator(model_path)
        for calculator in (full, stepped):
            calculator.evaluator._set_mh0_state_policy(policy)
        full.get_potential_energy(atoms)
        _prepare_graph(stepped.evaluator, atoms)
        full.get_forces(atoms)
        full.get_stress(atoms)
        reference = _final_retained(_cursor(full.evaluator, atoms), atoms)
        cursor = _stepped_cursor(stepped.evaluator, atoms)
        assert tuple(cursor.checkpoints()) == (
            SINGLE_LAYER_CHECKPOINTS + SINGLE_LAYER_REVERSE_CHECKPOINTS
        )
        cursor.run_until("readout")
        for checkpoint, field in (
            ("gemm_h1_reverse", "m0_adj"),
            ("m0_reverse", "a0_adj"),
            ("gemm_r0_reverse", "phi0_adj"),
            ("r0_reverse", "directed_forces"),
            ("finalize", "directed_forces"),
        ):
            cursor.run_until(checkpoint)
            assert cursor.state_view()["fields"][field]["valid"], (checkpoint, field)
        cursor.reduce_results(float(atoms.get_volume()))
        report = _assert_compare(
            cursor, reference, FORWARD_FIELDS + REVERSE_FIELDS + RESULT_FIELDS
        )
        assert report["ok"] is True
    finally:
        _close([calculator for calculator in (full, stepped) if calculator is not None])
