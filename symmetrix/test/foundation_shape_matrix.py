"""Deterministic MH0 staged-shape matrix fixtures (test-local).

The matrix enumerates channels ``C=32n`` for ``n=1..4``, edge harmonics
``l_max`` 0..3, and hidden shells ``L_max`` 0..2.  Two-interaction models give
the 48 channel/angular combinations; the single-layer shells enumerate the
same grid with ``num_interactions=1``.  Every spline, weight, monomial,
execution contract, and payload fingerprint is derived from the declared
shape: no C128/L1 table is copied and relabeled, and validation is never
weakened to admit a fixture.

Physically meaningless corners are excluded explicitly: the coupled M0
readout cannot synthesize hidden momentum ``L`` from scalar-only edge
harmonics (the reachable momentum ceiling is ``correlation * edge_l_max``),
so ``edge_l_max == 0`` with ``L_max > 0`` is named and refused rather than
silently dropped.

Capture extents derive from the declared topology rather than a fixed
four-component M0 logical extent (pinned by
``test_capture_extents_derive_from_declared_topology``).  Python
model-level admission
accepts the whole declared matrix on this base; the pending refusal is the
native staged install, surfaced through strict-xfail marks on the
not-yet-promoted integration items with the pending-native-integration
reason (the shape classes observed green under ``--runxfail`` run unmarked
as regression tests); any base-support predicate kept for test ordering is
pinned against the production validator, never trusted as admission
evidence.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from functools import cache
from math import factorial, sqrt
from pathlib import Path

MATRIX_CHANNELS = (32, 64, 96, 128)
MATRIX_EDGE_L_MAXES = (0, 1, 2, 3)
MATRIX_HIDDEN_L_MAXES = (0, 1, 2)
MATRIX_POLICIES = ("full-retention-v1", "reuse-adjoints-v1")
MATRIX_ATOMIC_NUMBERS = (1, 8)
# The default compact radial layout's hidden layer width (the qualified
# shape). The radial embedding is never declared separately: it is the radial
# network's penultimate dim (production: extract_mace_data reads R0 shape[-2],
# and the staged runtime/loader compare against it), and this layout
# materializes that axis from the width each model declares.
MATRIX_RADIAL_HIDDEN_WIDTH = 64
MATRIX_QUALIFICATION_MODULE = "test_foundation_pipeline_shape_matrix.py"

PENDING_CORE_INTEGRATION_REASON = (
    "pending native integration: the shape classes observed green under "
    "--runxfail (two-layer e1..e3-L1/L2, single-layer e1..e3-L1/e1..e3-L2) "
    "run as promoted regression tests; the native staged gates still refuse "
    "the remaining hidden-L corners - two-layer L_max=0 and single-layer "
    "L_max=0, while the single-layer L_max stays at (1, 2); "
    "the historical fixed 16-component M0 harmonic input, the 4C R0 "
    "projected width, and the A0 block count at 4 no longer gate admission "
    "because the declared topology derives them; R0/R1/registry staged "
    "support beyond the promoted shapes is not claimed"
)


@dataclass(frozen=True)
class ShapeCase:
    """One declared shape of the matrix."""

    channels: int
    edge_l_max: int
    hidden_l_max: int
    num_interactions: int

    @property
    def case_id(self) -> str:
        return (
            f"C{self.channels}-e{self.edge_l_max}-L{self.hidden_l_max}"
            f"-{self.num_interactions}l"
        )

    @property
    def edge_components(self) -> int:
        return (self.edge_l_max + 1) ** 2

    @property
    def hidden_components(self) -> int:
        return (self.hidden_l_max + 1) ** 2

    @property
    def exclusion_reason(self) -> str | None:
        if self.edge_l_max == 0 and self.hidden_l_max > 0:
            return (
                f"the coupled M0 readout cannot synthesize hidden momentum "
                f"L={self.hidden_l_max} from scalar-only edge harmonics (the "
                f"reachable momentum ceiling is correlation * l_max = 0)"
            )
        return None

    @property
    def included(self) -> bool:
        return self.exclusion_reason is None


def _grid(num_interactions: int) -> tuple[ShapeCase, ...]:
    return tuple(
        ShapeCase(channels, edge_l_max, hidden_l_max, num_interactions)
        for channels, edge_l_max, hidden_l_max in itertools.product(
            MATRIX_CHANNELS, MATRIX_EDGE_L_MAXES, MATRIX_HIDDEN_L_MAXES
        )
    )


def shape_cases() -> tuple[ShapeCase, ...]:
    """All 48 two-interaction combinations with explicit exclusions."""

    return _grid(2)


def single_layer_shape_cases() -> tuple[ShapeCase, ...]:
    """The same grid at ``num_interactions=1`` (applicable shell layouts)."""

    return _grid(1)


def included_cases() -> tuple[ShapeCase, ...]:
    return tuple(case for case in shape_cases() if case.included)


def case_by_id(case_id: str) -> ShapeCase:
    for case in _grid(1) + _grid(2):
        if case.case_id == case_id:
            return case
    raise KeyError(f"unknown shape matrix case id: {case_id}")


def _validate_declared_shape(
    channels: int, edge_l_max: int, hidden_l_max: int, num_interactions: int
) -> ShapeCase:
    case = ShapeCase(channels, edge_l_max, hidden_l_max, num_interactions)
    if num_interactions not in (1, 2):
        raise ValueError(
            f"num_interactions={num_interactions!r} outside the matrix; the "
            "staged shape matrix qualifies one- and two-interaction graphs only"
        )
    if channels not in MATRIX_CHANNELS:
        if (
            isinstance(channels, int)
            and not isinstance(channels, bool)
            and channels % 32 == 0
        ):
            raise ValueError(
                f"channels {channels} exceeds the qualified C<=128 range; "
                "C>128 tiling is out of scope for this matrix"
            )
        raise ValueError(
            f"channels {channels} is not a multiple of the 32-lane tiling; "
            "the matrix declares C=32n for n=1..4"
        )
    if edge_l_max not in MATRIX_EDGE_L_MAXES:
        raise ValueError(
            f"edge l_max={edge_l_max} outside the matrix 0..3; l_max>3 is out "
            "of scope (the unrolled 16-harmonic R0/R1 tables end at l_max 3)"
        )
    if hidden_l_max not in MATRIX_HIDDEN_L_MAXES:
        raise ValueError(f"hidden L_max={hidden_l_max} outside the matrix 0..2")
    if not case.included:
        raise ValueError(
            f"shape {case.case_id} is excluded from the matrix: {case.exclusion_reason}"
        )
    return case


# ---------------------------------------------------------------------------
# Clebsch-Gordan tables (exact Racah-formula Wigner 3j, test-local).
# ---------------------------------------------------------------------------


@cache
def wigner_3j(l1: int, l2: int, l3: int, m1: int, m2: int, m3: int) -> float:
    """Exact Wigner 3j via the Racah formula for the matrix's angular range."""

    if abs(m1) > l1 or abs(m2) > l2 or abs(m3) > l3:
        return 0.0
    if m1 + m2 + m3 != 0 or l3 < abs(l1 - l2) or l3 > l1 + l2:
        return 0.0
    delta = (
        factorial(l1 + l2 - l3)
        * factorial(l1 - l2 + l3)
        * factorial(-l1 + l2 + l3)
        / factorial(l1 + l2 + l3 + 1)
    )
    t_min = max(0, l2 - l3 - m1, l1 - l3 + m2)
    t_max = min(l1 + l2 - l3, l1 - m1, l2 + m2)
    total = 0.0
    for t in range(t_min, t_max + 1):
        arguments = (
            t,
            l1 + l2 - l3 - t,
            l1 - m1 - t,
            l2 + m2 - t,
            l3 - l2 + m1 + t,
            l3 - l1 - m2 + t,
        )
        if any(value < 0 for value in arguments):
            continue
        denominator = 1
        for value in arguments:
            denominator *= factorial(value)
        total += (-1) ** t / denominator
    numerator = (
        factorial(l1 + m1)
        * factorial(l1 - m1)
        * factorial(l2 + m2)
        * factorial(l2 - m2)
        * factorial(l3 + m3)
        * factorial(l3 - m3)
    )
    sign = (-1) ** (l1 - l2 - m3)
    return sign * sqrt(delta) * sqrt(numerator) * total


def _irreps_label(count: int, l_max: int) -> str:
    return "+".join(
        f"{count}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(l_max + 1)
    )


def _r1_contract(
    channels: int, edge_l_max: int, hidden_l_max: int, radial_embedding: int
) -> dict:
    """Build the full-shell uvu R1 contract for the declared angular axes.

    Paths cover every triangle-valid (edge_l, source_l, output_l) triple
    truncated to the model l_max (production takes Phi1_l from the second
    interaction's irreps_out, and the staged lifecycle refuses a path with
    l < 0 or l > l_max); sparse terms enumerate every (output component,
    path, edge_lm, source_lm) combination with its exact Wigner 3j
    coefficient, in the contract's ``edge_lm,source_lm,path,output_m``
    ordering semantics.
    """

    from symmetrix.mace_execution_contract import make_factorized_contract

    paths = []
    for l_edge in range(edge_l_max + 1):
        for l_source in range(hidden_l_max + 1):
            for l_out in range(
                abs(l_edge - l_source), min(l_edge + l_source, edge_l_max) + 1
            ):
                paths.append((l_out, l_edge, l_source))

    instructions = [
        {"connection_mode": "uvu", "has_weight": True, "path_shape": [channels, 1]}
        for _ in paths
    ]
    path_offsets = [0]
    for l_out, l_edge, l_source in paths:
        path_offsets.append(path_offsets[-1] + (2 * l_edge + 1) * (2 * l_source + 1))

    sparse_lme: list[int] = []
    sparse_lm1: list[int] = []
    sparse_lm2: list[int] = []
    sparse_rows: list[int] = []
    sparse_coefficients: list[float] = []
    groups: dict[int, list[int]] = {}
    for index, (l_out, _, _) in enumerate(paths):
        groups.setdefault(l_out, []).append(index)
    lme = 0
    for l_out in sorted(groups):
        for component in range(2 * l_out + 1):
            for path_index in groups[l_out]:
                _, l_edge, l_source = paths[path_index]
                m_out = component - l_out
                for edge_component in range(2 * l_edge + 1):
                    for source_component in range(2 * l_source + 1):
                        m1 = edge_component - l_edge
                        m2 = source_component - l_source
                        sparse_lme.append(lme)
                        sparse_lm1.append(l_edge * l_edge + edge_component)
                        sparse_lm2.append(l_source * l_source + source_component)
                        sparse_rows.append(
                            path_offsets[path_index]
                            + edge_component * (2 * l_source + 1)
                            + source_component
                        )
                        sparse_coefficients.append(
                            wigner_3j(l_edge, l_source, l_out, m1, m2, -m_out)
                        )
                lme += 1

    return make_factorized_contract(
        channels=channels,
        radial_embedding=radial_embedding,
        edge_l_max=edge_l_max,
        source_l_max=hidden_l_max,
        source_irreps=_irreps_label(channels, hidden_l_max),
        edge_irreps=_irreps_label(1, edge_l_max),
        output_irreps=_irreps_label(channels, edge_l_max),
        output_l=[path[0] for path in paths],
        edge_l=[path[1] for path in paths],
        source_l=[path[2] for path in paths],
        instructions=instructions,
        sparse_lme=sparse_lme,
        sparse_coefficients=sparse_coefficients,
        sparse_rows=sparse_rows,
        sparse_lm1=sparse_lm1,
        sparse_lm2=sparse_lm2,
    )


# ---------------------------------------------------------------------------
# Shape-derived foundation payload.
# ---------------------------------------------------------------------------


def _stage_weight(species: int, basis_index: int, channel: int) -> float:
    """The canonical per-case weight formula (mirrors the compact builder)."""

    return 0.01 * (1 + species) * (1 + basis_index) + 0.001 * (
        (channel + 7 * basis_index) % 5 + 1
    )


def _stage_weights(species_count: int, basis_rows: int, channels: int) -> list:
    return [
        [
            [
                _stage_weight(species, basis_index, channel)
                for channel in range(channels)
            ]
            for basis_index in range(basis_rows)
        ]
        for species in range(species_count)
    ]


def _coupled_stage(
    *,
    input_components: int,
    output_components: int,
    basis: list,
    species_count: int,
    channels: int,
    stage_name: str,
):
    from symmetrix.foundation_pipeline_contract import _fingerprint

    stage = {
        "input_components": input_components,
        "output_components": output_components,
        "value_count": input_components,
        "products": [],
        "coefficients": [],
        "basis": [list(entry) for entry in basis],
        "weights": _stage_weights(species_count, len(basis), channels),
        "input_irreps": f"{input_components}x0e",
        "output_irreps": f"{output_components}x0e",
    }
    for destination, left, right in stage["products"]:
        stage["value_count"] = max(stage["value_count"], destination + 1)
    if stage_name == "M0" and input_components >= 3:
        # Correlation-3 product chain over the first three edge components
        # (v[E] = v0*v1, v[E+1] = v0*v1*v2), mirroring the canonical C128
        # payload's two-product design scaled to the declared shape.
        stage["products"] = [
            [input_components, 0, 1],
            [input_components + 1, input_components, 2],
        ]
        stage["coefficients"] = [1.0, 1.0]
        stage["value_count"] = input_components + 2
    stage["fingerprint"] = _fingerprint(stage)
    return stage


def _m0_basis(input_components: int, output_components: int) -> list:
    """Diagonal identity slabs plus one correlation-3 chain row per output."""

    basis = [
        [output, output, 1]
        for output in range(min(input_components, output_components))
    ]
    if input_components >= 3:
        chain = input_components + 1
        for output in range(output_components):
            basis.append([output, chain, 1])
    return basis


def _m1_basis(input_components: int) -> list:
    """Identity readout: one slab row per input component."""

    return [[0, component, 1] for component in range(input_components)]


def _m0_correlation(stage: dict, species_count: int, channels: int) -> int:
    """The expanded M0 monomials' maximum degree (the production rule).

    The runtime derives the correlation from the monomial table
    (mace_kokkos_model) and ``add_standard_base_contracts`` passes the same
    derivation, so the payload declares what the stage expansion itself
    realizes.
    """

    from symmetrix.foundation_pipeline_contract import _expanded_stage_polynomials

    return max(
        len(term)
        for species in range(species_count)
        for channel in range(channels)
        for output_terms in _expanded_stage_polynomials(stage, species, channel)
        for term in output_terms
    )


def _foundation_payload(case: ShapeCase) -> dict:
    from symmetrix.foundation_pipeline_contract import _fingerprint

    species_count = len(MATRIX_ATOMIC_NUMBERS)
    m1_input = (
        case.edge_components if case.num_interactions == 2 else case.hidden_components
    )
    m0_stage = _coupled_stage(
        input_components=case.edge_components,
        output_components=case.hidden_components,
        basis=_m0_basis(case.edge_components, case.hidden_components),
        species_count=species_count,
        channels=case.channels,
        stage_name="M0",
    )
    payload = {
        "version": 1,
        "atomic_numbers": list(MATRIX_ATOMIC_NUMBERS),
        "channels": case.channels,
        "correlation": _m0_correlation(m0_stage, species_count, case.channels),
        "stages": {
            "M0": m0_stage,
            "M1": _coupled_stage(
                input_components=m1_input,
                output_components=1,
                basis=_m1_basis(m1_input),
                species_count=species_count,
                channels=case.channels,
                stage_name="M1",
            ),
        },
    }
    payload["fingerprint"] = _fingerprint(payload)
    return payload


# ---------------------------------------------------------------------------
# Model assembly.
# ---------------------------------------------------------------------------


def make_shape_model(
    channels: int,
    edge_l_max: int,
    hidden_l_max: int,
    num_interactions: int = 2,
    radial_hidden_width: int = MATRIX_RADIAL_HIDDEN_WIDTH,
) -> dict:
    """Derive the complete synthetic MH0 model for one declared shape.

    ``radial_hidden_width`` is the R0 hidden width the model declares.
    """

    case = _validate_declared_shape(
        channels, edge_l_max, hidden_l_max, num_interactions
    )
    from compact_r1_model import foundation_r1_test_model
    from symmetrix.foundation_pipeline_contract import _expanded_stage_polynomials
    from symmetrix.mace_execution_contract import (
        make_standard_m0_contract,
        make_standard_r0_contract,
    )

    # The radial embedding is the radial network's penultimate dim: this
    # builder materializes that axis from the declared hidden width, and the
    # contracts carry the same value (the invariant is enforced by
    # test_radial_embedding_equals_the_radial_network_penultimate_width).
    radial_embedding = radial_hidden_width
    r1_contract = _r1_contract(
        case.channels, case.edge_l_max, case.hidden_l_max, radial_embedding
    )
    model = foundation_r1_test_model(r1_contract, atomic_numbers=MATRIX_ATOMIC_NUMBERS)
    payload = _foundation_payload(case)
    model["foundation_pipeline"] = payload
    model["num_interactions"] = case.num_interactions
    model["single_layer_readout"] = case.num_interactions == 1
    if case.num_interactions == 1:
        # A one-interaction graph has no second-interaction radial: the native
        # loader refuses has_R1() on a single_layer_readout model, and the
        # single-layer staged route requires the R1 tensor-product arrays
        # empty.
        model["compact_radial"]["networks"].pop("R1", None)
        for key in (
            "Phi1_l",
            "Phi1_l1",
            "Phi1_l2",
            "Phi1_lme",
            "Phi1_lelm1lm2",
            "Phi1_clebsch_gordan",
            "A1_weights",
        ):
            model[key] = []
    # The compact radial layout carries the declared hidden layer
    # ([embedding, hidden width, output width]); the staged admission and the
    # native loader both read it, and the penultimate dim is the radial
    # embedding the contracts declare.
    for network in model["compact_radial"]["networks"].values():
        input_width, output_width = network["shape"]
        network["shape"] = [input_width, radial_embedding, output_width]
        network["weights"] = [
            [
                0.01 * (1 + (input_index + hidden) % 3)
                if hidden == input_index % radial_embedding
                else 0.0
                for input_index in range(input_width)
                for hidden in range(radial_embedding)
            ],
            [
                0.02 * (1 + (hidden + output) % 5)
                if hidden == output % radial_embedding
                else 0.0
                for hidden in range(radial_embedding)
                for output in range(output_width)
            ],
        ]

    # Expand the payload stages into the model's monomial/weight tables so the
    # expanded model, the payload, and the M0 contract all describe the same
    # polynomial (production validators enforce this parity).
    species_count = len(MATRIX_ATOMIC_NUMBERS)
    m0_monomials: dict[str, list] = {}
    m0_weights: dict[str, dict[str, dict[str, list]]] = {}
    seen: dict[int, list] = {}
    for species in range(species_count):
        for channel in range(case.channels):
            expansion = _expanded_stage_polynomials(
                payload["stages"]["M0"], species, channel
            )
            for output in range(case.hidden_components):
                terms = sorted(expansion[output])
                if output not in seen:
                    seen[output] = [list(term) for term in terms]
                monomials = seen[output]
                row = [expansion[output].get(tuple(term), 0.0) for term in monomials]
                m0_weights.setdefault(str(species), {}).setdefault(str(output), {})[
                    str(channel)
                ] = row
    for output, monomials in seen.items():
        m0_monomials[str(output)] = monomials
    model["M0_monomials"] = m0_monomials
    model["M0_weights"] = m0_weights

    m1_terms = sorted(
        {
            term
            for species in range(species_count)
            for channel in range(case.channels)
            for term in _expanded_stage_polynomials(
                payload["stages"]["M1"], species, channel
            )[0]
        }
    )
    m1_monomials = [list(term) for term in m1_terms]
    m1_weights: dict[str, dict[str, list]] = {}
    for species in range(species_count):
        for channel in range(case.channels):
            expansion = _expanded_stage_polynomials(
                payload["stages"]["M1"], species, channel
            )[0]
            m1_weights.setdefault(str(species), {})[str(channel)] = [
                expansion.get(tuple(term), 0.0) for term in m1_terms
            ]
    model["M1_monomials"] = m1_monomials
    model["M1_weights"] = m1_weights

    output_l = list(range(case.edge_l_max + 1))
    model["execution_contracts"]["R0"] = make_standard_r0_contract(
        channels=case.channels,
        radial_embedding=model["compact_radial"]["networks"]["R0"]["shape"][-2],
        edge_l_max=case.edge_l_max,
        source_irreps=_irreps_label(case.channels, 0),
        edge_irreps=_irreps_label(1, case.edge_l_max),
        output_irreps=_irreps_label(case.channels, case.edge_l_max),
        output_l=output_l,
        edge_l=output_l,
        source_l=[0] * len(output_l),
        instructions=[
            {
                "connection_mode": "uvu",
                "has_weight": True,
                "path_shape": [case.channels, 1],
            }
            for _ in output_l
        ],
    )
    model["execution_contracts"]["M0"] = make_standard_m0_contract(
        channels=case.channels,
        type_count=species_count,
        input_l_max=case.edge_l_max,
        output_l_max=case.hidden_l_max,
        correlation=payload["correlation"],
        monomials=m0_monomials,
    )
    return model


def write_shape_model(case: ShapeCase, directory: Path) -> Path:
    """Persist one case's model JSON and return the path."""

    model = make_shape_model(
        case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
    )
    path = Path(directory) / f"{case.case_id}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


def case_payload_fingerprint(model: dict) -> str:
    """The case's payload identity (shape-scoped, never shared across shapes)."""

    return model["foundation_pipeline"]["fingerprint"]


def assert_case_topology(model: dict, case: ShapeCase) -> None:
    """Assert a built model declares exactly the requested shape.

    Checks the declared metadata, the (edge_l_max+1)^2 and
    (hidden_l_max+1)^2 component counts on every table axis, the canonical
    M0/M1 dimensions, and the contract identity chain.
    """

    e_components = case.edge_components
    h_components = case.hidden_components
    assert model["num_channels"] == case.channels
    assert model["l_max"] == case.edge_l_max
    assert model["L_max"] == case.hidden_l_max
    assert model["num_interactions"] == case.num_interactions
    assert model["single_layer_readout"] == (case.num_interactions == 1)
    # Edge axis: one A0 block per edge harmonic order.
    assert len(model["A0_weights"][0]) == case.edge_l_max + 1
    # Projected R0 width follows the edge harmonic ceiling: (edge_l_max+1)*C
    # (e0 -> C ... e3 -> 4C), independently from the M0 harmonic input width
    # (edge_l_max+1)^2.  A fixed-4C or E*C reading is wrong below l_max 3.
    r0 = model["compact_radial"]["networks"]["R0"]
    assert r0["shape"][-1] == (case.edge_l_max + 1) * case.channels
    # Radial embedding invariant: the contracts declare the radial network's
    # penultimate dim, never a free constant.
    assert model["execution_contracts"]["R0"]["radial_embedding"] == r0["shape"][-2]
    if case.num_interactions == 2:
        assert (
            model["execution_contracts"]["R1"]["radial_embedding"]
            == model["compact_radial"]["networks"]["R1"]["shape"][-2]
        )
    # Hidden axis: one KxK H1 channel-mixing block per shell order
    # (h1_affine layout (L_max + 1) * K * K).
    assert len(model["H1_weights"]) == (case.hidden_l_max + 1) * case.channels**2
    # R1 contract carries the requested angular axes and dense path/term arrays.
    r1 = model["execution_contracts"]["R1"]
    assert r1["edge_harmonics"]["l_max"] == case.edge_l_max
    assert r1["source_harmonics"]["l_max"] == case.hidden_l_max
    assert r1["channels"] == case.channels
    if case.num_interactions == 2:
        assert len(r1["paths"]) == len(model["Phi1_l"])
        assert len(r1["sparse_coupling"]["terms"]) == len(model["Phi1_lme"])
    else:
        # A single-layer graph has no second-interaction radial: the native
        # loader refuses has_R1() and the R1 tensor-product arrays are empty.
        assert model["Phi1_l"] == []
    # M0 contract: (edge -> hidden); the correlation is the expanded
    # monomials' maximum degree (the production rule), never a declared
    # constant.
    derived_correlation = max(
        len(term) for terms in model["M0_monomials"].values() for term in terms
    )
    m0 = model["execution_contracts"]["M0"]
    assert m0["input_components"] == e_components
    assert m0["output_components"] == h_components
    assert m0["input_l_max"] == case.edge_l_max
    assert m0["output_l_max"] == case.hidden_l_max
    assert m0["correlation"] == derived_correlation
    # M1 reads the edge shell (two-layer) or the hidden shell (single-layer).
    m1_count = e_components if case.num_interactions == 2 else h_components
    assert len(model["M1_monomials"]) == m1_count
    # Payload stages declare the same canonical dims.
    payload = model["foundation_pipeline"]
    assert payload["channels"] == case.channels
    assert payload["stages"]["M0"]["input_components"] == e_components
    assert payload["stages"]["M0"]["output_components"] == h_components
    assert payload["stages"]["M1"]["output_components"] == 1
    assert payload["correlation"] == derived_correlation


# ---------------------------------------------------------------------------
# Qualification entry point.
# ---------------------------------------------------------------------------


def _qualification_case_ids(num_interactions: int) -> list[str]:
    """Included case ids for one route: two-layer tests take ``-2l`` ids and
    single-layer tests take ``-1l`` ids, so every composed node id exists in
    the module's pytest collection."""

    if num_interactions == 2:
        return [case.case_id for case in included_cases()]
    return [case.case_id for case in single_layer_shape_cases() if case.included]


def qualification_node_ids(module: str = MATRIX_QUALIFICATION_MODULE) -> dict:
    """Reusable qualification entry point: full node ids per memory policy.

    ``pytest <module> -k "<policy>"`` selects one policy's full matrix;
    running both entries qualifies the retention-versus-adjoint-reuse axis.
    Two-layer tests carry the ``-2l`` case ids and single-layer tests the
    ``-1l`` ids; every emitted id is pinned against an actual pytest
    collection by
    ``test_qualification_node_ids_exist_in_pytest_collection``.

    Promotion after the native R0/R1/registry integration lands: run the
    module with pytest ``--runxfail`` (for example
    ``pytest symmetrix/test/test_foundation_pipeline_shape_matrix.py
    --runxfail``).  The integration items are strict-xfail, so under
    ``--runxfail`` any remaining refusal FAILS instead of recording xfail;
    a fully green ``--runxfail`` run is the per-case promotion evidence.
    An xfail count is never promotion evidence.
    """

    entry = {}
    for policy in MATRIX_POLICIES:
        ids = []
        for tests, num_interactions in (
            (
                (
                    "test_staged_two_layer_numerical_parity",
                    "test_staged_two_layer_reverse_checkpoints",
                ),
                2,
            ),
            (
                (
                    "test_staged_single_layer_numerical_parity",
                    "test_staged_single_layer_reverse_checkpoints",
                ),
                1,
            ),
        ):
            for test in tests:
                for case_id in _qualification_case_ids(num_interactions):
                    ids.append(f"{module}::{test}[{case_id}-{policy}]")
        entry[policy] = ids
    return entry
