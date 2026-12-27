"""Registry, stage-export, access, and descriptor contracts for the nine stages.

Access entries expose ``kind`` (one of ``read_only``, ``overwrite``,
``read_modify_write``, or ``unused``), ``aliases``, ``atomic``, and
``nonzero``.  The compact model is the R1 base fixture with a fixed coupled
M0/M1 payload whose expanded polynomials are derived through the production
parity helper.
"""

import ast
import copy
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import symmetrix
from compact_r1_model import foundation_r1_test_model
from symmetrix import jit
from symmetrix.foundation_pipeline_source import (
    generator_closure_sha256,
    load_foundation_stage_registry,
)
from symmetrix.foundation_pipeline_artifact import (
    _stage_model_identity,
    prepare_foundation_stage_artifact,
)
from symmetrix.foundation_pipeline_contract import (
    _expanded_stage_polynomials,
    _fingerprint,
)
from symmetrix.foundation_pipeline_stages import (
    DEFAULT_STAGE_VARIANTS,
    HOST_STAGE_ALLOWED,
    HOST_STAGE_VARIANTS,
    STAGE_ORDER,
    STAGES,
    StageSpec,
    get_stage_comparison,
    get_stage_spec,
    effective_launch_topology,
    render_foundation_pipeline_stage,
    FOUNDATION_STAGE_PROFILE_V3,
    FOUNDATION_STAGE_PROFILE_GENERIC,
)


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "source" / "symmetrix"
CONTRACT_ROOT = Path(__file__).resolve().parent / "data" / "execution_contracts"


def _cpp_stage_body(model, stage, variant="baseline", target="sm_120", edge_tile=64):
    """One stage body through the production native renderer binding."""

    return symmetrix._render_stage_source(stage, variant, model, target, edge_tile)


ATOMIC_NUMBERS = (1, 8)
CHANNELS = 128
COUPLED_INPUT_COMPONENTS = 16
COUPLED_VALUE_COUNT = 18
COUPLED_PRODUCTS = [[16, 0, 1], [17, 16, 2]]
COUPLED_COEFFICIENTS = [1.0, 1.0]
ACCESS_MODES = {"read_only", "overwrite", "read_modify_write", "unused"}
CANONICAL_ABI = "symmetrix.foundation-pipeline/8"
CANONICAL_LAYOUT = "angular-slabs-v1"
LAUNCH_FIELDS = (
    "threads",
    "rows_per_block",
    "grid_y_mode",
    "group_threshold",
    "groups",
    "edge_tile",
    "shared_bytes",
    "alias_class",
    "max_receiver_split",
)


def _coupled_stage(
    *,
    output_components,
    basis,
    species_count=len(ATOMIC_NUMBERS),
    channels=CHANNELS,
):
    stage = {
        "input_components": COUPLED_INPUT_COMPONENTS,
        "output_components": output_components,
        "value_count": COUPLED_VALUE_COUNT,
        "products": [list(product) for product in COUPLED_PRODUCTS],
        "coefficients": list(COUPLED_COEFFICIENTS),
        "basis": [list(entry) for entry in basis],
        "weights": [
            [
                [
                    0.01 * (1 + species) * (1 + basis_index)
                    + 0.001 * ((channel + 7 * basis_index) % 5 + 1)
                    for channel in range(channels)
                ]
                for basis_index in range(len(basis))
            ]
            for species in range(species_count)
        ],
        "input_irreps": "2x0e",
        "output_irreps": "1x0e",
    }
    stage["fingerprint"] = _fingerprint(stage)
    return stage


def _coupled_payload(atomic_numbers=ATOMIC_NUMBERS, channels=CHANNELS):
    payload = {
        "version": 1,
        "atomic_numbers": list(atomic_numbers),
        "channels": channels,
        "correlation": 3,
        "stages": {
            "M0": _coupled_stage(
                output_components=4,
                basis=[[0, 17, 1], [1, 0, 1], [2, 1, 1], [3, 2, 1]],
                species_count=len(atomic_numbers),
                channels=channels,
            ),
            "M1": _coupled_stage(
                output_components=1,
                basis=[[0, 17, 1]],
                species_count=len(atomic_numbers),
                channels=channels,
            ),
        },
    }
    payload["fingerprint"] = _fingerprint(payload)
    return payload


def _second_shape_payload(channels=96):
    """OFF23-small-style coupled payload: 96 channels, C128-matching harmonics.

    The M1 second-shape gate is channel-delta only (Task 1 review ruling):
    edge l_max 3 / source l_max 1 / basis 64 / hidden 16 stay at their
    qualified values, so this is the coupled C128 payload at a declared
    narrower channel block.
    """

    return _coupled_payload(channels=channels)


def test_m_guard_accepts_second_shape_topology():
    """The M guard rejects only arithmetic-required mismatches; a 96-channel
    contract (the second shape: channels 96 with C128-matching harmonics,
    source l_max 1) passes the guard and renders with contract-derived
    channel arithmetic."""

    from symmetrix.foundation_pipeline_contract import validate_foundation_pipeline

    payload = _second_shape_payload(channels=96)
    normalized = validate_foundation_pipeline(payload)
    assert normalized["channels"] == 96

    model_data = {"foundation_pipeline": payload}
    source = render_foundation_pipeline_stage(
        model_data,
        "m0_forward",
        variant="baseline",
        artifact_id="m0_forward:second-shape",
    )
    assert "channel >= 96" in source
    assert "l * l * 96" in source
    assert '\\"channels\\":96' in source


def test_r1_guard_names_arithmetic_required_parameters():
    """R1 kernel arithmetic bounds the edge/source harmonic staging at
    l_max 3 / l_max 2 (16 / 9 harmonics); values above the bounds are
    rejected with the offending named parameter, values inside are admitted
    with derived component counts."""

    from symmetrix.foundation_pipeline_shape import _static_program

    with pytest.raises(ValueError, match=r"edge_harmonics\.l_max at most 3"):
        _static_program(
            {
                "channels": 128,
                "edge_harmonics": {"l_max": 4},
                "source_harmonics": {"l_max": 1},
            }
        )
    with pytest.raises(ValueError, match=r"source_harmonics\.l_max at most 2"):
        _static_program(
            {
                "channels": 96,
                "edge_harmonics": {"l_max": 3},
                "source_harmonics": {"l_max": 3},
            }
        )
    # A contract whose channel count differs from the qualified default is
    # accepted: channels are contract-derived topology, not arithmetic.
    program = _static_program(
        {
            "channels": 96,
            "edge_harmonics": {"l_max": 3},
            "source_harmonics": {"l_max": 1},
            "paths": [{"index": 0, "output_l": 0, "edge_l": 0, "source_l": 0}],
            "groups": [{"l": 0, "path_indices": [0]}],
            "sparse_coupling": {
                "terms": [
                    {
                        "lme": 0,
                        "lm1": 0,
                        "lm2": 0,
                        "row": 0,
                        "coefficient": 1.0,
                    }
                ]
            },
        }
    )
    assert program["channels"] == 96


@pytest.mark.parametrize("channels", (32, 64, 96, 128))
@pytest.mark.parametrize("edge_l_max", (0, 1, 2, 3))
@pytest.mark.parametrize("source_l_max", (0, 1, 2))
def test_r1_program_accepts_the_full_qualified_angular_matrix(
    channels, edge_l_max, source_l_max
):
    """Every admitted (C, edge l_max, source l_max) cell builds a program
    whose component counts derive from the contract; out-of-matrix cells
    (C72, C100, C288, edge l_max 4) reject by name."""

    from symmetrix.foundation_pipeline_shape import _static_program

    terms = []
    paths = []
    row = 0
    lme = 0
    for output_l in range(source_l_max + 1):
        path_indices = []
        for edge_l in range(edge_l_max + 1):
            for source_l in range(source_l_max + 1):
                if not (abs(output_l - source_l) <= edge_l <= output_l + source_l):
                    continue
                path_indices.append(len(paths))
                paths.append(
                    {
                        "index": len(paths),
                        "output_l": output_l,
                        "edge_l": edge_l,
                        "source_l": source_l,
                    }
                )
        for local_path, path_index in enumerate(path_indices):
            path = paths[path_index]
            for m_e in range(2 * path["edge_l"] + 1):
                for m_s in range(2 * path["source_l"] + 1):
                    terms.append(
                        {
                            "lme": lme + local_path,
                            "lm1": path["edge_l"] ** 2 + m_e,
                            "lm2": path["source_l"] ** 2 + m_s,
                            "row": row,
                            "coefficient": 1.0,
                        }
                    )
                    row += 1
        lme += (2 * output_l + 1) * len(path_indices)
    groups = [
        {
            "l": output_l,
            "path_indices": [
                path["index"] for path in paths if path["output_l"] == output_l
            ],
        }
        for output_l in range(source_l_max + 1)
    ]
    program = _static_program(
        {
            "channels": channels,
            "edge_harmonics": {"l_max": edge_l_max},
            "source_harmonics": {"l_max": source_l_max},
            "paths": paths,
            "groups": groups,
            "sparse_coupling": {"terms": terms},
        }
    )
    assert program["channels"] == channels
    expected_outputs = sum(
        (2 * output_l + 1) * sum(1 for path in paths if path["output_l"] == output_l)
        for output_l in range(source_l_max + 1)
    )
    assert len(program["outputs"]) == expected_outputs
    assert max(term["lm1"] for term in program["terms"]) < (edge_l_max + 1) ** 2
    assert max(term["lm2"] for term in program["terms"]) < (source_l_max + 1) ** 2


@pytest.mark.parametrize(
    ("channels", "message"),
    (
        (72, "must be a multiple of 32"),
        (100, "must be a multiple of 32"),
        (288, "exceeds the 256-thread stage launch bound"),
    ),
)
def test_r1_program_rejects_non_block_channels_by_name(channels, message):
    from symmetrix.foundation_pipeline_shape import _static_program

    with pytest.raises(ValueError, match=message):
        _static_program(
            {
                "channels": channels,
                "edge_harmonics": {"l_max": 3},
                "source_harmonics": {"l_max": 1},
            }
        )


@pytest.mark.parametrize("edge_l_max", (0, 1, 2, 3))
@pytest.mark.parametrize("radial", (16, 64, 128))
def test_r0_shape_accepts_the_full_edge_shell_range(edge_l_max, radial):
    from symmetrix.foundation_pipeline_shape import _r0_shape

    basis, harmonics = _r0_shape(
        {
            "execution_contracts": {
                "R0": {
                    "edge_harmonics": {"l_max": edge_l_max},
                    "radial_embedding": radial,
                }
            }
        }
    )
    assert basis == radial
    assert harmonics == (edge_l_max + 1) ** 2


def test_r0_shape_rejects_above_the_qualified_edge_range_by_name():
    from symmetrix.foundation_pipeline_shape import _r0_shape

    with pytest.raises(ValueError, match=r"edge_harmonics\.l_max at most 3"):
        _r0_shape(
            {
                "execution_contracts": {
                    "R0": {
                        "edge_harmonics": {"l_max": 4},
                        "radial_embedding": 64,
                    }
                }
            }
        )


@pytest.mark.parametrize("l_max", (-1, -4, True, False))
def test_r0_shape_rejects_negative_and_bool_l_max_by_name(l_max):
    from symmetrix.foundation_pipeline_shape import _r0_shape

    if isinstance(l_max, bool):
        with pytest.raises(ValueError, match=r"must be an integer"):
            _r0_shape(
                {
                    "execution_contracts": {
                        "R0": {
                            "edge_harmonics": {"l_max": l_max},
                            "radial_embedding": 64,
                        }
                    }
                }
            )
    else:
        with pytest.raises(ValueError, match=r"edge_harmonics\.l_max at least 0"):
            _r0_shape(
                {
                    "execution_contracts": {
                        "R0": {
                            "edge_harmonics": {"l_max": l_max},
                            "radial_embedding": 64,
                        }
                    }
                }
            )


_R1_TOPOLOGY_DEFAULT = {
    "kind": "r1_receiver_channel",
    "channels": 128,
    "edge_harmonics": 16,
    "source_harmonics": 4,
}


_R1_L_MAX_ABSENT = object()


def _r1_topology_contract(edge_l_max=3, source_l_max=1):
    """A minimal R1 contract with the declared harmonic objects present.

    Pass ``_R1_L_MAX_ABSENT`` to keep a harmonics object without its
    ``l_max`` key (the native registry rejects that shape by name), or
    ``None`` to drop the object entirely (defaults retained, as in the
    native registry).
    """
    contract = {
        "interaction": "R1",
        "channels": 128,
        "paths": [{"index": 0, "output_l": 0, "edge_l": 0, "source_l": 0}],
    }
    if edge_l_max is not None:
        harmonics = {"layout": "lm=l*l+l+m"}
        if edge_l_max is not _R1_L_MAX_ABSENT:
            harmonics["l_max"] = edge_l_max
        contract["edge_harmonics"] = harmonics
    if source_l_max is not None:
        harmonics = {"layout": "lm=l*l+l+m"}
        if source_l_max is not _R1_L_MAX_ABSENT:
            harmonics["l_max"] = source_l_max
        contract["source_harmonics"] = harmonics
    return {"execution_contract": contract}


@pytest.mark.parametrize("l_max", (-1, True, False, "2", 2.0))
def test_r1_topology_rejects_bad_edge_l_max_by_name(l_max):
    """Bool, negative, and non-integer edge l_max reject; none can silently
    retain the E=16 default the way ``isinstance(x, int)`` allowed."""

    from symmetrix.foundation_pipeline_stages import _derived_topology

    with pytest.raises(ValueError, match=r"edge_harmonics\.l_max"):
        _derived_topology(_R1_TOPOLOGY_DEFAULT, _r1_topology_contract(edge_l_max=l_max))


@pytest.mark.parametrize("l_max", (-1, True, False, "1", 1.0))
def test_r1_topology_rejects_bad_source_l_max_by_name(l_max):
    from symmetrix.foundation_pipeline_stages import _derived_topology

    with pytest.raises(ValueError, match=r"source_harmonics\.l_max"):
        _derived_topology(
            _R1_TOPOLOGY_DEFAULT, _r1_topology_contract(source_l_max=l_max)
        )


def test_r1_topology_rejects_missing_harmonic_l_max_by_name():
    """A present harmonics object without l_max must reject, matching the
    native registry, instead of silently retaining 16/4."""

    from symmetrix.foundation_pipeline_stages import _derived_topology

    with pytest.raises(ValueError, match=r"edge_harmonics\.l_max"):
        _derived_topology(
            _R1_TOPOLOGY_DEFAULT,
            _r1_topology_contract(edge_l_max=_R1_L_MAX_ABSENT),
        )
    with pytest.raises(ValueError, match=r"source_harmonics\.l_max"):
        _derived_topology(
            _R1_TOPOLOGY_DEFAULT,
            _r1_topology_contract(source_l_max=_R1_L_MAX_ABSENT),
        )


def test_r1_topology_retains_defaults_without_harmonic_objects():
    """A contract without the harmonics objects keeps the qualified
    default, matching the native registry."""

    from symmetrix.foundation_pipeline_stages import _derived_topology

    derived = _derived_topology(
        _R1_TOPOLOGY_DEFAULT, _r1_topology_contract(edge_l_max=None, source_l_max=None)
    )
    assert derived == _R1_TOPOLOGY_DEFAULT


def test_r1_topology_preserves_the_qualified_default_identity():
    """The qualified C128 contract derives exactly the declared default."""

    from symmetrix.foundation_pipeline_stages import _derived_topology

    derived = _derived_topology(_R1_TOPOLOGY_DEFAULT, _r1_topology_contract())
    assert derived == _R1_TOPOLOGY_DEFAULT


def _standard_admission_model(channels, l_max, r0_width=None):
    """A minimal declared standard-MACE admission request.

    The compact R0 final width defaults to the radial order count
    ``(l_max + 1) * channels`` that compact_r1_model derives; pass
    ``r0_width`` to declare a different (wrong) width.
    """
    if r0_width is None:
        r0_width = (l_max + 1) * channels
    return {
        "model_type": "MACE",
        "num_channels": channels,
        "l_max": l_max,
        "L_max": 1,
        "num_interactions": 2,
        "compact_radial": {
            "num_spline_points": 16,
            "networks": {
                "R0": {"shape": [8, 64, r0_width], "postprocess": False},
                "R1": {"shape": [8, 64, channels], "postprocess": False},
            },
        },
        "execution_contracts": {
            "R1": {"paths": [{"index": 0, "output_l": 0, "edge_l": 0, "source_l": 0}]}
        },
        "foundation_pipeline": {"channels": channels},
    }


@pytest.mark.parametrize("l_max", (0, 1, 2, 3))
def test_standard_admission_requires_order_count_r0_width(l_max):
    """Standard admission pins the compact R0 final width at the radial
    order count (l_max + 1) * C: e0 -> C, e1 -> 2C, e2 -> 3C, e3 -> 4C."""

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    validate_foundation_pipeline_model(_standard_admission_model(32, l_max))


def test_standard_admission_refuses_fixed_4c_r0_width_below_l3():
    """The historical 4*C width is wrong below l_max=3: the R0 projection
    spans edge orders, not the four spline coefficients."""

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    with pytest.raises(ValueError, match=r"projected compact R0 width 64"):
        validate_foundation_pipeline_model(
            _standard_admission_model(32, 1, r0_width=128)
        )


def test_standard_admission_keeps_m0_harmonic_input_distinct_from_r0_width():
    """C=32 with edge l_max=1: R0 final width 64 and two A0 blocks, while
    the M0 harmonic input stays E = 4."""

    model = _standard_admission_model(32, 1)
    assert model["compact_radial"]["networks"]["R0"]["shape"][-1] == 64

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    validate_foundation_pipeline_model(model)
    # The projected width spans two A0 blocks (one per admitted radial
    # order e0..e1), and the M0 harmonic input stays E = 4: the two
    # extents are distinct quantities.
    networks = model["compact_radial"]["networks"]
    assert networks["R0"]["shape"][-1] // model["num_channels"] == 2
    assert (model["l_max"] + 1) ** 2 == 4


def _expanded_stage(
    stage, output_components, species_count=len(ATOMIC_NUMBERS), channels=CHANNELS
):
    """Return canonical term order and per-species/channel polynomials."""
    terms = [set() for _ in range(output_components)]
    polynomials = {}
    for species in range(species_count):
        for channel in range(channels):
            expansion = _expanded_stage_polynomials(stage, species, channel)
            polynomials[(species, channel)] = expansion
            for output in range(output_components):
                terms[output].update(expansion[output])
    ordered = [sorted(output_terms) for output_terms in terms]
    return ordered, polynomials


def _expanded_m0(stage, species_count=len(ATOMIC_NUMBERS), channels=CHANNELS):
    ordered, polynomials = _expanded_stage(stage, 4, species_count, channels)
    monomials = {
        str(output): [list(term) for term in ordered[output]] for output in range(4)
    }
    weights = {
        str(species): {
            str(output): {
                str(channel): [
                    polynomials[(species, channel)][output].get(term, 0.0)
                    for term in ordered[output]
                ]
                for channel in range(channels)
            }
            for output in range(4)
        }
        for species in range(species_count)
    }
    return monomials, weights


def _expanded_m1(stage, species_count=len(ATOMIC_NUMBERS), channels=CHANNELS):
    ordered, polynomials = _expanded_stage(stage, 1, species_count, channels)
    monomials = [list(term) for term in ordered[0]]
    weights = {
        str(species): {
            str(channel): [
                polynomials[(species, channel)][0].get(term, 0.0) for term in ordered[0]
            ]
            for channel in range(channels)
        }
        for species in range(species_count)
    }
    return monomials, weights


def _compact_model(atomic_numbers=ATOMIC_NUMBERS, channels=CHANNELS):
    """The compact stage model at the declared channel count.

    ``channels=128`` reproduces the historical compact model byte for byte;
    the channel-delta second shape (96 with C128-matching harmonics) passes
    ``channels=96`` and re-declares every contract/payload table at that
    width.
    """
    r1_contract = json.loads(
        (CONTRACT_ROOT / "jit_r1_mace_mpa0_medium_contract.json").read_text()
    )
    m0_contract = json.loads((CONTRACT_ROOT / "standard_m0_contract.json").read_text())
    r0_contract = json.loads((CONTRACT_ROOT / "standard_r0_contract.json").read_text())
    if channels != CHANNELS:
        # Channel-delta second shape: every contract declares the same
        # l_max/harmonic structure at the narrower channel block. The baked
        # fingerprints cover the declared channel count, so they are rebaked
        # through the production normalizers (which revalidate the mutated
        # contract end to end).
        from symmetrix.mace_execution_contract import (
            _normalize_execution_contract,
            normalize_standard_m0_contract,
            normalize_standard_r0_contract,
        )

        r1_contract = dict(r1_contract)
        r1_contract["channels"] = channels
        for key in ("generation_fingerprint", "fingerprint", "structure_fingerprint"):
            r1_contract.pop(key, None)
        # uvu path extents carry the channel block: rescale [128, 1] to the
        # declared width so the specialization's shape gate matches.
        r1_contract["paths"] = [
            dict(
                path,
                path_shape=[channels, 1]
                if path["path_shape"] == [CHANNELS, 1]
                else path["path_shape"],
            )
            for path in r1_contract["paths"]
        ]
        r1_contract = _normalize_execution_contract(r1_contract, "R1")
        m0_contract = dict(m0_contract)
        m0_contract["channels"] = channels
        for key in (
            "semantic_fingerprint",
            "generation_fingerprint",
            "structure_fingerprint",
        ):
            m0_contract.pop(key, None)
        m0_contract = normalize_standard_m0_contract(m0_contract)
        r0_contract = dict(r0_contract)
        r0_contract["channels"] = channels
        for key in (
            "fingerprint",
            "generation_fingerprint",
            "structure_fingerprint",
        ):
            r0_contract.pop(key, None)
        r0_contract = normalize_standard_r0_contract(r0_contract)
    m0_contract["type_count"] = len(atomic_numbers)
    model = foundation_r1_test_model(
        r1_contract,
        atomic_numbers=atomic_numbers,
        m0_contract=m0_contract,
        r0_contract=r0_contract,
    )
    payload = _coupled_payload(atomic_numbers, channels=channels)
    model["foundation_pipeline"] = payload
    m0_monomials, m0_weights = _expanded_m0(
        payload["stages"]["M0"], species_count=len(atomic_numbers), channels=channels
    )
    m1_monomials, m1_weights = _expanded_m1(
        payload["stages"]["M1"], species_count=len(atomic_numbers), channels=channels
    )
    model["M0_monomials"] = m0_monomials
    model["M0_weights"] = m0_weights
    model["M1_monomials"] = m1_monomials
    model["M1_weights"] = m1_weights
    return model


@pytest.fixture(scope="module")
def compact_model():
    return _compact_model()


def _packet_fields():
    text = (SOURCE_ROOT / "foundation_pipeline_abi.h").read_text()
    match = re.search(
        r"typedef struct SymmetrixFoundationPipelineArgsV1 \{(.*?)\}"
        r"\s*SymmetrixFoundationPipelineArgsV1;",
        text,
        re.DOTALL,
    )
    assert match, "foundation_pipeline_abi.h must declare the V1 packet"
    fields = []
    for line in match.group(1).splitlines():
        declaration = line.strip().rstrip(";").strip()
        if not declaration or declaration.startswith("//"):
            continue
        fields.append(declaration.split()[-1])
    return tuple(fields)


def test_stage_order_matches_production():
    assert STAGE_ORDER == (
        "r0_forward",
        "m0_forward",
        "r1_forward",
        "m1_forward",
        "readout",
        "m1_reverse",
        "r1_reverse",
        "m0_reverse",
        "r0_reverse",
    )
    assert [STAGES[name].launch_id for name in STAGE_ORDER] == list(range(9))


@pytest.mark.parametrize("name", STAGE_ORDER)
def test_stage_render_exports_only_declared_entry_points(name, compact_model):
    spec = get_stage_spec(name)
    source = render_foundation_pipeline_stage(
        compact_model,
        name,
        variant=DEFAULT_STAGE_VARIANTS[name],
        artifact_id=f"{name}:baseline",
    )
    for entry_point in spec.entry_points:
        assert f"{entry_point}(SymmetrixFoundationPipelineArgsV1 packet)" in source
    for other in STAGES.values():
        if other.name != name:
            for entry_point in other.entry_points:
                assert (
                    f"{entry_point}(SymmetrixFoundationPipelineArgsV1 packet)"
                    not in source
                )


def test_registry_lookup_and_default_variants_cover_every_stage():
    assert set(STAGES) == set(STAGE_ORDER)
    assert set(DEFAULT_STAGE_VARIANTS) == set(STAGE_ORDER)
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        assert isinstance(spec, StageSpec)
        assert spec is STAGES[name]
        assert spec.name == name
        assert DEFAULT_STAGE_VARIANTS[name] in spec.variants


def test_stage_access_records_exact_aliases_over_the_packet():
    fields = set(_packet_fields())
    assert fields
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        assert (
            set(spec.access) == fields
        ), f"{name} access map must classify every packet field"
        for field, entry in spec.access.items():
            assert entry.kind in ACCESS_MODES, f"{name}.{field} has no access class"
            assert isinstance(entry.aliases, tuple)
            for alias in entry.aliases:
                assert alias in fields, f"{name}.{field} aliases unknown {alias}"
                table = spec.access[alias]
                if table.kind == "unused":
                    continue
                assert (
                    field in table.aliases
                ), f"{name}.{field} alias {alias} is not recorded symmetrically"


def test_host_default_variants_promote_eb_tiled_r1_only():
    """The host matrix defaults both R1 stages to the measured ``eb_tiled``.

    The recovery matrix measured the host pair at 0.72862x the direct owner
    with numerical parity, so it is the host default. The device table is
    unchanged and an explicit ``baseline`` request stays admitted for
    comparisons; ``baseline`` is not a silent host fallback.
    """

    assert HOST_STAGE_VARIANTS["r1_forward"] == "eb_tiled"
    assert HOST_STAGE_VARIANTS["r1_reverse"] == "eb_tiled"
    for name in STAGE_ORDER:
        if name in {"r1_forward", "r1_reverse"}:
            continue
        assert HOST_STAGE_VARIANTS[name] == "baseline"
    for name in ("r1_forward", "r1_reverse"):
        assert "baseline" in HOST_STAGE_ALLOWED[name]
        assert "eb_tiled" in HOST_STAGE_ALLOWED[name]
    assert "deterministic" in HOST_STAGE_ALLOWED["r1_reverse"]
    assert "deterministic" not in HOST_STAGE_ALLOWED["r1_forward"]
    assert DEFAULT_STAGE_VARIANTS["r1_forward"] == "baseline"
    assert DEFAULT_STAGE_VARIANTS["r1_reverse"] == "packed_edge"


def test_m_reverse_variants_are_declared_with_promoted_defaults():
    expected = ("baseline", "warp_reduce", "fp32_accum", "warp_reduce_fp32")
    assert get_stage_spec("m0_reverse").variants == expected
    assert get_stage_spec("m1_reverse").variants == expected
    assert DEFAULT_STAGE_VARIANTS["m0_reverse"] == "warp_reduce_fp32"
    assert DEFAULT_STAGE_VARIANTS["m1_reverse"] == "warp_reduce_fp32"
    for name in ("m0_forward", "m1_forward"):
        assert get_stage_spec(name).variants == ("baseline",)
        assert DEFAULT_STAGE_VARIANTS[name] == "baseline"


def test_m_reverse_cross_variant_comparison_contracts_are_ordered():
    for stage, density in (
        ("m0_reverse", "density_dot0"),
        ("m1_reverse", "density_dot1"),
    ):
        adjoint = "a" + stage[1] + "_adj"
        expected = {adjoint: "bitwise", density: "tolerance"}
        assert (
            get_stage_comparison(
                stage, reference_variant="baseline", candidate_variant="baseline"
            )
            == expected
        )
        fp32_policy = {
            "policy": "m_density_dot_tolerance",
            "max_abs": 1.0e-6,
            "max_rel": 4.0e-6,
        }
        assert (
            get_stage_comparison(
                stage, reference_variant="baseline", candidate_variant="warp_reduce"
            )
            == expected
        )
        for candidate in ("fp32_accum", "warp_reduce_fp32"):
            assert get_stage_comparison(
                stage, reference_variant="baseline", candidate_variant=candidate
            ) == {adjoint: "bitwise", density: fp32_policy}
        with pytest.raises(ValueError, match="cross-variant"):
            get_stage_comparison(
                stage, reference_variant="fp32_accum", candidate_variant="baseline"
            )


def test_m_density_policy_covers_declared_rounding_terms():
    for stage in ("m0_reverse", "m1_reverse"):
        fp32 = get_stage_comparison(
            stage, reference_variant="baseline", candidate_variant="warp_reduce_fp32"
        )[f"density_dot{stage[1]}"]
        assert fp32["max_rel"] >= 39.0 * 2.0**-24
        assert fp32["max_abs"] >= 1.0e-7


@pytest.mark.parametrize("stage", ("m0_reverse", "m1_reverse"))
def test_m_reverse_warp_reduce_fp64_reference_is_renderable(compact_model, stage):
    source = render_foundation_pipeline_stage(
        compact_model,
        stage,
        variant="warp_reduce",
        artifact_id=f"{stage}:warp_reduce",
    )
    assert "double density_dot = 0.0" in source
    assert "__shared__ double reductions[4]" in source
    assert "__shfl_down_sync" in source


@pytest.mark.parametrize(
    ("stage", "variant"),
    [
        ("r0_forward", "baseline"),
        ("r0_reverse", "upstream_v03"),
        ("r1_reverse", "upstream_full"),
        ("m0_reverse", "warp_reduce"),
        ("readout", "warp_float"),
        ("readout", "warp_double"),
    ],
)
def test_gfx_render_widens_only_hip_shuffle_masks_and_widths(
    compact_model, stage, variant
):
    cuda = _cpp_stage_body(compact_model, stage, variant, target="sm_120")
    hip = _cpp_stage_body(compact_model, stage, variant, target="gfx1151")
    assert "__shfl" in cuda

    normalized = hip
    cuda_mask_type = (
        "constexpr unsigned int mask"
        if "constexpr unsigned int mask" in cuda
        else "constexpr unsigned mask"
    )
    normalized = (
        normalized.replace("constexpr unsigned long long mask", cuda_mask_type)
        .replace("0xffffffffffffffffull", "0xffffffffu")
        .replace("~0ull", "~0u")
    )
    normalized = re.sub(
        r"(__shfl(?:_(?:down|xor))?_sync\([^;\n]*?), 32\)", r"\1)", normalized
    )
    assert normalized == cuda
    assert "0xffffffffffffffffull" in hip or "~0ull" in hip
    assert re.search(r"__shfl(?:_(?:down|xor))?_sync\([^;\n]*?, 32\)", hip)


@pytest.mark.parametrize(
    ("stage", "variant"),
    [
        ("r0_forward", "baseline"),
        ("r0_reverse", "upstream_v03"),
        ("r1_forward", "packed_edge"),
        ("r1_reverse", "baseline"),
        ("m0_reverse", "warp_reduce"),
        ("m1_forward", "baseline"),
        ("readout", "warp_float"),
    ],
)
def test_cuda_stage_bodies_do_not_depend_on_the_target_spelling(
    compact_model, stage, variant
):
    """Every CUDA sm_<arch> target renders the same device body.

    The stage bodies follow the host/device/gfx classification only; the
    target spelling enters the emitted symbol block at the bundle layer,
    not the rendered source, so a device-derived target such as sm_80 keeps
    sm_120's bytes.
    """

    assert _cpp_stage_body(compact_model, stage, variant, target="sm_80") == (
        _cpp_stage_body(compact_model, stage, variant, target="sm_120")
    )


@pytest.mark.parametrize(
    ("stage", "input_name", "density"),
    (("m0_reverse", "a0", "density_dot0"), ("m1_reverse", "a1", "density_dot1")),
)
def test_m_renderer_exposes_independent_reduction_mechanisms(
    compact_model, stage, input_name, density
):
    baseline = _cpp_stage_body(compact_model, stage)
    baseline_explicit = _cpp_stage_body(compact_model, stage, "baseline")
    forward = _cpp_stage_body(compact_model, stage.replace("reverse", "forward"))
    forward_explicit = _cpp_stage_body(
        compact_model, stage.replace("reverse", "forward"), "baseline"
    )
    assert baseline == baseline_explicit
    assert forward == forward_explicit
    fp32 = _cpp_stage_body(compact_model, stage, "fp32_accum")
    combined = _cpp_stage_body(compact_model, stage, "warp_reduce_fp32")
    assert "__shared__ double reductions[128]" in baseline
    assert "__syncthreads();" in baseline
    assert "float density_dot = 0.0f" in fp32
    assert "__shared__ float reductions[128]" in fp32
    assert "__shfl_down_sync" in combined
    assert "__shared__ float reductions[4]" in combined
    for source in (fp32, combined):
        assert f"packet.{input_name}_adj" in source
        assert f"packet.{density}" in source


def test_m_renderer_uses_float_inverse_and_narrowed_density_packet_stores(
    compact_model,
):
    for stage in ("m0_reverse", "m1_reverse"):
        production = _cpp_stage_body(
            compact_model, stage, DEFAULT_STAGE_VARIANTS[stage]
        )
        reference = _cpp_stage_body(compact_model, stage, "baseline")
        assert "const float inverse = packet.inverse_density" in production
        assert "float density_dot = 0.0f" in production
        assert "static_cast<double>(reductions" not in production
        assert "static_cast<float>(reductions" in reference
        assert "static_cast<double>(reductions" not in reference


def test_reverse_m_stages_declare_exact_alias_or_disjoint_inputs():
    for name in ("m0_reverse", "m1_reverse"):
        spec = get_stage_spec(name)
        read_only = [
            (field, entry)
            for field, entry in spec.access.items()
            if entry.kind == "read_only"
        ]
        assert read_only, f"{name} must declare its read-only inputs"
        pairs = [
            (field, alias) for field, entry in read_only for alias in entry.aliases
        ]
        assert pairs, f"{name} must pair a forward input with its adjoint"
        for field, alias in pairs:
            assert alias in spec.access, f"{name}.{field} aliases unknown {alias}"
            assert (
                field in spec.access[alias].aliases
            ), f"{name}.{field} alias is not recorded symmetrically"


def test_r1_reverse_declares_atomic_h1_adj_accumulation():
    entry = get_stage_spec("r1_reverse").access["h1_adj"]
    assert entry.kind == "read_modify_write"
    assert entry.atomic is True


def test_readout_declares_nonzero_node_energies_read_modify_write():
    entry = get_stage_spec("readout").access["node_energies"]
    assert entry.kind == "read_modify_write"
    assert entry.nonzero is True


def test_stage_specs_declare_complete_metadata():
    expected_fields = {
        "name",
        "launch_id",
        "renderer",
        "variants",
        "entry_points",
        "topology",
        "abi",
        "layout",
        "generator_closure",
        "preconditions",
        "fixtures",
        "comparison",
        "launch",
        "access",
        "synthetic",
    }
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        assert set(StageSpec.__dataclass_fields__) == expected_fields
        assert isinstance(spec.renderer, str) and spec.renderer.strip()
        assert spec.variants, f"{name} must declare supported variants"
        assert DEFAULT_STAGE_VARIANTS[name] in spec.variants
        assert spec.entry_points, f"{name} must export entry points"
        assert isinstance(spec.topology, dict) and spec.topology
        assert spec.abi == CANONICAL_ABI
        assert spec.layout == CANONICAL_LAYOUT
        closure = tuple(spec.generator_closure)
        assert closure, f"{name} must declare its generator closure"
        for relative in closure:
            assert (
                SOURCE_ROOT / relative
            ).is_file(), f"{name} generator closure entry does not exist: {relative}"
        assert "foundation_pipeline_abi.h" in closure
        assert spec.preconditions, f"{name} must declare preconditions"
        assert spec.fixtures, f"{name} must declare applicable fixture kinds"
        assert isinstance(spec.comparison, dict) and spec.comparison
        for output, policy in spec.comparison.items():
            assert isinstance(output, str) and output
            if isinstance(policy, dict):
                # Measured atomic repeatability policy (Task 8): every dict
                # policy carries explicit abs/rel/ULP bounds and only the
                # two R-reverse stages use it.
                assert spec.name in ("r1_reverse", "r0_reverse")
                assert policy.get("policy") == "atomic_tolerance"
                assert set(policy) == {"policy", "max_abs", "max_rel", "max_ulp"}
                assert policy["max_abs"] > 0.0
                assert policy["max_rel"] > 0.0
                assert policy["max_ulp"] > 0.0
            else:
                assert isinstance(policy, str) and policy


def test_r_reverse_measured_repeatability_bounds_are_pinned():
    """The R-reverse measured atomic policies equal the derived bounds.

    Every constant is the maximum spread over all unordered run pairs
    across the eight review records (task8 review-repeatability-20261113:
    r1_reverse compact/omat-captured/omat-edge/omat-1023/omat-1024 and
    r0_reverse compact/omat-captured/omat-edge) times a 4x documented
    margin, rounded upward to one significant digit.
    """

    pinned = {
        ("r0_reverse", "directed_forces"): (1.0e-6, 4.0e-2, 3.0e5),
        ("r1_reverse", "h1_adj"): (7.0e-6, 7.0, 7.0e9),
        ("r1_reverse", "directed_forces"): (1.0e-5, 1.0, 2.0e7),
    }
    for (stage, output), (max_abs, max_rel, max_ulp) in pinned.items():
        policy = get_stage_spec(stage).comparison[output]
        assert policy == {
            "policy": "atomic_tolerance",
            "max_abs": max_abs,
            "max_rel": max_rel,
            "max_ulp": max_ulp,
        }


def test_synthetic_cases_are_registry_declared_per_stage():
    m_forward = (
        "poisoned_adjoint_outputs",
        "forward_oracle",
        "logical_tails",
        "capacity_guards",
    )
    m_reverse = (
        "poisoned_adjoint_outputs",
        "reverse_oracle",
        "nonzero_adjoint_inputs",
        "alias_layout_parity",
        "logical_tails",
        "capacity_guards",
    )
    r_forward = (
        "poisoned_adjoint_outputs",
        "empty_receiver_rows",
        "edge_degree_rows",
        "fp32_geometry_semantics",
        "single_edge_oracle",
        "launch_transitions",
        "logical_tails",
        "capacity_guards",
    )
    r_reverse = (
        "poisoned_adjoint_outputs",
        "empty_receiver_rows",
        "edge_degree_rows",
        "directed_edge_identity",
        "fp32_geometry_semantics",
        "accumulator_deltas",
        "single_edge_oracle",
        "launch_transitions",
        "logical_tails",
        "capacity_guards",
    )
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        assert isinstance(spec.synthetic, tuple)
        if name == "readout":
            assert set(spec.synthetic) == {
                "sub_warp_rows",
                "poisoned_adjoint_outputs",
                "nonzero_initial_node_energies",
                "logical_tails",
                "capacity_guards",
            }
        elif name in ("m0_forward", "m1_forward"):
            assert spec.synthetic == m_forward
        elif name in ("m0_reverse", "m1_reverse"):
            assert spec.synthetic == m_reverse
        elif name in ("r0_forward", "r1_forward"):
            assert spec.synthetic == r_forward
        elif name in ("r0_reverse", "r1_reverse"):
            assert spec.synthetic == r_reverse
        else:
            assert spec.synthetic == ()


def test_r_reverse_accumulator_declarations_match_initialization():
    # Production zero-initializes h1_adj, so a universal nonzero BEFORE
    # declaration would reject valid baseline replay; directed forces are
    # ZBL-initialized in the qualified models, but legitimate zero
    # accumulators must not be forbidden either.  Atomic/RMW metadata stays.
    r1_reverse = get_stage_spec("r1_reverse").access
    assert r1_reverse["h1_adj"].kind == "read_modify_write"
    assert r1_reverse["h1_adj"].atomic is True
    assert r1_reverse["h1_adj"].nonzero is False
    assert r1_reverse["directed_forces"].kind == "read_modify_write"
    assert r1_reverse["directed_forces"].atomic is True
    assert r1_reverse["directed_forces"].nonzero is False
    r0_reverse = get_stage_spec("r0_reverse").access
    assert r0_reverse["directed_forces"].kind == "read_modify_write"
    assert r0_reverse["directed_forces"].atomic is True
    assert r0_reverse["directed_forces"].nonzero is False
    # Preconditions describe actual initialization.
    r1_preconditions = get_stage_spec("r1_reverse").preconditions
    assert "zero_initialized_h1_adj" in r1_preconditions
    assert "zbl_initialized_directed_forces" in r1_preconditions
    r0_preconditions = get_stage_spec("r0_reverse").preconditions
    assert "zero_initialized_directed_forces" not in r0_preconditions
    assert "zbl_initialized_directed_forces" in r0_preconditions


def test_get_stage_comparison_same_variant_and_undeclared_rejection():
    spec = get_stage_spec("readout")
    policy = get_stage_comparison(
        "readout", reference_variant="baseline", candidate_variant="baseline"
    )
    assert policy == dict(spec.comparison)
    # Task 6: the measured baseline -> warp_double pair resolves to the
    # FP64-reassociation tolerance policy; undeclared pairs still reject.
    declared = get_stage_comparison(
        "readout", reference_variant="baseline", candidate_variant="warp_double"
    )
    assert declared == {
        "m1_adj": "tolerance",
        "m0_scalar_adj": "tolerance",
        "node_energies": "tolerance",
    }
    with pytest.raises(ValueError, match="cross-variant"):
        get_stage_comparison(
            "readout", reference_variant="warp_double", candidate_variant="baseline"
        )
    with pytest.raises(ValueError, match="unknown foundation stage"):
        get_stage_comparison(
            "not_a_stage",
            reference_variant="baseline",
            candidate_variant="baseline",
        )


def _symbol_literal(source, symbol):
    match = re.search(rf"{symbol}\[\] = (\"(?:[^\"\\]|\\.)*\");", source)
    assert match, f"missing {symbol}"
    return json.loads(match.group(1))


def _stage_descriptor(source):
    return json.loads(
        _symbol_literal(source, "symmetrix_foundation_stage_descriptor_v1")
    )


def _stage_topology(source):
    return json.loads(_symbol_literal(source, "symmetrix_foundation_stage_topology_v1"))


def test_rendered_stage_packet_references_are_never_unused(compact_model):
    references = re.compile(r"packet\.([A-Za-z_][A-Za-z0-9_]*)")
    fields = set(_packet_fields())
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        source = render_foundation_pipeline_stage(
            compact_model,
            name,
            variant=DEFAULT_STAGE_VARIANTS[name],
            artifact_id=f"{name}:refs",
        )
        referenced = set(references.findall(source))
        assert referenced <= fields, f"{name} references unknown packet fields"
        unused = {field for field in referenced if spec.access[field].kind == "unused"}
        assert not unused, f"{name} references unclassified packet fields {unused}"


def test_stage_descriptor_encodes_launch_and_entry_points(compact_model):
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        source = render_foundation_pipeline_stage(
            compact_model,
            name,
            variant=DEFAULT_STAGE_VARIANTS[name],
            artifact_id=f"{name}:descriptor",
        )
        line = next(
            line for line in source.splitlines() if "stage_descriptor_v1" in line
        )
        payload = line.split("= ", 1)[1].rstrip(";")
        assert len(payload) - 2 < 512
        descriptor = _stage_descriptor(source)
        assert descriptor["stage"] == name
        assert descriptor["launch_id"] == spec.launch_id
        assert descriptor["entry_points"] == list(spec.entry_points)
        expected_launch, _, _ = effective_launch_topology(
            spec, stage=name, variant=DEFAULT_STAGE_VARIANTS[name], edge_tile=64
        )
        for field in LAUNCH_FIELDS:
            assert descriptor["launch"][field] == expected_launch[field]
        assert "symmetrix_operator_term_count_v1" not in source


@pytest.mark.parametrize("stage", ["r1_forward", "r1_reverse"])
@pytest.mark.parametrize("profile", ["generic_abi3", FOUNDATION_STAGE_PROFILE_V3])
@pytest.mark.parametrize("variant", ["adaptive_rows", "autotune_rows"])
def test_r1_multi_entry_schedules_export_expected_entries(
    compact_model, stage, profile, variant
):
    source = render_foundation_pipeline_stage(
        compact_model,
        stage,
        variant=variant,
        artifact_id=f"{stage}:{variant}",
        profile=profile,
    )
    entry = f"symmetrix_foundation_{stage}"
    expected = [entry, f"{entry}_warp"]
    if variant == "autotune_rows":
        expected.extend(["r1_b16", "r1_w2", "r1_w8", "r1_wu2", "r1_bu2"])
    descriptor = _stage_descriptor(source)
    assert descriptor["entry_points"] == expected
    assert len(json.dumps(descriptor, separators=(",", ":")).encode()) < 512
    for symbol in expected:
        assert source.count(f"void {symbol}(") == 1


def test_generic_identity_is_frozen_and_v3_changes_profile_only(compact_model):
    generic = render_foundation_pipeline_stage(
        compact_model,
        "r1_forward",
        variant="baseline",
        artifact_id="r1_forward:baseline",
    )
    descriptor = _stage_descriptor(generic)
    assert descriptor == {
        "abi": CANONICAL_ABI,
        "entry_points": ["symmetrix_foundation_r1_forward"],
        "launch": {
            "alias_class": "disjoint",
            "edge_tile": 64,
            "grid_y_mode": "adaptive_angular",
            "group_threshold": 0,
            "groups": 4,
            "max_receiver_split": 1,
            "rows_per_block": 1,
            "shared_bytes": 0,
            "threads": 128,
        },
        "launch_id": 2,
        "layout": CANONICAL_LAYOUT,
        "stage": "r1_forward",
        "variant": "baseline",
        "version": 1,
    }
    v3 = render_foundation_pipeline_stage(
        compact_model,
        "r1_forward",
        variant="baseline",
        artifact_id="r1_forward:baseline",
        profile=FOUNDATION_STAGE_PROFILE_V3,
    )
    v3_descriptor = _stage_descriptor(v3)
    assert v3_descriptor["profile"] == FOUNDATION_STAGE_PROFILE_V3
    assert v3_descriptor["launch"]["edge_tile"] == 64
    assert 'symmetrix_operator_artifact_id_v1[] = "r1_forward:baseline"' in v3


def test_stage_fingerprint_identity_is_literal_and_profile_qualified(compact_model):
    generic = render_foundation_pipeline_stage(
        compact_model,
        "r0_forward",
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint="unqualified-stage-render",
    )
    assert (
        'symmetrix_operator_structure_fingerprint_v1[] = "unqualified-stage-render"'
        in generic
    )
    v3 = render_foundation_pipeline_stage(
        compact_model,
        "r0_forward",
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint="v3-stage-fingerprint",
        profile=FOUNDATION_STAGE_PROFILE_V3,
    )
    assert (
        'symmetrix_operator_structure_fingerprint_v1[] = "v3-stage-fingerprint"' in v3
    )
    assert 'symmetrix_operator_artifact_id_v1[] = "r0_forward:baseline"' in v3


def test_artifact_preparation_freezes_profile_fingerprint_and_name(
    compact_model, tmp_path, monkeypatch
):
    from symmetrix import jit as jit_module

    artifact = tmp_path / "fake.cubin"
    artifact.write_bytes(b"fake")
    captured = []

    def fake_prepare(*args, **kwargs):
        captured.append(kwargs["artifact_name"])
        return jit_module.JitResult("built", "cache", artifact, None, None, (), ())

    monkeypatch.setattr(jit_module, "prepare_nvrtc_jit_artifact", fake_prepare)
    evaluator = SimpleNamespace(
        device_cuda_environment={"available": True, "compute_capability_code": 120}
    )
    generic = prepare_foundation_stage_artifact(
        evaluator,
        compact_model,
        "r0_forward",
        variant="baseline",
        profile="generic_abi3",
    )
    v3 = prepare_foundation_stage_artifact(
        evaluator,
        compact_model,
        "r0_forward",
        variant="baseline",
        profile=FOUNDATION_STAGE_PROFILE_V3,
    )
    assert captured == [
        "foundation_stage_r0_forward_baseline",
        "foundation_stage_r0_forward_baseline_v3segmented",
    ]
    assert (
        generic["stage_fingerprint"]
        == "6005a6282c4c5ada7156652eb998809f544869b764dda0f14b33d64d2450d9fa"
    )
    assert (
        v3["stage_fingerprint"]
        == "c621c4fe62ab67af9dfb42cd1e7b28a76b8c9f998d99ee9b46dd6c3be680d476"
    )
    assert generic["artifact_id"] == v3["artifact_id"] == "r0_forward:baseline"


def test_r1_render_threads_edge_tile_into_kernel_and_metadata(compact_model):
    for name in ("r1_forward", "r1_reverse"):
        source = render_foundation_pipeline_stage(
            compact_model,
            name,
            variant=DEFAULT_STAGE_VARIANTS[name],
            artifact_id=f"{name}:tile128",
            edge_tile=128,
        )
        assert "constexpr int pipeline_r1_edge_tile = 128;" in source
        assert _stage_descriptor(source)["launch"]["edge_tile"] == 128
        assert _stage_topology(source)["edge_tile"] == 128

        default = render_foundation_pipeline_stage(
            compact_model,
            name,
            variant=DEFAULT_STAGE_VARIANTS[name],
            artifact_id=f"{name}:tile64",
        )
        expected_tile = 128 if DEFAULT_STAGE_VARIANTS[name] == "packed_edge" else 64
        assert f"constexpr int pipeline_r1_edge_tile = {expected_tile};" in default
        assert _stage_descriptor(default)["launch"]["edge_tile"] == expected_tile


def test_r1_reverse_sparse_hoist_variant_emits_key_hoisted_chains(compact_model):
    """The sparse_hoist reverse variant folds term chains by (path, lm2) key.

    Structural contract: the per-term ``term_scale_`` products disappear,
    every key group declares one shared ``rh`` product and per-path ``hs``
    staging, and the forward emission is untouched by the reverse variant.
    """

    hoisted = _cpp_stage_body(compact_model, "r1_reverse", "sparse_hoist")
    baseline = _cpp_stage_body(compact_model, "r1_reverse")
    assert "term_scale_" not in hoisted
    assert hoisted != baseline
    # One deferred radial staging accumulator per used path and one shared
    # radial/source product per (path, lm2) key group.
    assert len(re.findall(r"Scalar r1_hoist_hs_\d+ = Scalar\(0\);", hoisted)) > 0
    keys = set(re.findall(r"r1_hoist_rh_(\d+) = radial_value\[(\d+)\]", hoisted))
    assert keys, "sparse_hoist must emit key-group products"
    # The final radial reduction multiplies the spline derivative once per
    # path instead of once per term.
    assert re.search(
        r"radial_force \+= radial_derivative\[\d+\] \* r1_hoist_hs_\d+;", hoisted
    )
    # The baseline keeps the per-term products; the forward stage is
    # variant-independent so phi1 bitwise identity is structural.
    assert "term_scale_" in baseline
    assert "r1_hoist_rh_" not in _cpp_stage_body(compact_model, "r1_forward")
    with pytest.raises(ValueError, match="reverse variant"):
        _cpp_stage_body(compact_model, "r1_reverse", "unknown")


@pytest.mark.parametrize("stage", ["r1_forward", "r1_reverse"])
def test_r1_row_schedules_share_the_stage_comparison_policy(stage):
    for ref, candidate in (
        ("block_rows", "warp_rows"),
        ("warp_rows", "block_rows"),
        ("autotune_rows", "block_rows"),
        ("adaptive_rows", "autotune_rows"),
        (DEFAULT_STAGE_VARIANTS[stage], "autotune_rows"),
    ):
        policy = get_stage_comparison(
            stage, reference_variant=ref, candidate_variant=candidate
        )
        assert policy == get_stage_spec(stage).comparison


def test_r1_reverse_sparse_hoist_declared_with_packed_edge_default(compact_model):
    spec = get_stage_spec("r1_reverse")
    assert spec.variants == (
        "baseline",
        "sparse_hoist",
        "sparse_hoist_v4",
        "upstream_full",
        "packed_edge",
        "warp_rows",
        "block_rows",
        "adaptive_rows",
        "autotune_rows",
        "upstream_v03",
        "eb_tiled",
        "deterministic",
    )
    assert DEFAULT_STAGE_VARIANTS["r1_reverse"] == "packed_edge"
    source = render_foundation_pipeline_stage(
        compact_model,
        "r1_reverse",
        variant="sparse_hoist",
        artifact_id="r1_reverse:sparse_hoist",
    )
    assert _stage_descriptor(source)["variant"] == "sparse_hoist"
    with pytest.raises(ValueError, match="variant"):
        render_foundation_pipeline_stage(
            compact_model,
            "r1_forward",
            variant="sparse_hoist",
            artifact_id="r1_forward:sparse_hoist",
        )


def test_r0_upstream_v03_source_contract_and_baseline_preservation(compact_model):
    forward = _cpp_stage_body(compact_model, "r0_forward")
    reverse = _cpp_stage_body(compact_model, "r0_reverse")
    assert "symmetrix_foundation_r0_reverse" not in forward
    assert "symmetrix_foundation_r0_forward" not in reverse

    v3_forward = _cpp_stage_body(compact_model, "r0_forward", "upstream_v03")
    v3_reverse = _cpp_stage_body(compact_model, "r0_reverse", "upstream_v03")
    for source, bounds, entry in (
        (v3_forward, "__launch_bounds__(64, 16)", "symmetrix_foundation_r0_forward"),
        (v3_reverse, "__launch_bounds__(128, 8)", "symmetrix_foundation_r0_reverse"),
    ):
        assert bounds in source
        assert entry in source
        assert "const int receiver = packet.row_to_node[row]" in source
        # The hoisted pair must reproduce packet.pair_types' folded
        # symmetric layout (lo*(2A-lo-1)/2+hi); a dense receiver*A+species
        # row mis-numbers cross pairs and reads past the last table row.
        assert (
            "const int pair = lo * (2 * packet.active_types - lo - 1) / 2 + hi"
            in source
        )
        assert (
            "type_to_active[receiver_type] * packet.active_types + species"
            not in source
        )
        assert "const float* table = packet.r0_basis_coefficients" in source
        assert (
            "const int lo = receiver_active < species ? receiver_active : species"
            in source
        )
        assert (
            "const int hi = receiver_active < species ? species : receiver_active"
            in source
        )
        assert "table + interval * 4 * 64 + basis" in source
        assert "pair_types" not in source
    # The V3 reverse reduction is the single upstream warp_add3 butterfly
    # call replacing the WHOLE baseline reduction; leaving the baseline
    # warp_sum assignments or the lane-0 atomic tail in place would
    # double-count contributions (the Task 5 defect).
    assert "pipeline_r0_warp_add3(packet.directed_forces" in v3_reverse
    assert "fx = pipeline_r0_warp_sum(fx)" not in v3_reverse
    assert "if ((threadIdx.x & 31) == 0)" not in v3_reverse
    assert "atomicAdd(packet.directed_forces + 3 * q.edge, fx)" not in v3_reverse
    assert "fx = pipeline_r0_warp_sum(fx)" in reverse
    assert "if ((threadIdx.x & 31) == 0)" in reverse
    assert "atomicAdd(packet.directed_forces + 3 * q.edge, fx)" in reverse
    assert "symmetrix_foundation_r0_reverse" not in v3_forward
    assert "symmetrix_foundation_r0_forward" not in v3_reverse
    with pytest.raises(ValueError, match="upstream_v03"):
        render_foundation_pipeline_stage(
            compact_model,
            "r0_forward",
            variant="upstream_v03",
            artifact_id="r0_forward:upstream_v03",
            profile=FOUNDATION_STAGE_PROFILE_GENERIC,
        )


def test_r0_upstream_v03_hoisted_pair_stays_inside_folded_table(compact_model):
    """The V3 table hoist must reproduce the fill kernel's pair numbering.

    ``prepare_foundation_pipeline_active_stream`` stamps every compact edge
    with ``lo*(2*active_count-lo-1)/2+hi`` and uploads the coefficient table
    with exactly ``active_count*(active_count+1)/2`` pair rows, so the hoisted
    block-level pair must use the same folded layout. A dense
    ``receiver*active_types+species`` row (upstream's ``k_Phi0`` hoist, whose
    table is dense T*T) reads a wrong cross-pair row and, for the last dense
    row, past the end of this pipeline's triangular table -- the NaN root
    cause this test pins.
    """
    for stage in ("r0_forward", "r0_reverse"):
        source = _cpp_stage_body(compact_model, stage, "upstream_v03")
        assert (
            "const int pair = lo * (2 * packet.active_types - lo - 1) / 2 + hi"
            in source
        )
        assert "packet.pair_types" not in source

    for active_types in (1, 2, 3, 5, 17, 119):
        rows = active_types * (active_types + 1) // 2
        dense_overflow = 0
        for receiver in range(active_types):
            for species in range(active_types):
                lo = min(receiver, species)
                hi = max(receiver, species)
                folded = lo * (2 * active_types - lo - 1) // 2 + hi
                assert 0 <= folded < rows
                if receiver * active_types + species >= rows:
                    dense_overflow += 1
        if active_types >= 2:
            assert dense_overflow > 0


def test_r1_reverse_packed_edge_variant_is_default_and_preserves_upstream_algebra(
    compact_model,
):
    spec = get_stage_spec("r1_reverse")
    assert "packed_edge" in spec.variants
    assert DEFAULT_STAGE_VARIANTS["r1_reverse"] == "packed_edge"
    packed = _cpp_stage_body(compact_model, "r1_reverse", "packed_edge")
    upstream = _cpp_stage_body(compact_model, "r1_reverse", "upstream_full")
    # Task 2 preserves the upstream algebra and force tail while leaving the
    # schedule body independently replaceable by Task 4.
    for source in (packed, upstream):
        assert "r1_hoist_rh_0" in source
        assert "pipeline_r1_stage_grad_terms(" in source
        assert "constexpr int pipeline_r1_grad_terms_padded = 36;" in source
        assert "pipeline_r1_warp_force(" in source
    assert "pipeline_r1_warp_sum(local" not in packed
    assert "pipeline_r1_stage_common_no_h" in packed


def test_r1_reverse_packed_edge_has_distinct_stage_identity_and_policy(compact_model):
    spec = get_stage_spec("r1_reverse")
    policy = get_stage_comparison(
        "r1_reverse", reference_variant="baseline", candidate_variant="packed_edge"
    )
    assert policy["h1_adj"] == spec.comparison["h1_adj"]
    assert policy["directed_forces"]["ulp_enforcement"] == "advisory"
    packed = render_foundation_pipeline_stage(
        compact_model,
        "r1_reverse",
        variant="packed_edge",
        artifact_id="r1_reverse:packed_edge",
    )
    baseline = render_foundation_pipeline_stage(
        compact_model,
        "r1_reverse",
        variant="upstream_full",
        artifact_id="r1_reverse:upstream_full",
    )
    assert _stage_descriptor(packed)["variant"] == "packed_edge"
    assert _symbol_literal(
        packed, "symmetrix_operator_artifact_id_v1"
    ) != _symbol_literal(baseline, "symmetrix_operator_artifact_id_v1")
    assert "constexpr int pipeline_r1_edge_tile = 128;" in packed
    assert _stage_descriptor(packed)["launch"]["edge_tile"] == 128
    assert _stage_topology(packed)["edge_tile"] == 128
    assert _stage_descriptor(packed)["launch"]["max_receiver_split"] == 4
    assert "__launch_bounds__(128, 4)" in packed


def test_r1_packed_schedule_only_changes_reverse_body(compact_model):
    upstream_forward = _cpp_stage_body(compact_model, "r1_forward")
    packed_forward = _cpp_stage_body(compact_model, "r1_forward", "packed_edge")
    upstream_reverse = _cpp_stage_body(compact_model, "r1_reverse", "upstream_full")
    packed_reverse = _cpp_stage_body(compact_model, "r1_reverse", "packed_edge")
    assert packed_forward != upstream_forward
    assert "pipeline_r1_stage_common_no_h" not in packed_forward
    assert "pipeline_r1_stage_common(packet, tile_begin + slot" in packed_forward
    assert (
        "staged_harmonics + slot * pipeline_r1_harmonics_slot_stride" in packed_forward
    )
    assert "constexpr int pipeline_r1_harmonics_slot_stride = 20;" in packed_forward
    assert "pipeline_r1_h1_offset(packet, first_source_row" in packed_forward
    assert (
        "pipeline_r1_h1_offset(packet, staged_source_row[next_slot]" in packed_forward
    )
    assert "pipeline_r1_cubic_at(r1_coeff_base + " in packed_forward
    assert "const int r1_phi_offsets_" in packed_forward
    assert "pipeline_r1_phi_offset(packet," not in packed_forward
    assert "pipeline_r1_h1_offset_static<" not in packed_forward
    assert "pipeline_r1_cubic_static(" not in packed_forward
    assert "pipeline_r1_phi_offset_static<" not in packed_forward
    assert "__align__(16) PipelineR1Stage" in packed_forward
    assert "pipeline_r1_warp_sum(local" not in packed_forward
    assert "phi1_adj" not in packed_forward
    assert "directed_forces" not in packed_forward
    assert "degree * blockIdx.z / gridDim.z" in packed_reverse
    assert "degree * blockIdx.z / gridDim.z" not in upstream_reverse


def test_r1_upstream_v03_emits_aligned_aos_staged_records(compact_model):
    """V3 stages whole aligned records, one edge per thread, then slots."""

    forward = _cpp_stage_body(compact_model, "r1_forward", "upstream_v03")
    reverse = _cpp_stage_body(compact_model, "r1_reverse", "upstream_v03")
    # Forward record: harmonics, geometry/local-x, source row, pair, interval,
    # edge.  Reverse adds the padded folded D-table.
    assert (
        "struct __align__(16) PipelineR1StagedV3 {\n"
        "    float S[pipeline_r1_edge_harmonics];\n"
        "    float x, y, z, rinv, t;\n"
        "    int row, pair, interval, edge;\n"
        "};" in forward
    )
    assert (
        "struct __align__(16) PipelineR1StagedDV3 : PipelineR1StagedV3 {\n"
        "    float D[pipeline_r1_grad_terms_padded];\n"
        "};" in reverse
    )
    assert "constexpr int pipeline_r1_grad_terms_padded = 36;" in reverse
    assert "__shared__ PipelineR1StagedV3 staged[pipeline_r1_edge_tile];" in forward
    assert "__shared__ PipelineR1StagedDV3 staged[pipeline_r1_edge_tile];" in reverse


def test_r1_upstream_v03_tile_split_and_thread_mapping(compact_model):
    """One 128-thread receiver block over 128-edge tiles, split 4 in reverse."""

    forward = _cpp_stage_body(compact_model, "r1_forward", "upstream_v03")
    reverse = _cpp_stage_body(compact_model, "r1_reverse", "upstream_v03")
    for source in (forward, reverse):
        assert "constexpr int pipeline_r1_edge_tile = 128;" in source
        # One block per receiver on x; channels are the 128 threads. The
        # receiver starts at the packet's tile window (version 7).
        assert (
            "const long long receiver = packet.row_begin\n"
            "        + static_cast<long long>(blockIdx.x);" in source
        )
        assert "const int channel = static_cast<int>(threadIdx.x);" in source
        assert "tile_begin += pipeline_r1_edge_tile" in source
    # Forward: no receiver split and direct phi1 writes.
    assert "gridDim.z" not in forward
    assert "if (AllGroups || pipeline_r1_group == " in forward
    assert "pipeline_r1_forward_group<true>(packet, staged)" in forward
    assert "pipeline_r1_forward_group<false>(packet, staged)" in forward
    assert "packet.phi1[" in forward
    # Reverse: deterministic receiver split 4 plus atomic H1 adjoints.
    assert "degree * blockIdx.z / gridDim.z" in reverse
    assert "degree * (blockIdx.z + 1) / gridDim.z" in reverse
    assert "atomicAdd(h1_adj + " in reverse
    assert "packet.phi1[" not in reverse


def test_r1_upstream_v03_preserves_hoisted_algebra_and_warp_force(compact_model):
    """V3 keeps the promoted reverse algebra, projection, and force reduction."""

    reverse = _cpp_stage_body(compact_model, "r1_reverse", "upstream_v03")
    packed = _cpp_stage_body(compact_model, "r1_reverse", "packed_edge")
    # Key-hoisted sparse coupling reads the staged record harmonics.
    assert "r1_hoist_rh_0" in reverse
    assert "Scalar r1_hoist_hs_" in reverse
    assert "* q.S[" in reverse
    # No flat staged harmonics plane: the only harmonic identifier left is the
    # shared 16-entry shape constant.
    assert "edge_harmonics[" not in reverse
    # Deferred tangential projection and the packed butterfly reduction.
    assert "pipeline_r1_warp_force(" in reverse
    assert "pipeline_r1_warp_sum(local" not in reverse
    assert "q.D[" in reverse
    # Every butterfly stage of the packed reduction is present verbatim.
    for xor in ("hi ? a : gz, 16", "b8 ? p : q, 8", "c, 4", "c, 2", "c, 1"):
        assert f"__shfl_xor_sync(~0u, {xor})" in reverse
    assert "atomicAdd(dst + lane, -(A*u + g - u*ug));" in reverse
    # The upstream_full/packed_edge emission is untouched by V3 support.
    assert "edge_harmonics" in packed
    assert "q.D[" not in packed


def test_r1_upstream_v03_does_not_traverse_packet_term_arrays(compact_model):
    """Sparse coupling stays straight-line; packet r1_term_* is never read."""

    for stage, variant in (
        ("r1_forward", {"forward_variant": "upstream_v03"}),
        ("r1_reverse", {"reverse_variant": "upstream_v03"}),
    ):
        source = _cpp_stage_body(
            compact_model,
            stage,
            variant["forward_variant" if stage == "r1_forward" else "reverse_variant"],
        )
        assert "r1_term_lme" not in source
        assert "r1_term_lm1" not in source
        assert "r1_term_lm2" not in source
        assert "r1_term_coefficients" not in source


# SHA-256 of one R1 stage body per (stage, variant, effective edge tile),
# recorded from the deleted Python renderer at 7a4e9f64 (the C++ parity
# suites proved byte-identity live before the cutover) and moved once when
# the alchemical edge-weight fields joined the packet (ABI 5): every body
# scales its staged solid harmonics by the packet edge weight, and removing
# exactly those insertions restores the earlier digests. The knot streams
# stay the ABI-4 interaction-specific ones.
# They moved once more when the version-7 tile window bounded every stage body
# (seat T3b, Task 2): the receiver loop and guard bounds became
# packet.row_begin/row_count expressions.
# They moved again after R1 kernel latency Tasks 3-5 (8d74eaed two-deep reverse
# grad-term ring, 3745f411 direction-split stage struct, 9fde9099 forward
# sender-row prefetch), which intentionally modified every device R1 emission.
# They moved once more by the device R1 AllGroups fast path: both device group
# bodies are `template<bool AllGroups>` (whole-graph launch guard-free, split
# launch runtime-guarded) and the deferred reverse stages its D-table in a
# 64-edge tile, which changes every non-deterministic device emission and
# leaves the host ones untouched.
PINNED_R1_RENDER_SHA256 = {
    (
        "r1_forward",
        "baseline",
        64,
    ): "9c03944fe9da0d5b53bcea0630bd2c97a4e3dda2fa9161f09580c7d3e0c12f0f",
    (
        "r1_forward",
        "baseline",
        128,
    ): "b82bfbfb3f7fa194c445f7ea51a132349303a0248765df049fff1c32a93350ec",
    (
        "r1_forward",
        "packed_edge",
        64,
    ): "eaeb1e367398974759555b7039620659fb2f9b8e9c89b7bf0d54b40e005a6aac",
    (
        "r1_forward",
        "packed_edge",
        128,
    ): "966e82470ce723c71c41acca1b2b7cf6f7a250a5e11e72d0bf22258177413579",
    (
        "r1_forward",
        "upstream_v03",
        64,
    ): "4d2b3b022c503ac799e98f68f89978dd240057f3ce29751bf3fc9cf967cd1140",
    (
        "r1_forward",
        "upstream_v03",
        128,
    ): "4d2b3b022c503ac799e98f68f89978dd240057f3ce29751bf3fc9cf967cd1140",
    (
        "r1_reverse",
        "baseline",
        64,
    ): "ab4c3997665ecbc9b7659782298dd5dc04ea8e0854694a00707e25c1877644f0",
    (
        "r1_reverse",
        "baseline",
        128,
    ): "234466212aca4b907cc653bfa8c0bb81af69f64d4e47bd6cbc2d80ad08d5a374",
    (
        "r1_reverse",
        "sparse_hoist",
        64,
    ): "dbde998fe9c5c0f95b839390376b48a2568b8df07445ee3c7e15a033e33e4016",
    (
        "r1_reverse",
        "sparse_hoist",
        128,
    ): "16403696836244478cb249af3af3d83cb30e5bc4246e4a77db1f3578e74f43f6",
    (
        "r1_reverse",
        "sparse_hoist_v4",
        64,
    ): "884fc10ee43175116aa5f2754b44f06ecff71eb6456c330d5f7b55ceb95f1e7c",
    (
        "r1_reverse",
        "sparse_hoist_v4",
        128,
    ): "637e2442fa1f5602db4c0054fb994af1051cebb1cdc1e1a9538fe9ddde4b8577",
    (
        "r1_reverse",
        "upstream_full",
        64,
    ): "a79adc6afd3c050e7211f05c8e5d7982272b2eb3f4b95ef3ba8a34e500b57202",
    (
        "r1_reverse",
        "upstream_full",
        128,
    ): "bf85ee628214455370ee6b1961820bce06e69b1e2582346865d79d69a09d75ca",
    (
        "r1_reverse",
        "packed_edge",
        64,
    ): "45c90cbb52441dee2187831d9558f946efc35476438ad4ab287ebd5b11b3763b",
    (
        "r1_reverse",
        "packed_edge",
        128,
    ): "a45e31d481c0d02e20316909410bf998df47a427220d2e674f18353b2972356e",
    (
        "r1_reverse",
        "upstream_v03",
        64,
    ): "e804399479bd2192b696016000c765b1f7c5b5c3a668f1d57a9bfef71fa05d68",
    (
        "r1_reverse",
        "upstream_v03",
        128,
    ): "e804399479bd2192b696016000c765b1f7c5b5c3a668f1d57a9bfef71fa05d68",
}


def test_r1_upstream_v03_preserves_all_existing_variant_renders(compact_model):
    """Every non-V3 render is byte-identical to the recorded emission."""

    # Digests pinned from the emission before the V3 path existed: the
    # dedicated V3 emitter must not perturb any existing variant. They moved
    # once with the alchemical edge-weight insertions (see the table).
    for (stage, variant, edge_tile), digest in PINNED_R1_RENDER_SHA256.items():
        source = _cpp_stage_body(compact_model, stage, variant, edge_tile=edge_tile)
        assert (
            hashlib.sha256(source.encode()).hexdigest() == digest
        ), f"{stage}/{variant}/{edge_tile} render changed"
        if variant == "upstream_v03":
            # The V3 rows pin the dedicated staged-records emission itself.
            continue
        assert "PipelineR1Staged" not in source
        assert "pipeline_r1_stage_edge" not in source
        assert "upstream_v03" not in source
    # The baseline emission is still the per-term product form, and the
    # packed_edge emission still stages flat planes.
    baseline = _cpp_stage_body(compact_model, "r1_reverse", edge_tile=64)
    assert "term_scale_" in baseline
    packed = _cpp_stage_body(compact_model, "r1_reverse", "packed_edge", edge_tile=128)
    assert "staged_grad_terms" in packed
    assert "PipelineR1StagedDV3" not in packed


def test_r1_upstream_v03_requires_the_v3_profile(compact_model):
    """The generic profile still rejects the V3 variant at the registry layer."""

    for stage in ("r1_forward", "r1_reverse"):
        with pytest.raises(ValueError, match="upstream_v03"):
            render_foundation_pipeline_stage(
                compact_model,
                stage,
                variant="upstream_v03",
                artifact_id=f"{stage}:upstream_v03",
                profile=FOUNDATION_STAGE_PROFILE_GENERIC,
            )
        with pytest.raises(ValueError, match="upstream_v03"):
            effective_launch_topology(
                get_stage_spec(stage),
                stage=stage,
                variant="upstream_v03",
                edge_tile=64,
                profile=FOUNDATION_STAGE_PROFILE_GENERIC,
            )
        # Under the V3 profile the stage renders with its own launch identity.
        source = render_foundation_pipeline_stage(
            compact_model,
            stage,
            variant="upstream_v03",
            artifact_id=f"{stage}:upstream_v03",
            profile=FOUNDATION_STAGE_PROFILE_V3,
        )
        descriptor = _stage_descriptor(source)
        assert descriptor["variant"] == "upstream_v03"
        assert descriptor["profile"] == FOUNDATION_STAGE_PROFILE_V3
        assert descriptor["launch"]["edge_tile"] == 128
        assert _stage_topology(source)["edge_tile"] == 128
        assert "constexpr int pipeline_r1_edge_tile = 128;" in source
        entry = get_stage_spec(stage).entry_points[0]
        other = (
            "symmetrix_foundation_r1_reverse"
            if stage == "r1_forward"
            else "symmetrix_foundation_r1_forward"
        )
        assert entry in source
        assert other not in source
    split = get_stage_comparison(
        "r1_reverse",
        reference_variant="baseline",
        candidate_variant="upstream_v03",
        profile=FOUNDATION_STAGE_PROFILE_V3,
    )
    assert split["directed_forces"]["ulp_enforcement"] == "advisory"
    launch, topology, tile = effective_launch_topology(
        get_stage_spec("r1_reverse"),
        stage="r1_reverse",
        variant="upstream_v03",
        edge_tile=64,
        profile=FOUNDATION_STAGE_PROFILE_V3,
    )
    assert tile == 128
    assert launch["edge_tile"] == 128
    assert launch["max_receiver_split"] == 4
    assert topology["edge_tile"] == 128


def test_r1_upstream_v03_emitted_launch_bounds_track_shared_memory(
    compact_model,
):
    """Emitted resident-block bounds match the measured SM120 record budget."""

    forward = _cpp_stage_body(compact_model, "r1_forward", "upstream_v03")
    reverse = _cpp_stage_body(compact_model, "r1_reverse", "upstream_v03")
    # Measured static shared memory on sm_120: 14336 B forward, 32768 B
    # reverse, i.e. 112 B and 256 B per staged edge record; the emitted
    # resident-block bounds are 5 forward and 3 reverse.
    assert "14336" not in forward
    assert "__launch_bounds__(128, 5)" in forward
    assert "__launch_bounds__(128, 3)" in reverse
    # The reverse bound is the shared-memory cap, not the upstream request of
    # four resident blocks: 4 * 32768 B exceeds the 100 KB budget.
    assert 4 * 128 * 256 > 102400
    assert 3 * 128 * 256 <= 102400
    assert 5 * 128 * 112 <= 102400
    # Forward records carry no D-table; reverse records do.
    assert "q.D[" not in forward
    assert "q.D[" in reverse


def test_r1_upstream_v03_serves_one_sided_stage_requests(compact_model):
    """The single-stage path keeps its intentional one-sided V3 request."""

    for stage in ("r1_forward", "r1_reverse"):
        assert "PipelineR1StagedV3" in _cpp_stage_body(
            compact_model, stage, "upstream_v03"
        )
    # The flat variants never stage the V3 records.
    assert "PipelineR1StagedV3" not in _cpp_stage_body(compact_model, "r1_reverse")


def test_r1_forward_packed_comparison_is_explicit(compact_model):
    policy = get_stage_comparison(
        "r1_forward", reference_variant="baseline", candidate_variant="packed_edge"
    )
    assert policy == get_stage_spec("r1_forward").comparison


def test_artifact_launch_identity_uses_packed_effective_policy():
    spec = get_stage_spec("r1_reverse")
    launch, topology, effective_tile = effective_launch_topology(
        spec, stage="r1_reverse", variant="packed_edge", edge_tile=64
    )
    assert effective_tile == 128
    assert launch["edge_tile"] == 128
    assert launch["max_receiver_split"] == 4
    assert topology["edge_tile"] == 128


def test_comparison_resolver_declares_r1_reverse_sparse_hoist_pair():
    spec = get_stage_spec("r1_reverse")
    cross = get_stage_comparison(
        "r1_reverse", reference_variant="baseline", candidate_variant="sparse_hoist"
    )
    # The measured atomic repeatability policy bounds the key-hoisted
    # reassociation the same way it bounds atomic-order spread.
    assert cross == dict(spec.comparison)
    for variant in spec.variants:
        if variant == "upstream_v03":
            continue
        assert get_stage_comparison(
            "r1_reverse", reference_variant=variant, candidate_variant=variant
        ) == dict(spec.comparison)
    assert get_stage_comparison(
        "r1_reverse",
        reference_variant="upstream_v03",
        candidate_variant="upstream_v03",
        profile=FOUNDATION_STAGE_PROFILE_V3,
    ) == dict(spec.comparison)
    with pytest.raises(ValueError, match="cross-variant"):
        get_stage_comparison(
            "r1_reverse", reference_variant="sparse_hoist", candidate_variant="baseline"
        )


def test_r1_reverse_sparse_hoist_v4_variant_vectorizes_shared_staging(
    compact_model,
):
    """The sparse_hoist_v4 variant keeps the hoisted algebra, vectorizes LDS.

    Structural contract: the key-hoisted term stream, the dense per-lm
    projected gradient staging, and the three warp sums stay; the harmonics
    and gradients move to 128-bit shared accesses with register caching, and
    the source-plane offsets resolve at compile time.  The forward emission
    stays variant-independent.
    """

    source = _cpp_stage_body(compact_model, "r1_reverse", "sparse_hoist_v4")
    hoisted = _cpp_stage_body(compact_model, "r1_reverse", "sparse_hoist")
    assert "pipeline_r1_staged_gradients_v4(" in source
    assert "pipeline_r1_warp_sum(local" in source
    assert "r1_hoist_rh_0" in source, "key-hoisted term stream must be present"
    assert "reinterpret_cast<const float4*>(edge_harmonics" in source
    assert "reinterpret_cast<const float4*>(staged_gradients + slot * 3" in source
    assert "__align__(16) PipelineR1Stage" in source
    assert "pipeline_r1_h1_offset_static<" in source
    scalar_grad_reads = re.findall(
        r"local_force_[xyz] \+= angular_\d+ \* gradients\[", source
    )
    assert not scalar_grad_reads, "gradient reads must go through float4 registers"
    vec_reads = re.findall(
        r"local_force_[xyz] \+= angular_\d+ \* r1_g[xyz]\d\.[xyzw];", source
    )
    assert len(vec_reads) >= 30
    assert "sparse_hoist_v4" not in _cpp_stage_body(compact_model, "r1_forward")
    assert "reinterpret_cast" not in hoisted.split("r1_reverse_group")[1]


def test_r1_reverse_sparse_hoist_v4_declared_with_packed_edge_default(compact_model):
    assert DEFAULT_STAGE_VARIANTS["r1_reverse"] == "packed_edge"
    source = render_foundation_pipeline_stage(
        compact_model,
        "r1_reverse",
        variant="sparse_hoist_v4",
        artifact_id="r1_reverse:sparse_hoist_v4",
    )
    assert _stage_descriptor(source)["variant"] == "sparse_hoist_v4"
    with pytest.raises(ValueError, match="variant"):
        render_foundation_pipeline_stage(
            compact_model,
            "r1_forward",
            variant="sparse_hoist_v4",
            artifact_id="r1_forward:sparse_hoist_v4",
        )


def test_comparison_resolver_declares_r1_reverse_sparse_hoist_v4_pair():
    spec = get_stage_spec("r1_reverse")
    assert get_stage_comparison(
        "r1_reverse", reference_variant="baseline", candidate_variant="sparse_hoist_v4"
    ) == dict(spec.comparison)
    with pytest.raises(ValueError, match="cross-variant"):
        get_stage_comparison(
            "r1_reverse",
            reference_variant="sparse_hoist_v4",
            candidate_variant="baseline",
        )


def test_comparison_resolver_declares_upstream_full_ulp_advisory():
    """The upstream_full pair declares the ULP criterion advisory.

    The deferred projection is an exact reassociation, but its rounding
    profile exceeds the measured atomic-order ULP envelope at near-zero
    directed-force elements.  Only directed_forces is advisory; h1_adj
    stays enforced and the enforced absolute/relative bounds are carried
    through unchanged.
    """

    spec = get_stage_spec("r1_reverse")
    policy = get_stage_comparison(
        "r1_reverse", reference_variant="baseline", candidate_variant="upstream_full"
    )
    declared = dict(spec.comparison)
    assert policy["directed_forces"]["ulp_enforcement"] == "advisory"
    del policy["directed_forces"]["ulp_enforcement"]
    assert policy["directed_forces"] == declared["directed_forces"]
    assert policy["h1_adj"] == declared["h1_adj"]


def test_measured_policy_advisory_ulp_tier_warns_without_rejecting():
    """Advisory ULP excess reports; absolute excess still rejects."""

    import contextlib
    import io

    import numpy as np

    from foundation_stage_test_utils import _r_compare_measured

    reference = np.array([1.0, 0.0], dtype=np.float32)
    # A zero-crossing flip at a cancellation residue: tiny absolute
    # deviation, unbounded ULP distance at the near-zero element.
    candidate = np.array([1.0, -3e-8], dtype=np.float32)
    advisory = {
        "policy": "atomic_tolerance",
        "max_abs": 1.0e-5,
        "max_rel": 1.0,
        "max_ulp": 100.0,
        "ulp_enforcement": "advisory",
    }
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        _r_compare_measured(reference, candidate, advisory, "field")
    assert "advisory" in stderr.getvalue()
    enforced = {k: v for k, v in advisory.items() if k != "ulp_enforcement"}
    with pytest.raises(ValueError, match="absolute spread"):
        _r_compare_measured(
            reference, np.array([1.0, 1e-3], dtype=np.float32), enforced, "field"
        )


def test_r1_reverse_upstream_full_variant_emits_deferred_force_formulation(
    compact_model,
):
    """The upstream_full variant ports the complete upstream force path.

    Structural contract: the key-hoisted term stream stays, the dense
    48-gradient staging disappears in favor of a padded 36-entry D-table
    staged with float4 stores, the contraction reads the table through
    float4 registers, and the force tail is the packed butterfly with the
    deferred tangential projection.  The forward emission stays
    variant-independent.
    """

    source = _cpp_stage_body(compact_model, "r1_reverse", "upstream_full")
    assert "r1_hoist_rh_0" in source, "key-hoisted term stream must be present"
    # The dense-gradient staging helper may remain in the shared prelude;
    # the active staging path must be the D-table.
    assert "gradients_slot" not in source
    assert "staged.gradients" not in source
    assert "pipeline_r1_stage_grad_terms(" in source
    assert "constexpr int pipeline_r1_grad_terms_padded = 36;" in source
    assert "pipeline_r1_warp_force(" in source
    assert "pipeline_r1_warp_sum(local" not in source
    # Shape constants baked from the model contract (upstream's constexpr
    # Shape specialization): phi path counts/offsets and the spline
    # interval count are render-time immediates.
    # The baked values must match the fixture model contract (the OMAT
    # pipeline JSON bakes {2,3,3,2}/{0,2,11,26}/255).
    import re

    paths = re.search(r"constexpr int pipeline_r1_phi_paths\[4\] = \{([^}]*)\}", source)
    offsets = re.search(
        r"constexpr int pipeline_r1_phi_offsets\[4\] = \{([^}]*)\}", source
    )
    intervals = re.search(
        r"constexpr int pipeline_r1_spline_intervals = (\d+);", source
    )
    assert paths and offsets and intervals
    phi_paths = [int(v) for v in paths.group(1).split(",")]
    phi_offsets = [int(v) for v in offsets.group(1).split(",")]
    for l in range(1, 4):
        assert phi_offsets[l] == phi_offsets[l - 1] + (2 * l - 1) * phi_paths[l - 1]
    spline_points = compact_model["compact_radial"]["num_spline_points"]
    assert int(intervals.group(1)) == spline_points - 1
    assert source.count("pipeline_r1_phi_offset_static<") >= 10
    assert source.count("pipeline_r1_cubic_static(packet, staged_pair") == 10

    # The contraction reads the staged table from shared per term (broadcast
    # across the warp, matching upstream's grad_staged), so the kernel stays
    # at upstream's 128-register live-state profile.  The D-table stages once
    # per edge at tile top into the 64-edge stage tile (no refill helper).
    assert "r1_dt" not in source
    assert "reinterpret_cast<float4*>(grad_terms + 4 * q)" in source
    assert "pipeline_r1_stage_grad_terms_refill(" not in source
    assert "constexpr int pipeline_r1_reverse_stage_tile =" in source
    staged = re.findall(r"d\[(\d+)\] = (-?[0-9.e+-]+)f \* rinv \* s\[(\d+)\];", source)
    assert len(staged) == 35, "D-table must stage the 35 gradient terms once"
    contraction = re.findall(
        r"angular_grad_([xyz]) \+= staged_grad_terms\[slot"
        r" \* pipeline_r1_grad_terms_padded \+ (\d+)\]"
        r" \* angular_(\d+);",
        source,
    )
    assert len(contraction) == 35
    assert {int(g) for _, g, _ in contraction} == set(range(35))
    assert "pipeline_r1_h1_offset_static<" in source
    assert "__align__(16) PipelineR1Stage" in source
    assert "upstream_full" not in _cpp_stage_body(compact_model, "r1_forward")


def test_compact_model_materializes_independent_interaction_grids(
    compact_model,
    tmp_path,
):
    from symmetrix import symmetrix as native_symmetrix

    model = copy.deepcopy(compact_model)
    model["compact_radial"]["num_spline_points_by_interaction"] = {
        "0": 8,
        "1": 32,
    }
    model_path = tmp_path / "split-radial-grids.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACEKokkos(str(model_path))
    pair_types = np.asarray([[0, 0]], dtype=np.int32)

    def network_report(network, node_count):
        embedding = model["compact_radial"]["networks"][network]["shape"][-2]
        output_width = model["compact_radial"]["networks"][network]["shape"][-1]
        report = evaluator._compact_radial_backpropagation_report(
            network,
            pair_types,
            np.zeros((node_count - 1) * 4 * embedding, dtype=np.float64),
            True,
            np.zeros(embedding * output_width, dtype=np.float64),
        )
        assert report["coefficient_values"].size == ((node_count - 1) * 4 * embedding)
        assert report["nodal_values"].size == node_count * embedding

    network_report("R0", 8)
    network_report("R1", 32)


def test_compact_model_materializes_one_shared_interaction_grid(
    compact_model,
    tmp_path,
):
    from symmetrix import symmetrix as native_symmetrix

    model = copy.deepcopy(compact_model)
    node_count = model["compact_radial"]["num_spline_points"]
    model_path = tmp_path / "shared-radial-grid.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACEKokkos(str(model_path))
    pair_types = np.asarray([[0, 0]], dtype=np.int32)

    def network_report(network, node_count):
        embedding = model["compact_radial"]["networks"][network]["shape"][-2]
        output_width = model["compact_radial"]["networks"][network]["shape"][-1]
        report = evaluator._compact_radial_backpropagation_report(
            network,
            pair_types,
            np.zeros((node_count - 1) * 4 * embedding, dtype=np.float64),
            True,
            np.zeros(embedding * output_width, dtype=np.float64),
        )
        assert report["coefficient_values"].size == ((node_count - 1) * 4 * embedding)
        assert report["nodal_values"].size == node_count * embedding

    network_report("R0", node_count)
    network_report("R1", node_count)


@pytest.mark.parametrize(
    "mapping",
    (
        {"2": 8},
        {"0": 3},
        {"1": "32"},
        {"0": 8.5},
        [8, 32],
    ),
)
def test_compact_model_rejects_invalid_interaction_grid_mappings(
    compact_model, tmp_path, mapping
):
    from symmetrix import symmetrix as native_symmetrix

    model = copy.deepcopy(compact_model)
    model["compact_radial"]["num_spline_points_by_interaction"] = mapping
    model_path = tmp_path / "invalid-radial-grids.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    with pytest.raises(ValueError, match="spline"):
        native_symmetrix.MACEKokkos(str(model_path))


def test_compact_model_rejects_r1_grid_on_single_interaction_model(
    compact_model, tmp_path
):
    from symmetrix import symmetrix as native_symmetrix

    model = copy.deepcopy(compact_model)
    model["single_layer_readout"] = True
    model["num_interactions"] = 1
    model["compact_radial"]["networks"].pop("R1")
    model["execution_contracts"].pop("R1", None)
    for key in (
        "A1_weights",
        "Phi1_l",
        "Phi1_l1",
        "Phi1_l2",
        "Phi1_lme",
        "Phi1_lelm1lm2",
        "Phi1_clebsch_gordan",
    ):
        model.pop(key, None)
    model["compact_radial"]["num_spline_points_by_interaction"] = {"1": 32}
    model_path = tmp_path / "single-interaction-radial-grid.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    with pytest.raises(ValueError, match="R1 spline-grid override"):
        native_symmetrix.MACEKokkos(str(model_path))


def _split_grid_trimer_atoms():
    from ase import Atoms

    first = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    second = [[x, y, z + 2.4] for x, y, z in first]
    third = [[x, y, z + 4.7] for x, y, z in first]
    return Atoms("O3H6", positions=first + second + third, cell=[14.0] * 3, pbc=True)


@pytest.fixture(scope="module")
def split_grid_cpu_evaluations(tmp_path_factory):
    """End-to-end CPU energy/forces/stress for shared and split-grid models.

    The direct routing is deterministic single-thread execution, so
    the shared grid and an equal-count mapping must agree bit-for-bit while the
    split grid must change the evaluation. Recording the virial together with
    the energy and forces pins the per-interaction grids across every
    compact-radial consumer instead of one property.
    """
    from foundation_stage_test_utils import _pipeline_capture_model
    from symmetrix import Symmetrix
    from symmetrix import symmetrix as native_symmetrix

    shared = _pipeline_capture_model()
    split = copy.deepcopy(shared)
    split["compact_radial"]["num_spline_points_by_interaction"] = {"0": 8, "1": 32}
    equal_mapping = copy.deepcopy(shared)
    equal_mapping["compact_radial"]["num_spline_points_by_interaction"] = {
        "0": shared["compact_radial"]["num_spline_points"],
        "1": shared["compact_radial"]["num_spline_points"],
    }

    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    directory = tmp_path_factory.mktemp("split-grid-cpu")
    results = {}
    try:
        for name, model in (
            ("shared", shared),
            ("split", split),
            ("equal_mapping", equal_mapping),
        ):
            model_path = directory / f"{name}.json"
            model_path.write_text(json.dumps(model, separators=(",", ":")))
            calculator = Symmetrix(
                str(model_path),
                dtype="float64",
                streamed_edges="direct",
            )
            try:
                atoms = _split_grid_trimer_atoms()
                energy = float(calculator.get_potential_energy(atoms))
                forces = np.array(calculator.get_forces(atoms))
                stress = np.array(calculator.get_stress(atoms))
            finally:
                calculator.evaluator = None
                del calculator
            results[name] = (energy, forces, stress)
    finally:
        import gc

        gc.collect()
    return results


@pytest.fixture(scope="module")
def split_grid_staged_model_path(tmp_path_factory):
    """The capture model resampled onto split R0=8/R1=32 interaction grids."""

    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model()
    model["compact_radial"]["num_spline_points_by_interaction"] = {"0": 8, "1": 32}
    directory = tmp_path_factory.mktemp("split-grid-staged")
    path = directory / "split-grid-staged.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    cache = directory / "jit"
    cache.mkdir()
    cache.chmod(0o700)
    directory.chmod(0o700)
    return path, cache


def test_split_grid_staged_pipeline_matches_whole_module_energy_forces_stress(
    split_grid_staged_model_path, monkeypatch
):
    """The nine-stage host pipeline honors split R0/R1 grids numerically.

    The staged path consumes the producer-packet interval counts and spacings
    while the direct whole-module route materializes the compact tables
    directly; agreement on energy, forces, and stress proves both interaction
    grids reach the staged density and force consumers rather than one shared
    table.
    """

    from foundation_stage_test_utils import enable_foundation_pipeline
    from symmetrix import Symmetrix

    model_path, cache = split_grid_staged_model_path
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")

    whole_module = Symmetrix(str(model_path), dtype="float32", streamed_edges="direct")
    try:
        atoms = _split_grid_trimer_atoms()
        whole_module_energy = float(whole_module.get_potential_energy(atoms))
        whole_module_forces = np.array(whole_module.get_forces(atoms))
        whole_module_stress = np.array(whole_module.get_stress(atoms))
    finally:
        whole_module.evaluator = None
        del whole_module

    staged = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, model_path
    )
    staged.configure_direct_jit()
    try:
        atoms = _split_grid_trimer_atoms()
        energy = float(staged.get_potential_energy(atoms))
        forces = np.array(staged.get_forces(atoms))
        stress = np.array(staged.get_stress(atoms))
        report = dict(staged.evaluator.foundation_pipeline_report)
    finally:
        staged.evaluator = None
        del staged

    assert energy == pytest.approx(whole_module_energy, rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(forces, whole_module_forces, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(stress, whole_module_stress, rtol=1e-4, atol=1e-5)
    assert int(report["stage_launch_count"]) == 9
    assert report["ready"] == "true"


def test_grid_mapping_equal_to_shared_count_is_cpu_evaluation_identity(
    split_grid_cpu_evaluations,
):
    """An equal-count mapping is the shared grid, not a resampled one.

    The compact-radial parser stores only the per-interaction point counts
    and spacings; a mapping whose entries equal the shared count produces
    identical grid parameters, so both models evaluate the same tables. The
    energy is bit-identical; forces and stress are pinned to the reference
    routing's accumulation order, whose last-ulp scatter differs between
    otherwise identical graphs.
    """
    shared = split_grid_cpu_evaluations["shared"]
    equal = split_grid_cpu_evaluations["equal_mapping"]
    assert equal[0] == shared[0]
    np.testing.assert_allclose(equal[1], shared[1], rtol=1e-12, atol=1e-30)
    np.testing.assert_allclose(equal[2], shared[2], rtol=1e-12, atol=1e-30)


def test_r1_grid_override_changes_cpu_evaluation(split_grid_cpu_evaluations):
    shared = split_grid_cpu_evaluations["shared"]
    split = split_grid_cpu_evaluations["split"]
    # Resampling the R0 and R1 tables onto their own node counts must change
    # the spline approximation, so identical results would mean the mapping
    # was silently ignored during evaluation.
    assert split[0] != shared[0]
    assert abs(split[0] - shared[0]) > 1e-25
    assert not np.array_equal(split[1], shared[1])
    assert not np.array_equal(split[2], shared[2])


def test_r1_codegen_uses_interaction_specific_spline_interval_count(compact_model):
    from symmetrix.foundation_pipeline_shape import foundation_r1_model_identity

    model = copy.deepcopy(compact_model)
    model["compact_radial"]["num_spline_points_by_interaction"] = {"1": 32}
    source = _cpp_stage_body(model, "r1_reverse", "upstream_full")

    baseline_identity = foundation_r1_model_identity(compact_model)
    split_identity = foundation_r1_model_identity(model)
    assert split_identity["compact_grid"] == {"num_spline_points": 32}
    assert baseline_identity != split_identity
    assert "constexpr int pipeline_r1_spline_intervals = 31;" in source
    assert "constexpr int pipeline_r1_spline_intervals = 15;" not in source


def test_density_spline_fp32_horner_differs_from_fp64_and_keeps_packed_knot():
    radius = np.float64(1.23456789)
    h = np.float64(1.0)
    x0 = np.float64(0.0)
    interval = int(np.floor((radius - x0) / h))
    packed_radius = np.float32(radius)
    local = radius - x0 - h * interval
    packed = np.float32(local)
    c = np.asarray([0.1, 0.3, -0.7, 1.1], dtype=np.float64)
    fp64 = c[0] + local * (c[1] + local * (c[2] + local * c[3]))
    c32 = c.astype(np.float32)
    fp32 = np.float32(c32[0] + packed * (c32[1] + packed * (c32[2] + packed * c32[3])))
    assert interval == 1
    assert int(np.floor((packed_radius - x0) / h)) == interval
    assert packed == np.float32(local)
    assert fp32 != np.float32(fp64)


def test_r1_solid_gradient_table_math_matches_dense_staged_gradients():
    """The sparse D-table contraction equals the dense tangential gradients.

    Regression guard for the axis mapping and the render-time normalization
    folding: per-lm tangential projection commutes with the contraction by
    linearity, so the deferred projection of the sparse contraction must
    reproduce the baseline staged-gradient force to float64 noise.
    """

    from symmetrix.foundation_pipeline_shape import (
        _GRAD_TERMS,
        _MACE_HARMONIC_NORMALIZATION,
        _SH_NORM,
    )

    import numpy as np

    def solid(x, y, z):
        xx, yy, zz = x * x, y * y, z * z
        r2 = xx + yy + zz
        f5 = 5 * zz - r2
        return np.array(
            [
                1,
                y,
                z,
                x,
                x * y,
                y * z,
                3 * zz - r2,
                x * z,
                xx - yy,
                y * (3 * xx - yy),
                x * y * z,
                y * f5,
                z * (5 * zz - 3 * r2),
                x * f5,
                z * (xx - yy),
                x * (xx - 3 * yy),
            ]
        )

    rng = np.random.default_rng(11)
    component_of_axis = (2, 0, 1)
    for _ in range(64):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        ux, uy, uz = d
        rinv = 1 / rng.uniform(0.5, 6.0)
        angular = rng.normal(size=16)
        a_rad = rng.normal()
        s = solid(uz, ux, uy)
        tdx = np.zeros(16)
        tdy = np.zeros(16)
        tdz = np.zeros(16)
        for lm, axis, mp, c in _GRAD_TERMS:
            (tdx, tdy, tdz)[axis][lm] += c * s[mp]
        scale = _MACE_HARMONIC_NORMALIZATION * rinv
        dense = np.zeros(3)
        for cc, (td, u) in enumerate(((tdy, ux), (tdz, uy), (tdx, uz))):
            for lm in range(16):
                rs = tdx[lm] * uz + tdy[lm] * ux + tdz[lm] * uy
                dense[cc] += angular[lm] * scale * _SH_NORM[lm] * (td[lm] - u * rs)
        sparse = np.zeros(3)
        for lm, axis, mp, c in _GRAD_TERMS:
            sparse[component_of_axis[axis]] += (
                scale * _SH_NORM[lm] * c * s[mp] * angular[lm]
            )
        u = np.array([ux, uy, uz])
        ug = u @ sparse
        dense_force = -(a_rad * u + dense)
        sparse_force = -(a_rad * u + sparse - u * ug)
        assert np.allclose(dense_force, sparse_force, rtol=1e-12, atol=1e-14)


def test_artifact_identity_symbol_distinguishes_artifacts(compact_model):
    first = render_foundation_pipeline_stage(
        compact_model,
        "readout",
        variant=DEFAULT_STAGE_VARIANTS["readout"],
        artifact_id="readout:baseline",
    )
    second = render_foundation_pipeline_stage(
        compact_model,
        "readout",
        variant=DEFAULT_STAGE_VARIANTS["readout"],
        artifact_id="readout:candidate",
    )
    assert _symbol_literal(first, "symmetrix_operator_artifact_id_v1") == (
        "readout:baseline"
    )
    assert _symbol_literal(second, "symmetrix_operator_artifact_id_v1") == (
        "readout:candidate"
    )
    assert first != second


def test_r1_launch_descriptor_carries_edge_tile_and_entry_points(compact_model):
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        for field in LAUNCH_FIELDS:
            assert hasattr(spec.launch, field), f"{name}.launch is missing {field}"
    for name in ("r1_forward", "r1_reverse"):
        assert get_stage_spec(name).launch.edge_tile == 64
    source = render_foundation_pipeline_stage(
        compact_model,
        "r1_forward",
        variant=DEFAULT_STAGE_VARIANTS["r1_forward"],
        artifact_id="r1_forward:descriptor",
    )
    for entry_point in get_stage_spec("r1_forward").entry_points:
        assert entry_point in source


_STAGE_CACHE_COMPILER = {
    "kind": "nvrtc",
    "version": [13, 3],
    "library": "libnvrtc.so.13",
}
_STAGE_CACHE_CPU = {"compute_capability": 120, "architecture": "sm_120"}


def _copied_stage_source(tmp_path):
    source = Path(symmetrix.__file__).parent
    target = tmp_path / "symmetrix" / "source" / "symmetrix"
    shutil.copytree(
        source, target, ignore=shutil.ignore_patterns("__pycache__", "*.so")
    )
    return tmp_path


def _stage_cache_key(registry, source):
    return jit.jit_cache_key(
        source,
        abi=registry.STAGE_ABI,
        build=registry.STAGE_BUILD,
        compiler=_STAGE_CACHE_COMPILER,
        cpu=_STAGE_CACHE_CPU,
    )


def test_generator_comment_preserves_rendered_cache_identity(compact_model, tmp_path):
    root = _copied_stage_source(tmp_path)
    codegen = (
        root / "symmetrix" / "source" / "symmetrix" / "foundation_pipeline_stages.py"
    )
    codegen.write_text(codegen.read_text() + "\n# Provenance-only comment.\n")
    registry = load_foundation_stage_registry(root)
    kwargs = dict(variant="baseline", artifact_id="readout:baseline")
    expected = render_foundation_pipeline_stage(compact_model, "readout", **kwargs)
    actual = registry.render_foundation_pipeline_stage(
        compact_model, "readout", **kwargs
    )
    assert actual == expected
    assert registry.generator_closure_sha256() != generator_closure_sha256()
    assert _stage_cache_key(registry, actual) == _stage_cache_key(
        load_foundation_stage_registry(), expected
    )


def test_explicit_source_root_does_not_mutate_sys_path(tmp_path):
    before = list(sys.path)
    registry = load_foundation_stage_registry(_copied_stage_source(tmp_path))
    assert Path(registry.__file__).is_relative_to(tmp_path)
    assert sys.path == before


def test_source_loader_hashes_resolved_declared_files(tmp_path):
    root = _copied_stage_source(tmp_path)
    header = root / "symmetrix" / "source" / "symmetrix" / "foundation_pipeline_abi.h"
    original = header.read_text()
    baseline = load_foundation_stage_registry(root).generator_closure_sha256()
    header.write_text(original + "\n// Declared dependency change.\n")
    changed = load_foundation_stage_registry(root).generator_closure_sha256()
    assert changed != baseline
    header.write_text(original)
    restored = load_foundation_stage_registry(root).generator_closure_sha256()
    assert restored == baseline


def test_generator_closure_declares_renderer_imports_and_abi_reads():
    stages_source = (SOURCE_ROOT / "foundation_pipeline_stages.py").read_text()
    abi_reads = set(re.findall(r'with_name\("([^"]+)"\)\.read_text', stages_source))
    assert "foundation_pipeline_abi.h" in abi_reads
    repo_root = Path(__file__).resolve().parents[2]
    for name in STAGE_ORDER:
        spec = get_stage_spec(name)
        closure = set(spec.generator_closure)
        # The renderer identity names the native translation unit that
        # emits the stage body; its bytes ride the native source digest.
        assert spec.renderer.startswith("cpp:libsymmetrix/source/jit_stage_render_")
        translation_unit = Path(spec.renderer.split(":", 1)[1].split("#", 1)[0])
        assert (
            repo_root / translation_unit
        ).is_file(), (
            f"{name} renderer names a missing translation unit: {translation_unit}"
        )
        for dependency in abi_reads:
            assert (
                dependency in closure
            ), f"{name} closure omits the renderer file read {dependency}"
        for relative in closure:
            path = SOURCE_ROOT / relative
            if path.suffix != ".py":
                continue
            tree = ast.parse(path.read_text())
            imported = set()
            for node in tree.body:
                if not isinstance(node, ast.ImportFrom) or not node.level:
                    continue
                if node.module:
                    imported.add(node.module.split(".", 1)[0])
                else:
                    imported.update(alias.name for alias in node.names)
            for module in imported:
                assert (
                    f"{module}.py" in closure
                ), f"{name} closure omits imported module {module}"


def test_registry_stage_identity_is_stage_and_variant(compact_model):
    registry = load_foundation_stage_registry()
    sources = {}
    for stage in ("readout", "m0_forward"):
        variant = DEFAULT_STAGE_VARIANTS[stage]
        artifact_id = f"{stage}:{variant}"
        source = registry.render_foundation_pipeline_stage(
            compact_model, stage, variant=variant, artifact_id=artifact_id
        )
        assert (
            _symbol_literal(source, "symmetrix_operator_artifact_id_v1") == artifact_id
        )
        descriptor = _stage_descriptor(source)
        assert descriptor["stage"] == stage
        assert descriptor["variant"] == variant
        for field in LAUNCH_FIELDS:
            assert descriptor["launch"][field] == getattr(STAGES[stage].launch, field)
        sources[stage] = source

    readout = sources["readout"]
    m_stage = sources["m0_forward"]
    assert _symbol_literal(
        readout, "symmetrix_operator_artifact_id_v1"
    ) != _symbol_literal(m_stage, "symmetrix_operator_artifact_id_v1")
    assert "readout_node_channel" in readout
    assert "m_node_channel" not in readout
    assert "m_node_channel" in _stage_topology(m_stage)["kind"]


def test_unrelated_runtime_model_table_does_not_change_readout_identity(compact_model):
    registry = load_foundation_stage_registry()
    kwargs = dict(variant="baseline", artifact_id="readout:baseline")
    baseline = registry.render_foundation_pipeline_stage(
        compact_model, "readout", **kwargs
    )
    candidate_model = copy.deepcopy(compact_model)
    candidate_model["M1_weights"] = {"runtime": "table"}
    candidate_model["readout_m1"] = [[0.0] * CHANNELS]
    candidate = registry.render_foundation_pipeline_stage(
        candidate_model, "readout", **kwargs
    )
    assert candidate == baseline
    assert _stage_cache_key(registry, candidate) == _stage_cache_key(registry, baseline)


@pytest.mark.cuda
@pytest.mark.device_compile
def test_stage_artifact_preparation_persists_provenance(compact_model, tmp_path):
    evaluator = SimpleNamespace(
        device_cuda_environment={
            "available": True,
            "backend": "cuda",
            "execution_space": "Cuda",
            "major": 12,
            "minor": 0,
            "compute_capability": "12.0",
            "compute_capability_code": 120,
            "runtime_version": 13030,
            "device_memory": 1,
        }
    )
    result = prepare_foundation_stage_artifact(
        evaluator,
        compact_model,
        "readout",
        variant="baseline",
        cache_root=tmp_path / "cache",
    )
    assert set(result) == {
        "stage",
        "variant",
        "artifact_id",
        "stage_fingerprint",
        "path",
        "cache_key",
        "cubin_sha256",
        "generator_closure_sha256",
        "native_source_content_sha256",
        "source_origin",
        "source_sha256",
        "layout",
        "target",
        "model_sha256",
        "model_file_sha256",
        "access",
        "access_sha256",
        "launch",
    }
    assert result["stage"] == "readout"
    assert result["variant"] == "baseline"
    assert result["artifact_id"] == "readout:baseline"
    assert len(result["stage_fingerprint"]) == 64
    artifact = Path(result["path"])
    assert artifact.is_file()
    assert result["cubin_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert result["source_origin"] == "renderer"
    assert (
        result["source_sha256"]
        == hashlib.sha256((artifact.parent / "module.cu").read_bytes()).hexdigest()
    )
    assert result["layout"] == CANONICAL_LAYOUT
    assert result["target"] == "sm_120"
    for field in LAUNCH_FIELDS:
        assert result["launch"][field] == getattr(STAGES["readout"].launch, field)
    assert result["generator_closure_sha256"] == generator_closure_sha256()

    manifest = jit.validate_jit_manifest(
        artifact.parent, expected_key=result["cache_key"]
    )
    # The target JIT schema publishes exactly the twelve cache-identity
    # fields and carries no provenance block; stage provenance rides in the
    # key inputs (source identity plus the stage-local build request) and in
    # the record returned above.
    assert set(manifest) == jit._MANIFEST_FIELDS
    assert "provenance" not in manifest
    assert "provenance" not in jit._MANIFEST_FIELDS
    assert set(manifest["key_inputs"]) == jit._KEY_INPUT_FIELDS
    assert "provenance" not in manifest["key_inputs"]
    assert "provenance" not in jit._KEY_INPUT_FIELDS
    assert (
        manifest["key_inputs"]["source_content_sha256"]
        == result["native_source_content_sha256"]
    )
    request = manifest["key_inputs"]["build"]["request"]["request"]
    assert request["stage"] == "readout"
    assert request["variant"] == "baseline"
    assert request["layout"] == CANONICAL_LAYOUT
    # Readout renders from no model data, so its canonical stage model
    # identity is the empty payload.
    assert request["model"] == hashlib.sha256(b"{}").hexdigest()


def test_stage_artifact_rejects_a_device_target_mismatch(compact_model, tmp_path):
    """A requested CUDA target must match the device compute capability.

    The staged target follows the loaded device, so a request naming another
    architecture is refused before any compile instead of building a
    mismatched artifact.
    """

    evaluator = SimpleNamespace(
        device_cuda_environment={
            "available": True,
            "compute_capability": "9.0",
            "compute_capability_code": 90,
        }
    )
    cache_root = tmp_path / "cache"
    with pytest.raises(ValueError, match="does not match the device"):
        prepare_foundation_stage_artifact(
            evaluator,
            compact_model,
            "readout",
            variant="baseline",
            cache_root=cache_root,
        )
    assert not cache_root.exists()


def _stage_evaluator():
    return SimpleNamespace(
        device_cuda_environment={
            "available": True,
            "backend": "cuda",
            "execution_space": "Cuda",
            "major": 12,
            "minor": 0,
            "compute_capability": "12.0",
            "compute_capability_code": 120,
            "runtime_version": 13030,
            "device_memory": 1,
        }
    )


def _refresh_fingerprints(payload):
    """Recompute stage and payload fingerprints over the mutated payload."""
    for stage in payload["stages"].values():
        stage.pop("fingerprint", None)
        stage["fingerprint"] = _fingerprint(stage)
    payload.pop("fingerprint", None)
    payload["fingerprint"] = _fingerprint(payload)


def _mutate_runtime_tables(model):
    """Change only values that production kernels read from packet tables."""
    payload = model["foundation_pipeline"]
    for stage in payload["stages"].values():
        stage["weights"] = [
            [[value * 1.5 for value in channel] for channel in basis]
            for basis in stage["weights"]
        ]
    _refresh_fingerprints(payload)
    monomials, weights = _expanded_m0(payload["stages"]["M0"])
    model["M0_monomials"] = monomials
    model["M0_weights"] = weights
    monomials, weights = _expanded_m1(payload["stages"]["M1"])
    model["M1_monomials"] = monomials
    model["M1_weights"] = weights
    model["readout_2_weights_1"] = [[0.5] * CHANNELS]
    return model


def test_registry_reload_reflects_changed_declared_generator(compact_model, tmp_path):
    root = _copied_stage_source(tmp_path)
    package = root / "symmetrix" / "source" / "symmetrix"
    codegen = package / "foundation_pipeline_stages.py"
    baseline = load_foundation_stage_registry(root)
    kwargs = dict(variant="baseline", artifact_id="m0_forward:baseline")
    original = baseline.render_foundation_pipeline_stage(
        compact_model, "m0_forward", **kwargs
    )
    installed = render_foundation_pipeline_stage(compact_model, "m0_forward", **kwargs)
    assert "symmetrix_operator_scalar_kind_v1 = 1;" in original
    assert "symmetrix_operator_scalar_kind_v1 = 1;" in installed

    needle = '"float32": (1, 4),'
    text = codegen.read_text()
    assert needle in text
    patched = '"float32": (2, 8),'
    codegen.write_text(text.replace(needle, patched, 1))

    reloaded = load_foundation_stage_registry(root)
    assert Path(reloaded.__file__).is_relative_to(tmp_path)
    assert (
        "symmetrix_operator_scalar_kind_v1 = 2;"
        in reloaded.render_foundation_pipeline_stage(
            compact_model, "m0_forward", **kwargs
        )
    )
    assert reloaded.generator_closure_sha256() != baseline.generator_closure_sha256()


def test_r1_model_identity_uses_selected_source_generator(compact_model, tmp_path):
    root = _copied_stage_source(tmp_path)
    package = root / "symmetrix" / "source" / "symmetrix"
    codegen = package / "foundation_pipeline_shape.py"
    source = codegen.read_text()
    needle = """            if isinstance(contracts.get("R1"), Mapping):
                return contracts["R1"]"""
    replacement = """            if isinstance(contracts.get("R1"), Mapping):
                contract = contracts["R1"]
                return {
                    **contract,
                    "paths": [
                        {**path, "path_shape": 999} for path in contract["paths"]
                    ],
                }"""
    assert source.count(needle) == 1
    codegen.write_text(source.replace(needle, replacement))
    registry = load_foundation_stage_registry(root)

    identity = _stage_model_identity(
        compact_model, registry.get_stage_spec("r1_forward"), registry=registry
    )

    assert identity["contract"]["paths"][0]["path_shape"] == 999


def test_stage_artifact_launch_identity_uses_selected_source_registry(
    compact_model, tmp_path, monkeypatch
):
    root = _copied_stage_source(tmp_path)
    package = root / "symmetrix" / "source" / "symmetrix"
    stages_path = package / "foundation_pipeline_stages.py"
    source = stages_path.read_text()
    needle = 'launch["max_receiver_split"] = 4'
    assert source.count(needle) == 1
    stages_path.write_text(source.replace(needle, 'launch["max_receiver_split"] = 2'))
    registry = load_foundation_stage_registry(root)
    captured = {}

    def fake_prepare_nvrtc_jit_artifact(source, **kwargs):
        artifact = tmp_path / "candidate.cubin"
        artifact.write_bytes(b"candidate")
        captured["source"] = source
        captured.update(kwargs)
        return SimpleNamespace(
            available=True,
            artifact_path=str(artifact),
            reason=None,
            cache_key="candidate-cache-key",
        )

    monkeypatch.setattr(
        jit, "prepare_nvrtc_jit_artifact", fake_prepare_nvrtc_jit_artifact
    )
    result = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        compact_model,
        "r1_reverse",
        variant="packed_edge",
        registry=registry,
    )

    descriptor = _stage_descriptor(captured["source"])
    assert result["launch"]["max_receiver_split"] == 2
    assert descriptor["launch"] == result["launch"]
    assert captured["build"]["request"]["launch"] == descriptor["launch"]


@pytest.mark.cuda
@pytest.mark.device_compile
@pytest.mark.parametrize("stage", ["r0_forward", "r1_forward"])
def test_runtime_model_tables_do_not_change_r0_r1_artifact_identity(
    stage, compact_model, tmp_path
):
    baseline = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        compact_model,
        stage,
        variant="baseline",
        cache_root=tmp_path / "baseline",
    )
    candidate = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        _mutate_runtime_tables(copy.deepcopy(compact_model)),
        stage,
        variant="baseline",
        cache_root=tmp_path / "candidate",
    )
    assert candidate["cache_key"] == baseline["cache_key"]
    assert candidate["cubin_sha256"] == baseline["cubin_sha256"]
    assert candidate["stage_fingerprint"] == baseline["stage_fingerprint"]


@pytest.mark.cuda
@pytest.mark.device_compile
def test_m_artifact_identity_ignores_runtime_weights_and_tracks_coefficients(
    compact_model, tmp_path
):
    baseline = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        compact_model,
        "m0_forward",
        variant="baseline",
        cache_root=tmp_path / "baseline",
    )
    runtime_only = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        _mutate_runtime_tables(copy.deepcopy(compact_model)),
        "m0_forward",
        variant="baseline",
        cache_root=tmp_path / "runtime",
    )
    assert runtime_only["cache_key"] == baseline["cache_key"]
    assert runtime_only["cubin_sha256"] == baseline["cubin_sha256"]
    assert runtime_only["stage_fingerprint"] == baseline["stage_fingerprint"]

    sourced = copy.deepcopy(compact_model)
    payload = sourced["foundation_pipeline"]
    stage = payload["stages"]["M0"]
    stage["coefficients"] = [coefficient * 2.0 for coefficient in stage["coefficients"]]
    _refresh_fingerprints(payload)
    monomials, weights = _expanded_m0(stage)
    sourced["M0_monomials"] = monomials
    sourced["M0_weights"] = weights
    changed = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        sourced,
        "m0_forward",
        variant="baseline",
        cache_root=tmp_path / "sourced",
    )
    assert changed["cache_key"] != baseline["cache_key"]
    assert changed["stage_fingerprint"] != baseline["stage_fingerprint"]


@pytest.mark.cuda
@pytest.mark.device_compile
def test_r1_artifact_identity_tracks_contract_coefficients(compact_model, tmp_path):
    baseline = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        compact_model,
        "r1_forward",
        variant="baseline",
        cache_root=tmp_path / "baseline",
    )
    sourced = copy.deepcopy(compact_model)
    terms = sourced["execution_contracts"]["R1"]["sparse_coupling"]["terms"]
    terms[0]["coefficient"] = float(terms[0]["coefficient"]) + 1.0
    changed = prepare_foundation_stage_artifact(
        _stage_evaluator(),
        sourced,
        "r1_forward",
        variant="baseline",
        cache_root=tmp_path / "sourced",
    )
    assert changed["cache_key"] != baseline["cache_key"]
    assert changed["stage_fingerprint"] != baseline["stage_fingerprint"]


# ---------------------------------------------------------------------------
# Task 6: readout warp_double variant
# ---------------------------------------------------------------------------


def test_readout_declares_all_variants_and_keeps_others_default():
    assert get_stage_spec("readout").variants == (
        "baseline",
        "warp_double",
        "warp_float",
    )
    for name in STAGE_ORDER:
        if name not in (
            "readout",
            "r1_forward",
            "r1_reverse",
            "m0_reverse",
            "m1_reverse",
        ) and name not in ("r0_forward", "r0_reverse"):
            assert get_stage_spec(name).variants == ("baseline",)
    assert get_stage_spec("m0_reverse").variants == (
        "baseline",
        "warp_reduce",
        "fp32_accum",
        "warp_reduce_fp32",
    )
    assert get_stage_spec("m1_reverse").variants == (
        "baseline",
        "warp_reduce",
        "fp32_accum",
        "warp_reduce_fp32",
    )
    # r1_reverse declares the experimental key-hoisted candidates; its
    # packed_edge is the promoted production default; upstream_full remains
    # explicitly selectable for comparison and compatibility coverage.
    assert get_stage_spec("r1_reverse").variants == (
        "baseline",
        "sparse_hoist",
        "sparse_hoist_v4",
        "upstream_full",
        "packed_edge",
        "warp_rows",
        "block_rows",
        "adaptive_rows",
        "autotune_rows",
        "upstream_v03",
        "eb_tiled",
        "deterministic",
    )


def test_readout_baseline_render_is_free_of_candidate_schedule():
    baseline = _cpp_stage_body({}, "readout", "baseline")
    assert "pipeline_warp_sum" not in baseline
    assert "part[17][4]" not in baseline
    # The baseline sequential-halving reduction barriers more than twice.
    assert baseline.count("__syncthreads()") > 2


def test_readout_warp_double_render_uses_measured_schedule():
    candidate = _cpp_stage_body({}, "readout", "warp_double")
    assert "pipeline_warp_sum" in candidate
    # Exactly two barriers: one ordering the 17 warp reductions, one ordering
    # the activation writes.
    assert candidate.count("__syncthreads()") == 2
    assert "__shfl_xor_sync" in candidate
    assert "__shared__ double part[17][4]" in candidate
    # RMW energy accumulation and complete adjoint writes are preserved.
    assert (
        "packet.node_energies[node] += energy + packet.atomic_energies[species]"
        in candidate
    )
    assert "packet.m1_adj[" in candidate and "packet.m0_scalar_adj[" in candidate
    # Shared addressing helper is not contaminated: it is only emitted for the
    # m* stages and must not gain the candidate helper.
    assert "pipeline_warp_sum" not in symmetrix._render_pipeline_addressing(
        "sm_120", None
    )


def test_readout_variant_dispatch_rejects_unknown_names(compact_model):
    with pytest.raises(ValueError, match="variant"):
        _cpp_stage_body({}, "readout", "sequential_float")
    with pytest.raises(ValueError, match="variant"):
        render_foundation_pipeline_stage(
            compact_model,
            "readout",
            variant="sequential_float",
            artifact_id="proof:x",
        )


def test_warp_double_stage_source_differs_only_in_body_schedule(compact_model):
    baseline = render_foundation_pipeline_stage(
        compact_model, "readout", variant="baseline", artifact_id="proof:a"
    )
    candidate = render_foundation_pipeline_stage(
        compact_model, "readout", variant="warp_double", artifact_id="proof:b"
    )
    assert baseline != candidate
    assert candidate.count("__syncthreads()") == 2
    assert "pipeline_warp_sum" in candidate
    assert "pipeline_warp_sum" not in baseline


def test_comparison_resolver_declares_measured_cross_variant_pair_only():
    spec = get_stage_spec("readout")
    # Same-variant policies are untouched and bitwise for every variant.
    for variant in ("baseline", "warp_double", "warp_float"):
        assert get_stage_comparison(
            "readout", reference_variant=variant, candidate_variant=variant
        ) == dict(spec.comparison)
    expected = {
        "m1_adj": "tolerance",
        "m0_scalar_adj": "tolerance",
        "node_energies": "tolerance",
    }
    for candidate in ("warp_double", "warp_float"):
        assert (
            get_stage_comparison(
                "readout", reference_variant="baseline", candidate_variant=candidate
            )
            == expected
        )
    # The reverse direction is rejected explicitly: baseline is the reference
    # of record.
    for candidate in ("warp_double", "warp_float"):
        with pytest.raises(ValueError, match="cross-variant"):
            get_stage_comparison(
                "readout", reference_variant=candidate, candidate_variant="baseline"
            )
    with pytest.raises(ValueError):
        get_stage_comparison(
            "readout", reference_variant="baseline", candidate_variant="m1_sequential"
        )


def test_promoted_default_variants_are_pinned():
    """Task 1, 2, and 4 promotions are explicit production defaults."""
    assert DEFAULT_STAGE_VARIANTS["readout"] == "warp_float"
    for stage in STAGE_ORDER:
        if stage not in ("readout", "m0_reverse", "m1_reverse", "r1_reverse"):
            assert DEFAULT_STAGE_VARIANTS[stage] == "baseline"
    assert get_stage_spec("readout").variants == (
        "baseline",
        "warp_double",
        "warp_float",
    )


def test_hip_no_native_fp32_atomics_render_isolation(compact_model):
    """Non-atomic FP32 force paths emit only on HIP targets lacking hardware FP32 atomics."""
    r0_906 = _cpp_stage_body(compact_model, "r0_reverse", "baseline", target="gfx906")
    r0_928 = _cpp_stage_body(compact_model, "r0_reverse", "baseline", target="gfx928")
    r0_936 = _cpp_stage_body(compact_model, "r0_reverse", "baseline", target="gfx936")
    r0_120 = _cpp_stage_body(compact_model, "r0_reverse", "baseline", target="sm_120")
    assert "#define SYMMETRIX_HIP_NO_NATIVE_FP32_ATOMICS 1" in r0_906
    assert "__launch_bounds__(pipeline_r0_reverse_threads, 4)" in r0_906
    for other in (r0_928, r0_936, r0_120):
        assert "#define SYMMETRIX_HIP_NO_NATIVE_FP32_ATOMICS 1" not in other
    assert r0_928 == r0_936

    r1_906 = _cpp_stage_body(
        compact_model, "r1_reverse", "packed_edge", target="gfx906", edge_tile=64
    )
    r1_928 = _cpp_stage_body(
        compact_model, "r1_reverse", "packed_edge", target="gfx928", edge_tile=64
    )
    r1_936 = _cpp_stage_body(
        compact_model, "r1_reverse", "packed_edge", target="gfx936", edge_tile=64
    )
    r1_120 = _cpp_stage_body(
        compact_model, "r1_reverse", "packed_edge", target="sm_120", edge_tile=64
    )
    assert "tile_force" in r1_906
    assert "pipeline_r1_edge_tile > 56 ? 56 : pipeline_r1_edge_tile;" in r1_906
    assert "r1_cas_pending" in r1_906
    assert "__hip_atomic_load" in r1_906
    for other in (r1_928, r1_936):
        assert "tile_force" not in other
        assert "r1_cas_pending" not in other
        assert "pipeline_r1_edge_tile > 64 ? 64 : pipeline_r1_edge_tile;" in other
    assert "__builtin_amdgcn" not in r1_120
    assert "SYMMETRIX_R1_PACKED_BP8" not in r1_120
    assert "tile_force" not in r1_120
    assert "r1_cas_pending" not in r1_120


def test_r1_bp8_prefetch_isolated_to_packed_reverse(compact_model, monkeypatch):
    def render(target, model=compact_model, stage="r1_reverse", variant="packed_edge"):
        return _cpp_stage_body(model, stage, variant, target=target, edge_tile=64)

    monkeypatch.setenv("SYMMETRIX_R1_PACKED_BP8", "1")
    source = render("gfx928")
    assert "#define SYMMETRIX_R1_PACKED_BP8 1" in source
    assert "PackedEdge pending = prefetch_edge(0);" in source
    assert "if (slot + 1 < tile_count) pending = prefetch_edge(slot + 1);" in source
    assert "pipeline_r1_cubic_static(current.address, current.bits[0]" in source
    for other in (
        render("gfx906"),
        render("gfx936"),
        render("sm_120"),
        render("gfx928", model=_compact_model(channels=64)),
        render("gfx928", stage="r1_forward", variant="baseline"),
        render("gfx928", variant="baseline"),
    ):
        assert "prefetch_edge(" not in other

    monkeypatch.setenv("SYMMETRIX_R1_PACKED_BP8", "0")
    unpacked = render("gfx928")
    assert "prefetch_edge(" not in unpacked
    assert "#define SYMMETRIX_R1_PACKED_BP8 1" not in unpacked
    assert "pipeline_r1_cubic_static(packet, staged_pair[slot]" in unpacked


def test_readout_soft_fp64_is_isolated_to_gfx928(compact_model):
    def render(target):
        return _cpp_stage_body(compact_model, "readout", "warp_float", target=target)

    software = render("gfx928")
    assert "float delta_energy = 0.0f;" in software
    assert "node_weight_f * scalar_adjoint" in software
    for target in ("gfx906", "gfx936", "sm_120"):
        native = render(target)
        assert "delta_energy" not in native
        assert "double energy = packet.atomic_energies[species];" in native
        assert "static_cast<float>(node_weight*scalar_adjoint)" in native
