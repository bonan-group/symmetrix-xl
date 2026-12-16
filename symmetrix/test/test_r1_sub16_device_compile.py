"""Compile-only device gate for the R1 sub-16 deferred and V03 variants.

The sub-16 review reported a "constexpr-array nvcc issue" for the deferred
(upstream_full / packed_edge) and V03 (upstream_v03) R1 device variants at
edge-harmonic counts below the qualified 16.  Standalone nvcc evidence at
commit 44bdcf01 shows the failure mode on both counts: without the packet
header the sources miss ``SymmetrixFoundationPipelineArgsV1``, and with it
nvcc 13.3 still rejects the device-code references to the anonymous-
namespace ``constexpr`` phi tables with "identifier ... is undefined in
device code" — a host/device-split front-end diagnostic that pure NVRTC
(device-only compilation) does not share.

This module closes the gate through the production path instead: every cell
compiles through :func:`prepare_foundation_pipeline_module`, the calculator
entry for staged device bundles, at ``target="sm_120"`` with NVRTC and the
registry's compile-on-miss scheduler.  No kernel is launched and no
numerical result is compared; the bundle load step (device execution) is
recorded, not performed.

Cells: r1_forward/r1_reverse for (edge_harmonics, source_harmonics) in
{(1,1), (9,4), (9,9)} — edge l_max 0/2 and source l_max 0/1/2 — for the
deferred and V03 variants, with sparse_hoist_v4 as the known-good control
and the aligned (16, 4) qualified shape as the per-variant control.
``upstream_full`` has no forward variant in the registry (the forward stage
admits only baseline / packed_edge / upstream_v03), so its forward cell is
asserted as the registry default rather than a compile.
"""

import sys
import time
from hashlib import sha256
from pathlib import Path

import pytest

from symmetrix.foundation_pipeline_artifact import prepare_foundation_pipeline_module
from symmetrix.jit import jit_nvrtc_information

TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

# (edge_harmonics, source_harmonics) shapes as (edge_l_max, source_l_max):
# E = (edge_l_max + 1)**2, S = (source_l_max + 1)**2.
SHAPES = ((0, 0), (2, 1), (2, 2), (3, 1))

# (name, profile, stage_variants, gated stages).  The bundle's non-R1
# stages ride the production defaults; each arm overrides only the stages
# it gates.
ARMS = (
    (
        "sparse_hoist_v4",
        "generic_abi3",
        {"r1_reverse": "sparse_hoist_v4"},
        ("r1_reverse",),
    ),
    (
        "upstream_full",
        "generic_abi3",
        {"r1_reverse": "upstream_full"},
        ("r1_reverse",),
    ),
    (
        "packed_edge",
        "generic_abi3",
        {"r1_forward": "packed_edge", "r1_reverse": "packed_edge"},
        ("r1_forward", "r1_reverse"),
    ),
    (
        "upstream_v03",
        "v3_segmented_fp32",
        {"r1_forward": "upstream_v03", "r1_reverse": "upstream_v03"},
        ("r1_forward", "r1_reverse"),
    ),
)


def _cell_model(edge_l_max, source_l_max):
    """The bundle-qualified compact fixture rebuilt at the declared shells.

    Same recipe as test_foundation_pipeline_cuda.pipeline_model_path: the
    synthetic R1 model from the declared contract, the coupled M0/M1
    payload, and the two-layer compact networks that admission requires.
    """

    from compact_r1_model import foundation_r1_test_model
    from test_foundation_pipeline_stages import (
        ATOMIC_NUMBERS,
        CHANNELS,
        _coupled_payload,
        _expanded_m0,
        _expanded_m1,
    )
    from test_r1_vector_slot_staging_matrix import _r1_contract

    contract = _r1_contract(edge_l_max, source_l_max, CHANNELS)
    model = foundation_r1_test_model(contract, atomic_numbers=ATOMIC_NUMBERS)
    payload = _coupled_payload(ATOMIC_NUMBERS, channels=CHANNELS)
    model["foundation_pipeline"] = payload
    model["M0_monomials"], model["M0_weights"] = _expanded_m0(
        payload["stages"]["M0"], species_count=len(ATOMIC_NUMBERS), channels=CHANNELS
    )
    model["M1_monomials"], model["M1_weights"] = _expanded_m1(
        payload["stages"]["M1"], species_count=len(ATOMIC_NUMBERS), channels=CHANNELS
    )
    # Canonical R0 contract at this cell's shells (the r0 renderer reads
    # its radial embedding and edge shell); must run while the network
    # shapes are still two-entry (the radial embedding is read from
    # shape[-2]).  The M0 contract is deliberately absent: the staged
    # bundle reads the M0/M1 stages from the payload, and the coupled
    # payload's qualified M0 shell does not describe this cell's model.
    from symmetrix.mace_execution_contract import make_standard_r0_contract

    output_l = list(range(edge_l_max + 1))
    model["execution_contracts"]["R0"] = make_standard_r0_contract(
        channels=CHANNELS,
        radial_embedding=model["compact_radial"]["networks"]["R0"]["shape"][-2],
        edge_l_max=edge_l_max,
        source_irreps=f"{CHANNELS}x0e",
        edge_irreps=" + ".join(f"1x{l}e" for l in output_l),
        output_irreps=" + ".join(f"{CHANNELS}x{l}e" for l in output_l),
        output_l=output_l,
        edge_l=output_l,
        source_l=[0] * len(output_l),
        instructions=[
            {"connection_mode": "uvu", "has_weight": True, "path_shape": [CHANNELS, 1]}
            for _ in output_l
        ],
    )
    model.update(
        num_interactions=2,
        single_layer_readout=False,
        first_interaction_residual=False,
        readout_2_hidden_size=16,
    )
    for network in model["compact_radial"]["networks"].values():
        input_width, output_width = network["shape"]
        network["shape"] = [input_width, 64, output_width]
        network["weights"] = [
            [
                0.01 * (1 + (input_index + hidden) % 3)
                if hidden == input_index % 64
                else 0.0
                for input_index in range(input_width)
                for hidden in range(64)
            ],
            [
                0.02 * (1 + (hidden + output) % 5) if hidden == output % 64 else 0.0
                for hidden in range(64)
                for output in range(output_width)
            ],
        ]
    return model


class _CompileOnlyEvaluator:
    """Records the resolved bundle instead of loading it on a device.

    The bundle load is the device-execution step this slice deliberately
    does not claim; compilation itself already ran inside the production
    scheduler before this hook is reached.
    """

    device_cuda_environment = {
        "available": True,
        "compute_capability": "sm_120",
        "compute_capability_code": 120,
    }

    def __init__(self):
        self.loaded = []

    def _load_foundation_pipeline_bundle(self, records):
        self.loaded.append([dict(record) for record in records])


def test_compile_only_evaluator_is_declared_at_the_stage_precision():
    """The prepare engine reads a live evaluator's precision back through the
    family registry -- the one declaration of evaluator classes -- and the
    staged foundation bundle is FP32 by construction, so this module's
    test-local evaluator is declared there at that width."""

    from symmetrix.pipeline_artifacts import evaluator_precision

    assert evaluator_precision(_CompileOnlyEvaluator()) == "float32"


@pytest.fixture(scope="module", autouse=True)
def _declared_compile_only_evaluator():
    """Declare this module's compile-only evaluator in the family registry.

    ``prepare_foundation_pipeline_module`` reads a live evaluator's precision
    back through the family registry -- the one declaration of evaluator
    classes -- so a test-local evaluator has to be declared there.  The MACE
    family owns the staged foundation bundle this module compiles, and that
    bundle is FP32 by construction.  The declaration is this module's alone:
    the process registry is restored at teardown.
    """

    from dataclasses import replace

    from symmetrix import family_registry

    declared = family_registry.declared_registry()
    entry = declared.by_key("MACE")
    variant = family_registry.EvaluatorVariant(
        kokkos=True,
        precision="float32",
        class_name="_CompileOnlyEvaluator",
    )
    registry = family_registry.FamilyRegistry(
        [
            replace(candidate, evaluators=candidate.evaluators + (variant,))
            if candidate.key == entry.key
            else candidate
            for candidate in declared.entries
        ]
    )
    with pytest.MonkeyPatch.context() as scope:
        scope.setattr(family_registry, "_DECLARED_REGISTRY", registry)
        yield


@pytest.fixture(scope="module")
def compiled_cells(tmp_path_factory):
    """Compile every cell once through the production device bundle entry."""

    information = jit_nvrtc_information()
    if not information.get("available"):
        pytest.skip(f"NVRTC is unavailable on this host: {information.get('reason')}")
    if 120 not in information.get("supported_architectures", ()):
        pytest.skip(f"NVRTC cannot target sm_120: {information}")

    cells = {}
    for edge_l_max, source_l_max in SHAPES:
        model = _cell_model(edge_l_max, source_l_max)
        # One cache per shape: the first arm of a shape compiles the shared
        # non-R1 stages, every arm's R1 sources differ and always miss.
        cache_root = tmp_path_factory.mktemp(f"r1-sub16-e{edge_l_max}-s{source_l_max}")
        for name, profile, stage_variants, _stages in ARMS:
            evaluator = _CompileOnlyEvaluator()
            started = time.perf_counter()
            result = prepare_foundation_pipeline_module(
                evaluator,
                model,
                stage_variants=stage_variants,
                profile=profile,
                target="sm_120",
                cache_root=cache_root,
            )
            elapsed = time.perf_counter() - started
            assert result["status"] == "ready", (
                f"{name} at ({(edge_l_max + 1) ** 2},{(source_l_max + 1) ** 2}) "
                f"failed to compile: {result.get('reason')}"
            )
            assert evaluator.loaded, "the bundle records were not handed to the loader"
            cells[(edge_l_max, source_l_max, name)] = {
                "result": result,
                "seconds": elapsed,
            }
    return cells


@pytest.mark.parametrize("edge_l_max,source_l_max", SHAPES)
@pytest.mark.parametrize(
    ("name", "profile", "stage_variants", "stages"),
    ARMS,
    ids=[arm[0] for arm in ARMS],
)
def test_r1_stage_compiles_through_the_production_device_bundle(
    compiled_cells, edge_l_max, source_l_max, name, profile, stage_variants, stages
):
    """Every requested R1 stage of the cell holds a compiled sm_120 cubin."""

    cell = compiled_cells[(edge_l_max, source_l_max, name)]
    result = cell["result"]
    assert result["status"] == "ready"
    for stage in stages:
        record = result["stages"][stage]
        assert record["variant"] == stage_variants[stage]
        assert record["target"] == "sm_120"
        assert record["source_origin"] == "renderer"
        if profile != "generic_abi3":
            assert record["profile"] == profile
        artifact = Path(record["path"])
        assert artifact.is_file() and artifact.suffix == ".cubin"
        assert artifact.stat().st_size > 0
        assert record["cubin_sha256"] == sha256(artifact.read_bytes()).hexdigest()


@pytest.mark.parametrize("edge_l_max,source_l_max", SHAPES)
def test_upstream_full_forward_rides_the_registry_default(
    compiled_cells, edge_l_max, source_l_max
):
    """The forward stage admits no upstream_full variant; its bundle row
    keeps the registry default, so the cell has no forward compile to close."""

    cell = compiled_cells[(edge_l_max, source_l_max, "upstream_full")]
    forward = cell["result"]["stages"]["r1_forward"]
    assert forward["variant"] == "baseline"


def test_forward_device_variants_compile_to_distinct_sources(compiled_cells):
    """Spot evidence the forward-stage device cells are real renders: the
    packed_edge and upstream_v03 forward sources exist and differ."""

    digests = {
        (edge_l_max, source_l_max, name): cell["result"]["stages"]["r1_forward"][
            "cubin_sha256"
        ]
        for edge_l_max, source_l_max in SHAPES
        for name in ("packed_edge", "upstream_v03")
        for cell in (compiled_cells[(edge_l_max, source_l_max, name)],)
    }
    assert len(set(digests.values())) == 2 * len(SHAPES)
