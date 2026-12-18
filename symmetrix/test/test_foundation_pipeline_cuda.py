"""Foundation pipeline policy qualification regression tests.

These pin the construction-time policy gates and the native pipeline state
contract that must hold on every backend.  The full same-build A/B/C and
FP64 numerical qualification runs through the external integrated pipeline
qualification driver on the SM120 CUDA candidate build; it is deliberately
not duplicated here.
"""

import copy
import gc
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import symmetrix
from ase import Atoms
from ase.neighborlist import neighbor_list
from compact_r1_model import foundation_r1_test_model
from test_foundation_pipeline_stages import _compact_model

from symmetrix import Symmetrix
from symmetrix import symmetrix as native_symmetrix
from foundation_stage_test_utils import (
    _assert_pipeline_field_match,
    _open_pipeline_session,
    _pipeline_capture_model,
    _require_pipeline_cursor,
    _wide_dimer_atoms,
    enable_foundation_pipeline,
)
from test_staged_parameter_gradients import (
    _DEFAULT_MAX_BYTES,
    GRADIENT_TOLERANCE,
)
from test_macefield_foundation_stage import (  # noqa: F401 - register fixtures
    _dielectric_fixture,
    _with_field,
    macefield_json_path,
)
from symmetrix.foundation_pipeline_stages import (
    DEFAULT_STAGE_VARIANTS,
    STAGE_ORDER,
)
from test_staged_tiled_walk import (  # noqa: F401 - named fixtures of this module
    dimer_atoms,
    two_layer_path,
)


CONTRACT_ROOT = Path(__file__).resolve().parent / "data" / "execution_contracts"


@pytest.fixture(scope="module")
def compact_model_path(tmp_path_factory):
    contract = json.loads(
        (CONTRACT_ROOT / "jit_r1_mace_mpa0_medium_contract.json").read_text()
    )
    model = foundation_r1_test_model(
        contract,
        atomic_numbers=(1, 8),
        m0_contract=json.loads(
            (CONTRACT_ROOT / "standard_m0_contract.json").read_text()
        ),
        r0_contract=json.loads(
            (CONTRACT_ROOT / "standard_r0_contract.json").read_text()
        ),
    )
    output = tmp_path_factory.mktemp("foundation-pipeline-policy") / "compact.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


@pytest.fixture(scope="module")
def prepared_oracle_model(tmp_path_factory):
    """Original MACE-MP checkpoint and a test-only converged compact export."""

    pytest.importorskip("torch")
    pytest.importorskip("mace")
    from mace.calculators.foundations_models import download_mace_mp_checkpoint

    from symmetrix.extract_mace_data import extract_mace_data

    checkpoint = download_mace_mp_checkpoint("medium")
    data = extract_mace_data(checkpoint, species=[1, 8], num_spline_points=1024)
    output = tmp_path_factory.mktemp("prepared-torch-oracle") / "compact.json"
    output.write_text(json.dumps(data, separators=(",", ":")))
    return output, checkpoint


@pytest.fixture(scope="module")
def pipeline_model_path(tmp_path_factory):
    model = _compact_model()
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
    output = tmp_path_factory.mktemp("foundation-pipeline-bundle") / "compact.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


def _pipeline_calculator(
    model_path,
    tmp_path,
    *,
    stage_variants=None,
    edge_tile=64,
    execution_profile="speed",
    debug_plan=None,
):
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation pipeline CUDA tests require the CUDA execution space")
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile=execution_profile,
        _defer_direct_jit=True,
    )
    calculator.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        calculator,
        model_path,
        stage_variants=stage_variants,
        edge_tile=edge_tile,
        debug_plan=(
            debug_plan
            if debug_plan is not None
            else "mh0-direct-capacity-retained"
            if execution_profile == "capacity"
            else "mh0-direct-speed"
        ),
    )
    calculator.configure_direct_jit()
    return calculator


@pytest.fixture(scope="module")
def single_layer_model_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    output = tmp_path_factory.mktemp("single-layer-foundation") / "compact.json"
    output.write_text(
        json.dumps(_executable_single_layer_model(), separators=(",", ":"))
    )
    return output


@pytest.fixture(scope="module")
def single_layer_jit_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("single-layer-foundation-jit")
    root.chmod(0o700)
    return root


@pytest.fixture(scope="module")
def two_layer_model_path(tmp_path_factory):
    """The integrated two-layer capture model: the tiled walk's parity model."""

    output = tmp_path_factory.mktemp("two-layer-foundation") / "compact.json"
    output.write_text(
        json.dumps(_pipeline_capture_model(), separators=(",", ":")),
        encoding="utf-8",
    )
    return output


@pytest.fixture(scope="module")
def two_layer_jit_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("two-layer-foundation-jit")
    root.chmod(0o700)
    return root


@pytest.fixture(scope="module")
def pipeline_calculator(pipeline_model_path, tmp_path_factory):
    calculator = _pipeline_calculator(
        pipeline_model_path, tmp_path_factory.mktemp("foundation-pipeline-runtime")
    )
    yield calculator
    calculator.evaluator = None
    del calculator


@pytest.mark.parametrize("graph_case", ["water", "edge_free", "active_subset"])
def test_single_layer_pipeline_matches_direct_and_tiled_whole_models(
    single_layer_model_path,
    single_layer_jit_cache,
    monkeypatch,
    graph_case,
):
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip(
            "single-layer pipeline qualification requires the CUDA execution space"
        )
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(single_layer_jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")

    if graph_case == "edge_free":
        atoms = Atoms(
            "HO", positions=[[1, 1, 1], [11, 1, 1]], cell=[25, 25, 25], pbc=True
        )
    elif graph_case == "active_subset":
        atoms = Atoms(
            "H4",
            positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1], [1.8, 1.8, 1]],
            cell=[12, 12, 12],
            pbc=True,
        )
    else:
        atoms = Atoms(
            "H2O",
            positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1]],
            cell=[12, 12, 12],
            pbc=True,
        )
    properties = ["energy", "energies", "forces", "stress"]

    def evaluate_whole_model(plan):
        calculator = Symmetrix(
            single_layer_model_path,
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            _debug_execution_plan=plan,
        )
        try:
            calculator.calculate(atoms, properties=properties)
            assert calculator.execution_plan["selected_id"] == plan
            return {
                key: np.array(calculator.results[key], copy=True) for key in properties
            }
        finally:
            calculator.evaluator = None
            del calculator

    direct = evaluate_whole_model("mh0-direct-capacity-y-only")
    tiled = evaluate_whole_model("mh0-single-layer-tiled-v1")
    staged = Symmetrix(
        single_layer_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, single_layer_model_path
    )
    staged.configure_direct_jit()
    try:
        for evaluation in range(2):
            staged.calculate(atoms, properties=properties)
            for reference in (direct, tiled):
                np.testing.assert_allclose(
                    staged.results["energy"], reference["energy"], rtol=1e-5, atol=1e-6
                )
                np.testing.assert_allclose(
                    staged.results["forces"], reference["forces"], rtol=1e-4, atol=1e-5
                )
                np.testing.assert_allclose(
                    staged.results["stress"], reference["stress"], rtol=1e-4, atol=1e-6
                )
            assert int(
                staged.evaluator.foundation_pipeline_report["stage_launch_count"]
            ) == 5 * (evaluation + 1)
        report = staged.evaluator.foundation_pipeline_report
        assert int(staged.evaluator.factorized_fallback_evaluation_count) == 0
    finally:
        staged.evaluator = None
        del staged
    assert report["ready"] == "true"
    assert report["layout"] == "angular-slabs-single-layer-v1"


def test_staged_native_refuses_tiled_before_the_tiled_branch_mutates_state(
    single_layer_model_path, single_layer_jit_cache, tmp_path, monkeypatch
):
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("staged fixed-workspace refusal requires the CUDA execution space")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(single_layer_jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    atoms = Atoms(
        "H2O",
        positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1]],
        cell=[12, 12, 12],
        pbc=True,
    )

    # The boundary sits between the tiled and the Y-only estimates, where an
    # opted-in whole-module evaluator selects the tiled plan.
    probe = Symmetrix(
        single_layer_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _debug_execution_plan="mh0-direct-capacity-y-only",
    )
    device_bytes = 32 * 1024**3
    probe.evaluator._set_low_memory_device_memory_info_for_testing(
        device_bytes, device_bytes
    )
    probe.evaluator._prepare_factorized_graph(*probe._mace_inputs(atoms)[:5])
    estimates = {
        candidate["id"]: candidate["estimated_bytes"]
        for candidate in probe.execution_plan["candidates"]
    }
    tiled_estimate = estimates["mh0-single-layer-tiled-v1"]
    y_only_estimate = estimates["mh0-direct-capacity-y-only"]
    assert tiled_estimate < y_only_estimate
    reserve = device_bytes // 20
    available = (tiled_estimate + y_only_estimate) // 2
    probe.evaluator = None

    whole_module = Symmetrix(
        single_layer_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        use_tiled_execution=True,
    )
    whole_module.evaluator._set_low_memory_device_memory_info_for_testing(
        reserve + available, device_bytes
    )
    whole_module.evaluator._prepare_factorized_graph(
        *whole_module._mace_inputs(atoms)[:5]
    )
    assert whole_module.execution_plan["selected_id"] == "mh0-single-layer-tiled-v1"
    whole_module.evaluator = None

    # The debug pins stay refused. The automatic capacity request is the
    # staged tiled request itself, so it is covered by
    # test_staged_tiled_request_is_not_refused_by_the_whole_module_tiled_plan.
    for plan in ("mh0-single-layer-tiled-v1", "mh0-direct-capacity-y-only"):
        staged = _pipeline_calculator(
            single_layer_model_path,
            tmp_path,
            execution_profile="capacity",
            debug_plan=plan,
        )
        evaluator = staged.evaluator
        evaluator._set_use_tiled_execution(True)
        inputs = staged._mace_inputs(atoms)
        evaluator._set_low_memory_device_memory_info_for_testing(
            reserve + available, device_bytes
        )
        # A refused evaluator is left as it was. A capacity single-layer
        # evaluator already sits on Y-only storage before the plan resolves,
        # so the contract is "unchanged", not "retained".
        state_before = _plan_state(evaluator)
        with pytest.raises(
            ValueError, match="is refused under the staged pipeline"
        ) as record:
            evaluator._prepare_factorized_graph(*inputs[:5])
        refused = plan
        assert refused in str(record.value)
        assert "execution_pipeline='whole-module'" in str(record.value)
        assert _plan_state(evaluator) == state_before
        assert evaluator.single_layer_workspace_active_receivers == 0
        staged.evaluator = None


def _plan_state(evaluator):
    return (
        evaluator.low_memory_policy,
        evaluator.harmonic_storage_policy,
        evaluator.single_layer_workspace_active_receivers,
    )


def test_staged_tiled_request_is_not_refused_by_the_whole_module_tiled_plan(
    single_layer_model_path, single_layer_jit_cache, tmp_path, monkeypatch
):
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip(
            "staged fixed-workspace admission requires the CUDA execution space"
        )
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(single_layer_jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    # The old refusal needs a budget under the whole-module speed and Y-only
    # estimates, admission needs one at or above the staged tiled
    # requirement, and on three atoms those bands do not overlap: the
    # requirement is mostly fixed model tables. A lattice of hydrogen opens
    # the band, because the whole-module estimates grow with the edges while
    # the staged tiled requirement is bounded by its tile.
    spacing = 2.5
    side = 8
    tile_rows = 64
    positions = [
        [i * spacing, j * spacing, k * spacing]
        for i in range(side)
        for j in range(side)
        for k in range(side)
    ]
    atoms = Atoms(
        "H" * len(positions),
        positions=positions,
        cell=[side * spacing] * 3,
        pbc=True,
    )

    # The probe is the neighbour test's: a whole-module evaluator at its own
    # debug pin, whose candidate rows carry the tiled and Y-only estimates.
    probe = Symmetrix(
        single_layer_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _debug_execution_plan="mh0-direct-capacity-y-only",
    )
    device_bytes = 32 * 1024**3
    probe.evaluator._set_low_memory_device_memory_info_for_testing(
        device_bytes, device_bytes
    )
    probe.evaluator._prepare_factorized_graph(*probe._mace_inputs(atoms)[:5])
    estimates = {
        candidate["id"]: candidate["estimated_bytes"]
        for candidate in probe.execution_plan["candidates"]
    }
    tiled_estimate = estimates["mh0-single-layer-tiled-v1"]
    y_only_estimate = estimates["mh0-direct-capacity-y-only"]
    speed_estimate = estimates["mh0-direct-speed"]
    probe.evaluator = None
    reserve = device_bytes // 20

    # The staged tiled requirement, read off one refusal at no budget. Its
    # tile is the request's own, so the staged calculator takes the receiver
    # limit the admitted request below takes.
    refused_request = _pipeline_calculator(
        single_layer_model_path,
        tmp_path,
        execution_profile="capacity",
        debug_plan="",
    )
    try:
        evaluator = refused_request.evaluator
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        evaluator._set_low_memory_device_memory_info_for_testing(reserve, device_bytes)
        with pytest.raises(ValueError, match=r"requires \d+ device bytes") as refused:
            evaluator._prepare_factorized_graph(
                *refused_request._mace_inputs(atoms)[:5]
            )
        required_bytes = int(
            re.search(r"requires (\d+) device bytes", str(refused.value)).group(1)
        )
    finally:
        refused_request.evaluator = None

    available = (required_bytes + y_only_estimate) // 2
    assert tiled_estimate < y_only_estimate
    assert y_only_estimate <= speed_estimate
    assert required_bytes <= available < y_only_estimate
    staged = _pipeline_calculator(
        single_layer_model_path,
        tmp_path,
        execution_profile="capacity",
        debug_plan="",
    )
    try:
        evaluator = staged.evaluator
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        evaluator._set_low_memory_device_memory_info_for_testing(
            reserve + available, device_bytes
        )
        evaluator._prepare_factorized_graph(*staged._mace_inputs(atoms)[:5])
        assert (
            evaluator.foundation_pipeline_report["plan"]
            == "foundation-pipeline-v3-tiled"
        )
        assert staged.execution_plan["available_bytes"] == available
    finally:
        staged.evaluator = None


def test_staged_native_refuses_the_y_only_plan_before_applying_its_policy(
    single_layer_model_path, single_layer_jit_cache, monkeypatch
):
    """Runs on every backend: the host takes the resolver's no-query path."""

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(single_layer_jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    atoms = Atoms(
        "H2O",
        positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1]],
        cell=[12, 12, 12],
        pbc=True,
    )
    staged = Symmetrix(
        single_layer_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, single_layer_model_path, debug_plan="mh0-direct-capacity-y-only"
    )
    staged.configure_direct_jit()
    evaluator = staged.evaluator
    inputs = staged._mace_inputs(atoms)
    state_before = _plan_state(evaluator)
    with pytest.raises(
        ValueError, match="plan mh0-direct-capacity-y-only is refused under the staged"
    ) as record:
        evaluator._prepare_factorized_graph(*inputs[:5])
    assert "execution_pipeline='whole-module'" in str(record.value)
    assert _plan_state(evaluator) == state_before
    assert evaluator.single_layer_workspace_active_receivers == 0
    staged.evaluator = None


def _pipeline_evaluator(compact_model_path):
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation pipeline CUDA tests require the CUDA execution space")
    evaluator = native_symmetrix.MACEKokkosFloat(str(compact_model_path))
    evaluator.set_streamed_edges("direct")
    evaluator._set_direct_foundation(True)
    evaluator._set_direct_foundation_pipeline(True)
    return evaluator


def _direct_calculator(model_path, *, direct_foundation):
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="speed",
        neighbor_skin=0.5,
        _defer_direct_jit=True,
    )
    calculator.evaluator._set_direct_foundation(direct_foundation)
    calculator.evaluator.set_streamed_edges("direct")
    calculator._debug_execution_plan = "mh0-direct-speed"
    calculator.low_memory_request = True
    calculator._configure_jit(
        model_file=model_path,
        model_data=json.loads(model_path.read_text()),
        dtype="float32",
        streamed_edges="direct",
    )
    calculator.evaluator._set_execution_plan_request(
        "direct", "speed", "mh0-direct-speed"
    )
    return calculator


# User-approved external-oracle contract (2026-11-21): mace-torch FP64 is
# authoritative.  The test-only 1024-point compact export has measured FP64
# extraction/path floors of 2.80372973193721e-6 (energy),
# 3.674417949639519e-5 (forces), and 1.715255966287018e-9 (stress).
# Add the existing 32-ULP forward and 64-ULP reverse quantization margins at
# the measured reference magnitudes; rtol retains the historical class band.
PREPARED_ENERGY_ATOL = 2.80372973193721e-6 + 32.0 * float(
    np.spacing(np.float32(10.102062277507937))
)
PREPARED_FORCE_ATOL = 3.674417949639519e-5 + 64.0 * float(
    np.spacing(np.float32(19.577047022687196))
)
PREPARED_STRESS_ATOL = max(
    1.0e-5,
    1.715255966287018e-9 + 64.0 * float(np.spacing(np.float32(0.0008220909292873655))),
)
# Accepted synthetic prepared/noncompiled FP32 force delta, plus the existing
# 64-ULP reverse margin at the measured force magnitude. No arithmetic chase.
SYNTHETIC_PREPARED_FORCE_ATOL = 4.19602989e-5 + 64.0 * float(
    np.spacing(np.float32(8.27115296033349e-5))
)


@pytest.mark.parametrize("edge_free", [True, False])
def test_direct_non_pipeline_uses_prepared_r0_r1_and_matches_runtime(
    compact_model_path, edge_free
):
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("prepared direct execution requires the CUDA backend")
    if edge_free:
        atoms = Atoms(
            "HO", positions=[[1, 1, 1], [11, 1, 1]], cell=[25, 25, 25], pbc=True
        )
    else:
        atoms = Atoms(
            "H2O",
            positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1]],
            cell=[25, 25, 25],
            pbc=True,
        )
    # Both graph cases exercise the null-density-state prepared route. The
    # compact contract deliberately disables A0 density scaling.
    assert json.loads(compact_model_path.read_text())["A0_scaled"] is False
    candidate = _direct_calculator(compact_model_path, direct_foundation=True)
    reference = Symmetrix(compact_model_path, dtype="float32", streamed_edges="direct")
    try:
        candidate.calculate(atoms, properties=["energy", "forces", "stress"])
        inputs = candidate._mace_inputs(atoms)
        candidate.evaluator.compute_node_energies_forces(
            *inputs[:5], np.asarray(inputs[5]).reshape(-1), inputs[6]
        )
        actual = candidate._collect_mace_results(atoms, inputs)
        assert (
            getattr(candidate.evaluator, "standard_r0_prepared_forward_launch_count", 0)
            > 0
        )
        assert (
            getattr(
                candidate.evaluator,
                "standard_r0_prepared_coordinate_reverse_launch_count",
                0,
            )
            > 0
        )
        assert candidate.evaluator.factorized_jit_prepared_r1_reverse_launch_count > 0
        assert (
            candidate.evaluator.factorized_selected_direct_reverse_executor
            == "jit_r1_prepared_v3"
        )

        reference.calculate(atoms, properties=["energy", "forces", "stress"])
        for key in ("energy", "forces", "stress"):
            atol = SYNTHETIC_PREPARED_FORCE_ATOL if key == "forces" else 1e-5
            np.testing.assert_allclose(
                actual[key], reference.results[key], rtol=1e-5, atol=atol
            )
    finally:
        candidate.evaluator = None
        reference.evaluator = None


@pytest.mark.parametrize("edge_free", [True, False])
def test_real_checkpoint_uses_supported_runtime_and_matches_mace_torch(
    prepared_oracle_model, edge_free
):
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("prepared direct execution requires the CUDA backend")
    if edge_free:
        atoms = Atoms(
            "HO", positions=[[1, 1, 1], [11, 1, 1]], cell=[25, 25, 25], pbc=True
        )
    else:
        atoms = Atoms(
            "H2O",
            positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1]],
            cell=[25, 25, 25],
            pbc=True,
        )
    from mace.calculators import MACECalculator

    model_path, checkpoint = prepared_oracle_model
    candidate = _direct_calculator(model_path, direct_foundation=True)
    reference = MACECalculator(
        model_paths=checkpoint, device="cpu", default_dtype="float64"
    )
    try:
        # Format-4 pre-linear-up and residual models belong to the native
        # runtime, not the legacy direct R1 kernel. The original mace-torch
        # FP64 checkpoint remains the numerical authority for the fallback.
        candidate.calculate(atoms, properties=["energy", "forces", "stress"])
        actual = candidate.results
        assert (
            candidate.evaluator.factorized_selected_direct_reverse_executor == "runtime"
        )
        assert candidate.evaluator.factorized_jit_prepared_r1_reverse_launch_count == 0

        reference.calculate(atoms, properties=["energy", "forces", "stress"])
        np.testing.assert_allclose(
            actual["energy"],
            reference.results["energy"],
            rtol=1e-5,
            atol=PREPARED_ENERGY_ATOL,
        )
        np.testing.assert_allclose(
            actual["forces"],
            reference.results["forces"],
            rtol=1e-5,
            atol=PREPARED_FORCE_ATOL,
        )
        np.testing.assert_allclose(
            actual["stress"],
            reference.results["stress"],
            rtol=1e-5,
            atol=PREPARED_STRESS_ATOL,
        )
    finally:
        candidate.evaluator = None


def test_pipeline_bundle_rejects_abi2_cubin_in_native_loader(
    pipeline_model_path, tmp_path, monkeypatch
):
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_pipeline_module,
    )

    source = tmp_path / "symmetrix" / "source" / "symmetrix"
    shutil.copytree(Path(symmetrix.__file__).parent, source)
    header = source / "foundation_pipeline_abi.h"
    text = header.read_text()
    text = text.replace(
        "#define SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1 8u",
        "#define SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1 2u",
    )
    header.write_text(text)
    # Native preparation intentionally owns its compiled canonical ABI.  Use
    # the source-root Python renderer only to construct the ABI2 cubin; the
    # assertion below still exercises the real native bundle loader.
    monkeypatch.setattr("symmetrix.jit_prepare_native.native_enabled", lambda: False)
    evaluator = _pipeline_evaluator(pipeline_model_path)
    try:
        with pytest.raises((ValueError, RuntimeError), match="ABI|abi"):
            prepare_foundation_pipeline_module(
                evaluator,
                json.loads(pipeline_model_path.read_text()),
                source_root=tmp_path,
                cache_root=tmp_path / "jit-cache",
            )
        assert evaluator.foundation_pipeline_ready is False
    finally:
        del evaluator


def _bundle_requests(pipeline_calculator):
    bundle = pipeline_calculator.jit_operator_modules["foundation_pipeline"]
    assert bundle["status"] == "ready"
    assert bundle["layout"] == "angular-slabs-v1"
    assert set(bundle["stages"]) == set(STAGE_ORDER)
    return copy.deepcopy(list(bundle["stages"].values()))


def test_pipeline_bundle_reports_all_stage_identities(pipeline_calculator):
    manifest = json.loads(
        pipeline_calculator.evaluator.foundation_pipeline_report["bundle_manifest"]
    )
    assert set(manifest["stages"]) == set(STAGE_ORDER)
    for name, stage in manifest["stages"].items():
        assert stage["variant"] == DEFAULT_STAGE_VARIANTS[name]
        assert len(stage["cache_key"]) == 64
        assert len(stage["cubin_sha256"]) == 64
        assert stage["launch"]["threads"] in (64, 128)


def test_pipeline_workspace_report_uses_float_scalar_slots(tmp_path):
    """The four scalar slots are float views, not legacy double storage."""

    model_path = tmp_path / "pipeline-workspace.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    calc = _pipeline_calculator(
        model_path, tmp_path / "workspace-runtime", execution_profile="capacity"
    )
    try:
        atoms = Atoms(
            "HO",
            positions=[[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]],
            cell=[1.25, 1.25, 1.25],
            pbc=True,
        )
        calc.calculate(atoms, properties=["energy", "forces", "stress"])
        report = calc.evaluator.foundation_pipeline_report
        nodes = int(report["logical_nodes"])
        active_types = int(report["active_types"])
        edges = int(report["workspace_edges"])

        # The R1 contract has phi path counts {2, 3, 3, 2}, hence 40
        # angular components per node.  Keep this independently derived from
        # the native byte-count implementation so sizeof(double) cannot pass.
        phi_components = 2 + 3 * 3 + 5 * 3 + 7 * 2
        phi0 = nodes * 16 * active_types * 64
        a0 = nodes * 16 * 128
        m0 = nodes * 4 * 128
        phi1 = nodes * phi_components * 128
        scalar = nodes * 128
        floats = 2 * phi0 + 4 * a0 + 4 * m0 + 2 * phi1 + 3 * scalar
        # The staged default binds adjoint slabs to their forward sources, and
        # the logical layout omits the bound bytes; the pinned layouts are
        # derived in test_foundation_pipeline_workspace.py.
        bound = phi0 + 2 * a0 + 2 * m0 + phi1
        pipeline_bytes = (floats - bound) * 4 + 4 * nodes * 4
        stream_bytes = (
            (nodes + 1) * 4
            + 2 * nodes * (active_types + 1) * 4
            + edges * 4 * 4
            + edges * (4 * 4 + 4 + 4)
            # R1 spline coordinate plus interval per candidate edge; the
            # R0 pair rides the term above.
            + edges * (4 + 4)
            + edges * 3 * 4
            # Packed reverse retains one receiver-index slot per directed
            # edge.  Keep this term explicit so the byte contract documents
            # the Task 3 allocation independently of the implementation.
            + edges * 4
        )
        map_bytes = 2 * nodes * 4
        expected = pipeline_bytes + stream_bytes + map_bytes
        assert int(report["logical_workspace_bytes"]) == expected
    finally:
        calc.evaluator = None
        del calc
        gc.collect()


def test_pipeline_bundle_rejects_wrong_stage_cubin_before_evaluation(
    pipeline_model_path, pipeline_calculator
):
    requests = _bundle_requests(pipeline_calculator)
    by_stage = {request["stage"]: request for request in requests}
    readout = by_stage["readout"]
    by_stage["m0_forward"].update(
        path=readout["path"],
        artifact_id=readout["artifact_id"],
        stage_fingerprint=readout["stage_fingerprint"],
        cache_key=readout["cache_key"],
        cubin_sha256=readout["cubin_sha256"],
    )
    evaluator = _pipeline_evaluator(pipeline_model_path)
    try:
        with pytest.raises((ValueError, RuntimeError), match="stage|entry.point"):
            evaluator._load_foundation_pipeline_bundle(requests)
        assert evaluator.foundation_pipeline_ready is False
    finally:
        del evaluator


@pytest.mark.parametrize("field", ["cache_key", "cubin_sha256"])
def test_pipeline_bundle_rejects_altered_artifact_identity_before_evaluation(
    pipeline_model_path, pipeline_calculator, field
):
    requests = _bundle_requests(pipeline_calculator)
    requests[0][field] = "0" * 64
    evaluator = _pipeline_evaluator(pipeline_model_path)
    try:
        with pytest.raises((ValueError, RuntimeError), match="cache|cubin|artifact"):
            evaluator._load_foundation_pipeline_bundle(requests)
        assert evaluator.foundation_pipeline_ready is False
    finally:
        del evaluator


def test_pipeline_bundle_reads_launch_descriptors_from_cubins(
    pipeline_model_path, pipeline_calculator, tmp_path, monkeypatch
):
    default_manifest = json.loads(
        pipeline_calculator.evaluator.foundation_pipeline_report["bundle_manifest"]
    )
    assert default_manifest["stages"]["r0_forward"]["launch"]["rows_per_block"] == 2
    assert default_manifest["stages"]["r0_forward"]["launch"]["threads"] == 64
    assert (
        default_manifest["stages"]["r1_forward"]["launch"]["grid_y_mode"]
        == "adaptive_angular"
    )

    source = tmp_path / "symmetrix" / "source" / "symmetrix"
    shutil.copytree(Path(symmetrix.__file__).parent, source)
    registry = source / "foundation_pipeline_stages.py"
    text = registry.read_text()
    text = text.replace('"adaptive_angular", 0, 4', '"adaptive_angular", 512, 4')
    assert text.count('"adaptive_angular", 512, 4') == 2
    registry.write_text(text)

    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_pipeline_module,
    )

    monkeypatch.setattr("symmetrix.jit_prepare_native.native_enabled", lambda: False)
    evaluator = _pipeline_evaluator(pipeline_model_path)
    prepare_foundation_pipeline_module(
        evaluator,
        json.loads(pipeline_model_path.read_text()),
        source_root=tmp_path,
    )
    manifest = json.loads(evaluator.foundation_pipeline_report["bundle_manifest"])
    assert manifest["stages"]["r1_forward"]["launch"]["group_threshold"] == 512
    assert manifest["stages"]["r1_reverse"]["launch"]["group_threshold"] == 512
    del evaluator


@pytest.mark.parametrize("malformed_split", [0, 5])
def test_packed_cubin_rejects_malformed_receiver_split_descriptor(
    pipeline_model_path, tmp_path, malformed_split, monkeypatch
):
    """The native loader rejects malformed packed descriptors from cubins."""
    source = tmp_path / "symmetrix" / "source" / "symmetrix"
    shutil.copytree(Path(symmetrix.__file__).parent, source)
    registry = source / "foundation_pipeline_stages.py"
    text = registry.read_text()
    needle = 'launch["max_receiver_split"] = 4'
    assert text.count(needle) == 1
    registry.write_text(
        text.replace(needle, f'launch["max_receiver_split"] = {malformed_split}')
    )

    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_pipeline_module,
    )

    monkeypatch.setattr("symmetrix.jit_prepare_native.native_enabled", lambda: False)
    evaluator = _pipeline_evaluator(pipeline_model_path)
    try:
        with pytest.raises(
            (ValueError, RuntimeError), match="invalid foundation max receiver split"
        ):
            prepare_foundation_pipeline_module(
                evaluator,
                json.loads(pipeline_model_path.read_text()),
                stage_variants={"r1_reverse": "packed_edge"},
                source_root=tmp_path,
                cache_root=tmp_path / "jit-cache",
            )
        assert evaluator.foundation_pipeline_ready is False
    finally:
        del evaluator


def test_pipeline_bundle_rejects_undeclared_entry_point_list(
    pipeline_model_path, tmp_path, monkeypatch
):
    source = tmp_path / "symmetrix" / "source" / "symmetrix"
    shutil.copytree(Path(symmetrix.__file__).parent, source)
    registry = source / "foundation_pipeline_stages.py"
    text = registry.read_text()
    original = (
        'list(spec.entry_points) if target != "host" else [HOST_STAGE_LAUNCH_ENTRY]'
    )
    assert text.count(original) == 1
    registry.write_text(
        text.replace(
            original,
            '["symmetrix_not_the_stage"] if target != "host" '
            "else [HOST_STAGE_LAUNCH_ENTRY]",
        )
    )

    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_pipeline_module,
    )

    monkeypatch.setattr("symmetrix.jit_prepare_native.native_enabled", lambda: False)
    evaluator = _pipeline_evaluator(pipeline_model_path)
    try:
        with pytest.raises((ValueError, RuntimeError), match="entry.point"):
            prepare_foundation_pipeline_module(
                evaluator,
                json.loads(pipeline_model_path.read_text()),
                source_root=tmp_path,
            )
        assert evaluator.foundation_pipeline_ready is False
    finally:
        del evaluator


def test_pipeline_variant_mapping_is_validated(pipeline_model_path, tmp_path):
    for variants in ([], {"unknown": "baseline"}):
        with pytest.raises(ValueError, match="stage_variants|unknown"):
            _pipeline_calculator(
                pipeline_model_path,
                tmp_path / "invalid-variants",
                stage_variants=variants,
            )


def test_pipeline_edge_tile_validation(pipeline_model_path, tmp_path):
    with pytest.raises((ValueError, RuntimeError), match="edge.tile.*64 or 128"):
        _pipeline_calculator(
            pipeline_model_path, tmp_path / "invalid-edge-tile", edge_tile=32
        )


def test_pipeline_calculator_forwards_explicit_edge_tile(
    pipeline_model_path, pipeline_calculator, tmp_path
):
    default_manifest = json.loads(
        pipeline_calculator.evaluator.foundation_pipeline_report["bundle_manifest"]
    )
    calculator = _pipeline_calculator(
        pipeline_model_path, tmp_path / "edge-tile-128", edge_tile=128
    )
    try:
        manifest = json.loads(
            calculator.evaluator.foundation_pipeline_report["bundle_manifest"]
        )
        assert manifest["stages"]["r1_forward"]["launch"]["edge_tile"] == 128
        assert manifest["stages"]["r1_reverse"]["launch"]["edge_tile"] == 128
        assert (
            manifest["stages"]["m0_forward"]["launch"]
            == default_manifest["stages"]["m0_forward"]["launch"]
        )
    finally:
        calculator.evaluator = None
        del calculator


@pytest.mark.parametrize("direct_foundation", [False, True])
def test_direct_compact_geometry_accepts_an_edge_free_graph(
    compact_model_path, direct_foundation
):
    import numpy as np
    from ase import Atoms

    atoms = Atoms("HO", positions=[[1, 1, 1], [11, 1, 1]], cell=[25, 25, 25], pbc=True)
    calc = Symmetrix(
        compact_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.5,
        _defer_direct_jit=True,
    )
    calc.evaluator._set_direct_foundation(direct_foundation)
    assert calc.evaluator.direct_foundation_requested is direct_foundation
    calc.evaluator.set_streamed_edges("direct")
    calc._debug_execution_plan = "mh0-direct-capacity-retained"
    calc.low_memory_request = True
    calc._configure_jit(
        model_file=compact_model_path,
        model_data=json.loads(compact_model_path.read_text()),
        dtype="float32",
        streamed_edges="direct",
    )
    calc.evaluator._set_execution_plan_request(
        "direct", "capacity", "mh0-direct-capacity-retained"
    )
    calc.calculate(atoms, properties=["energy", "forces", "stress"])
    np.testing.assert_array_equal(calc.results["forces"], np.zeros((2, 3)))
    np.testing.assert_array_equal(calc.results["stress"], np.zeros(6))


def _require_cuda_session_target():
    _require_pipeline_cursor()
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("public pipeline sessions require the CUDA execution space")
    return str(
        native_symmetrix._execution_device_execution_environment()["architecture"]
    )


def _session_cache(tmp_path, name):
    cache = tmp_path / name
    cache.mkdir(mode=0o700)
    return cache


def _forward_session(model_path, atoms, cache_root, monkeypatch, variant):
    variants = dict(DEFAULT_STAGE_VARIANTS)
    variants["r1_forward"] = variant
    return _open_pipeline_session(
        model_path,
        atoms,
        cache_root,
        monkeypatch=monkeypatch,
        target=_require_cuda_session_target(),
        variants=variants,
    )


def _assert_bitwise_state(reference, development, field):
    np.testing.assert_array_equal(
        np.asarray(reference.state_array(field)),
        np.asarray(development.state_array(field)),
        err_msg=f"{field} is not bitwise across the packed forward layouts",
    )


def test_r1_forward_multi_tile_oracle(tmp_path, monkeypatch):
    target = _require_cuda_session_target()
    model_path = tmp_path / "pipeline-capture.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = Atoms(
        "HO",
        positions=[[0, 0, 0], [0.4, 0, 0]],
        cell=[1.25, 1.25, 1.25],
        pbc=True,
    )
    receivers, _ = neighbor_list("ij", atoms, 4.5)
    degrees = np.bincount(receivers, minlength=len(atoms))
    assert degrees.max() > 64
    variants = dict(DEFAULT_STAGE_VARIANTS)
    variants["r1_reverse"] = "upstream_full"
    reference = _open_pipeline_session(
        model_path,
        atoms,
        _session_cache(tmp_path, "tile-64"),
        monkeypatch=monkeypatch,
        target=target,
        variants=variants,
        edge_tile=64,
    )
    development = _open_pipeline_session(
        model_path,
        atoms,
        _session_cache(tmp_path, "tile-128"),
        monkeypatch=monkeypatch,
        target=target,
        variants=variants,
        edge_tile=128,
    )
    try:
        assert reference.artifact_info("r1_reverse")["variant"] == "upstream_full"
        assert development.artifact_info("r1_reverse")["variant"] == "upstream_full"
        # Different edge tiles must produce distinct admitted artifacts, so
        # the comparison below really spans the two tiling schedules.
        assert (
            reference.artifact_info("r1_forward")["cache_key"]
            != development.artifact_info("r1_forward")["cache_key"]
        )
        reference.run_until("r1_forward")
        development.run_until("r1_forward")
        _assert_bitwise_state(reference, development, "phi1")
        _assert_pipeline_field_match(reference, development, "phi1")
        for checkpoint, field in (
            ("r1_reverse", "h1_adj"),
            ("r0_reverse", "directed_forces"),
        ):
            reference.run_until(checkpoint)
            development.run_until(checkpoint)
            _assert_pipeline_field_match(reference, development, field)
    finally:
        reference.close()
        development.close()


@pytest.mark.cuda
@pytest.mark.parametrize("edge_degree", [0, 1, 63, 64, 65, 127, 128, 129])
def test_r1_forward_packed_degree_boundary_oracle(tmp_path, monkeypatch, edge_degree):
    _require_cuda_session_target()
    model_path = tmp_path / "pipeline-capture.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    cases = {
        0: ("HO", [12, 12, 12], [[0, 0, 0], [4.5, 0, 0]], False),
        1: ("HO", [20, 20, 20], [[0, 0, 0], [1.0, 0, 0]], False),
        63: ("HO", [1.75, 4.0, 1.5], [[0, 0, 0], [0.31, 0.17, 0.23]], True),
        64: ("HO", [1.5, 1.75, 4.0], [[0, 0, 0], [0.31, 0.17, 0.23]], True),
        65: ("HO", [1.5, 3.5, 2.25], [[0, 0, 0], [0.31, 0.17, 0.23]], True),
        127: ("HO", [1.0, 1.45, 4.0], [[0, 0, 0], [0.31, 0.17, 0.23]], True),
        128: ("HO", [1.383, 1.668, 2.686], [[0, 0, 0], [0.31, 0.17, 0.23]], True),
        129: ("HO", [1.93, 1.45, 2.042], [[0, 0, 0], [0.31, 0.17, 0.23]], True),
    }
    symbols, cell, positions, pbc = cases[edge_degree]
    atoms = Atoms(symbols, positions=positions, cell=cell, pbc=pbc)
    receivers, _ = neighbor_list("ij", atoms, 4.5)
    assert int(np.bincount(receivers, minlength=len(atoms)).max()) == edge_degree
    baseline = _forward_session(
        model_path, atoms, _session_cache(tmp_path, "baseline"), monkeypatch, "baseline"
    )
    packed = _forward_session(
        model_path,
        atoms,
        _session_cache(tmp_path, "packed"),
        monkeypatch,
        "packed_edge",
    )
    repeat = _forward_session(
        model_path,
        atoms,
        _session_cache(tmp_path, "repeat"),
        monkeypatch,
        "packed_edge",
    )
    try:
        for session in (baseline, packed, repeat):
            session.run_until("r1_forward")
        # The former stage-capture oracle was bitwise on the forward phi1
        # field; keep that exact requirement and add the declared-policy
        # comparison so a future policy narrowing is still caught.
        _assert_bitwise_state(baseline, packed, "phi1")
        _assert_bitwise_state(packed, repeat, "phi1")
        _assert_pipeline_field_match(baseline, packed, "phi1")
        assert baseline.artifact_info("r1_forward")["variant"] == "baseline"
        assert packed.artifact_info("r1_forward")["variant"] == "packed_edge"
    finally:
        for session in (baseline, packed, repeat):
            session.close()


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dispatch", "threshold_env"),
    [("single", "0"), ("split", str(1 << 40))],
)
def test_r1_forward_packed_node_group_transition_oracle(
    tmp_path, monkeypatch, dispatch, threshold_env
):
    _require_cuda_session_target()
    # The placed default never splits; the group transition is driven through
    # the environment override so both grid-Y shapes stay oracled at a fixed
    # node count.
    monkeypatch.setenv("SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD", threshold_env)
    node_count = 1024
    model_path = tmp_path / "pipeline-capture.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    positions = np.zeros((node_count, 3), dtype=float)
    positions[:, 0] = np.arange(node_count, dtype=float) * 4.0
    atoms = Atoms(
        "O" * node_count,
        positions=positions,
        cell=[node_count * 4.0 + 10.0, 20, 20],
        pbc=False,
    )
    baseline = _forward_session(
        model_path, atoms, _session_cache(tmp_path, "baseline"), monkeypatch, "baseline"
    )
    packed = _forward_session(
        model_path,
        atoms,
        _session_cache(tmp_path, "packed"),
        monkeypatch,
        "packed_edge",
    )
    try:
        baseline.run_until("r1_forward")
        packed.run_until("r1_forward")
        _assert_bitwise_state(baseline, packed, "phi1")
        _assert_pipeline_field_match(baseline, packed, "phi1")
        values = np.asarray(packed.state_array("phi1"))
        assert values.size > 0
        assert np.any(values != 0.0)
        assert baseline.artifact_info("r1_forward")["variant"] == "baseline"
        assert packed.artifact_info("r1_forward")["variant"] == "packed_edge"
    finally:
        baseline.close()
        packed.close()


@pytest.mark.parametrize(
    ("case", "symbols", "cell", "positions", "expected_degree"),
    [
        ("degree-63", "HO", [1.75, 4.0, 1.5], [[0, 0, 0], [0.31, 0.17, 0.23]], 63),
        ("degree-64", "HO", [1.5, 1.75, 4.0], [[0, 0, 0], [0.31, 0.17, 0.23]], 64),
        ("degree-65", "HO", [1.5, 3.5, 2.25], [[0, 0, 0], [0.31, 0.17, 0.23]], 65),
        (
            "active-species-subset",
            "OO",
            [1.5, 1.75, 4.0],
            [[0, 0, 0], [0.31, 0.17, 0.23]],
            64,
        ),
        ("strict-cutoff-boundary", "HO", [12, 12, 12], [[0, 0, 0], [4.5, 0, 0]], 0),
        (
            "shuffled-node-order",
            "OH",
            [1.5, 1.75, 4.0],
            [[0.31, 0.17, 0.23], [0, 0, 0]],
            64,
        ),
    ],
)
def test_packed_reverse_boundary_degree_and_repeat_matrix(
    tmp_path, case, symbols, cell, positions, expected_degree
):
    """Packed reverse agrees with upstream at boundary degrees and row layouts."""

    # Use the coupled payload so all reverse channels and force paths are
    # populated; each candidate is a fresh evaluator after the prior run.
    model_path = tmp_path / f"{case}.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = Atoms(symbols, positions=positions, cell=cell, pbc=True)
    receivers, _ = neighbor_list("ij", atoms, 4.5)
    degrees = np.bincount(receivers, minlength=len(atoms))
    assert int(degrees.max()) == expected_degree

    def run(variant):
        calc = _pipeline_calculator(
            model_path,
            Path(model_path).parent / f"reverse-{variant}",
            stage_variants={"r1_reverse": variant},
            execution_profile="capacity",
        )
        try:
            calc.calculate(atoms, properties=["energy", "forces", "stress"])
            # Repeated evaluation exercises the same prepared tables and
            # workspace ownership without relying on incidental seed values.
            calc.calculate(atoms, properties=["energy", "forces", "stress"])
            report = dict(calc.evaluator.foundation_pipeline_report)
            return {
                "energy": float(calc.results["energy"]),
                "forces": np.array(calc.results["forces"], copy=True),
                "stress": np.array(calc.results["stress"], copy=True),
                "report": report,
            }
        finally:
            calc.evaluator = None
            del calc
            gc.collect()

    reference = run("upstream_full")
    candidate = run("packed_edge")
    np.testing.assert_allclose(
        candidate["energy"], reference["energy"], rtol=0, atol=2e-5
    )
    np.testing.assert_allclose(
        candidate["forces"], reference["forces"], rtol=2e-4, atol=2e-4
    )
    np.testing.assert_allclose(
        candidate["stress"], reference["stress"], rtol=2e-4, atol=2e-5
    )
    assert int(candidate["report"]["stage_launch_count"]) >= 18


@pytest.mark.parametrize("node_count", [1023, 1025])
def test_packed_reverse_actual_node_threshold_launch(tmp_path, node_count):
    """Launch the packed reverse stage at both group-threshold node counts.

    The default dispatch no longer splits at any node count; these sizes are
    kept as large-node-count launches with the boundary itself env-forced.
    """

    model_path = tmp_path / f"threshold-{node_count}.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    positions = np.zeros((node_count, 3), dtype=float)
    positions[:, 0] = np.arange(node_count, dtype=float) * 10.0
    atoms = Atoms(
        "O" * node_count,
        positions=positions,
        cell=[node_count * 10.0 + 10.0, 20.0, 20.0],
        pbc=False,
    )
    calc = _pipeline_calculator(
        model_path,
        tmp_path / f"threshold-runtime-{node_count}",
        stage_variants={"r1_reverse": "packed_edge"},
        execution_profile="capacity",
    )
    try:
        calc.calculate(atoms, properties=["energy", "forces", "stress"])
        report = dict(calc.evaluator.foundation_pipeline_report)
        assert report["logical_nodes"] == str(node_count)
        assert int(report["stage_launch_count"]) >= 9
    finally:
        calc.evaluator = None
        del calc
        gc.collect()


def test_stage_scheduler_prepares_sm120_sets_in_parallel(tmp_path):
    """The same bounded scheduler compiles device cubins with NVRTC."""

    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import DEFAULT_STAGE_VARIANTS

    environment = native_symmetrix._native_device_environment()
    if not environment.get("available"):
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
        environment = native_symmetrix._native_device_environment()
    if not environment.get("available"):
        pytest.skip("the stage scheduler needs an available device backend")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("the stage scheduler SM120 test requires the CUDA execution space")
    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    from test_mh0_stage_registry import _policy

    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    cuda_target = str(
        native_symmetrix._execution_device_execution_environment()["architecture"]
    )
    policy = _policy(
        model,
        registry,
        target=cuda_target,
        variants=DEFAULT_STAGE_VARIANTS,
    )
    resolution = symmetrix._resolve_mh0_stage_set(model, policy)

    def options(cache_root, stage_jobs):
        return {
            "cache_root": str(cache_root),
            "precision": policy["precision"],
            "generation": policy["jit_generation_version"],
            "sequence_version": policy["sequence_version"],
            "abi": dict(policy["abi"]),
            "build_base": dict(policy["build_base"]),
            "source_content_sha256": policy["source_content_sha256"],
            "native_source_content_sha256": policy["native_source_content_sha256"],
            "generator_closure_sha256": policy["generator_closure_sha256"],
            "git_provenance": dict(policy["git_provenance"]),
            "compute_capability": dict(policy["compute_capability"]),
            "runtime_target": dict(policy["compute_capability"]),
            "nvrtc_options": [],
            "stage_jobs": stage_jobs,
        }

    sequential = symmetrix._prepare_stage_set(
        resolution, options(tmp_path / "sequential", 1)
    )
    parallel = symmetrix._prepare_stage_set(
        resolution, options(tmp_path / "parallel", 2)
    )
    assert sequential["status"] == "ready", sequential.get("diagnostics")
    assert parallel["status"] == "ready", parallel.get("diagnostics")
    assert sequential["report"]["peak_active"] == 1
    assert parallel["report"]["workers"] == 2
    assert parallel["report"]["peak_active"] == 2
    assert parallel["report"]["distinct_keys"] == 9
    assert parallel["report"]["compiled"] == 9
    assert len(parallel["outcomes"]) == 9

    sequential_hashes = {}
    for sequential_outcome, parallel_outcome in zip(
        sequential["outcomes"], parallel["outcomes"]
    ):
        assert (
            sequential_outcome["canonical_index"] == parallel_outcome["canonical_index"]
        )
        assert sequential_outcome["stage"] == parallel_outcome["stage"]
        assert sequential_outcome["source_sha256"] == parallel_outcome["source_sha256"]
        sequential_record = sequential_outcome["record"]
        parallel_record = parallel_outcome["record"]
        for field in (
            "stage",
            "kind",
            "layer",
            "direction",
            "stage_code",
            "variant",
            "artifact_id",
            "stage_fingerprint",
            "layout",
            "target",
            "model_sha256",
            "model_file_sha256",
            "stage_key",
            "semantic_size",
            "full_sha256",
            "access",
            "access_sha256",
        ):
            assert sequential_record[field] == parallel_record[field]
        assert Path(parallel_record["path"]).suffix == ".cubin"
        assert Path(parallel_record["path"]).is_file()
        assert parallel_record["artifact_size"] > 0
        assert len(parallel_record["cubin_sha256"]) == 64
        assert sequential_record["cubin_sha256"] == parallel_record["cubin_sha256"]
        assert (
            Path(sequential_record["path"]).read_bytes()
            == Path(parallel_record["path"]).read_bytes()
        )
        sequential_hashes[parallel_outcome["stage"]] = parallel_record["cubin_sha256"]

    # A warm arm reuses the parallel cache at a different worker count without
    # compiling or changing any artifact identity.
    warm = symmetrix._prepare_stage_set(resolution, options(tmp_path / "parallel", 1))
    assert warm["status"] == "ready", warm.get("diagnostics")
    assert warm["report"]["cache_hits"] == 9
    assert warm["report"]["row_cache_hits"] == 9
    assert warm["report"]["compiled"] == 0
    assert warm["report"]["workers"] == 0
    assert warm["report"]["peak_active"] == 0
    for outcome in warm["outcomes"]:
        assert outcome["record"]["cubin_sha256"] == sequential_hashes[outcome["stage"]]


@pytest.mark.cuda
def test_staged_field_route_compiles_its_stages_for_sm120(macefield_json_path):
    """The staged MACEField bundle's stages are `sm_120` artifacts.

    A response comparison that passed on host-compiled stages would qualify
    nothing. The calculator selects the loaded backend's stage target and the
    bundle manifest names the target of every loaded stage, so both are
    asserted: the device arm runs the device stage set, not a host fallback.
    """
    expected_target = _require_cuda_session_target()
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    calculator = Symmetrix(
        str(macefield_json_path), dtype="float32", execution_pipeline="staged"
    )
    try:
        calculator.calculate(
            _with_field(atoms, field),
            properties=["energy", "forces", "polarization", "polarizability", "becs"],
        )
        assert calculator.staged_target == expected_target
        report = dict(calculator.evaluator.foundation_pipeline_report)
    finally:
        calculator.evaluator = None
        del calculator

    manifest = json.loads(report["bundle_manifest"])
    assert manifest["target"] == expected_target
    assert len(manifest["stages"]) == 9
    assert {stage["target"] for stage in manifest["stages"].values()} == {
        expected_target
    }


@pytest.mark.parametrize(
    "receiver_limit", [2, 4, 8], ids=("rows-2", "rows-4", "rows-8")
)
def test_staged_tiled_request_matches_untiled_staged_on_sm120(
    single_layer_model_path, single_layer_jit_cache, monkeypatch, receiver_limit
):
    """The calculator's tiled request runs the staged tiled walk on sm_120.

    The request is the fixed-workspace opt-in under staged planning; the
    route drives the native tiled walk with the evaluator's receiver limit
    as the tile size, so the sweep over limits 2, 4 and 8 runs the walk
    over three, two and one tile -- every rendered stage once per tile.
    The result matches the same calculator without the request -- the
    untiled staged walk -- within the staged tolerance the walk's own
    parity tests use, and the plan report carries the plan identity beside
    its workspace estimate and the measured peak.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled requires a device backend")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(single_layer_jit_cache))
    atoms = _wide_dimer_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    def build(**request):
        return Symmetrix(
            str(single_layer_model_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            execution_pipeline="staged",
            **request,
        )

    untiled = build()
    try:
        untiled.calculate(atoms, properties=properties)
        reference = {
            key: np.array(untiled.results[key], copy=True) for key in properties
        }
    finally:
        untiled.evaluator = None
        del untiled

    tiled = build(use_tiled_execution=True)
    try:
        # The receiver limit is the plan's tile size, and the walk carves
        # the six receiver rows at it: limit 2 runs three tiles, 4 two,
        # and 8 keeps the whole graph in one tile (the whole-module tiled
        # reference's pattern).
        tiled.evaluator._set_single_layer_workspace_receiver_limit_for_testing(
            receiver_limit
        )
        tiled.calculate(atoms, properties=properties)
        results = {key: np.array(tiled.results[key], copy=True) for key in properties}
        report = dict(tiled.evaluator.foundation_pipeline_report)
    finally:
        tiled.evaluator = None
        del tiled

    for key in properties:
        np.testing.assert_allclose(
            results[key],
            reference[key],
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg=f"{key} through the staged tiled request",
        )
    assert report["plan"] == "foundation-pipeline-v3-tiled"
    # Every rendered stage runs once per tile of the type-grouped rows:
    # the five single-layer stages per tile, so the launch count observes
    # the tiling the receiver limit carves rather than trusting the plan
    # identity alone.
    expected_tiles = -(-len(atoms) // receiver_limit)
    assert int(report["stage_launch_count"]) == 5 * expected_tiles
    estimate = int(report["workspace_estimate_bytes"])
    measured = int(report["measured_workspace_bytes"])
    # The whole-module tiled plan report accounts its workspace in exact
    # allocated bytes; the staged tiled report keeps that contract.
    assert estimate > 0
    assert measured > 0
    assert estimate == measured
    print(
        f"staged tiled plan on the CUDA device at receiver limit "
        f"{receiver_limit}: {expected_tiles} tiles, "
        f"workspace_estimate_bytes={estimate}, "
        f"measured_workspace_bytes={measured}"
    )


@pytest.mark.parametrize("spelling", ["fixed-workspace", "tiled-plan"])
def test_staged_tiled_deterministic_selection_is_refused_by_name_on_sm120(
    single_layer_model_path, spelling
):
    """The calculator refuses the tiled request behind the deterministic switch.

    Step 0's ruling for the L3 review's F2: the calculator refuses both
    spellings of the tiled request behind ``execution_deterministic`` before
    the tiled gate, so no session launches the deterministic
    ``r0_reverse`` kernel on a window (``row_begin > 0``). The request
    carries no receiver limit and none could apply, because the refusal
    precedes any session; this pin is the by-name refusal on the device, and
    no kernel behaviour is claimed.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled requires a device backend")
    request = (
        {"use_tiled_execution": True}
        if spelling == "fixed-workspace"
        else {"_debug_execution_plan": "foundation-pipeline-v3-tiled"}
    )
    with pytest.raises(ValueError, match="does not take a fixed-workspace tiled plan"):
        Symmetrix(
            str(single_layer_model_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            execution_pipeline="staged",
            execution_deterministic=True,
            **request,
        )


def test_staged_tiled_request_refuses_the_execution_observer_on_sm120(
    single_layer_model_path, single_layer_jit_cache, monkeypatch
):
    """The calculator's tiled request refuses an execution observer by name.

    The untiled staged route captures the observer's retained fields after
    each walk; the tiled arm drives the native walk directly, so the
    calculator refuses the combination by name instead of silently
    capturing nothing.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled requires a device backend")
    from symmetrix.policy import PolicyAdmissionError

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(single_layer_jit_cache))
    tiled = Symmetrix(
        str(single_layer_model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        execution_pipeline="staged",
        use_tiled_execution=True,
    )
    try:
        tiled.evaluator._set_factorized_observer(True)
        with pytest.raises(
            PolicyAdmissionError,
            match="the staged tiled walk serves no execution observer",
        ):
            tiled.calculate(_wide_dimer_atoms(), properties=["energy"])
    finally:
        tiled.evaluator = None
        del tiled


@pytest.mark.parametrize(
    "receiver_limit", [2, 4, 8], ids=("rows-2", "rows-4", "rows-8")
)
def test_two_layer_staged_tiled_request_matches_untiled_staged_on_sm120(
    two_layer_model_path, two_layer_jit_cache, monkeypatch, receiver_limit
):
    """The two-layer tiled request runs the staged tiled walk on sm_120.

    The two-layer walk runs three passes over the tiles: the first layer's
    forward with ZBL, the second layer's forward and reverse over the
    whole-graph ``h1``/``h1_adj``, and the first layer's reverse, each pass
    folding its own forces and stress. The request is the fixed-workspace
    opt-in under staged planning; the receiver limit is the plan's tile
    size, so limits 2 and 4 carve the six receiver rows into three and two
    tiles and 8 keeps the whole graph in one tile. The result matches the
    same calculator without the request -- the untiled staged walk on the
    same backend -- within the staged tiled gate's tolerance, and the plan
    report carries the plan identity, the per-tile launch counts, and the
    workspace estimate beside the measured allocation in exact bytes.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled requires a device backend")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(two_layer_jit_cache))
    atoms = _wide_dimer_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    def build(**request):
        return Symmetrix(
            str(two_layer_model_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            execution_pipeline="staged",
            **request,
        )

    untiled = build()
    try:
        untiled.calculate(atoms, properties=properties)
        reference = {
            key: np.array(untiled.results[key], copy=True) for key in properties
        }
    finally:
        untiled.evaluator = None
        del untiled

    tiled = build(use_tiled_execution=True)
    try:
        # The receiver limit is the plan's tile size; the walk carves the
        # six receiver rows at it, so limit 8 keeps the whole graph in one
        # tile (the whole-module tiled reference's pattern).
        tiled.evaluator._set_single_layer_workspace_receiver_limit_for_testing(
            receiver_limit
        )
        tiled.calculate(atoms, properties=properties)
        results = {key: np.array(tiled.results[key], copy=True) for key in properties}
        report = dict(tiled.evaluator.foundation_pipeline_report)
    finally:
        tiled.evaluator = None
        del tiled

    for key in properties:
        np.testing.assert_allclose(
            results[key],
            reference[key],
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg=f"{key} through the two-layer staged tiled request",
        )
    assert report["plan"] == "foundation-pipeline-v3-tiled"
    # Every tile issues its twelve rendered-module launches and its
    # twenty cursor transitions (four in phase A, ten in phase B, six in
    # phase C: phase C recomputes the tile's r0_forward and
    # gemm_r0_forward before its reverse, so the reverse reads the tile's
    # own first-layer primals); the once-only work of an evaluation does
    # not grow with the tiling.
    expected_tiles = -(-len(atoms) // receiver_limit)
    assert int(report["stage_launch_count"]) == 12 * expected_tiles
    assert int(report["launch_count"]) == 20 * expected_tiles + 1
    estimate = int(report["workspace_estimate_bytes"])
    measured = int(report["measured_workspace_bytes"])
    # The two-layer estimate keeps the whole-graph H1 slabs and takes every
    # other row slab at the tile, and the measured sum reads the same
    # allocated extents, so the two agree in exact bytes.
    assert estimate > 0
    assert measured > 0
    assert estimate == measured
    energy = float(np.asarray(results["energy"]).reshape(-1)[0])
    reference_energy = float(np.asarray(reference["energy"]).reshape(-1)[0])
    force_difference = float(
        np.max(np.abs(np.asarray(results["forces"], dtype=float) - reference["forces"]))
    )
    stress_difference = float(
        np.max(np.abs(np.asarray(results["stress"], dtype=float) - reference["stress"]))
    )
    print(
        f"two-layer staged tiled plan on the CUDA device at receiver limit "
        f"{receiver_limit}: {expected_tiles} tiles, energy difference "
        f"{abs(energy - reference_energy):.3e} ({energy:.6e}), largest force "
        f"difference {force_difference:.3e}, largest stress difference "
        f"{stress_difference:.3e}, stage_launch_count="
        f"{int(report['stage_launch_count'])}, launch_count="
        f"{int(report['launch_count'])}, workspace_estimate_bytes={estimate}, "
        f"measured_workspace_bytes={measured}"
    )


@pytest.mark.parametrize("receiver_limit", [2, 4], ids=("rows-2", "rows-4"))
def test_two_layer_tiled_walk_allocates_at_the_tile_from_its_first_allocation(
    two_layer_model_path, two_layer_jit_cache, monkeypatch, receiver_limit
):
    """The device walk sizes its row slabs at the tile from its first allocation.

    The two-layer staged tiled request runs at the receiver limit; the
    evaluator's high-water row count (``workspace_rows_high_water``) is the
    tile the walk serves -- the limit, or the graph's rows when the limit
    exceeds them -- so the graph-extent row slabs the first allocation used
    to take are gone on the device as on the host. The walk's energy, forces
    and stress are the untiled staged route's within the staged tiled gate's
    tolerance, and an untiled evaluation on the same evaluator afterwards
    regrows the high-water to the graph's rows.

    The cell runs on the CUDA device with the file's other device cells:
    the receiver limits 2 and 4 carve the six receiver rows into three and
    two tiles, the tiled arm's high-water marks are the tile's, and the
    same evaluator's untiled walk afterwards regrows them to the graph.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled requires a device backend")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(two_layer_jit_cache))
    atoms = _wide_dimer_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    def build(**request):
        return Symmetrix(
            str(two_layer_model_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            execution_pipeline="staged",
            **request,
        )

    untiled = build()
    try:
        untiled.calculate(atoms, properties=properties)
        reference = {
            key: np.array(untiled.results[key], copy=True) for key in properties
        }
    finally:
        untiled.evaluator = None
        del untiled

    tiled = build(use_tiled_execution=True)
    try:
        evaluator = tiled.evaluator
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(receiver_limit)
        tiled.calculate(atoms, properties=properties)
        results = {key: np.array(tiled.results[key], copy=True) for key in properties}
        report = dict(evaluator.foundation_pipeline_report)
        assert int(report["workspace_rows_high_water"]) == min(
            receiver_limit, len(atoms)
        )
        # The compact stream's per-edge views are the carving's largest tile:
        # the first allocation takes no per-edge storage and the high-water
        # per-edge extent is the published bound.
        assert int(report["workspace_edges_high_water"]) == int(
            report["workspace_edges"]
        )
        # The same evaluator's untiled staged evaluation regrows the
        # workspace to the graph: the tile bounds die with the walk.
        inputs = tiled._mace_inputs(atoms)
        cursor = native_symmetrix._make_foundation_pipeline_cursor(
            evaluator, inputs[5], inputs[6], None
        )
        try:
            cursor.run_all()
            cursor.reduce_results(float(atoms.get_volume()))
        finally:
            del cursor
        regrown = dict(evaluator.foundation_pipeline_report)
        assert int(regrown["workspace_rows_high_water"]) == len(atoms)
        assert int(regrown["workspace_edges_high_water"]) == int(
            regrown["workspace_edges"]
        )
    finally:
        tiled.evaluator = None
        del tiled

    for key in properties:
        np.testing.assert_allclose(
            results[key],
            reference[key],
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg=f"{key} through the two-layer tiled request at the tile",
        )


def _prepared_positions_state(two_layer_model_path, two_layer_jit_cache, monkeypatch):
    """A staged evaluator with a current graph, geometry, and NaN positions.

    The state mirrors what the LAMMPS pair style's positions route holds
    when it refreshes the retained geometry: a prepared factorized graph,
    a prepared non-segmented Cartesian geometry, and node-ordered
    positions whose first component is not finite.
    """

    from symmetrix.neighbor_graph import build_host_neighbor_graph

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(two_layer_jit_cache))
    calculator = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        execution_pipeline="staged",
    )
    evaluator = calculator.evaluator
    atoms = _wide_dimer_atoms()
    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    node_types = np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)
    token = evaluator._prepare_factorized_graph(
        len(atoms),
        node_types,
        graph.num_neigh,
        graph.sources.astype(np.int32),
        graph.neighbor_types(node_types),
    )
    xyz = (
        atoms.positions[graph.sources]
        - atoms.positions[graph.receivers]
        + graph.shifts @ atoms.cell
    )
    evaluator._prepare_factorized_geometry(
        token,
        np.asarray(atoms.positions, dtype=np.float64).reshape(-1),
        np.asarray(xyz, dtype=np.float64).reshape(-1),
        np.asarray(atoms.cell, dtype=np.float64).reshape(-1),
        np.asarray(np.linalg.inv(atoms.cell), dtype=np.float64).reshape(-1),
        np.array([1, 1, 1], dtype=np.int32),
    )
    positions = np.asarray(atoms.positions, dtype=np.float64).reshape(-1).copy()
    positions[0] = np.nan
    return calculator, evaluator, token, positions


def test_prepared_positions_refuse_a_non_finite_value(
    two_layer_model_path, two_layer_jit_cache, monkeypatch
):
    """The host prepared-positions entry rejects a non-finite position."""

    calculator, evaluator, _, positions = _prepared_positions_state(
        two_layer_model_path, two_layer_jit_cache, monkeypatch
    )
    try:
        with pytest.raises(
            ValueError, match="prepared positions contain a non-finite value"
        ):
            evaluator._prepare_prepared_factorized_positions(positions)
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


def test_prepared_positions_device_refuse_a_non_finite_value(
    two_layer_model_path, two_layer_jit_cache, monkeypatch
):
    """The device prepared-positions entry rejects the same input."""

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip(
            "the device prepared-positions entry requires the CUDA " "execution space"
        )
    calculator, evaluator, token, positions = _prepared_positions_state(
        two_layer_model_path, two_layer_jit_cache, monkeypatch
    )
    try:
        with pytest.raises(
            ValueError, match="prepared positions contain a non-finite value"
        ):
            evaluator._update_prepared_factorized_positions_geometry_device(
                token, positions
            )
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()


def test_edge_rebuild_matches_focused_reference(two_layer_model_path, monkeypatch):
    """The active edge rebuild matches the pinned reference stream and results.

    The identity arrays -- receiver and species offsets, compact indices,
    source rows, packed receivers, pair types and original candidate edge
    numbers -- must match exactly, so per-node edge counts and the ascending
    candidate order inside every receiver/species segment are identical to the
    reference. Energy, forces, stress and the floating geometry metadata use
    the cross-backend tolerance.
    """

    atoms = _wide_dimer_atoms()
    properties = ["energy", "forces", "stress"]
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    golden_sets = json.loads(
        (
            Path(__file__).resolve().parent
            / "data"
            / "edge_rebuild_focused_golden.json.fixture"
        ).read_text()
    )
    if native_symmetrix._kokkos_default_execution_space() == "Cuda":
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "automatic")
        golden = golden_sets["cuda"]
    else:
        from symmetrix import neighbor_graph

        # The host golden was captured with ASE. Matscipy preserves a
        # different within-receiver order for this same candidate graph.
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
        monkeypatch.setenv(
            neighbor_graph.NEIGHBOR_EDGE_ORDER_ENVIRONMENT_VARIABLE, "receiver-major"
        )
        monkeypatch.setattr(neighbor_graph, "neighbor_list", neighbor_list)
        golden = golden_sets["host"]
    staged = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        execution_pipeline="staged",
    )
    try:
        staged.calculate(atoms, properties=properties)
        results = {
            key: np.asarray(staged.results[key], dtype=np.float64).copy()
            for key in properties
        }
        stream = staged.evaluator._foundation_pipeline_active_stream_for_testing()
    finally:
        staged.evaluator = None
        del staged

    np.testing.assert_allclose(
        results["energy"], golden["results"]["energy"], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        results["forces"], golden["results"]["forces"], rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        results["stress"], golden["results"]["stress"], rtol=1e-4, atol=1e-6
    )
    for key in (
        "receiver_offsets",
        "neighbor_offsets",
        "active_counts",
        "compact_indices",
        "compact_rows",
        "packed_receivers",
        "pair_types",
        "original_edges",
        "r0_intervals",
        "r1_intervals",
    ):
        np.testing.assert_array_equal(
            np.asarray(stream[key]), np.asarray(golden["stream"][key])
        )
    receiver_offsets = np.asarray(stream["receiver_offsets"], dtype=np.int64)
    np.testing.assert_array_equal(
        np.diff(receiver_offsets),
        np.diff(np.asarray(golden["stream"]["receiver_offsets"], dtype=np.int64)),
    )
    np.testing.assert_allclose(
        np.asarray(stream["geometry"], dtype=np.float64),
        np.asarray(golden["stream"]["geometry"], dtype=np.float64),
        rtol=1e-5,
        atol=1e-6,
    )
    for key in ("r0_coordinates", "r1_coordinates"):
        np.testing.assert_allclose(
            np.asarray(stream[key], dtype=np.float64),
            np.asarray(golden["stream"][key], dtype=np.float64),
            rtol=1e-5,
            atol=1e-6,
        )
    for key in ("inverse_density0", "inverse_density1"):
        np.testing.assert_allclose(
            np.asarray(stream[key], dtype=np.float64),
            np.asarray(golden["stream"][key], dtype=np.float64),
            rtol=1e-4,
            atol=1e-6,
        )


def test_edge_rebuild_boundary_classification_matches_fill(
    two_layer_model_path,
):
    """Squared-threshold count and sqrt fill admit identical boundary edges."""

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    # The first vector has squared norm equal to the smallest double whose
    # correctly rounded sqrt is not below 4.5, so a plain `squared < 4.5*4.5`
    # classifier would admit it while the old sqrt classifier rejects it.
    vectors = [
        (1.7624958009159908, -2.103024955884664, 3.566636312645264),
        (4.5, 0.0, 0.0),
        (np.nextafter(4.5, -np.inf), 0.0, 0.0),
        (np.nextafter(4.5, np.inf), 0.0, 0.0),
        (3.0, 3.0, 1.5),
        (3.0, 3.0, np.nextafter(1.5, -np.inf)),
        (3.0, 3.0, np.nextafter(1.5, np.inf)),
    ]
    for offset in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
        scale = 4.5 / np.sqrt(3.0)
        vectors.append((scale, scale, scale + offset))
    positions = []
    symbols = []
    for index, vector in enumerate(vectors):
        base = np.array([20.0 + 30.0 * (index % 4), 20.0 + 30.0 * (index // 4), 20.0])
        positions.append(base)
        positions.append(base + np.asarray(vector, dtype=np.float64))
        symbols.extend(("H", "O"))
    atoms = Atoms(
        symbols="".join(symbols),
        positions=positions,
        cell=[240.0, 240.0, 240.0],
        pbc=False,
    )
    staged = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        execution_pipeline="staged",
    )
    try:
        staged.calculate(atoms, properties=["energy", "forces"])
        stream = staged.evaluator._foundation_pipeline_active_stream_for_testing()
    finally:
        staged.evaluator = None
        del staged
    receiver_offsets = np.asarray(stream["receiver_offsets"], dtype=np.int64)
    active_counts = np.asarray(stream["active_counts"], dtype=np.int64)
    neighbor_offsets = np.asarray(stream["neighbor_offsets"], dtype=np.int64)
    packed_receivers = np.asarray(stream["packed_receivers"], dtype=np.int64)
    nodes = int(stream["nodes"])
    active_types = int(stream["active_types"])
    stride = active_types + 1
    per_row = np.diff(receiver_offsets)
    np.testing.assert_array_equal(per_row, active_counts[:, :active_types].sum(axis=1))
    assert int(stream["edges"]) == int(per_row.sum())
    assert int(stream["edges"]) == int(active_counts[:, :active_types].sum())
    for row in range(nodes):
        for species in range(active_types):
            start = neighbor_offsets[row, species]
            end = neighbor_offsets[row, species + 1]
            assert end - start == active_counts[row, species]
            if end > start:
                np.testing.assert_array_equal(packed_receivers[start:end], row)
    assert stride > 0


def test_two_layer_pipeline_matches_the_tiled_whole_model(two_layer_model_path):
    """The two-layer staged route matches whole-module's dual-layer tiled plan.

    The single-layer cuda cell compares its staged route with whole-module's
    ``mh0-single-layer-tiled-v1``; this is the two-layer analogue. The
    reference is ``mh0-dual-layer-tiled-v1`` over the same model and atoms --
    whole-module's own fixed-workspace tiled route, tiles and tail batches
    included -- compared at the tolerance that cell uses for the same three
    results. The staged arm is the untiled staged walk on the device.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation pipeline CUDA tests require the CUDA execution space")
    atoms = _wide_dimer_atoms()
    properties = ["energy", "forces", "stress"]

    whole = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _debug_execution_plan="mh0-dual-layer-tiled-v1",
    )
    try:
        whole.calculate(atoms, properties=properties)
        assert whole.execution_plan["selected_id"] == "mh0-dual-layer-tiled-v1"
        reference = {key: np.array(whole.results[key], copy=True) for key in properties}
    finally:
        whole.evaluator = None
        del whole

    staged = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        execution_pipeline="staged",
    )
    try:
        staged.calculate(atoms, properties=properties)
        assert staged.execution_plan["selected_id"] == (
            "foundation-pipeline-v2-active-csr"
        )
        results = {key: np.array(staged.results[key], copy=True) for key in properties}
    finally:
        staged.evaluator = None
        del staged

    np.testing.assert_allclose(
        results["energy"], reference["energy"], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        results["forces"], reference["forces"], rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        results["stress"], reference["stress"], rtol=1e-4, atol=1e-6
    )
    for key in properties:
        difference = np.max(
            np.abs(
                np.asarray(results[key], dtype=float)
                - np.asarray(reference[key], dtype=float)
            )
        )
        print(
            f"two-layer staged against whole-module's tiled plan on the CUDA "
            f"device: {key} largest difference {float(difference):.3e}"
        )


@pytest.mark.parametrize("spelling", ["fixed-workspace", "tiled-plan"])
def test_two_layer_staged_tiled_deterministic_selection_is_refused_by_name_on_sm120(
    two_layer_model_path, spelling
):
    """The two-layer calculator refuses the tiled request behind the switch.

    The refusal precedes any session, so it is by name and no kernel
    behaviour is claimed; the two-layer model carries the same refusal as
    the single-layer one, for both spellings of the tiled request.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled requires a device backend")
    request = (
        {"use_tiled_execution": True}
        if spelling == "fixed-workspace"
        else {"_debug_execution_plan": "foundation-pipeline-v3-tiled"}
    )
    with pytest.raises(ValueError, match="does not take a fixed-workspace tiled plan"):
        Symmetrix(
            str(two_layer_model_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            execution_pipeline="staged",
            execution_deterministic=True,
            **request,
        )


def test_two_layer_staged_tiled_request_refuses_the_execution_observer_on_sm120(
    two_layer_model_path, two_layer_jit_cache, monkeypatch
):
    """The two-layer tiled request refuses an execution observer by name.

    The tiled arm drives the native walk directly and returns before the
    cursor arm's observer capture, so the calculator refuses the combination
    by name instead of silently capturing nothing -- the same refusal the
    single-layer tiled request carries.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled requires a device backend")
    from symmetrix.policy import PolicyAdmissionError

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(two_layer_jit_cache))
    tiled = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        execution_pipeline="staged",
        use_tiled_execution=True,
    )
    try:
        tiled.evaluator._set_factorized_observer(True)
        with pytest.raises(
            PolicyAdmissionError,
            match="the staged tiled walk serves no execution observer",
        ):
            tiled.calculate(_wide_dimer_atoms(), properties=["energy"])
    finally:
        tiled.evaluator = None
        del tiled


# The staged parameter-gradient device arm: the two-layer capture model the
# host parity was measured on, the same water atoms, and a CPU subprocess
# publishing the host staged groups for the device-against-host gate.
_GRADIENT_ATOMS_SPEC = {
    "symbols": "OH2",
    "positions": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    "cell": [12.0, 12.0, 12.0],
    "pbc": True,
}


@pytest.fixture(scope="module")
def staged_gradient_model_path(tmp_path_factory):
    output = tmp_path_factory.mktemp("staged-gradient-device") / "compact.json"
    output.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return output


def _gradient_atoms():
    return Atoms(
        _GRADIENT_ATOMS_SPEC["symbols"],
        positions=_GRADIENT_ATOMS_SPEC["positions"],
        cell=_GRADIENT_ATOMS_SPEC["cell"],
        pbc=_GRADIENT_ATOMS_SPEC["pbc"],
    )


def _device_gradients(model_path, *, dtype, execution_pipeline=None):
    kwargs = {"execution_pipeline": execution_pipeline} if execution_pipeline else {}
    calculator = Symmetrix(str(model_path), dtype=dtype, neighbor_skin=0.0, **kwargs)
    try:
        calculator.evaluator.set_execution_parameter_gradients(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_gradient_atoms(), properties=["energy", "forces"])
        result = calculator.evaluator.execution_parameter_gradients()
        assert result["ready"]
        return {
            group["name"]: np.asarray(group["values"]) for group in result["groups"]
        }
    finally:
        calculator.evaluator = None


_HOST_STAGED_GRADIENT_WORKER = r"""
import json
import sys

import numpy as np
from ase import Atoms

from symmetrix import Symmetrix

model_path, output_path, atoms_json = sys.argv[1:4]
spec = json.loads(atoms_json)
atoms = Atoms(
    spec["symbols"], positions=spec["positions"], cell=spec["cell"], pbc=spec["pbc"]
)
calculator = Symmetrix(
    model_path,
    dtype="float32",
    neighbor_skin=0.0,
    execution_pipeline="staged",
)
try:
    calculator.evaluator.set_execution_parameter_gradients(True, 256 * 1024 * 1024)
    calculator.calculate(atoms, properties=["energy", "forces"])
    result = calculator.evaluator.execution_parameter_gradients()
    assert result["ready"]
    np.savez(
        output_path,
        **{group["name"]: np.asarray(group["values"]) for group in result["groups"]},
    )
finally:
    calculator.evaluator = None
"""


def _host_staged_gradients(model_path, tmp_path):
    """The host staged groups of the same model and atoms, in a CPU subprocess."""

    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": str(Path(__file__).resolve().parent),
            "SYMMETRIX_BACKEND": "cpu",
        }
    )
    output_path = tmp_path / "host-staged-gradients.npz"
    subprocess.run(
        [
            sys.executable,
            "-c",
            _HOST_STAGED_GRADIENT_WORKER,
            str(model_path),
            str(output_path),
            json.dumps(_GRADIENT_ATOMS_SPEC),
        ],
        check=True,
        capture_output=True,
        env=environment,
    )
    with np.load(output_path) as result:
        return {name: np.asarray(result[name]) for name in result.files}


def test_staged_gradient_groups_match_whole_module_on_sm120(
    staged_gradient_model_path,
):
    """Every staged gradient group on the device matches whole-module there.

    The whole-module FP64 replay runs on the same CUDA backend, so this is
    the host parity gate executed on the device: the shared
    ``GRADIENT_TOLERANCE`` (rtol 1e-3, atol 1e-14) that the staged FP32
    walk measured against the whole-module FP64 reference on host (maxima
    7.5e-15 absolute and 1.9e-4 relative across the thirteen groups).
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation pipeline CUDA tests require the CUDA execution space")
    staged = _device_gradients(
        staged_gradient_model_path, dtype="float32", execution_pipeline="staged"
    )
    whole = _device_gradients(staged_gradient_model_path, dtype="float64")
    assert set(staged) == set(whole)
    for name, values in staged.items():
        np.testing.assert_allclose(
            values, whole[name], **GRADIENT_TOLERANCE, err_msg=name
        )


def test_staged_gradient_groups_match_the_host_staged_result_on_sm120(
    staged_gradient_model_path, tmp_path
):
    """The device staged groups match the host staged groups on the same atoms.

    Both routes are the same FP32 walk with the same FP64 host replay, so
    the comparison isolates the device walk's own rounding. It is measured,
    not inherited from the whole-module parity gate: the device staged
    route is not bitwise reproducible run to run (its force envelope is
    about 1e-8 absolute, DetGap's record), and the measured per-group
    maxima here are 4.6e-15 absolute and 1.1e-3 relative across the
    thirteen groups, so the gate keeps an order of magnitude over each:
    atol 1e-13 and rtol 1e-2.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation pipeline CUDA tests require the CUDA execution space")
    staged = _device_gradients(
        staged_gradient_model_path, dtype="float32", execution_pipeline="staged"
    )
    host = _host_staged_gradients(staged_gradient_model_path, tmp_path)
    assert set(staged) == set(host)
    for name, values in staged.items():
        np.testing.assert_allclose(
            values, host[name], rtol=1.0e-2, atol=1.0e-13, err_msg=name
        )


def test_tiled_device_graph_leaves_out_the_r1_tables_on_cuda(
    two_layer_path, dimer_atoms
):
    """A device-built graph under the tiled request carries no whole-module arrays.

    The tiled request and the native periodic preparation are the ones the
    route drives; the graph is read back through the metadata extents, so
    the assertion is the allocated list, not a device copy.
    """

    from foundation_stage_test_utils import _calculator
    from execution_test_utils import require_cuda_backend
    from test_staged_tiled_plan import _periodic_graph_inputs
    from test_staged_tiled_walk import _full_retention

    require_cuda_backend()
    calculator = _calculator(str(two_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(4)
        evaluator._set_use_tiled_execution(True)
        evaluator._prepare_periodic_factorized_graph(
            *_periodic_graph_inputs(evaluator, dimer_atoms)
        )
        extents = dict(evaluator.execution_prepared_graph_extents)
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()

    for key in (
        "r1_pair_types",
        "r1_active",
        "r1_spline_intervals",
        "r1_local_coordinates",
        "edge_types",
        "r0_edge_types",
        "neighbor_edges",
        "neighbor_offsets",
        "direct_source_edges",
    ):
        assert extents[key] == 0
    assert extents["neigh_indices"] > 0


@pytest.mark.cuda
def test_fp64_staged_calculator_loads_the_cuda_stage_set(tmp_path):
    """The staged FP64 bundle targets the loaded CUDA device in double precision.

    A load that silently fell back to a host or float32 stage set would
    qualify nothing: the calculator selects the loaded backend's stage
    target, the route's bundle carries the double evaluator's scalar pair,
    and the native manifest names the target of every loaded stage, so all
    three are asserted. Parity against whole-module ``dtype="float64"`` on
    the device is recorded in ``test_staged_fp64_parity.py``.
    """
    expected_target = _require_cuda_session_target()
    model_path = tmp_path / "fp64-cuda-stage-set.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = Atoms(
        "H2O",
        positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1]],
        cell=[12, 12, 12],
        pbc=True,
    )
    calculator = Symmetrix(
        str(model_path), dtype="float64", execution_pipeline="staged"
    )
    try:
        prepared = calculator._mh0_pipeline_prepared
        assert prepared is not None
        assert prepared.precision == "float64"
        assert prepared.scalar == (2, 8)
        assert set(prepared.records) == set(STAGE_ORDER)
        calculator.calculate(atoms, properties=["energy", "forces"])
        assert calculator.staged_target == expected_target
        report = dict(calculator.evaluator.foundation_pipeline_report)
        assert int(calculator.evaluator.factorized_fallback_evaluation_count) == 0
    finally:
        calculator.evaluator = None
        del calculator

    assert report["ready"] == "true"
    assert int(report["stage_launch_count"]) == len(STAGE_ORDER)
    manifest = json.loads(report["bundle_manifest"])
    assert manifest["target"] == expected_target
    assert set(manifest["stages"]) == set(STAGE_ORDER)
    assert {stage["target"] for stage in manifest["stages"].values()} == {
        expected_target
    }
    # The precision-aware device default: the FP64 bundle loads the
    # baseline r1_reverse body, whose 64-edge tile fits the 48 KiB CUDA
    # static shared window at double scalars.
    assert manifest["stages"]["r1_reverse"]["variant"] == "baseline"


def test_r1_reverse_device_default_is_precision_aware(tmp_path, monkeypatch):
    """The R1 reverse default follows the scalar size on a device target.

    The promoted device default ``packed_edge`` body tiles 128 edges and its
    per-edge shared struct doubles with the scalar, so at scalar size 8 its
    63,488 static shared bytes exceed the 48 KiB CUDA window (ptxas
    ``0xf800`` > ``0xc000`` max) and the bundle cannot build; the declared
    ``baseline`` body (tile 64) fits at every precision. The default for a
    device target is therefore precision-aware: ``baseline`` at scalar size
    8, the promoted table unchanged at scalar size 4 and on the host target,
    and an explicit ``stage_variants`` request for ``r1_reverse`` never
    silently replaced. One function loops over the cases because ``conftest``
    keeps only the first parametrisation id in the default profile. The
    resolved map is captured at the stage-set resolver seam, so the
    admission itself is pinned without compiling stage bodies; the loaded
    manifest's variant on the device is pinned by
    ``test_fp64_staged_calculator_loads_the_cuda_stage_set``.
    """

    import symmetrix.foundation_pipeline_artifact as artifact
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_pipeline_module,
    )
    from symmetrix.foundation_pipeline_stages import (
        DEFAULT_STAGE_VARIANTS,
        HOST_STAGE_VARIANTS,
    )
    from symmetrix.jit_prepare_native import native_enabled

    assert native_enabled(), "the production prepare route is the native engine"

    model_path = tmp_path / "fp64-variant-selection.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    model_data = json.loads(model_path.read_text())

    captured = {}

    def _capture_selection(evaluator, data, **kwargs):
        captured.update(kwargs["variants"])
        return {"status": "not-ready", "reason": "selection captured"}

    monkeypatch.setattr(artifact, "resolve_foundation_stage_set", _capture_selection)

    cases = (
        ("float64", "sm_120", None, "baseline"),
        ("float32", "sm_120", None, DEFAULT_STAGE_VARIANTS["r1_reverse"]),
        ("float64", "host", None, HOST_STAGE_VARIANTS["r1_reverse"]),
        ("float32", "host", None, HOST_STAGE_VARIANTS["r1_reverse"]),
        ("float64", "sm_120", "packed_edge", "packed_edge"),
    )
    for precision, target, explicit, expected in cases:
        captured.clear()
        stage_variants = None if explicit is None else {"r1_reverse": explicit}
        # The precision is explicit and the resolver is captured, so the
        # evaluator stand-in is never consulted before the refusal below.
        with pytest.raises(RuntimeError, match="selection captured"):
            prepare_foundation_pipeline_module(
                object(),
                model_data,
                stage_variants=stage_variants,
                target=target,
                precision=precision,
            )
        assert captured["r1_reverse"] == expected, (precision, target, explicit)
    # The calculator's production route resolves its device default through
    # the prepare engine's recipe selection, so the same rule is pinned
    # there: the FP64 device map carries the baseline body, the FP32 device
    # map the promoted table, and the host map the host table.
    from symmetrix.prepare import _stage_selection

    selection_cases = (
        ("MACE", "cuda", "float64", "baseline"),
        ("MACE", "cuda", "float32", DEFAULT_STAGE_VARIANTS["r1_reverse"]),
        ("MACE", "host", "float64", HOST_STAGE_VARIANTS["r1_reverse"]),
    )
    for model_type, backend, precision, expected in selection_cases:
        _, variants = _stage_selection(model_type, backend, precision=precision)
        assert variants["r1_reverse"] == expected, (model_type, backend, precision)


def test_two_layer_staged_tiled_alchemical_matches_untiled_on_sm120(
    two_layer_model_path, two_layer_jit_cache, monkeypatch
):
    """Two-layer staged tiled alchemical runs on sm_120 in FP32 and FP64.

    Sweeps receiver tile limits (2, 4, 8), verifies untiled-staged parity for
    energy, per-atom energies, forces, and stress, verifies ``set_fractions``
    updates, and pins exact ``workspace_estimate_bytes == measured_workspace_bytes``.
    """

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation-pipeline-v3-tiled CUDA test requires CUDA backend")
    from symmetrix.mace_alchemical import ElementMixture

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(two_layer_jit_cache))
    atoms = _wide_dimer_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    for dtype in ("float32", "float64"):
        atol = 1.0e-11 if dtype == "float64" else 5.0e-4
        rtol = 1.0e-10 if dtype == "float64" else 2.0e-4
        ref_mix = ElementMixture("O", {"O": 0.35, "H": 0.65})
        untiled = Symmetrix(
            str(two_layer_model_path),
            dtype=dtype,
            streamed_edges="direct",
            execution_profile="capacity",
            neighbor_skin=0.0,
            execution_pipeline="staged",
            alchemical=ref_mix,
        )
        try:
            untiled.calculate(atoms, properties=properties)
            ref_a = {k: np.array(untiled.results[k], copy=True) for k in properties}
            ref_mix.set_fractions({"O": 0.80, "H": 0.20})
            untiled.calculate(atoms, properties=properties)
            ref_b = {k: np.array(untiled.results[k], copy=True) for k in properties}
        finally:
            untiled.evaluator = None
            del untiled

        for receiver_limit in (2, 4, 8):
            mix = ElementMixture("O", {"O": 0.35, "H": 0.65})
            tiled = Symmetrix(
                str(two_layer_model_path),
                dtype=dtype,
                streamed_edges="direct",
                execution_profile="capacity",
                neighbor_skin=0.0,
                execution_pipeline="staged",
                use_tiled_execution=True,
                alchemical=mix,
            )
            try:
                tiled.evaluator._set_single_layer_workspace_receiver_limit_for_testing(
                    receiver_limit
                )
                tiled.calculate(atoms, properties=properties)
                report = dict(tiled.evaluator.foundation_pipeline_report)
                assert report["plan"] == "foundation-pipeline-v3-tiled"
                assert report["weights_active"] == "true"
                estimate = int(report["workspace_estimate_bytes"])
                measured = int(report["measured_workspace_bytes"])
                assert estimate > 0 and estimate == measured
                for key in properties:
                    np.testing.assert_allclose(
                        tiled.results[key],
                        ref_a[key],
                        rtol=rtol,
                        atol=atol,
                        err_msg=f"sm_120 {dtype} limit={receiver_limit} mixA {key}",
                    )
                mix.set_fractions({"O": 0.80, "H": 0.20})
                tiled.calculate(atoms, properties=properties)
                report_b = dict(tiled.evaluator.foundation_pipeline_report)
                assert int(report_b["workspace_estimate_bytes"]) == int(
                    report_b["measured_workspace_bytes"]
                )
                for key in properties:
                    np.testing.assert_allclose(
                        tiled.results[key],
                        ref_b[key],
                        rtol=rtol,
                        atol=atol,
                        err_msg=f"sm_120 {dtype} limit={receiver_limit} mixB {key}",
                    )
            finally:
                tiled.evaluator = None
                del tiled
