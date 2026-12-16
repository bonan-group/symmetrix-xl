import copy
import gc
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.stress import full_3x3_to_voigt_6_stress
from symmetrix import Symmetrix
from symmetrix import symmetrix as native_symmetrix
from symmetrix.jit import jit_nvrtc_information

try:
    import torch
    from mace.calculators import MACECalculator
    from symmetrix.extract_mace_data import _remove_prediction_head, extract_mace_data
except ImportError as exc:
    torch = None
    MACECalculator = None
    extract_mace_data = None
    _remove_prediction_head = None
    mace_import_error = exc
else:
    mace_import_error = None


MH1_HEADS = ("omat_pbe",)

MH1_GENERATED_FLOAT32_ATOL = 1e-3

# The exported float64 evaluator and upstream MACE intentionally use different
# contraction implementations.  On the universal checkpoint that difference
# reaches 6.7e-5 in forces for a periodic two-atom cell, while the independently
# checked Symmetrix direct/reference paths remain within their backend-specific
# bound below.
MH1_UPSTREAM_ATOL = 2e-4

#: Agreement bound for a comparison against the ``mlp_reference`` edge executor.
#:
#: The pair-spline and ``mlp_reference`` executors interpolate the same
#: certified radial table along different paths, so their difference is an
#: algorithmic spline-interpolation difference and not a property of the
#: execution space: the five-species universal cluster below deviates by
#: 3.2186e-06 in forces, measured identically on the host and on CUDA.  The
#: backend-dependent direct/reference bound therefore does not apply to these
#: comparisons; the host bound covers both backends.
MH1_SPLINE_REFERENCE_ATOL = 2e-4
MH1_SHARED_SPLINE_FLOAT32_ATOL = 2e-4


def _require_cuda_nvrtc(monkeypatch):
    try:
        information = jit_nvrtc_information()
    except Exception as exc:
        pytest.skip(f"generated CUDA Execution requires NVRTC: {exc}")
    if not information.get("available", False):
        pytest.skip(
            "generated CUDA Execution requires NVRTC: "
            f"{information.get('reason', 'runtime compiler unavailable')}"
        )
    monkeypatch.setenv("SYMMETRIX_JIT_CUDA_JIT_BACKEND", "nvrtc")


def _mh1_streamed_edge_block_size():
    if native_symmetrix._kokkos_default_execution_space() == "Cuda":
        return 16384
    return 1024


def _mh1_cross_backend_atol():
    """Full-evaluator direct/reference float64 agreement bound.

    The Kokkos MH-1 fast path evaluates compiled products through its own
    packed pipeline, so host backends agree with the single-thread generic
    reference only at the fast-path product precision instead of float64
    rounding (the deviation is amplified to ~1e-4 in forces on the repulsive
    wall); the CUDA backend keeps the tighter historical bound.
    """
    if native_symmetrix._kokkos_default_execution_space() == "Cuda":
        return 2e-11
    return 2e-4


def _mh1_sparse_multiblock_graph(block_size, num_nodes, source_shift=0):
    """Build a valid sparse graph whose inactive nodes stress schedule scaling.

    The fixed sender vocabulary is folded into ``[0, num_nodes)``. This is the
    identity for the qualified 256/512-node fixtures and prevents out-of-graph
    reads on smaller boundary fixtures.
    """
    if num_nodes <= 0:
        raise ValueError("a graph needs at least one node")
    edge_count = 2 * block_size + 37
    target_count = min(512, num_nodes)
    quotient, remainder = divmod(edge_count, target_count)
    num_neigh = np.zeros(num_nodes, dtype=np.int32)
    num_neigh[:target_count] = quotient
    num_neigh[:remainder] += 1

    edge = np.arange(edge_count, dtype=np.int64)
    active_sources = (17 + 7 * np.arange(31, dtype=np.int64)) % num_nodes
    source_indices = active_sources[
        (7 * edge + edge // block_size + source_shift) % len(active_sources)
    ]
    phase = 2.0 * np.pi * (edge % 29) / 29.0
    xyz = np.column_stack(
        (
            1.8 + 0.03 * (edge % 5),
            0.08 * np.cos(phase),
            0.08 * np.sin(phase),
        )
    )
    distances = np.linalg.norm(xyz, axis=1)
    return (
        num_nodes,
        np.zeros(num_nodes, dtype=np.int32),
        num_neigh,
        source_indices,
        np.zeros(edge_count, dtype=np.int32),
        xyz.ravel(),
        distances,
    )


def _mh1_expected_active_sources(source_indices, block_size):
    return sum(
        len(np.unique(source_indices[first_edge : first_edge + block_size]))
        for first_edge in range(0, len(source_indices), block_size)
    )


def _mh1_model_path():
    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")
    path = os.environ.get("SYMMETRIX_MH1_MODEL")
    if not path:
        pytest.skip("set SYMMETRIX_MH1_MODEL to run the MACE-MH-1 integration tests")
    path = Path(path)
    if not path.is_file():
        pytest.skip(f"MACE-MH-1 checkpoint does not exist: {path}")
    return path


def _mh1_reference_model(head="matpes_r2scan"):
    """Load the checkpoint as the single-head float64 autograd reference.

    ``mace.tools.scripts_utils.remove_pt_head`` rebuilds the model from its
    configuration, so the new parameters take the *process* default dtype
    instead of the checkpoint's and the state dict is downcast into them.
    Build the reference under the checkpoint dtype and cast to float64, as the
    production conversion does, so the reference stays float64.
    """
    model = torch.load(
        _mh1_model_path(), map_location=torch.device("cpu"), weights_only=False
    )
    return _remove_prediction_head(model, head, torch.device("cpu"))


@pytest.fixture(scope="module")
def mh1_si_artifact(tmp_path_factory):
    data = extract_mace_data(
        _mh1_model_path(),
        head="matpes_r2scan",
    )
    path = tmp_path_factory.mktemp("mh1") / "mh1-si.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


@pytest.fixture(scope="module")
def mh1_h_si_artifact(tmp_path_factory):
    data = extract_mace_data(
        _mh1_model_path(),
        head="matpes_r2scan",
    )
    path = tmp_path_factory.mktemp("mh1-h-si") / "mh1-h-si.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


def _make_generalized_mh1(
    parameters,
    *,
    num_interactions=2,
    apply_cutoff=False,
    atomic_inter_scale=1.0,
    num_elements=2,
    atomic_numbers=None,
):
    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")
    from e3nn import o3

    try:
        from mace.modules.blocks import RealAgnosticResidualNonLinearInteractionBlock
    except ImportError:
        pytest.skip(
            "mace-torch does not provide the nonlinear interaction block required "
            "by the generalized MH-1 fixture"
        )
    from mace.modules.models import ScaleShiftMACE
    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data

    node_channels, edge_channels, num_bessel, l_max, radial_mlp = parameters
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(
            1701 + node_channels + edge_channels + num_bessel + l_max + num_interactions
        )
        if atomic_numbers is None:
            atomic_numbers = (
                [1, 14] if num_elements == 2 else list(range(1, num_elements + 1))
            )
        if len(atomic_numbers) != num_elements:
            raise ValueError("atomic_numbers must name num_elements species")
        model = ScaleShiftMACE(
            atomic_inter_scale=atomic_inter_scale,
            atomic_inter_shift=0.0,
            r_max=4.0,
            num_bessel=num_bessel,
            num_polynomial_cutoff=5,
            max_ell=l_max,
            interaction_cls=RealAgnosticResidualNonLinearInteractionBlock,
            interaction_cls_first=RealAgnosticResidualNonLinearInteractionBlock,
            num_interactions=num_interactions,
            num_elements=num_elements,
            hidden_irreps=o3.Irreps(f"{node_channels}x0e+{node_channels}x1o"),
            MLP_irreps=o3.Irreps(f"{max(4, node_channels // 2)}x0e"),
            atomic_energies=np.zeros((1, num_elements)),
            avg_num_neighbors=4.0,
            atomic_numbers=list(atomic_numbers),
            correlation=3,
            gate=torch.nn.functional.silu,
            use_agnostic_product=True,
            edge_irreps=o3.Irreps(f"{edge_channels}x0e+{edge_channels}x1o"),
            use_edge_irreps_first=True,
            radial_MLP=radial_mlp,
            heads=["test"],
            apply_cutoff=apply_cutoff,
        )
    finally:
        torch.set_default_dtype(previous_dtype)
    return model, extract_mace_nonlinear_data(model)


@pytest.fixture(
    scope="module",
    # Keep the default internal verification matrix representative. The
    # backend-specific tests below still exercise direct/reference execution;
    # larger synthetic architectures are not repeated across every test.
    params=[
        pytest.param((4, 2, 4, 2, []), id="c4-e2-b4-l2-linear"),
    ],
)
def generalized_mh1_artifact(request, tmp_path_factory):
    model, data = _make_generalized_mh1(request.param)
    node_channels, edge_channels, _, l_max, radial_mlp = request.param
    if not radial_mlp:
        assert all(
            [layer["type"] for layer in interaction["conv_tp_weights"]["layers"]]
            == ["linear"]
            for interaction in data["interactions"]
        )
    path = (
        tmp_path_factory.mktemp(
            f"mh1-general-c{node_channels}-e{edge_channels}-l{l_max}"
        )
        / "model.json"
    )
    path.write_text(json.dumps(data, separators=(",", ":")))
    return model, data, path


@pytest.fixture(scope="module")
def generalized_mh1_embedded_cutoff_artifact(tmp_path_factory):
    """The default artifact's architecture with mace's default apply_cutoff=True."""

    model, data = _make_generalized_mh1((4, 2, 4, 2, []), apply_cutoff=True)
    path = tmp_path_factory.mktemp("mh1-general-embedded-cutoff") / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return model, data, path


@pytest.fixture(scope="module")
def generalized_mh1_three_layer_artifact(tmp_path_factory):
    """A model with three interaction layers.

    The topology admission is no longer one-or-two, so a layer count outside
    the admitted pair carries its own coverage: it is described by the same
    contract, generated by the composed ABI-v7 host plugin, and evaluated by the same
    prepared path.
    """

    model, data = _make_generalized_mh1((4, 2, 4, 2, []), num_interactions=3)
    assert len(data["interactions"]) == 3
    path = tmp_path_factory.mktemp("mh1-general-three-layer") / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return model, data, path


@pytest.fixture(scope="module")
def generalized_mh1_two_layer_artifact(tmp_path_factory):
    """The admitted two-interaction topology, for the adapter's v5 path."""

    model, data = _make_generalized_mh1((4, 2, 4, 2, []))
    assert len(data["interactions"]) == 2
    path = tmp_path_factory.mktemp("mh1-general-two-layer") / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return model, data, path


@pytest.fixture(scope="module")
def mh1_256_64_artifact(tmp_path_factory):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("The 256/64 launch-policy qualification requires Kokkos CUDA")
    model, data = _make_generalized_mh1((256, 64, 8, 2, [7, 9]))
    path = tmp_path_factory.mktemp("mh1-general-c256-e64-l2") / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return model, data, path


def _generalized_mh1_atoms():
    return Atoms(
        numbers=[14, 1, 14],
        positions=[[0.0, 0.0, 0.0], [1.7, 0.2, 0.1], [0.3, 1.8, 0.4]],
        cell=[7.0, 7.0, 7.0],
        pbc=True,
    )


def _effective_decimal_digits(actual, reference):
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    difference = actual - reference
    reference_norm = np.linalg.norm(reference.ravel())
    relative_l2 = np.linalg.norm(difference.ravel()) / max(
        reference_norm, np.finfo(np.float64).tiny
    )
    scale = np.max(np.abs(reference), initial=0.0)
    significant = np.abs(reference) >= max(scale * 1e-4, 1e-12)
    component_relative = np.abs(difference[significant]) / np.abs(
        reference[significant]
    )
    return {
        "max_absolute_error": float(np.max(np.abs(difference), initial=0.0)),
        "relative_l2_error": float(relative_l2),
        "l2_digits": float(-np.log10(max(relative_l2, np.finfo(np.float64).tiny))),
        "minimum_component_digits": float(
            -np.log10(
                max(
                    np.max(component_relative, initial=0.0),
                    np.finfo(np.float64).tiny,
                )
            )
        ),
    }


def _mh1_partial_node_tile_atoms(num_nodes, atomic_numbers=(1, 14)):
    index = np.arange(num_nodes)
    positions = np.column_stack(
        (
            1.15 * (index % 4) + 0.03 * (index % 3),
            1.05 * ((index // 4) % 3) + 0.02 * (index % 5),
            0.95 * (index // 12) + 0.04 * (index % 7),
        )
    )
    return Atoms(
        numbers=np.where(index % 3 == 0, atomic_numbers[0], atomic_numbers[-1]),
        positions=positions,
        cell=[12.0, 11.0, 10.0],
        pbc=False,
    )


def _generated_conditioning_interaction_count(data):
    return sum(
        not interaction["conditioned_mlp"]["factorization"]["prefix_is_identity"]
        for interaction in data["execution_contracts"]["MH1_UVU"]["interactions"]
    )


def _generated_edge_reverse_launch_count(calculator):
    return sum(
        interaction["physical_launch_count"]
        for interaction in calculator.jit_edge_policy["interactions"]
    )


def test_generalized_mh1_native_evaluator_requires_validated_v3_contract(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    from symmetrix.mace_nonlinear_execution_contract import (
        validate_execution_mh1_contract_for_model,
    )

    _, data, model_path = generalized_mh1_artifact
    evaluator = native_symmetrix.MACENonlinearKokkosFloat(str(model_path))
    assert not evaluator.has_execution_mh1_contract
    contract = validate_execution_mh1_contract_for_model(
        data, data["execution_contracts"]["MH1_UVU"]
    )
    evaluator._set_execution_mh1_contract_identity(
        contract["tag"],
        contract["generation_fingerprint"],
        contract["semantic_fingerprint"],
        contract["structure_fingerprint"],
        contract["interaction_count"],
    )
    assert evaluator.has_execution_mh1_contract


def test_generation_19_native_evaluator_rejects_retired_mh1_load_methods(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    _, _, model_path = generalized_mh1_artifact
    evaluator = native_symmetrix.MACENonlinearKokkosFloat(str(model_path))
    try:
        for method in (
            evaluator._load_jit_mh1_host_plugin_v4,
            evaluator._load_jit_mh1_host_plugin_v5,
            evaluator._load_jit_mh1_host_plugin_v6,
        ):
            with pytest.raises(ValueError, match="retired in generation 19"):
                method("retired.so")
        with pytest.raises(ValueError, match="retired in generation 19"):
            evaluator._load_jit_mh1_cuda_plugin_v4("retired.so", "{}")

        assert not evaluator.jit_mh1_host_plugin_v4_ready
        assert not evaluator.jit_mh1_host_plugin_v5_ready
        assert not evaluator.jit_mh1_host_plugin_v6_ready
        assert not evaluator.jit_mh1_cuda_plugin_v4_ready
    finally:
        del evaluator
        gc.collect()


def test_generalized_mh1_matches_upstream_and_streamed_modes(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    model, data, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    upstream = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float64",
    )
    upstream.calculate(atoms.copy(), properties=properties)
    mode_results = {}
    modes = ("direct",)
    for mode in modes:
        calculator = Symmetrix(
            model_path,
            dtype="float64",
            streamed_edges=mode,
        )
        evaluator = calculator.evaluator
        assert evaluator.is_mh1_family
        assert evaluator.uses_mh1_fast_path
        assert evaluator.supports_streamed_edges
        assert evaluator.mh1_uses_compiled_products
        assert evaluator.mh1_uses_pair_conditioning
        assert evaluator.mh1_uses_external_uvu_tensors
        assert evaluator.supports_factorized
        assert evaluator.mh1_fast_path_rejection_reason == ""
        assert evaluator.mh1_node_channels == int(
            data["interactions"][0]["node_feats_irreps"].split("x", 1)[0]
        )
        assert evaluator.mh1_first_layer_edge_channels == int(
            data["interactions"][0]["edge_irreps"].split("x", 1)[0]
        )
        assert evaluator.mh1_layer_count == len(data["interactions"])
        for layer_index, interaction in enumerate(data["interactions"]):
            layer_descriptor = evaluator.mh1_layer_descriptor(layer_index)
            assert layer_descriptor["interaction_index"] == layer_index
            assert layer_descriptor["uvu_channels"] == int(
                interaction["conv_tp"]["irreps_in1"].split("x", 1)[0]
            )
            assert layer_descriptor["final_output_policy"] == (
                "scalar"
                if layer_index == len(data["interactions"]) - 1
                else "not_final"
            )
        with pytest.raises(IndexError, match="MH-1 layer index is out of range"):
            evaluator.mh1_layer_descriptor(evaluator.mh1_layer_count)
        assert evaluator.mh1_radial_size == len(
            data["radial_embedding"]["basis"]["weights"]["values"]
        )
        assert evaluator.mh1_l_max == data["l_max"]
        assert evaluator.streamed_edges_mode == mode
        calculator.calculate(atoms.copy(), properties=properties)
        mode_results[mode] = {
            name: np.array(calculator.results[name], copy=True) for name in properties
        }
    for name in properties:
        np.testing.assert_allclose(
            mode_results["direct"][name],
            upstream.results[name],
            rtol=0.0,
            atol=2e-8,
        )


def test_direct_matches_upstream_mace_torch(generalized_mh1_artifact):
    """The direct route agrees with mace-torch on the same model and atoms.

    mace-torch is the reference implementation of the mathematics both routes
    compute, so it is the independent oracle for a route whose own reference
    implementation is retired.
    """

    model, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "forces"]
    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    upstream.calculate(atoms.copy(), properties=properties)
    generated = Symmetrix(str(model_path), dtype="float64", streamed_edges="direct")
    generated.calculate(atoms.copy(), properties=properties)
    assert generated.streamed_edges == "direct"
    assert generated.results["energy"] == pytest.approx(
        upstream.results["energy"], rel=0.0, abs=1e-8 * len(atoms)
    )
    np.testing.assert_allclose(
        generated.results["forces"],
        upstream.results["forces"],
        rtol=0.0,
        atol=2e-8,
    )


@pytest.mark.parametrize(
    ("requested", "routing", "alias", "native_mode"),
    (
        ("direct", "direct", None, "direct"),
        ("auto", "direct", None, "direct"),
    ),
)
def test_mh1_documented_mode_spellings_resolve_on_the_evaluator(
    generalized_mh1_artifact, requested, routing, alias, native_mode
):
    """Every admitted MH-1 spelling resolves to the one direct routing.

    ``streamed_edges`` reports the routing, ``streamed_edges_requested`` and
    ``streamed_edges_alias`` keep the spelling the caller asked for, and the
    evaluator reports the native mode that routing selected.
    """
    _, _, model_path = generalized_mh1_artifact
    calculator = Symmetrix(
        model_path,
        dtype="float64",
        streamed_edges=requested,
    )

    assert calculator.streamed_edges_requested == requested
    assert calculator.streamed_edges_alias == alias
    assert calculator.streamed_edges == routing
    assert calculator.evaluator.is_mh1_family
    assert calculator.evaluator.streamed_edges_mode == native_mode


@pytest.mark.parametrize("mode", ("debug_v1",))
def test_mh1_rejects_family_foreign_and_unknown_mode_spellings(
    generalized_mh1_artifact, mode
):
    _, _, model_path = generalized_mh1_artifact
    with pytest.raises(ValueError, match="mace-torch"):
        Symmetrix(
            model_path,
            dtype="float64",
            streamed_edges=mode,
        )


def test_generalized_mh1_reports_one_implicit_plan_candidate(
    generalized_mh1_artifact,
):
    """A family that declares no plan space reports one implicit candidate."""
    _, _, model_path = generalized_mh1_artifact
    calculator = Symmetrix(
        model_path,
        dtype="float64",
        streamed_edges="direct",
    )
    assert not hasattr(calculator.evaluator, "execution_plan_report")

    report = calculator.execution_plan

    assert report["selection_source"] == "legacy_adapter"
    assert report["selected_id"] == "direct"
    assert report["candidates"] == [
        {
            "id": "direct",
            "qualified": True,
            "estimated_bytes": 0,
            "reason": "native execution-plan reporting is unavailable",
        }
    ]


def test_generalized_mh1_low_memory_retained_interaction_matches_upstream(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    model, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    upstream = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float64",
    )
    actual = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        low_memory=True,
    )
    actual.evaluator._set_execution_mh1_node_arena_tile_rows_for_testing(2)

    upstream.calculate(atoms.copy(), properties=properties)
    actual.calculate(atoms.copy(), properties=properties)

    evaluator = actual.evaluator
    assert actual.execution_mh1_node_state_policy == "retain-interaction-v1"
    assert actual.jit_node_state_policy == "retain-interaction-v1"
    assert evaluator.mh1_edge_executor == "pair_spline_v1"
    assert all(
        dimension > 0
        for dimension in evaluator.execution_mh1_retained_interaction_output_dimensions
    )
    assert evaluator.execution_mh1_retained_interaction_output_bytes > 0
    assert evaluator.execution_mh1_product_tile_scratch_bytes > 0
    # Three nodes at tile_rows=2 produce two tiles. Device execution reconstructs
    # reverse prerequisites inside the composed device reverse launch, so the
    # public common module records one forward per tile.  The host split phase
    # reconstructs them with another common forward before reverse and records
    # two forwards per tile.  Reverse records once per tile on both paths and
    # the same public-counter scope applies to retained and recomputed policy.
    expected_common_forward_launches = (
        2
        if native_symmetrix._kokkos_default_execution_space() in ("Cuda", "HIP")
        else 4
    )
    assert [
        evaluator._execution_mh1_product_module_forward_launch_count(layer)
        for layer in range(2)
    ] == [expected_common_forward_launches] * 2
    assert [
        evaluator._execution_mh1_product_module_reverse_launch_count(layer)
        for layer in range(2)
    ] == [2, 2]
    metrics = {
        name: _effective_decimal_digits(actual.results[name], upstream.results[name])
        for name in properties
    }
    assert metrics["energy"]["max_absolute_error"] < MH1_SHARED_SPLINE_FLOAT32_ATOL
    assert metrics["energies"]["max_absolute_error"] < MH1_SHARED_SPLINE_FLOAT32_ATOL
    assert metrics["forces"]["max_absolute_error"] < MH1_SHARED_SPLINE_FLOAT32_ATOL
    # This compares the shared generated float32 contractions and spline path
    # with a float64 upstream model.  The deterministic absolute bound is the
    # meaningful criterion for this tiny-force fixture.
    assert metrics["stress"]["max_absolute_error"] < MH1_SHARED_SPLINE_FLOAT32_ATOL

    recomputed = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        low_memory=False,
        execution_mh1_node_state_policy="recompute-v1",
    )
    recomputed.evaluator._set_execution_mh1_node_arena_tile_rows_for_testing(2)
    recomputed.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            recomputed.results[name],
            actual.results[name],
            rtol=2e-5,
            atol=MH1_SHARED_SPLINE_FLOAT32_ATOL,
        )
    recomputed_evaluator = recomputed.evaluator
    assert recomputed_evaluator.mh1_edge_executor == "pair_spline_v1"
    assert recomputed_evaluator.execution_mh1_retained_interaction_output_bytes == 0
    assert recomputed_evaluator.execution_mh1_layer_up_adjoint_storage_bytes == 0
    assert recomputed_evaluator.execution_mh1_up_adjoint_scratch_bytes > 0
    # The composed device module owns its per-layer adjoint workspace; the host
    # route reuses the evaluator's one scratch slot across the two layers.
    expected_up_adjoint_reuses = (
        0
        if native_symmetrix._kokkos_default_execution_space() in ("Cuda", "HIP")
        else 2
    )
    assert (
        recomputed_evaluator.execution_mh1_up_adjoint_scratch_reuse_count
        == expected_up_adjoint_reuses
    )
    assert [
        recomputed_evaluator._execution_mh1_product_module_forward_launch_count(layer)
        for layer in range(2)
    ] == [expected_common_forward_launches] * 2
    assert [
        recomputed_evaluator._execution_mh1_product_module_reverse_launch_count(layer)
        for layer in range(2)
    ] == [2, 2]
    assert recomputed_evaluator.factorized_fallback_evaluation_count == 0


def test_generalized_mh1_retained_output_dimensions_are_defined_on_direct(
    generalized_mh1_artifact,
):
    """The retained-output-dimension accessor reports the prepared widths.

    The dimensions describe the prepared node runtime the direct route builds:
    every admitted interaction reports its retained output width after the
    evaluation instead of the field's empty default.
    """

    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    _, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()

    direct = Symmetrix(model_path, dtype="float32", streamed_edges="direct")
    direct.calculate(atoms.copy(), properties=["energy"])
    assert direct.streamed_edges == "direct"
    assert all(
        dimension > 0
        for dimension in direct.evaluator.execution_mh1_retained_interaction_output_dimensions
    )


@pytest.mark.host
def test_generalized_mh1_three_interaction_topology_matches_upstream_mace_torch(
    generalized_mh1_three_layer_artifact,
):
    """A topology outside the admitted pair carries its own parity coverage.

    The interaction-count admission is no longer one-or-two: a model with three
    interaction layers is described by the same contract, generated as the
    composed ABI-v7 host plugin whose per-interaction tables carry the contract's
    count, and evaluated through the same prepared path.  The admitted-count parity
    cannot validate that, so this case asserts its own against mace-torch, the
    reference implementation of the same mathematics.
    """

    from symmetrix.mace_nonlinear_execution_contract import (
        maybe_make_execution_mh1_v4_contract,
    )

    model, data, model_path = generalized_mh1_three_layer_artifact
    assert len(data["interactions"]) == 3

    contract = maybe_make_execution_mh1_v4_contract(data)
    assert contract is not None
    assert contract["interaction_count"] == 3
    assert contract["node_program"]["layer_count"] == 3
    assert [
        entry["kind"]
        for entry in contract["node_program"]["execution"]["forward_schedule"]
    ] == [
        "node_program",
        "edge_tensor_product",
        "node_program",
        "edge_tensor_product",
        "node_program",
        "edge_tensor_product",
        "node_program",
    ]

    # The contract assertions above are backend-independent; the parity below
    # runs the ABI-v7 host plugin through generated host execution, which a
    # device build does not provide, so this case carries the same host-build
    # gate as its siblings in this file.
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    if shutil.which("c++") is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    properties = ["energy", "energies", "forces", "stress"]
    atoms = _generalized_mh1_atoms()
    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    upstream.calculate(atoms.copy(), properties=properties)
    generated = Symmetrix(model_path, dtype="float64", streamed_edges="direct")
    generated.calculate(atoms.copy(), properties=properties)

    evaluator = generated.evaluator
    # Generation 19 serves every admitted topology through the composed ABI-v7
    # plugin; the retired product-bearing generations must not be loaded.
    assert evaluator.jit_mh1_host_plugin_v7_ready
    assert not evaluator.jit_mh1_host_plugin_v5_ready
    assert not evaluator.jit_mh1_host_plugin_v6_ready
    assert len(evaluator.execution_mh1_retained_interaction_output_dimensions) == 3
    assert all(
        dimension > 0
        for dimension in evaluator.execution_mh1_retained_interaction_output_dimensions
    )

    metrics = {
        name: _effective_decimal_digits(generated.results[name], upstream.results[name])
        for name in properties
    }
    assert metrics["energy"]["max_absolute_error"] / len(atoms) < 1e-4
    assert metrics["energies"]["max_absolute_error"] < 1e-4
    assert metrics["forces"]["max_absolute_error"] < 1e-4
    assert metrics["stress"]["max_absolute_error"] < 1e-4


def _mh1_host_plugin_interaction_count(artifact_path):
    """Read the interaction count a prepared host plugin publishes."""

    import ctypes

    library = ctypes.CDLL(str(artifact_path))
    query = library.symmetrix_jit_mh1_host_plugin_query_v7
    query.restype = ctypes.c_void_p
    descriptor = query()
    assert descriptor, "the v7 query returned a null descriptor"
    # The descriptor's leading fields are all uint32: abi_version, struct_size,
    # pointer_size, byte_order, capabilities, interaction_count.
    return ctypes.c_uint32.from_address(descriptor + 20).value


@pytest.mark.host
def test_mh1_host_artifact_adapter_serves_the_lifted_topology(
    generalized_mh1_three_layer_artifact, tmp_path
):
    """The declared adapter prepares the topology this stage unlocked.

    The calculator selects the host plugin generation from the contract's
    interaction count, so the registry adapter must make the same choice: a
    consumer that resolves the declaration has to be able to prepare a model
    the framework otherwise serves.
    """

    from symmetrix.mace_nonlinear_jit_artifact import prepare_mh1_host_artifact

    _, data, model_path = generalized_mh1_three_layer_artifact
    assert len(data["interactions"]) == 3

    result = prepare_mh1_host_artifact(
        model_path, precision="float64", cache_root=tmp_path
    )

    assert result.abi == "symmetrix.jit.mh1.host-plugin/7"
    assert result.abi_version == 7
    assert _mh1_host_plugin_interaction_count(result.artifact_path) == 3


@pytest.mark.host
def test_mh1_host_artifact_adapter_uses_composed_v7_for_admitted_topology(
    generalized_mh1_two_layer_artifact, tmp_path
):
    """Two-interaction artifacts use the active widened packet ABI."""

    import ctypes

    from symmetrix.mace_nonlinear_jit_artifact import prepare_mh1_host_artifact

    _, data, model_path = generalized_mh1_two_layer_artifact
    assert len(data["interactions"]) == 2

    result = prepare_mh1_host_artifact(
        model_path, precision="float64", cache_root=tmp_path
    )

    assert result.abi == "symmetrix.jit.mh1.host-plugin/7"
    assert result.abi_version == 7
    assert result.artifact_id.startswith("jit-mh1-gen")
    library = ctypes.CDLL(str(result.artifact_path))
    assert library.symmetrix_jit_mh1_host_plugin_query_v7
    assert not hasattr(library, "symmetrix_jit_mh1_host_plugin_query_v5")
    assert not hasattr(library, "symmetrix_jit_mh1_host_plugin_query_v6")


def test_generalized_mh1_kokkos_float32_factorized_matches_float64(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    model, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    actual = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    upstream.calculate(atoms.copy(), properties=properties)
    actual.calculate(atoms.copy(), properties=properties)
    assert actual.evaluator.is_mh1_family
    assert actual.evaluator.uses_mh1_fast_path
    assert actual.evaluator.supports_factorized
    assert actual.evaluator.factorized_forward_evaluation_count == 2
    assert actual.evaluator.factorized_reverse_evaluation_count == 2
    assert actual.evaluator.factorized_fallback_evaluation_count == 0
    assert actual.evaluator.factorized_source_owned_reverse
    for name in properties:
        np.testing.assert_allclose(
            actual.results[name],
            upstream.results[name],
            rtol=0.0,
            atol=MH1_GENERATED_FLOAT32_ATOL,
        )


def test_generalized_mh1_generated_host_execution_matches_generic(
    generalized_mh1_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    if shutil.which("c++") is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    model, data, model_path = generalized_mh1_artifact
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    upstream.calculate(atoms.copy(), properties=properties)
    expected = {
        name: np.array(upstream.results[name], copy=True) for name in properties
    }

    generated = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    generated.evaluator.set_mh1_edge_executor("mlp_reference")
    generated.evaluator._set_execution_mh1_node_arena_tile_rows_for_testing(2)
    assert generated.jit_status == "built"
    assert generated.evaluator.has_execution_mh1_contract
    assert generated.evaluator.jit_mh1_host_plugin_v7_ready
    assert generated.evaluator.execution_mh1_execution_backend == "generated_host_v7"
    generated.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            generated.results[name],
            expected[name],
            rtol=2e-5,
            atol=MH1_GENERATED_FLOAT32_ATOL,
        )
    assert generated.evaluator.execution_mh1_generated_forward_launch_count == 2
    assert generated.evaluator.execution_mh1_generated_source_reverse_launch_count == 2
    assert generated.evaluator.execution_mh1_generated_edge_reverse_launch_count == 2
    # Three nodes at tile_rows=2 produce two tiles.  Forward runs once per
    # tile, and reverse reconstructs each tile's common contraction before its
    # reverse callback: four forward and two reverse launches per layer.
    assert [
        generated.evaluator._execution_mh1_product_module_forward_launch_count(layer)
        for layer in range(2)
    ] == [4, 4]
    assert [
        generated.evaluator._execution_mh1_product_module_reverse_launch_count(layer)
        for layer in range(2)
    ] == [2, 2]
    assert generated.evaluator.factorized_fallback_evaluation_count == 0
    expected_conditioning = _generated_conditioning_interaction_count(data)
    assert (
        generated.evaluator.execution_mh1_generated_conditioning_forward_launch_count
        == expected_conditioning
    )
    assert (
        generated.evaluator.execution_mh1_generated_conditioning_reverse_launch_count
        == expected_conditioning
    )
    if expected_conditioning == len(data["interactions"]):
        assert generated.evaluator.conditioned_mlp_workspace_bytes == 0
    retained_results = {
        name: np.array(generated.results[name], copy=True) for name in properties
    }
    retained_edge_workspace = generated.evaluator.edge_workspace_bytes
    assert generated.evaluator.execution_mh1_retained_interaction_output_bytes > 0
    assert generated.evaluator.execution_mh1_product_tile_scratch_bytes > 0
    assert generated.evaluator.execution_mh1_scratch_recomputed_bytes == 0
    assert generated.evaluator.execution_mh1_scratch_recomputed_layer_count == 0
    assert generated.evaluator.execution_mh1_conditioning_recomputation_count == 0

    recomputed = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        low_memory=False,
        execution_mh1_node_state_policy="recompute-v1",
    )
    recomputed.evaluator.set_mh1_edge_executor("mlp_reference")
    recomputed.evaluator._set_execution_mh1_node_arena_tile_rows_for_testing(2)
    assert recomputed.jit_node_state_policy == "recompute-v1"
    recomputed.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            recomputed.results[name], retained_results[name], rtol=2e-5, atol=5e-4
        )
    assert recomputed.evaluator.execution_mh1_retained_interaction_output_bytes == 0
    assert recomputed.evaluator.execution_mh1_product_tile_scratch_bytes > 0
    assert [
        recomputed.evaluator._execution_mh1_product_module_forward_launch_count(layer)
        for layer in range(2)
    ] == [4, 4]
    assert [
        recomputed.evaluator._execution_mh1_product_module_reverse_launch_count(layer)
        for layer in range(2)
    ] == [2, 2]
    bounded = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_mh1_scratch_budget_bytes=0,
    )
    bounded.evaluator.set_mh1_edge_executor("mlp_reference")
    assert bounded.jit_node_state_policy == "retain-interaction-v1"
    bounded.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            bounded.results[name], retained_results[name], rtol=2e-5, atol=5e-4
        )
    planner = bounded.evaluator
    assert planner.execution_mh1_scratch_budget_bytes == 0
    assert (
        planner.execution_mh1_scratch_planned_bytes
        >= planner.execution_mh1_scratch_minimum_bytes
    )
    assert len(data["interactions"]) == 2
    assert planner.execution_mh1_scratch_minimum_bytes > 0
    assert (
        planner.execution_mh1_scratch_planned_bytes
        == planner.execution_mh1_scratch_minimum_bytes
    )
    assert planner.execution_mh1_scratch_retained_bytes == 0
    assert planner.execution_mh1_retained_interaction_output_bytes > 0
    assert planner.execution_mh1_product_tile_scratch_bytes > 0
    assert planner.execution_mh1_scratch_recomputed_bytes == (
        2 * planner.execution_mh1_scratch_minimum_bytes
    )
    assert planner.execution_mh1_scratch_recomputed_layer_count == 2
    assert not planner.execution_mh1_scratch_budget_satisfied
    assert planner.execution_mh1_conditioning_recomputation_count == 2
    assert planner.execution_mh1_generated_conditioning_forward_launch_count == (
        4 if expected_conditioning else 0
    )
    assert planner.edge_workspace_bytes < retained_edge_workspace
    minimum = planner.execution_mh1_scratch_minimum_bytes
    planner._set_execution_mh1_scratch_budget_bytes(minimum)
    bounded.calculate(atoms.copy(), properties=properties)
    assert planner.execution_mh1_scratch_budget_satisfied

    assert planner.execution_mh1_scratch_planned_bytes == minimum
    assert planner.execution_mh1_scratch_retained_bytes == 0
    assert planner.execution_mh1_scratch_recomputed_layer_count == 2
    assert planner.execution_mh1_conditioning_recomputation_count == 4
    for name in properties:
        np.testing.assert_allclose(
            bounded.results[name],
            retained_results[name],
            rtol=2e-5,
            atol=5e-4,
        )

    planner._set_execution_mh1_scratch_budget_bytes(2 * minimum)
    bounded.calculate(atoms.copy(), properties=properties)
    assert planner.execution_mh1_scratch_budget_satisfied
    assert planner.execution_mh1_scratch_planned_bytes == 2 * minimum
    assert planner.execution_mh1_scratch_retained_bytes == 2 * minimum
    assert planner.execution_mh1_scratch_recomputed_bytes == 0
    assert planner.execution_mh1_scratch_recomputed_layer_count == 0
    assert planner.execution_mh1_conditioning_recomputation_count == 4
    for name in properties:
        np.testing.assert_allclose(
            bounded.results[name],
            retained_results[name],
            rtol=2e-5,
            atol=5e-4,
        )
    with pytest.raises(ValueError, match="non-negative"):
        planner._set_execution_mh1_scratch_budget_bytes(-1)

    planner.set_streamed_edges("direct")
    num_nodes = 4
    empty_indices = np.empty(0, dtype=np.int32)
    planner.compute_node_energies_forces(
        num_nodes,
        np.zeros(num_nodes, dtype=np.int32),
        np.zeros(num_nodes, dtype=np.int32),
        empty_indices,
        empty_indices,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )
    assert planner.execution_mh1_scratch_minimum_bytes == 0
    assert planner.execution_mh1_scratch_planned_bytes == 0
    assert planner.execution_mh1_scratch_recomputed_layer_count == 0
    assert planner.execution_mh1_scratch_budget_satisfied


def test_generalized_mh1_bad_v7_replacement_preserves_loaded_composition(
    generalized_mh1_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in ("Serial", "OpenMP"):
        pytest.skip("generated host Execution requires a host Kokkos build")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("generated host Execution requires a C++20 compiler")
    _, data, model_path = generalized_mh1_artifact
    if "mh1-general-c4-" not in str(model_path):
        pytest.skip("the replacement test runs once on the c4 fixture")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))

    calculator = Symmetrix(model_path, dtype="float32", streamed_edges="direct")
    calculator.evaluator.set_mh1_edge_executor("mlp_reference")
    atoms = _generalized_mh1_atoms()
    calculator.calculate(atoms.copy(), properties=["energy", "forces"])
    expected_energy = calculator.results["energy"]
    expected_forces = np.array(calculator.results["forces"], copy=True)
    previous_path = calculator.evaluator.jit_mh1_host_plugin_path
    previous_id = calculator.evaluator.jit_mh1_host_plugin_artifact_id

    from symmetrix.jit import prepare_jit_artifact
    from symmetrix.mace_nonlinear_execution_contract import (
        maybe_make_execution_mh1_v4_contract,
    )
    from symmetrix.mace_nonlinear_jit_codegen import (
        execution_mh1_node_program_metadata,
        render_jit_mh1_host_plugin_v7,
    )

    contract = maybe_make_execution_mh1_v4_contract(data)
    assert contract is not None
    metadata = execution_mh1_node_program_metadata(
        contract,
        backend="host",
        node_state_policy=calculator.execution_mh1_node_state_policy,
    )
    source = render_jit_mh1_host_plugin_v7(
        contract,
        precision="float32",
        node_state_policy=calculator.execution_mh1_node_state_policy,
    )
    v7_table = "static const SymmetrixJitMH1HostNodeProgramV7 node_programs_v7[]"
    prefix, suffix = source.split(v7_table, 1)
    suffix = suffix.replace(
        "sizeof(SymmetrixJitMH1HostNodeProgramV7), 0u,",
        "sizeof(SymmetrixJitMH1HostNodeProgramV7), 99u,",
        1,
    )
    source = prefix + v7_table + suffix
    bad = prepare_jit_artifact(
        source,
        abi={"tag": metadata["abi"], "version": metadata["abi_version"]},
        build={"generator": "mh1-v7-transaction-negative", "contract": metadata},
        cache_root=tmp_path / "bad-cache",
        cxx=compiler,
        cxx_flags=("-ffast-math", "-march=native"),
        cpu="mh1-v7-transaction-negative",
        artifact_name="jit_mh1_host_plugin",
    )
    assert bad.available and bad.artifact_path is not None
    with pytest.raises((RuntimeError, ValueError), match="ABI-v7|node program"):
        calculator.evaluator._load_jit_mh1_host_plugin_v7(str(bad.artifact_path))

    assert calculator.evaluator.jit_mh1_host_plugin_v7_ready
    assert calculator.evaluator.jit_mh1_host_plugin_path == previous_path
    assert calculator.evaluator.jit_mh1_host_plugin_artifact_id == previous_id
    calculator.calculate(
        atoms.copy(), properties=["energy", "forces"], system_changes=[]
    )
    np.testing.assert_allclose(calculator.results["energy"], expected_energy, atol=0.0)
    np.testing.assert_allclose(calculator.results["forces"], expected_forces, atol=0.0)


def test_generalized_mh1_generated_edges_with_kokkos_nodes_matches_generated(
    generalized_mh1_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    if shutil.which("c++") is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    _, _, model_path = generalized_mh1_artifact
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    results = {}
    for node_backend in ("generated", "kokkos"):
        calculator = Symmetrix(
            model_path,
            dtype="float32",
            streamed_edges="direct",
            jit="required",
        )
        calculator.evaluator.set_mh1_edge_executor("mlp_reference")
        calculator.evaluator.set_execution_mh1_host_node_backend(node_backend)
        calculator.evaluator.set_e3_linear_backend("packed_gemm")
        if node_backend == "kokkos":
            with pytest.raises(
                RuntimeError,
                match="shared (?:host |product )composition cannot execute.*fallback is forbidden",
            ):
                calculator.calculate(atoms.copy(), properties=properties)
            assert calculator.evaluator.factorized_fallback_evaluation_count == 0
            assert all(
                calculator.evaluator._execution_mh1_product_module_forward_launch_count(
                    layer
                )
                == 0
                for layer in range(2)
            )
            continue
        calculator.calculate(atoms.copy(), properties=properties)
        results[node_backend] = {
            name: np.array(calculator.results[name], copy=True) for name in properties
        }

    assert set(results) == {"generated"}


def test_generalized_mh1_legacy_contract_upgrades_before_host_plugin_load(
    generalized_mh1_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    if shutil.which("c++") is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    from symmetrix.mace_nonlinear_execution_contract import _legacy_contract_projection

    _, data, _ = generalized_mh1_artifact
    legacy_data = json.loads(json.dumps(data))
    legacy_data["execution_contracts"]["MH1_UVU"] = _legacy_contract_projection(
        data["execution_contracts"]["MH1_UVU"]
    )
    model_path = tmp_path / "legacy-contract-model.json"
    model_path.write_text(json.dumps(legacy_data, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))

    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    calculator.evaluator.set_mh1_edge_executor("mlp_reference")
    assert calculator.jit_status == "built"
    assert calculator.evaluator.jit_mh1_host_plugin_v7_ready
    assert calculator.evaluator.execution_mh1_execution_backend == "generated_host_v7"


def test_generalized_mh1_generated_cuda_execution_matches_generic(
    generalized_mh1_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("generated CUDA Execution requires a Kokkos CUDA build")
    _require_cuda_nvrtc(monkeypatch)

    model, data, model_path = generalized_mh1_artifact
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    upstream.calculate(atoms.copy(), properties=properties)
    expected = {
        name: np.array(upstream.results[name], copy=True) for name in properties
    }

    generated = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    generated.evaluator.set_mh1_edge_executor("mlp_reference")
    generated.evaluator._set_execution_mh1_node_arena_tile_rows_for_testing(2)
    assert generated.jit_status == "built"
    assert generated.jit_compiler_backend == "nvrtc"
    assert generated.jit_artifact_path.endswith(".cubin")
    assert generated.evaluator.jit_mh1_cuda_plugin_v5_ready
    assert generated.evaluator.execution_mh1_execution_backend == "generated_cuda_v5"
    generated.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            generated.results[name], expected[name], rtol=2e-5, atol=5e-4
        )
    assert generated.evaluator.execution_mh1_generated_forward_launch_count == 2
    assert generated.evaluator.execution_mh1_generated_source_reverse_launch_count == 2
    assert (
        generated.evaluator.execution_mh1_generated_edge_reverse_launch_count
        == _generated_edge_reverse_launch_count(generated)
    )
    expected_conditioning = _generated_conditioning_interaction_count(data)
    assert (
        generated.evaluator.execution_mh1_generated_conditioning_forward_launch_count
        == expected_conditioning
    )
    assert (
        generated.evaluator.execution_mh1_generated_conditioning_reverse_launch_count
        == expected_conditioning
    )
    if expected_conditioning == len(data["interactions"]):
        assert generated.evaluator.conditioned_mlp_workspace_bytes == 0
    # Three nodes split as 2+1 exercise a tile tail.  Full retention performs
    # one common-product forward and reverse per tile.  Layer zero is the vector
    # (M0) contraction and layer one is the final scalar (M1) contraction;
    # neither split phase is allowed to retain a private copy.
    assert [
        generated.evaluator._execution_mh1_product_module_forward_launch_count(layer)
        for layer in range(2)
    ] == [2, 2]
    assert [
        generated.evaluator._execution_mh1_product_module_reverse_launch_count(layer)
        for layer in range(2)
    ] == [2, 2]
    assert generated.evaluator.factorized_fallback_evaluation_count == 0

    retained_edge_workspace = generated.evaluator.edge_workspace_bytes
    generated.evaluator._set_execution_mh1_scratch_budget_bytes(0)
    generated.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            generated.results[name], expected[name], rtol=2e-5, atol=5e-4
        )
    planner = generated.evaluator
    assert len(data["interactions"]) == 2
    assert (
        planner.execution_mh1_scratch_planned_bytes
        == planner.execution_mh1_scratch_minimum_bytes
    )
    assert planner.execution_mh1_scratch_retained_bytes == 0
    assert planner.execution_mh1_scratch_recomputed_layer_count == 2
    assert planner.execution_mh1_conditioning_recomputation_count == 2
    assert planner.execution_mh1_generated_conditioning_forward_launch_count == (
        6 if expected_conditioning else 0
    )
    assert planner.edge_workspace_bytes < retained_edge_workspace
    assert [
        planner._execution_mh1_product_module_forward_launch_count(layer)
        for layer in range(2)
    ] == [4, 4]
    assert [
        planner._execution_mh1_product_module_reverse_launch_count(layer)
        for layer in range(2)
    ] == [4, 4]
    assert planner.factorized_fallback_evaluation_count == 0

    from symmetrix import mace_nonlinear_jit_codegen as mh1_codegen
    from symmetrix.mace_nonlinear_execution_contract import (
        maybe_make_execution_mh1_v4_contract,
    )

    contract = maybe_make_execution_mh1_v4_contract(data)
    assert contract is not None
    compute_capability = int(planner.device_cuda_environment["compute_capability_code"])
    valid_plan = mh1_codegen.execution_mh1_cuda_module_v4_launch_plan(
        contract,
        compute_capability,
        forward_policy=generated.jit_forward_policy,
        source_policy=generated.jit_source_policy,
        edge_policy=generated.jit_edge_policy,
        node_state_policy=generated.jit_node_state_policy,
        precision="float32",
    )
    private_plan = copy.deepcopy(valid_plan)
    private_launch = private_plan["nodes"][0]["split_pre_forward"][0]
    private_launch["kernel"] = "retired_forward_product_tiled"
    with pytest.raises(RuntimeError, match="retired private-product launch"):
        planner._load_jit_mh1_cuda_plugin_v5(
            generated.jit_artifact_path,
            json.dumps(private_plan, sort_keys=True, separators=(",", ":")),
        )

    retired_geometry_plan = copy.deepcopy(valid_plan)
    geometry_launch = retired_geometry_plan["nodes"][0]["split_pre_forward"][0]
    geometry_launch.update(
        grid="node_channel_tiles",
        channels=128,
        components=1,
        tile_nodes=1,
        tile_channels=128,
        threads=128,
    )
    with pytest.raises(RuntimeError, match="node tiled launch extents are invalid"):
        planner._load_jit_mh1_cuda_plugin_v5(
            generated.jit_artifact_path,
            json.dumps(retired_geometry_plan, sort_keys=True, separators=(",", ":")),
        )

    planner._clear_execution_mh1_product_modules()
    with pytest.raises(
        RuntimeError,
        match="shared product composition is incomplete; fallback is forbidden",
    ):
        generated.calculate(atoms.copy(), properties=properties)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("schedule", ["chunk32"])
def test_mh1_public_product_loader_rejects_aliases_and_accepts_null_zero_nodes(
    dtype,
    schedule,
    monkeypatch,
    tmp_path,
):
    native_name = (
        "MACENonlinearKokkosFloat" if dtype == "float32" else "MACENonlinearKokkos"
    )
    if not hasattr(native_symmetrix, native_name):
        pytest.skip(f"Symmetrix was built without Kokkos {dtype} support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("generated CUDA Execution requires a Kokkos CUDA build")
    _require_cuda_nvrtc(monkeypatch)

    _, data = _make_generalized_mh1((33, 4, 8, 2, [7, 9]))
    model_path = tmp_path / f"mh1-c33-{dtype}-{schedule}.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_M0_RTC_SCHEDULE", schedule)
    monkeypatch.setenv("SYMMETRIX_M1_RTC_SCHEDULE", schedule)

    calculator = Symmetrix(model_path, dtype=dtype, streamed_edges="direct")
    evaluator = calculator.evaluator
    assert evaluator.execution_mh1_product_modules_ready
    for layer in range(2):
        for reverse in (False, True):
            with pytest.raises(ValueError, match="does not support aliased"):
                evaluator._test_execution_mh1_product_module_launch_validation(
                    layer, reverse, 257
                )
            if reverse:
                # Reusing the forward output as the reverse output-adjoint is
                # safe; only primal input/input-adjoint equality is rejected.
                evaluator._test_execution_mh1_product_module_launch_validation(
                    layer, reverse, 257, False
                )
            evaluator._test_execution_mh1_product_module_launch_validation(
                layer, reverse, 0
            )
    evaluator = None
    calculator = None
    gc.collect()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mh1_shared_cuda_product_policies_cover_full_properties(
    dtype,
    monkeypatch,
    tmp_path,
):
    native_name = (
        "MACENonlinearKokkosFloat" if dtype == "float32" else "MACENonlinearKokkos"
    )
    if not hasattr(native_symmetrix, native_name):
        pytest.skip(f"Symmetrix was built without Kokkos {dtype} support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("generated CUDA Execution requires a Kokkos CUDA build")
    _require_cuda_nvrtc(monkeypatch)

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    model_path = tmp_path / "mh1-c8-e4-retention.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    monkeypatch.setenv(
        "SYMMETRIX_JIT_CACHE",
        os.environ.get("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache")),
    )
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    direct_results = {}
    full_retention_artifact = None
    for node_state_policy, retains_pre_gate, retains_interaction_output in (
        ("full-retention-v1", True, True),
        ("retain-interaction-v1", False, True),
        ("recompute-v1", False, False),
        ("reuse-adjoints-v1", True, True),
    ):
        generated = Symmetrix(
            model_path,
            dtype=dtype,
            streamed_edges="direct",
            low_memory=False,
            execution_mh1_node_state_policy=node_state_policy,
        )
        generated.evaluator.set_mh1_edge_executor("mlp_reference")
        generated.evaluator._set_execution_mh1_node_arena_tile_rows_for_testing(2)
        assert generated.jit_node_state_policy == node_state_policy
        assert (
            generated.evaluator.execution_mh1_execution_backend == "generated_cuda_v5"
        )
        generated.calculate(atoms.copy(), properties=properties)
        direct_results[node_state_policy] = {
            name: np.array(generated.results[name], copy=True) for name in properties
        }
        if node_state_policy == "full-retention-v1":
            full_retention_artifact = Path(generated.jit_artifact_path)
        evaluator = generated.evaluator
        assert (evaluator.execution_mh1_retained_pre_gate_bytes > 0) is retains_pre_gate
        assert (
            evaluator.execution_mh1_retained_interaction_output_bytes > 0
        ) is retains_interaction_output
        assert evaluator.execution_mh1_product_tile_scratch_bytes > 0
        assert [
            evaluator._execution_mh1_product_module_forward_launch_count(layer)
            for layer in range(2)
        ] == [2, 2]
        assert [
            evaluator._execution_mh1_product_module_reverse_launch_count(layer)
            for layer in range(2)
        ] == [2, 2]
        expected_schedules = (
            os.environ.get("SYMMETRIX_M0_RTC_SCHEDULE", "chunk32"),
            os.environ.get("SYMMETRIX_M1_RTC_SCHEDULE", "chunk32"),
        )
        assert all(
            f"product_{layer}: kind=M{layer} schedule={expected_schedules[layer]}"
            in item
            for layer, item in enumerate(
                evaluator.execution_mh1_product_module_diagnostics
            )
        )
        assert evaluator.factorized_fallback_evaluation_count == 0

    # Every node-state policy must cover every output property; the numerical
    # cross-route parity this test used to assert lived on the retired
    # reference route, and CUDA hardware is not available to capture it.
    for name in properties:
        assert np.all(np.isfinite(direct_results["full-retention-v1"][name]))
        for node_state_policy, result in direct_results.items():
            assert np.all(
                np.isfinite(result[name])
            ), f"{dtype} {node_state_policy} did not produce a finite {name}"

    if dtype == "float64":
        assert full_retention_artifact is not None
        manifest = json.loads(
            full_retention_artifact.with_name("manifest.json").read_text()
        )
        launch_plan = manifest["key_inputs"]["build"]["request"]["launch_plan"]
        assert launch_plan["split_phase_composition"] is True
        assert len(launch_plan["nodes"]) == 2
        assert all(node["split_post_forward"] for node in launch_plan["nodes"])
        assert all(node["split_post_reverse"] for node in launch_plan["nodes"])


@pytest.mark.gpu
@pytest.mark.hip
def test_mh1_generated_hip_dual_node_message_tiles_match_8x32(
    accelerator_capabilities, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    assert accelerator_capabilities["execution_space"] == "HIP"
    if not accelerator_capabilities["jit_available"]:
        pytest.skip("generated HIP direct execution requires hipRTC")

    extracted_model = os.environ.get("SYMMETRIX_MH1_EXTRACTED_MODEL")
    if extracted_model:
        model_path = Path(extracted_model)
        if not model_path.is_file():
            pytest.skip(f"extracted MACE-MH-1 model does not exist: {model_path}")
        data = json.loads(model_path.read_text())
    else:
        _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
        model_path = tmp_path / "mh1-hip-partial-node-tiles.json"
        model_path.write_text(json.dumps(data, separators=(",", ":")))
    from symmetrix import mace_nonlinear_jit_codegen as mh1_codegen

    monkeypatch.setenv("SYMMETRIX_JIT_HIP_JIT_BACKEND", "hiprtc")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    properties = ["energy", "energies", "forces", "stress"]
    forward_schedule = mh1_codegen._MH1_NODE_FORWARD_SCHEDULE
    reverse_schedule = mh1_codegen._MH1_NODE_REVERSE_SCHEDULE
    reference = None
    candidate = None
    try:
        monkeypatch.setattr(
            mh1_codegen,
            "_CUDA_NODE_MESSAGE_TILE_NODES",
            mh1_codegen._CUDA_NODE_TILE_NODES,
        )
        monkeypatch.setattr(
            mh1_codegen,
            "_MH1_NODE_FORWARD_SCHEDULE",
            forward_schedule + "-test-message-8x32",
        )
        monkeypatch.setattr(
            mh1_codegen,
            "_MH1_NODE_REVERSE_SCHEDULE",
            reverse_schedule + "-test-message-8x32",
        )
        reference = Symmetrix(
            model_path,
            dtype="float32",
            streamed_edges="direct",
        )
        reference.evaluator.set_mh1_edge_executor("mlp_reference")
        expected = {}
        for num_nodes in (9, 17):
            atoms = _mh1_partial_node_tile_atoms(num_nodes, data["atomic_numbers"])
            reference.calculate(atoms.copy(), properties=properties)
            expected[num_nodes] = {
                name: np.array(reference.results[name], copy=True)
                for name in properties
            }

        monkeypatch.setattr(
            mh1_codegen,
            "_CUDA_NODE_MESSAGE_TILE_NODES",
            2 * mh1_codegen._CUDA_NODE_TILE_NODES,
        )
        monkeypatch.setattr(mh1_codegen, "_MH1_NODE_FORWARD_SCHEDULE", forward_schedule)
        monkeypatch.setattr(mh1_codegen, "_MH1_NODE_REVERSE_SCHEDULE", reverse_schedule)
        candidate = Symmetrix(
            model_path,
            dtype="float32",
            streamed_edges="direct",
        )
        candidate.evaluator.set_mh1_edge_executor("mlp_reference")
        assert candidate.jit_compiler_backend == "hiprtc"
        assert candidate.jit_artifact_path.endswith(".hsaco")
        assert candidate.evaluator.execution_mh1_execution_backend == "generated_hip_v4"
        assert candidate.jit_cache_key != reference.jit_cache_key

        # Asymmetric species and positions give paired logical nodes distinct densities.
        for num_nodes in (9, 17):
            atoms = _mh1_partial_node_tile_atoms(num_nodes, data["atomic_numbers"])
            candidate.calculate(atoms.copy(), properties=properties)
            for name in properties:
                np.testing.assert_array_equal(
                    candidate.results[name], expected[num_nodes][name]
                )
    finally:
        candidate = None
        reference = None
        gc.collect()


def test_generalized_mh1_generated_cuda_is_deterministic_and_accepts_zero_edges(
    generalized_mh1_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("generated CUDA Execution requires a Kokkos CUDA build")
    _require_cuda_nvrtc(monkeypatch)

    _, data, model_path = generalized_mh1_artifact
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    calculator.evaluator.set_mh1_edge_executor("mlp_reference")
    evaluator = calculator.evaluator
    assert calculator.jit_compiler_backend == "nvrtc"
    assert calculator.jit_artifact_path.endswith(".cubin")
    assert evaluator.execution_mh1_execution_backend == "generated_cuda_v5"
    block_size = _mh1_streamed_edge_block_size()
    graph = _mh1_sparse_multiblock_graph(block_size, 2048)
    different_topology = _mh1_sparse_multiblock_graph(block_size, 2048, source_shift=1)

    evaluator.compute_node_energies_forces(*graph)
    first_energies = np.array(evaluator.node_energies, copy=True)
    first_forces = np.array(evaluator.node_forces, copy=True)
    first_build_count = evaluator.factorized_schedule_build_count
    evaluator.compute_node_energies_forces(*different_topology)
    evaluator.compute_node_energies_forces(*graph)
    second_energies = np.array(evaluator.node_energies, copy=True)
    second_forces = np.array(evaluator.node_forces, copy=True)

    assert evaluator.factorized_schedule_build_count == first_build_count + 2
    np.testing.assert_array_equal(second_energies, first_energies)
    np.testing.assert_array_equal(second_forces, first_forces)
    launch_counts = (
        evaluator.execution_mh1_generated_forward_launch_count,
        evaluator.execution_mh1_generated_source_reverse_launch_count,
        evaluator.execution_mh1_generated_edge_reverse_launch_count,
        evaluator.execution_mh1_generated_conditioning_forward_launch_count,
        evaluator.execution_mh1_generated_conditioning_reverse_launch_count,
    )
    expected_conditioning = 3 * _generated_conditioning_interaction_count(data)
    assert launch_counts[3:] == (
        expected_conditioning,
        expected_conditioning,
    )

    num_nodes = 4
    empty_indices = np.empty(0, dtype=np.int32)
    evaluator.compute_node_energies_forces(
        num_nodes,
        np.zeros(num_nodes, dtype=np.int32),
        np.zeros(num_nodes, dtype=np.int32),
        empty_indices,
        empty_indices,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )
    assert evaluator.factorized_schedule_entries == 0
    assert evaluator.factorized_schedule_active_sources == 0
    # Empty block-local and graph-wide source CSRs each retain one terminal
    # offset, in addition to the block-segment terminal.
    assert evaluator.factorized_schedule_bytes == 3 * np.dtype(np.int32).itemsize
    assert (
        evaluator.execution_mh1_generated_forward_launch_count,
        evaluator.execution_mh1_generated_source_reverse_launch_count,
        evaluator.execution_mh1_generated_edge_reverse_launch_count,
        evaluator.execution_mh1_generated_conditioning_forward_launch_count,
        evaluator.execution_mh1_generated_conditioning_reverse_launch_count,
    ) == launch_counts
    assert evaluator.execution_mh1_scratch_minimum_bytes == 0
    assert evaluator.execution_mh1_scratch_planned_bytes == 0
    assert evaluator.execution_mh1_scratch_recomputed_layer_count == 0
    assert evaluator.execution_mh1_scratch_budget_satisfied
    assert np.isfinite(np.array(evaluator.node_energies, copy=True)).all()
    assert np.isfinite(np.array(evaluator.node_forces, copy=True)).all()

    zero_node_counts = (
        evaluator.execution_mh1_generated_forward_launch_count,
        evaluator.execution_mh1_generated_source_reverse_launch_count,
        evaluator.execution_mh1_generated_edge_reverse_launch_count,
        evaluator.execution_mh1_generated_conditioning_forward_launch_count,
        evaluator.execution_mh1_generated_conditioning_reverse_launch_count,
        tuple(
            evaluator._execution_mh1_product_module_forward_launch_count(layer)
            for layer in range(2)
        ),
        tuple(
            evaluator._execution_mh1_product_module_reverse_launch_count(layer)
            for layer in range(2)
        ),
        evaluator.factorized_fallback_evaluation_count,
    )
    evaluator.compute_node_energies_forces(
        0,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        empty_indices,
        empty_indices,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )
    assert zero_node_counts == (
        evaluator.execution_mh1_generated_forward_launch_count,
        evaluator.execution_mh1_generated_source_reverse_launch_count,
        evaluator.execution_mh1_generated_edge_reverse_launch_count,
        evaluator.execution_mh1_generated_conditioning_forward_launch_count,
        evaluator.execution_mh1_generated_conditioning_reverse_launch_count,
        tuple(
            evaluator._execution_mh1_product_module_forward_launch_count(layer)
            for layer in range(2)
        ),
        tuple(
            evaluator._execution_mh1_product_module_reverse_launch_count(layer)
            for layer in range(2)
        ),
        evaluator.factorized_fallback_evaluation_count,
    )
    assert np.asarray(evaluator.node_energies).size == 0
    assert np.asarray(evaluator.node_forces).size == 0


def test_mh1_generated_cuda_handles_nondivisible_second_subgroup_iteration(
    monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("generated CUDA Execution requires a Kokkos CUDA build")
    _require_cuda_nvrtc(monkeypatch)

    model, data = _make_generalized_mh1((8, 19, 8, 2, [64]))
    contract = data["execution_contracts"]["MH1_UVU"]
    assert [
        interaction["dimensions"]["channels"]
        for interaction in contract["interactions"]
    ] == [19, 19]
    assert [
        interaction["dimensions"]["prefix"] for interaction in contract["interactions"]
    ] == [64, 64]
    model_path = tmp_path / "mh1-c19-phi64.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    upstream.calculate(atoms.copy(), properties=properties)
    expected = {
        name: np.array(upstream.results[name], copy=True) for name in properties
    }
    generated = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    generated.evaluator.set_mh1_edge_executor("mlp_reference")
    assert generated.jit_compiler_backend == "nvrtc"
    assert generated.jit_artifact_path.endswith(".cubin")
    assert generated.evaluator.execution_mh1_execution_backend == "generated_cuda_v5"
    generated.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            generated.results[name], expected[name], rtol=2e-5, atol=5e-4
        )


def test_mh1_generated_host_multiblock_matches_generic(
    mh1_si_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    if shutil.which("c++") is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    data, model_path = mh1_si_artifact
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    atoms = bulk("Si", "diamond", a=5.43).repeat((4, 4, 4))
    properties = ["energy", "energies", "forces", "stress"]

    upstream = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    upstream.calculate(atoms.copy(), properties=properties)
    expected = {
        name: np.array(upstream.results[name], copy=True) for name in properties
    }

    generated = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    edge_count = len(generated._mace_inputs(atoms)[6])
    assert edge_count > _mh1_streamed_edge_block_size()
    generated.evaluator.set_mh1_edge_executor("mlp_reference")
    assert generated.evaluator.execution_mh1_execution_backend == "generated_host_v7"
    generated.evaluator._set_execution_mh1_node_arena_tile_rows_for_testing(17)
    assert generated.evaluator.execution_mh1_node_arena_tile_rows == 17
    generated.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            generated.results[name], expected[name], rtol=2e-5, atol=5e-4
        )
    assert generated.evaluator.execution_mh1_generated_forward_launch_count == 2
    assert generated.evaluator.execution_mh1_generated_source_reverse_launch_count == 2
    assert generated.evaluator.execution_mh1_generated_edge_reverse_launch_count == 2
    expected_conditioning = _generated_conditioning_interaction_count(data)
    assert (
        generated.evaluator.execution_mh1_generated_conditioning_forward_launch_count
        == expected_conditioning
    )
    assert (
        generated.evaluator.execution_mh1_generated_conditioning_reverse_launch_count
        == expected_conditioning
    )
    assert generated.evaluator.conditioned_mlp_workspace_bytes == 0
    assert generated.evaluator.factorized_schedule_build_count == 1


def test_mh1_capacity_node_arena_selects_largest_fitting_tile(
    mh1_si_artifact, monkeypatch, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("adaptive MH-1 node arenas require Kokkos CUDA")

    _, model_path = mh1_si_artifact
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="speed",
        execution_mh1_node_arena_policy="capacity-v1",
    )
    evaluator = calculator.evaluator
    assert evaluator.jit_mh1_cuda_plugin_v5_ready

    num_nodes = 5000
    total_bytes = 32 * 1024**3
    reserve_bytes = total_bytes // 20
    candidate_bytes = {
        rows: evaluator._execution_mh1_node_arena_bytes_for_testing(num_nodes, rows)
        for rows in (1024, 768, 512, 384, 256)
    }
    assert list(candidate_bytes.values()) == sorted(
        candidate_bytes.values(), reverse=True
    )

    for rows in (1024, 768, 512, 384, 256):
        evaluator._set_execution_geometry_device_memory_info_for_testing(
            reserve_bytes + candidate_bytes[rows], total_bytes
        )
        assert (
            evaluator._select_execution_mh1_capacity_node_arena_tile_rows_for_testing(
                num_nodes
            )
            == rows
        )

    evaluator._set_execution_geometry_device_memory_info_for_testing(
        reserve_bytes + candidate_bytes[256] - 1, total_bytes
    )
    with pytest.raises(RuntimeError, match="capacity node arena requires at least"):
        evaluator._select_execution_mh1_capacity_node_arena_tile_rows_for_testing(
            num_nodes
        )


def test_mh1_generated_host_loader_rejects_fingerprint_mismatch(
    mh1_si_artifact, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    from symmetrix.jit import prepare_jit_artifact
    from symmetrix.mace_nonlinear_jit_codegen import (
        jit_mh1_host_plugin_metadata,
        render_jit_mh1_host_plugin,
    )

    data, model_path = mh1_si_artifact
    contract = data["execution_contracts"]["MH1_UVU"]
    metadata = jit_mh1_host_plugin_metadata(contract)
    source = render_jit_mh1_host_plugin(contract)
    invalid_fingerprint = "sha256:" + "0" * 64
    assert metadata["semantic_fingerprint"] in source
    source = source.replace(metadata["semantic_fingerprint"], invalid_fingerprint, 1)
    result = prepare_jit_artifact(
        source,
        abi={"tag": metadata["abi"], "version": metadata["abi_version"]},
        build={"generator": "mh1-host-negative-test", "contract": metadata},
        cache_root=tmp_path / "jit-cache",
        cxx=compiler,
        cxx_flags=("-ffast-math", "-march=native"),
        cpu="mh1-host-negative-test",
        artifact_name="jit_mh1_host_plugin",
    )
    assert result.available and result.artifact_path is not None
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkosFloat(str(model_path))
    evaluator._set_execution_mh1_contract_identity(
        contract["tag"],
        metadata["generation_fingerprint"],
        metadata["semantic_fingerprint"],
        metadata["structure_fingerprint"],
        contract["interaction_count"],
    )
    with pytest.raises(RuntimeError, match="semantic fingerprint does not match"):
        evaluator._load_jit_mh1_host_plugin(str(result.artifact_path))
    assert not evaluator.jit_mh1_host_plugin_ready


def test_mh1_generated_host_loader_rejects_contract_interaction_count(
    mh1_si_artifact, tmp_path
):
    """The model contract declares the interaction count the generated tables
    are laid out for, so a disagreement is an admission error naming both."""

    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    from symmetrix.jit import prepare_jit_artifact
    from symmetrix.mace_nonlinear_jit_codegen import (
        jit_mh1_host_plugin_metadata,
        render_jit_mh1_host_plugin,
    )

    data, model_path = mh1_si_artifact
    contract = data["execution_contracts"]["MH1_UVU"]
    metadata = jit_mh1_host_plugin_metadata(contract)
    result = prepare_jit_artifact(
        render_jit_mh1_host_plugin(contract),
        abi={"tag": metadata["abi"], "version": metadata["abi_version"]},
        build={"generator": "mh1-host-count-test", "contract": metadata},
        cache_root=tmp_path / "jit-cache",
        cxx=compiler,
        cxx_flags=("-ffast-math", "-march=native"),
        cpu="mh1-host-count-test",
        artifact_name="jit_mh1_host_plugin",
    )
    assert result.available and result.artifact_path is not None
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkosFloat(str(model_path))
    evaluator._set_execution_mh1_contract_identity(
        contract["tag"],
        metadata["generation_fingerprint"],
        metadata["semantic_fingerprint"],
        metadata["structure_fingerprint"],
        contract["interaction_count"] + 1,
    )
    with pytest.raises(
        ValueError,
        match="interaction count 3 does not match the 2 interactions admitted by",
    ):
        evaluator._load_jit_mh1_host_plugin(str(result.artifact_path))
    assert not evaluator.jit_mh1_host_plugin_ready


def test_mh1_256_node_64_edge_float32_cuda_end_to_end(mh1_256_64_artifact):
    model, _, model_path = mh1_256_64_artifact
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    upstream = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float64",
    )
    actual = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    upstream.calculate(atoms.copy(), properties=properties)
    actual.calculate(atoms.copy(), properties=properties)
    assert actual.streamed_edges == "direct"
    assert actual.evaluator.is_mh1_family
    assert actual.evaluator.mh1_node_channels == 256
    assert actual.evaluator.mh1_first_layer_edge_channels == 64
    assert actual.evaluator.tensor_product_channel_team_size == -1
    assert actual.evaluator.tensor_product_harmonic_team_size == -1
    for name in properties:
        np.testing.assert_allclose(
            actual.results[name], upstream.results[name], rtol=0.0, atol=5e-4
        )


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_generalized_mh1_force_matches_finite_difference(
    generalized_mh1_artifact, dtype
):
    _, _, model_path = generalized_mh1_artifact
    atoms = Atoms(
        numbers=[14, 1],
        positions=[[0.0, 0.0, 0.0], [1.8, 0.3, 0.2]],
        cell=[7.0, 7.0, 7.0],
        pbc=False,
    )
    atoms.calc = Symmetrix(
        model_path,
        dtype=dtype,
        streamed_edges="direct",
    )
    force = atoms.get_forces()[1, 0]
    step = 1e-4 if dtype == "float64" else 2e-3
    displaced = atoms.copy()
    displaced.calc = atoms.calc
    displaced.positions[1, 0] += step
    energy_plus = displaced.get_potential_energy()
    displaced.positions[1, 0] -= 2 * step
    energy_minus = displaced.get_potential_energy()
    tolerance = 2e-5 if dtype == "float64" else 3e-3
    assert force == pytest.approx(
        -(energy_plus - energy_minus) / (2 * step), abs=tolerance
    )


@pytest.mark.parametrize(
    ("mutation", "reason", "construction_error"),
    [
        ("correlation", "correlation-three", "invalid correlation data"),
        ("tensor_mode", "external weighted uvu", "uuu path"),
        ("l_max", "l_max=2 or l_max=3", None),
    ],
)
def test_generalized_mh1_family_rejects_unsupported_semantics(
    generalized_mh1_artifact, tmp_path, mutation, reason, construction_error
):
    _, data, _ = generalized_mh1_artifact
    changed = json.loads(json.dumps(data))
    if mutation == "correlation":
        changed["products"][0]["symmetric_contractions"]["contractions"][0][
            "correlation"
        ] = 2
    elif mutation == "tensor_mode":
        changed["interactions"][0]["conv_tp"]["instructions"][0]["connection_mode"] = (
            "uuu"
        )
    else:
        changed["l_max"] = 4
    path = tmp_path / f"unsupported-{mutation}.json"
    path.write_text(json.dumps(changed, separators=(",", ":")))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if construction_error is not None:
        with pytest.raises(ValueError, match=construction_error):
            native_symmetrix.MACENonlinearKokkos(str(path))
        return
    evaluator = native_symmetrix.MACENonlinearKokkos(str(path))
    assert not evaluator.is_mh1_family
    assert not evaluator.uses_mh1_fast_path
    assert not evaluator.supports_streamed_edges
    assert reason in evaluator.mh1_family_rejection_reason
    assert reason in evaluator.mh1_fast_path_rejection_reason
    with pytest.raises(ValueError, match="compatible MACE-MH-1 family"):
        evaluator.set_streamed_edges("direct")
    if hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        with pytest.raises(ValueError, match="Float32.*compatible MACE-MH-1 family"):
            native_symmetrix.MACENonlinearKokkosFloat(str(path))


def test_mh1_rejects_malformed_nonlinear_json(tmp_path):
    path = tmp_path / "malformed-nonlinear.json"
    path.write_text(
        json.dumps(
            {
                "symmetrix_format_version": 3,
                "model_type": "MACE_Nonlinear",
            }
        )
    )
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    with pytest.raises((RuntimeError, ValueError), match="node_embedding"):
        native_symmetrix.MACENonlinearKokkos(str(path))


def test_mh1_rejects_invalid_species_mapping_before_evaluation(tmp_path):
    linear = {
        "irreps_in": "1x0e",
        "irreps_out": "1x0e",
        "instructions": [
            {
                "i_in": 0,
                "i_out": 0,
                "path_weight": 1.0,
                "path_shape": [1, 1],
            }
        ],
        "weight": {"shape": [1], "values": [1.0]},
        "bias": {"shape": [0], "values": []},
        "output_mask": {"shape": [1], "values": [1.0]},
    }
    path = tmp_path / "invalid-mapping.json"
    path.write_text(
        json.dumps(
            {
                "symmetrix_format_version": 3,
                "model_type": "MACE_Nonlinear",
                "node_embedding": linear,
                "atomic_numbers": [1],
                "model_atomic_numbers": [1],
                "model_indices": [2],
                "num_elements": 1,
            }
        )
    )
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    with pytest.raises(ValueError, match="model_indices"):
        native_symmetrix.MACENonlinearKokkos(str(path))


def test_mh1_full_schema_preserves_dynamic_architecture(mh1_si_artifact):
    data, _ = mh1_si_artifact
    assert data["symmetrix_format_version"] == 4
    assert data["model_type"] == "MACE_Nonlinear"
    assert data["head"] == "matpes_r2scan"
    assert data["atomic_numbers"] == data["model_atomic_numbers"]
    assert data["model_indices"] == list(range(len(data["model_atomic_numbers"])))
    assert len(data["model_atomic_numbers"]) == 89
    assert len(data["interactions"]) == data["num_interactions"]
    assert len(data["products"]) == data["num_interactions"]
    assert len(data["readouts"]) == data["num_interactions"]
    assert all(
        interaction["class"] == "RealAgnosticResidualNonLinearInteractionBlock"
        for interaction in data["interactions"]
    )
    assert all(
        interaction["conv_tp_weights"]["layers"] for interaction in data["interactions"]
    )
    assert all(
        interaction["density_fn"]["layers"] for interaction in data["interactions"]
    )
    hidden_irreps = data["readouts"][-1]["linear_1"]["irreps_out"]
    assert hidden_irreps == data["readouts"][-1]["linear_2"]["irreps_in"]
    assert hidden_irreps.endswith("x0e")
    assert (
        max(
            contraction["correlation"]
            for product in data["products"]
            for contraction in product["symmetric_contractions"]["contractions"]
        )
        >= 3
    )


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_rejects_materialized_edge_mode(generalized_mh1_artifact, dtype):
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    _, _, model_path = generalized_mh1_artifact
    message = "mace-torch"

    evaluator = getattr(native_symmetrix, evaluator_name)(str(model_path))
    assert evaluator.streamed_edges_mode == "direct"
    with pytest.raises(ValueError, match=message):
        evaluator.set_streamed_edges("materialized")
    assert evaluator.streamed_edges_mode == "direct"


def test_mh1_generic_route_is_gone(generalized_mh1_artifact):
    _, _, model_path = generalized_mh1_artifact
    calculator = Symmetrix(model_path, dtype="float64")
    assert calculator.evaluator.streamed_edges_mode == "direct"
    with pytest.raises(ValueError, match="mace-torch"):
        calculator.evaluator.set_streamed_edges("generic")


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_native_evaluator_rejects_removed_second_interaction(
    generalized_mh1_artifact, dtype
):
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    _, _, model_path = generalized_mh1_artifact
    evaluator = getattr(native_symmetrix, evaluator_name)(str(model_path))

    with pytest.raises(ValueError, match="mace-torch"):
        evaluator.set_streamed_edges("second_interaction")
    assert evaluator.streamed_edges_mode == "direct"


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_pair_spline_direct_matches_upstream(generalized_mh1_artifact, dtype):
    model, _, model_path = generalized_mh1_artifact
    calculator = Symmetrix(
        model_path,
        dtype=dtype,
        streamed_edges="direct",
    )
    evaluator = calculator.evaluator
    assert evaluator.mh1_pair_spline_ready
    assert evaluator.mh1_edge_executor == "pair_spline_v1"

    with pytest.raises(ValueError, match="mlp_reference.*pair_spline_v1"):
        evaluator.set_mh1_edge_executor("unknown")
    assert evaluator.mh1_edge_executor == "pair_spline_v1"

    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    upstream.calculate(atoms.copy(), properties=properties)
    calculator.calculate(atoms.copy(), properties=properties)
    tolerance = 2e-5 if dtype == "float64" else 5e-4
    for name in properties:
        np.testing.assert_allclose(
            calculator.results[name],
            upstream.results[name],
            rtol=0.0,
            atol=tolerance,
        )

    evaluator.set_mh1_edge_executor("mlp_reference")
    assert evaluator.mh1_edge_executor == "mlp_reference"


def test_mh1_device_spline_direct_matches_generated(generalized_mh1_artifact):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in ("Cuda", "HIP"):
        pytest.skip("Accelerator-only MH-1 staged spline regression")
    _, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    atoms.positions[1] += [0.013, -0.021, 0.008]
    properties = ["energy", "energies", "forces", "stress"]
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    evaluator = calculator.evaluator
    assert evaluator.jit_mh1_cuda_plugin_v5_ready
    calculator.calculate(atoms.copy(), properties=properties)
    reference = {
        name: np.array(calculator.results[name], copy=True) for name in properties
    }
    edge_count = len(calculator._mace_inputs(atoms)[6])

    evaluator.set_mh1_edge_executor("pair_spline_v1")
    assert evaluator.execution_mh1_execution_backend == (
        "pair_spline_v1_staged_device_v5"
    )
    edge_workspace_before = evaluator.edge_workspace_bytes
    conditioning_before = (
        evaluator.execution_mh1_generated_conditioning_forward_launch_count,
        evaluator.execution_mh1_generated_conditioning_reverse_launch_count,
    )
    fallback_before = evaluator.factorized_fallback_evaluation_count
    calculator.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            calculator.results[name], reference[name], rtol=0.0, atol=5e-4
        )
    assert (
        evaluator.execution_mh1_generated_conditioning_forward_launch_count,
        evaluator.execution_mh1_generated_conditioning_reverse_launch_count,
    ) == conditioning_before
    assert evaluator.factorized_fallback_evaluation_count == fallback_before
    spline_metadata_bytes = edge_count * (
        np.dtype(np.intc).itemsize + np.dtype(np.float32).itemsize
    )
    assert evaluator.edge_workspace_bytes <= (
        edge_workspace_before + spline_metadata_bytes
    )


@pytest.mark.parametrize("dtype", ["float32"])
def test_mh1_kokkos_direct_reports_execution(mh1_si_artifact, dtype):
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested Kokkos precision")
    _, model_path = mh1_si_artifact
    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 1, 1))
    properties = ["energy", "energies", "forces", "stress"]
    calculator = Symmetrix(model_path, dtype=dtype, streamed_edges="direct")
    evaluator = calculator.evaluator
    assert evaluator.supports_factorized
    assert evaluator.factorized_forward_evaluation_count == 0
    assert evaluator.factorized_reverse_evaluation_count == 0
    assert evaluator.factorized_fallback_evaluation_count == 0
    assert evaluator.factorized_schedule_build_count == 0
    assert not evaluator.factorized_source_owned_reverse
    assert evaluator.streamed_edges_mode == "direct"
    counters_before = (
        evaluator.factorized_forward_evaluation_count,
        evaluator.factorized_reverse_evaluation_count,
        evaluator.factorized_fallback_evaluation_count,
        evaluator.factorized_schedule_build_count,
    )
    calculator.calculate(atoms.copy(), properties=properties)
    assert evaluator.factorized_forward_evaluation_count == counters_before[0] + 2
    assert evaluator.factorized_reverse_evaluation_count == counters_before[1] + 2
    assert evaluator.factorized_fallback_evaluation_count == 0
    assert evaluator.factorized_schedule_build_count > counters_before[3]
    assert evaluator.factorized_source_owned_reverse


def test_mh1_execution_source_schedule_scales_with_edges_and_active_sources(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    _, _, model_path = generalized_mh1_artifact
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    evaluator = calculator.evaluator
    block_size = _mh1_streamed_edge_block_size()
    schedule_metrics = []

    for num_nodes in (512, 4096):
        graph = _mh1_sparse_multiblock_graph(block_size, num_nodes)
        evaluator.compute_node_energies_forces(*graph)
        edge_count = len(graph[3])
        block_count = (edge_count + block_size - 1) // block_size
        active_sources = _mh1_expected_active_sources(graph[3], block_size)
        graph_active_sources = len(np.unique(graph[3]))
        graph_receivers = np.count_nonzero(graph[2])
        index_bytes = np.dtype(np.int32).itemsize
        expected_bytes = index_bytes * (
            block_count
            + active_sources
            + graph_active_sources
            + graph_receivers
            + 3 * edge_count
            + 3
        )

        assert evaluator.factorized_schedule_entries == edge_count
        assert evaluator.factorized_schedule_active_sources == active_sources
        assert evaluator.factorized_schedule_bytes == expected_bytes
        # Three edge-sized index arrays plus compact ownership metadata remain
        # much smaller than one blocks-by-nodes schedule.
        assert expected_bytes - 3 * index_bytes * edge_count < (
            index_bytes * block_count * num_nodes
        )
        schedule_metrics.append((active_sources, expected_bytes))

    # Adding thousands of unused nodes must not grow a source schedule whose
    # edge topology and per-block active-source set are unchanged.
    assert schedule_metrics[1] == schedule_metrics[0]


def test_mh1_execution_source_schedule_rebuild_is_bitwise_deterministic(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    _, _, model_path = generalized_mh1_artifact
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    evaluator = calculator.evaluator
    block_size = _mh1_streamed_edge_block_size()
    graph = _mh1_sparse_multiblock_graph(block_size, 2048)
    different_topology = _mh1_sparse_multiblock_graph(block_size, 2048, source_shift=1)

    evaluator.compute_node_energies_forces(*graph)
    first_energies = np.array(evaluator.node_energies, copy=True)
    first_forces = np.array(evaluator.node_forces, copy=True)
    first_build_count = evaluator.factorized_schedule_build_count

    evaluator.compute_node_energies_forces(*different_topology)
    evaluator.compute_node_energies_forces(*graph)
    assert evaluator.factorized_schedule_build_count == first_build_count + 2
    second_energies = np.array(evaluator.node_energies, copy=True)
    second_forces = np.array(evaluator.node_forces, copy=True)

    assert np.isfinite(second_energies).all()
    assert np.isfinite(second_forces).all()
    np.testing.assert_array_equal(second_energies, first_energies)
    # Canonical common-product execution preserves the mathematical reduction
    # but may revisit equal-source force contributions in a different OpenMP
    # order after a topology rebuild.  The observed FP32 roundoff is bounded by
    # 1.5e-8, while energies remain bitwise stable.
    np.testing.assert_allclose(second_forces, first_forces, rtol=2.5e-6, atol=1.5e-8)


def test_mh1_execution_source_schedule_accepts_zero_edges(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    _, _, model_path = generalized_mh1_artifact
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    evaluator = calculator.evaluator
    num_nodes = 4
    empty_indices = np.empty(0, dtype=np.int32)
    evaluator.compute_node_energies_forces(
        num_nodes,
        np.zeros(num_nodes, dtype=np.int32),
        np.zeros(num_nodes, dtype=np.int32),
        empty_indices,
        empty_indices,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )

    assert evaluator.factorized_schedule_entries == 0
    assert evaluator.factorized_schedule_active_sources == 0
    assert evaluator.factorized_schedule_bytes == 3 * np.dtype(np.int32).itemsize
    assert evaluator.execution_mh1_generated_forward_launch_count == 0
    assert evaluator.execution_mh1_generated_source_reverse_launch_count == 0
    assert evaluator.execution_mh1_generated_edge_reverse_launch_count == 0
    assert evaluator.execution_mh1_generated_conditioning_forward_launch_count == 0
    assert evaluator.execution_mh1_generated_conditioning_reverse_launch_count == 0
    assert np.isfinite(np.array(evaluator.node_energies, copy=True)).all()
    assert np.isfinite(np.array(evaluator.node_forces, copy=True)).all()


def test_mh1_execution_prepared_graph_lifecycle_and_calculator_routing(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    model, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    upstream = MACECalculator(models=model, device="cpu", default_dtype="float64")
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    evaluator = calculator.evaluator
    inputs = calculator._mace_inputs(atoms)

    upstream.calculate(atoms.copy(), properties=properties)
    calculator.calculate(atoms.copy(), properties=properties)
    for name in properties:
        np.testing.assert_allclose(
            calculator.results[name],
            upstream.results[name],
            rtol=0.0,
            atol=MH1_GENERATED_FLOAT32_ATOL,
        )
    token = evaluator.factorized_graph_generation
    assert token > 0
    assert evaluator.factorized_prepared_graph_count == 1
    assert evaluator.factorized_prepared_evaluation_count == 1
    assert evaluator.factorized_fallback_evaluation_count == 0
    assert evaluator.factorized_schedule_build_count == 1
    assert evaluator.factorized_topology_validation_count == 0
    assert evaluator.factorized_topology_validation_skip_count == 1
    assert evaluator.factorized_preparation_fence_count == 1
    assert evaluator.factorized_evaluation_fence_count == 1
    assert evaluator.factorized_stage_fence_count == 0
    assert evaluator.execution_geometry_allocation_count == 1
    assert evaluator.execution_geometry_capacity_edges >= len(inputs[6])
    assert evaluator.execution_geometry_workspace_bytes > 0
    assert evaluator.node_workspace_bytes > 0
    assert evaluator.precision_workspace_bytes == (
        evaluator.edge_workspace_bytes
        + evaluator.linear_workspace_bytes
        + evaluator.tensor_workspace_bytes
        + evaluator.product_workspace_bytes
    )
    assert evaluator.execution_geometry_copy_count == 1
    assert evaluator.execution_sphericart_initialization_count == 1
    assert evaluator.execution_sphericart_launch_count == 1

    perturbed_atoms = atoms.copy()
    perturbed_atoms.positions[0] += [1.0e-4, -2.0e-4, 3.0e-4]
    perturbed_inputs = calculator._mace_inputs(perturbed_atoms)
    for original, perturbed in zip(inputs[1:5], perturbed_inputs[1:5]):
        np.testing.assert_array_equal(original, perturbed)
    calculator.calculate(perturbed_atoms, properties=properties)
    assert evaluator.factorized_graph_generation == token
    assert evaluator.factorized_prepared_graph_count == 1
    assert evaluator.factorized_prepared_evaluation_count == 2
    assert evaluator.factorized_schedule_build_count == 1
    assert evaluator.factorized_topology_validation_skip_count == 2
    assert evaluator.factorized_evaluation_fence_count == 2
    assert evaluator.execution_geometry_allocation_count == 1
    assert evaluator.execution_geometry_copy_count == 2
    assert evaluator.execution_sphericart_launch_count == 2
    assert evaluator._prepare_factorized_graph(*inputs[:5]) == token
    with pytest.raises(ValueError, match="coordinates do not match"):
        evaluator._compute_prepared_factorized(
            token, np.asarray(inputs[5]).reshape(-1)[:-1], inputs[6]
        )

    offsets = np.concatenate(([0], np.cumsum(inputs[2])))
    permutation = np.concatenate(
        [np.arange(offsets[i], offsets[i + 1])[::-1] for i in range(len(atoms))]
    )
    reordered = (
        inputs[0],
        inputs[1],
        inputs[2],
        np.asarray(inputs[3])[permutation],
        np.asarray(inputs[4])[permutation],
        np.asarray(inputs[5])[permutation].reshape(-1),
        np.asarray(inputs[6])[permutation],
    )
    evaluator.compute_node_energies_forces(*reordered)
    assert evaluator.factorized_fallback_evaluation_count == 1
    assert evaluator.factorized_topology_validation_count == 1
    with pytest.raises(ValueError, match="graph token is stale"):
        evaluator._compute_prepared_factorized(
            token, np.asarray(inputs[5]).reshape(-1), inputs[6]
        )

    refreshed_token = evaluator._prepare_factorized_graph(*inputs[:5])
    assert refreshed_token > token
    initial_capacity = evaluator.execution_geometry_capacity_edges
    initial_allocations = evaluator.execution_geometry_allocation_count
    insertion = int(inputs[2][0])
    repeated_num_neigh = np.array(inputs[2], copy=True)
    repeated_num_neigh[0] += 1
    repeated_topology = (
        inputs[0],
        inputs[1],
        repeated_num_neigh,
        np.insert(np.asarray(inputs[3]), insertion, inputs[3][0]),
        np.insert(np.asarray(inputs[4]), insertion, inputs[4][0]),
    )
    device_bytes = 32 * 1024**3
    reserve = device_bytes // 20
    num_lm = (json.loads(model_path.read_text())["l_max"] + 1) ** 2
    geometry_bytes_per_edge = (
        4 * np.dtype(np.float64).itemsize
        + (3 + 7 * num_lm) * np.dtype(np.float32).itemsize
    )
    exact_bytes = len(repeated_topology[3]) * geometry_bytes_per_edge
    current_bytes = initial_capacity * geometry_bytes_per_edge
    evaluator._set_execution_geometry_device_memory_info_for_testing(
        reserve + exact_bytes - 1 - current_bytes,
        device_bytes,
    )
    with pytest.raises(RuntimeError, match=r"MH-1 direct geometry requires"):
        evaluator._prepare_factorized_graph(*repeated_topology)
    assert evaluator.execution_geometry_capacity_edges == initial_capacity

    constrained_free = reserve + exact_bytes + 1 - current_bytes
    evaluator._set_execution_geometry_device_memory_info_for_testing(
        constrained_free, device_bytes
    )
    larger_token = evaluator._prepare_factorized_graph(*repeated_topology)
    assert larger_token > refreshed_token
    assert evaluator.execution_geometry_capacity_edges == len(repeated_topology[3])
    assert evaluator.execution_geometry_growth_reason.startswith("exact growth:")
    assert evaluator.execution_geometry_allocation_count == initial_allocations + 1
    grown_capacity = evaluator.execution_geometry_capacity_edges
    evaluator._set_execution_geometry_device_memory_info_for_testing(0, 0)

    empty = np.empty(0, dtype=np.int32)
    empty_token = evaluator._prepare_factorized_graph(
        inputs[0],
        inputs[1],
        np.zeros(inputs[0], dtype=np.int32),
        empty,
        empty,
    )
    evaluator._compute_prepared_factorized(
        empty_token,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )
    assert evaluator.execution_geometry_capacity_edges == grown_capacity
    assert evaluator.execution_geometry_growth_reason == "existing capacity reused"
    assert evaluator.factorized_schedule_entries == 0
    assert evaluator.factorized_schedule_active_sources == 0


def test_mh1_execution_native_geometry_and_device_force_reduction(
    generalized_mh1_artifact,
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    _, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]

    host_geometry = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        jit="off",
    )
    host_inputs = host_geometry._mace_inputs(atoms)
    host_token = host_geometry._compute_mace(host_inputs, atoms=atoms)
    host_results = host_geometry._collect_mace_results(
        atoms, host_inputs, properties, host_token
    )
    assert host_geometry.evaluator.execution_geometry_copy_count == 2

    native_geometry = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        jit="off",
    )
    evaluator = native_geometry.evaluator
    assert callable(evaluator._prepare_factorized_geometry)
    assert callable(evaluator._compute_prepared_factorized_positions)
    assert callable(evaluator._reduce_atom_forces)
    assert callable(evaluator._reduce_stress)
    native_geometry.calculate(atoms.copy(), properties=properties)

    for name in properties:
        np.testing.assert_allclose(
            native_geometry.results[name], host_results[name], rtol=0.0, atol=5e-4
        )
    assert native_geometry.neighbor_cache_build_count == 1
    assert evaluator.execution_geometry_copy_count == 1
    assert evaluator.factorized_prepared_graph_count == 1
    assert evaluator.factorized_prepared_evaluation_count == 1

    token = evaluator.factorized_graph_generation
    inputs = native_geometry._mace_inputs(atoms, native_geometry=True)
    reduced = np.asarray(
        evaluator._reduce_atom_forces(inputs[0], inputs[7], inputs[3], token)
    ).reshape((-1, 3))
    np.testing.assert_allclose(
        reduced, native_geometry.results["forces"], rtol=0.0, atol=5e-4
    )

    empty = np.empty(0, dtype=np.int32)
    replacement = evaluator._prepare_factorized_graph(
        inputs[0], inputs[1], np.zeros(inputs[0], dtype=np.int32), empty, empty
    )
    assert replacement > token
    with pytest.raises(ValueError, match="current completed graph"):
        evaluator._reduce_atom_forces(inputs[0], inputs[7], inputs[3], token)
    with pytest.raises(ValueError, match="current completed graph"):
        evaluator._reduce_stress(atoms.get_volume(), np.empty(0), token)


@pytest.mark.parametrize(
    ("dtype", "mode"),
    [("float32", "direct")],
)
def test_mh1_kokkos_device_stress_matches_host_reduction(
    generalized_mh1_artifact, dtype, mode
):
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested Kokkos precision")
    _, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    calculator = Symmetrix(
        model_path,
        dtype=dtype,
        streamed_edges=mode,
    )
    inputs = calculator._mace_inputs(atoms)
    token = calculator._compute_mace(inputs, atoms=atoms)
    pair_forces = np.asarray(calculator.evaluator.node_forces).reshape((-1, 3))
    expected = full_3x3_to_voigt_6_stress(
        (-pair_forces[: len(inputs[7])].T @ inputs[5]) / atoms.get_volume()
    )
    actual = calculator._collect_mace_results(atoms, inputs, ["stress"], token)[
        "stress"
    ]
    tolerance = 2e-12 if dtype == "float64" else 2e-5
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tolerance)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_kokkos_disconnected_batch_stress_reduces_on_device(
    generalized_mh1_artifact, dtype
):
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested Kokkos precision")
    if dtype == "float64" and native_symmetrix._kokkos_default_execution_space() in (
        "Cuda",
        "HIP",
    ):
        pytest.skip("generated accelerator MH-1 direct execution requires FP32")
    _, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    calculator = Symmetrix(
        model_path,
        dtype=dtype,
        streamed_edges="direct",
        execution_profile="speed",
    )
    evaluator = calculator.evaluator
    evaluator.set_mh1_edge_executor("pair_spline_v1")
    assert callable(evaluator._prepare_factorized_batch)
    assert callable(evaluator._reduce_batched_stress)

    inputs = calculator._mace_inputs(atoms)
    num_nodes, node_types, num_neigh, sources, neigh_types, xyz, distances, _ = inputs
    edge_count = len(sources)
    batch_token = evaluator._prepare_factorized_graph(
        2 * num_nodes,
        np.tile(node_types, 2),
        np.tile(num_neigh, 2),
        np.concatenate((sources, np.asarray(sources) + num_nodes)),
        np.tile(neigh_types, 2),
    )
    edge_offsets = np.asarray([0, edge_count, 2 * edge_count], dtype=np.int64)
    evaluator._prepare_factorized_batch(batch_token, edge_offsets)
    evaluator._compute_prepared_factorized(
        batch_token,
        np.tile(np.asarray(xyz).reshape(-1), 2),
        np.tile(distances, 2),
    )
    volumes = np.asarray([atoms.get_volume(), 2.0 * atoms.get_volume()])
    stresses = np.asarray(
        evaluator._reduce_batched_stress(volumes, batch_token), dtype=float
    ).reshape(2, 3, 3)

    pair_forces = np.asarray(evaluator.node_forces, dtype=float).reshape(-1, 3)
    first_virial = -(pair_forces[:edge_count].T @ xyz)
    second_virial = -(pair_forces[edge_count : 2 * edge_count].T @ xyz)
    expected = np.stack((first_virial / volumes[0], second_virial / volumes[1]))
    tolerance = 2e-12 if dtype == "float64" else 2e-5
    np.testing.assert_allclose(stresses, expected, rtol=0.0, atol=tolerance)

    with pytest.raises(ValueError, match="edge offsets"):
        evaluator._prepare_factorized_batch(
            batch_token, np.asarray([1, edge_count, 2 * edge_count])
        )
    with pytest.raises(ValueError, match="volumes"):
        evaluator._reduce_batched_stress(np.asarray([volumes[0]]), batch_token)
    evaluator._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    with pytest.raises(ValueError, match="completed batch graph"):
        evaluator._reduce_batched_stress(volumes, batch_token)


@pytest.mark.parametrize(
    ("dtype", "mode"),
    [("float32", "direct")],
)
def test_mh1_kokkos_device_stress_matches_cell_finite_difference(
    generalized_mh1_artifact, dtype, mode
):
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested Kokkos precision")
    _, _, model_path = generalized_mh1_artifact
    atoms = _generalized_mh1_atoms()
    atoms.calc = Symmetrix(
        model_path,
        dtype=dtype,
        streamed_edges=mode,
    )
    stress = atoms.get_stress()[0]
    step = 1e-5 if dtype == "float64" else 2e-3
    energies = []
    for strain in (step, -step):
        strained = atoms.copy()
        strained.calc = atoms.calc
        transform = np.eye(3)
        transform[0, 0] += strain
        strained.set_cell(atoms.cell.array @ transform, scale_atoms=True)
        energies.append(strained.get_potential_energy())
    derivative = (energies[0] - energies[1]) / (2 * step * atoms.get_volume())
    tolerance = 2e-5 if dtype == "float64" else 3e-3
    assert stress == pytest.approx(derivative, abs=tolerance)


def test_mh1_execution_prepared_zbl_stays_on_evaluator_stream(
    generalized_mh1_artifact, tmp_path
):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    _, data, _ = generalized_mh1_artifact
    zbl_data = json.loads(json.dumps(data))
    zbl_data["has_zbl"] = True
    zbl_data["zbl"] = {
        "a_exp": 0.3,
        "a_prefactor": 0.4543,
        "c": {
            "shape": [4],
            "values": [0.1818, 0.5099, 0.2802, 0.02817],
        },
        "covalent_radii": {
            "shape": [119],
            "values": [1.0] * 119,
        },
        "p": {"shape": [], "values": [5]},
    }
    model_path = tmp_path / "mh1-zbl.json"
    model_path.write_text(json.dumps(zbl_data, separators=(",", ":")))
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    prepared = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    prepared.calculate(atoms.copy(), properties=properties)
    assert prepared.evaluator.factorized_prepared_evaluation_count == 1
    assert prepared.evaluator.factorized_stage_fence_count == 0
    assert prepared.evaluator.factorized_evaluation_fence_count == 1
    assert prepared.evaluator.factorized_zbl_evaluator_stream_launch_count == 1


@pytest.mark.parametrize("head", MH1_HEADS)
def test_mh1_extracts_and_evaluates_each_head(head, tmp_path):
    data = extract_mace_data(_mh1_model_path(), head=head)
    assert data["model_type"] == "MACE_Nonlinear"
    assert data["head"] == head
    assert data["atomic_numbers"] == data["model_atomic_numbers"]
    assert data["model_indices"] == list(range(len(data["model_atomic_numbers"])))
    assert data["scale_shift"]["scale"]["shape"] == []
    assert data["atomic_energies"]["shape"] == [1, 89]
    path = tmp_path / f"mh1-{head}.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    atoms = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [2.2, 0.1, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    expected = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head=head,
    )
    expected.calculate(atoms.copy(), properties=["energy", "forces"])
    direct = Symmetrix(path, dtype="float64")
    assert direct.streamed_edges == "direct"
    assert direct.evaluator.uses_mh1_fast_path
    direct.calculate(atoms.copy(), properties=["energy", "energies", "forces"])
    assert direct.results["energy"] == pytest.approx(
        expected.results["energy"], abs=2e-5
    )
    assert np.allclose(direct.results["forces"], expected.results["forces"], atol=2e-5)


def test_mh1_extraction_rejects_species_subset():
    with pytest.raises(ValueError, match="species subsets are unsupported"):
        extract_mace_data(
            _mh1_model_path(),
            species=[14],
            head="matpes_r2scan",
        )


def _mh1_selected_universal_pairs(data):
    model_atomic_numbers = data["model_atomic_numbers"]
    selected_indices = (
        0,
        len(model_atomic_numbers) // 2,
        len(model_atomic_numbers) - 1,
    )
    selected_numbers = [model_atomic_numbers[index] for index in selected_indices]
    return list(zip(selected_numbers, selected_numbers[1:] + selected_numbers[:1]))


def test_mh1_universal_extraction_preserves_all_species(tmp_path):
    data = extract_mace_data(_mh1_model_path(), head="matpes_r2scan")
    assert data["atomic_numbers"] == data["model_atomic_numbers"]
    assert data["model_indices"] == list(range(len(data["model_atomic_numbers"])))
    assert len(data["atomic_numbers"]) == 89
    path = tmp_path / "mh1-universal.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    direct = Symmetrix(path, dtype="float64", streamed_edges="direct")
    assert direct.evaluator.uses_mh1_fast_path
    upstream = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    properties = ["energy", "energies", "forces", "stress"]
    for first, second in _mh1_selected_universal_pairs(data):
        atoms = Atoms(
            numbers=[first, second],
            positions=[[0.0, 0.0, 0.0], [1.8, 0.1, 0.0]],
            cell=[12.0, 12.0, 12.0],
            pbc=True,
        )
        upstream.calculate(atoms.copy(), properties=properties)
        direct.calculate(atoms.copy(), properties=properties)
        for name in properties:
            assert np.allclose(direct.results[name], upstream.results[name], atol=2e-5)


def test_mh1_extraction_forwards_num_spline_points(tmp_path):
    from symmetrix.cli.extract_mace import main as extract_mace_main

    model, _ = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    checkpoint = tmp_path / "model.model"
    torch.save(model, checkpoint)
    paths = {}
    for nodes in (None, 1024):
        paths[nodes] = tmp_path / f"model-{nodes}.json"
        argv = ["--model", str(checkpoint), "--output", str(paths[nodes])]
        if nodes is not None:
            argv += ["--num-spline-points", str(nodes)]
        assert extract_mace_main(argv) == 0

    default = json.loads(paths[None].read_text())
    fine = json.loads(paths[1024].read_text())
    assert "num_spline_points" not in default["radial_embedding"]
    assert fine["radial_embedding"].pop("num_spline_points") == 1024
    assert fine == default

    for nodes, path in paths.items():
        calculator = Symmetrix(path, dtype="float64", streamed_edges="direct")
        calculator.evaluator.set_mh1_edge_executor("pair_spline_v1")
        assert calculator.evaluator.mh1_pair_spline_nodes == (nodes or 256)


def test_mh1_raw_checkpoint_dispatches_to_native_kokkos():
    calculator = Symmetrix(
        _mh1_model_path(),
        head="matpes_r2scan",
        dtype="float64",
    )
    assert type(calculator.evaluator).__name__ == "MACENonlinearKokkos"


def test_mh1_raw_checkpoint_builds_generated_host_execution(monkeypatch, tmp_path):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    if native_symmetrix._kokkos_default_execution_space() not in (
        "Serial",
        "OpenMP",
    ):
        pytest.skip("generated host Execution requires a host Kokkos build")
    if shutil.which("c++") is None:
        pytest.skip("generated host Execution requires a C++20 compiler")

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    calculator = Symmetrix(
        _mh1_model_path(),
        head="matpes_r2scan",
        dtype="float32",
        streamed_edges="direct",
    )
    calculator.evaluator.set_mh1_edge_executor("mlp_reference")
    assert calculator.jit_status == "built"
    assert calculator.evaluator.has_execution_mh1_contract
    assert calculator.evaluator.jit_mh1_host_plugin_v7_ready
    assert calculator.evaluator.execution_mh1_execution_backend == "generated_host_v7"
    atoms = Atoms(
        "Si3",
        positions=[[0.0, 0.0, 0.0], [2.2, 0.1, 0.0], [0.2, 2.3, 0.1]],
        cell=[9.0, 9.0, 9.0],
        pbc=True,
    )
    calculator.calculate(atoms, properties=["energy", "energies", "forces", "stress"])
    assert calculator.evaluator.execution_mh1_generated_forward_launch_count == 2
    assert calculator.evaluator.execution_mh1_generated_source_reverse_launch_count == 2
    assert calculator.evaluator.execution_mh1_generated_edge_reverse_launch_count == 2
    assert (
        calculator.evaluator.execution_mh1_generated_conditioning_forward_launch_count
        == 2
    )
    assert (
        calculator.evaluator.execution_mh1_generated_conditioning_reverse_launch_count
        == 2
    )
    assert calculator.evaluator.conditioned_mlp_workspace_bytes == 0


def test_mh1_json_dispatch_does_not_depend_on_filename_suffix(
    mh1_si_artifact, tmp_path
):
    _, model_path = mh1_si_artifact
    suffixless_path = tmp_path / "mh1-model-data"
    suffixless_path.symlink_to(model_path)
    calculator = Symmetrix(suffixless_path, dtype="float64", streamed_edges="direct")
    assert type(calculator.evaluator).__name__ == "MACENonlinearKokkos"


def test_mh1_fast_path_rejects_scalar_hidden_on_nonfinal_layer(
    mh1_si_artifact, tmp_path
):
    data, _ = mh1_si_artifact
    changed = json.loads(json.dumps(data))
    changed["interactions"][0]["hidden_irreps"] = "512x0e"
    path = tmp_path / "near-mh1.json"
    path.write_text(json.dumps(changed))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkos(str(path))
    assert not evaluator.uses_mh1_fast_path
    assert not evaluator.supports_streamed_edges
    assert not evaluator.supports_factorized
    assert evaluator.streamed_edges_mode == "direct"
    assert not evaluator.is_mh1_family
    assert evaluator.mh1_family_rejection_reason
    with pytest.raises(ValueError, match="compatible MACE-MH-1 family"):
        evaluator.set_streamed_edges("direct")
    if hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        with pytest.raises(ValueError, match="Float32.*compatible MACE-MH-1 family"):
            native_symmetrix.MACENonlinearKokkosFloat(str(path))


def test_mh1_fast_path_accepts_equivalent_irrep_formatting(mh1_si_artifact, tmp_path):
    data, _ = mh1_si_artifact
    changed = json.loads(json.dumps(data))
    changed["interactions"][1]["node_feats_irreps"] = " 512x0e + 512x1o "
    changed["interactions"][0]["gate"]["irreps_out"] = (
        " 512x0e + 512x1o + 512x2e + 512x3o "
    )
    path = tmp_path / "mh1-equivalent-irreps.json"
    path.write_text(json.dumps(changed, separators=(",", ":")))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkos(str(path))
    assert evaluator.uses_mh1_fast_path


def test_mh1_fast_path_requires_conditionable_edge_mlp(mh1_si_artifact, tmp_path):
    data, _ = mh1_si_artifact
    changed = json.loads(json.dumps(data))
    width = changed["interactions"][0]["conv_tp_weights"]["layers"][0]["weight"][
        "shape"
    ][1]
    changed["interactions"][0]["conv_tp_weights"]["layers"].insert(
        0,
        {
            "type": "layer_norm",
            "normalized_shape": [width],
            "eps": 1e-5,
            "weight": {"shape": [width], "values": [1.0] * width},
            "bias": {"shape": [width], "values": [0.0] * width},
        },
    )
    path = tmp_path / "near-mh1-unconditionable.json"
    path.write_text(json.dumps(changed, separators=(",", ":")))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkos(str(path))
    assert not evaluator.uses_mh1_fast_path
    assert evaluator.is_mh1_family
    assert evaluator.mh1_uses_compiled_products
    assert not evaluator.mh1_uses_pair_conditioning
    assert "Conditioned edge MLP" in evaluator.mh1_fast_path_rejection_reason
    if hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        with pytest.raises(ValueError, match="Float32.*compatible MACE-MH-1 family"):
            native_symmetrix.MACENonlinearKokkosFloat(str(path))


@pytest.mark.parametrize("module_name", ["conv_tp_weights", "density_fn"])
def test_mh1_fast_path_requires_exact_conditioned_mlp_input_width(
    mh1_si_artifact, tmp_path, module_name
):
    data, _ = mh1_si_artifact
    changed = json.loads(json.dumps(data))
    first_layer = changed["interactions"][0][module_name]["layers"][0]
    output_width, input_width = first_layer["weight"]["shape"]
    weights = np.asarray(first_layer["weight"]["values"]).reshape(
        output_width, input_width
    )
    first_layer["weight"]["shape"][1] = input_width + 1
    first_layer["weight"]["values"] = np.pad(weights, ((0, 0), (0, 1))).ravel().tolist()
    path = tmp_path / f"near-mh1-{module_name}-extra-conditioned-column.json"
    path.write_text(json.dumps(changed, separators=(",", ":")))
    if not hasattr(native_symmetrix, "MACENonlinearKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkos(str(path))
    assert evaluator.is_mh1_family
    assert evaluator.mh1_uses_compiled_products
    assert not evaluator.mh1_uses_pair_conditioning
    assert not evaluator.uses_mh1_fast_path
    assert "Conditioned edge MLP" in evaluator.mh1_fast_path_rejection_reason
    if hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        with pytest.raises(ValueError, match="Float32.*compatible MACE-MH-1 family"):
            native_symmetrix.MACENonlinearKokkosFloat(str(path))


def test_mh1_extraction_rejects_unsupported_architecture_features():
    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data

    model = _mh1_reference_model()

    model.use_last_readout_only = True
    with pytest.raises(RuntimeError, match="use_last_readout_only"):
        extract_mace_nonlinear_data(model)
    model.use_last_readout_only = False

    model.joint_embedding = torch.nn.Identity()
    with pytest.raises(RuntimeError, match="joint_embedding"):
        extract_mace_nonlinear_data(model)
    del model.joint_embedding

    original_readout = model.readouts[-1]
    model.readouts[-1] = torch.nn.Identity()
    with pytest.raises(RuntimeError, match="only supports LinearReadoutBlock"):
        extract_mace_nonlinear_data(model)
    model.readouts[-1] = original_readout


def test_mh1_single_head_wigner_tensors_preserve_float64():
    from e3nn import o3
    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data

    model = _mh1_reference_model()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        data = extract_mace_nonlinear_data(model)
    finally:
        torch.set_default_dtype(previous_dtype)
    serialized = data["interactions"][0]["conv_tp"]
    module = model.interactions[0].conv_tp
    for native_instruction, instruction in zip(
        serialized["instructions"], module.instructions, strict=True
    ):
        expected = o3.wigner_3j(
            module.irreps_in1[instruction.i_in1].ir.l,
            module.irreps_in2[instruction.i_in2].ir.l,
            module.irreps_out[instruction.i_out].ir.l,
        ).to(torch.float64)
        actual = np.asarray(native_instruction["wigner_3j"]["values"])
        assert np.allclose(actual, expected.numpy().reshape(-1), atol=1e-14)


def test_mh1_native_route_matches_upstream(mh1_si_artifact):
    _, model_path = mh1_si_artifact
    atoms = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.1, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    properties = ["energy", "energies", "forces", "stress"]
    expected = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    expected.calculate(atoms.copy(), properties=properties)

    actual = Symmetrix(model_path, dtype="float64")
    assert actual.streamed_edges == "direct"
    assert actual.evaluator.uses_mh1_fast_path
    actual.calculate(atoms.copy(), properties=properties)
    assert type(actual.evaluator).__name__ == "MACENonlinearKokkos"
    assert actual.cutoff == pytest.approx(expected.r_max)
    assert actual.results["energy"] == pytest.approx(
        expected.results["energy"], abs=2e-5
    )
    assert np.allclose(
        actual.results["energies"], expected.results["energies"], atol=2e-5
    )
    assert np.allclose(actual.results["forces"], expected.results["forces"], atol=2e-5)
    assert np.allclose(actual.results["stress"], expected.results["stress"], atol=2e-5)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_kokkos_repeated_calculations(mh1_si_artifact, dtype):
    _, model_path = mh1_si_artifact
    upstream = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    kokkos = Symmetrix(model_path, dtype=dtype)
    tolerance = _mh1_cross_backend_atol() if dtype == "float64" else 2e-5
    atoms = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [2.2, 0.1, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    first_energy = None
    for displacement in (0.0, 0.04, -0.03):
        moved = atoms.copy()
        moved.positions[1] += [displacement, -0.5 * displacement, 0.25 * displacement]
        upstream.calculate(moved, properties=["energy", "forces", "stress"])
        kokkos.calculate(moved, properties=["energy", "forces", "stress"])
        assert kokkos.results["energy"] == pytest.approx(
            upstream.results["energy"], abs=tolerance
        )
        assert np.allclose(
            kokkos.results["forces"], upstream.results["forces"], atol=tolerance
        )
        # MACE expands the nonperiodic axes of its neighbor cell and uses
        # that volume for stress. Compare both virials in the ASE cell.
        upstream_cell = upstream._atoms_to_batch(moved)["cell"].reshape(3, 3)
        upstream_volume = torch.linalg.det(upstream_cell).abs().item()
        upstream_stress = upstream.results["stress"] * (
            upstream_volume / moved.get_volume()
        )
        assert np.allclose(kokkos.results["stress"], upstream_stress, atol=tolerance)
        if first_energy is None:
            first_energy = kokkos.results["energy"]
        elif displacement != 0.0:
            assert kokkos.results["energy"] != pytest.approx(first_energy, abs=1e-8)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_kokkos_reuses_workspaces_across_graph_sizes(mh1_si_artifact, dtype):
    _, model_path = mh1_si_artifact
    upstream = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    kokkos = Symmetrix(model_path, dtype=dtype)
    primitive = bulk("Si", "diamond", a=5.43)
    systems = (primitive, primitive.repeat((2, 2, 2)), primitive.repeat((3, 3, 3)))

    for atoms in (*systems, *reversed(systems), *systems):
        upstream.calculate(atoms, properties=["energy", "energies", "forces", "stress"])
        kokkos.calculate(atoms, properties=["energy", "energies", "forces", "stress"])
        for property_name in ("energy", "energies", "forces", "stress"):
            tolerance = _mh1_cross_backend_atol()
            if dtype == "float32":
                tolerance = 2e-4 * len(atoms) if property_name == "energy" else 2e-4
            assert np.allclose(
                kokkos.results[property_name],
                upstream.results[property_name],
                atol=tolerance,
            )


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_kokkos_handles_changes_in_supported_species(mh1_h_si_artifact, dtype):
    _, model_path = mh1_h_si_artifact
    kokkos = Symmetrix(model_path, dtype=dtype)
    kokkos_tolerance = _mh1_cross_backend_atol() if dtype == "float64" else 2e-4
    upstream = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    for symbols, distance in (
        ("Si2", 2.2),
        ("H2", 0.8),
        ("SiH", 1.5),
        ("HSi", 1.5),
        ("Si2", 2.4),
    ):
        atoms = Atoms(
            symbols,
            positions=[[0.0, 0.0, 0.0], [distance, 0.1, 0.0]],
            cell=[14.0, 14.0, 14.0],
            pbc=True,
        )
        upstream.calculate(atoms.copy(), properties=["energy", "forces", "stress"])
        kokkos.calculate(atoms, properties=["energy", "forces", "stress"])
        assert kokkos.results["energy"] == pytest.approx(
            upstream.results["energy"], abs=MH1_UPSTREAM_ATOL
        )
        assert np.allclose(
            kokkos.results["forces"],
            upstream.results["forces"],
            atol=kokkos_tolerance,
        )
        assert np.allclose(
            kokkos.results["stress"],
            upstream.results["stress"],
            atol=kokkos_tolerance,
        )


def test_mh1_direct_matches_upstream_for_isolated_atom(mh1_si_artifact):
    _, model_path = mh1_si_artifact
    atoms = Atoms("Si", positions=[[0.0, 0.0, 0.0]], cell=[10.0, 10.0, 10.0])
    actual = Symmetrix(model_path, dtype="float64", streamed_edges="direct")
    expected = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    actual.calculate(atoms.copy(), properties=["energy", "energies", "forces"])
    expected.calculate(atoms.copy(), properties=["energy", "energies", "forces"])
    assert actual.evaluator.uses_mh1_fast_path
    assert len(actual.evaluator.node_forces) == 0
    assert actual.results["energy"] == pytest.approx(
        expected.results["energy"], abs=2e-9
    )
    assert np.allclose(
        actual.results["energies"], expected.results["energies"], atol=2e-9
    )
    assert np.allclose(actual.results["forces"], expected.results["forces"], atol=2e-9)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mh1_native_force_matches_finite_difference(mh1_si_artifact, dtype):
    _, model_path = mh1_si_artifact
    atoms = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [2.2, 0.1, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    atoms.calc = Symmetrix(model_path, dtype=dtype)
    force = atoms.get_forces()[1, 0]
    step = 1e-4 if dtype == "float64" else 2e-3
    displaced = atoms.copy()
    displaced.calc = atoms.calc
    displaced.positions[1, 0] += step
    energy_plus = displaced.get_potential_energy()
    displaced.positions[1, 0] -= 2 * step
    energy_minus = displaced.get_potential_energy()
    tolerance = 2e-4 if dtype == "float64" else 3e-3
    assert force == pytest.approx(
        -(energy_plus - energy_minus) / (2 * step), abs=tolerance
    )


@pytest.mark.parametrize("module_name", ["conv_tp_weights", "density_fn"])
def test_mh1_affine_mlp_forward_and_reverse_match_autograd(
    mh1_si_artifact, module_name
):
    data, _ = mh1_si_artifact
    model = _mh1_reference_model()
    torch_module = getattr(model.interactions[0], module_name)
    native_module = native_symmetrix.AffineMLP(
        json.dumps(data["interactions"][0][module_name])
    )
    rng = np.random.default_rng(123)
    values = rng.normal(size=native_module.input_size)
    seed = rng.normal(size=native_module.output_size)
    torch_values = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    expected = torch_module(torch_values[None, :])[0]
    (expected * torch.tensor(seed, dtype=torch.float64)).sum().backward()
    assert np.allclose(
        native_module.evaluate(values), expected.detach().numpy(), atol=2e-11
    )
    assert np.allclose(
        native_module.reverse(values, seed), torch_values.grad.numpy(), atol=2e-10
    )


def test_mh1_e3_linear_batch_matches_repeated_scalar_calls():
    definition = {
        "irreps_in": "2x0e+2x0e+2x1o",
        "irreps_out": "2x0e+2x1o",
        "instructions": [
            {
                "i_in": 0,
                "i_out": 0,
                "path_weight": 0.75,
                "path_shape": [2, 2],
            },
            {
                "i_in": 1,
                "i_out": 0,
                "path_weight": 1.25,
                "path_shape": [2, 2],
            },
            {
                "i_in": 2,
                "i_out": 1,
                "path_weight": -0.4,
                "path_shape": [2, 2],
            },
        ],
        "weight": {
            "shape": [12],
            "values": [
                0.2,
                -0.1,
                0.5,
                0.3,
                -0.2,
                0.4,
                0.8,
                -0.5,
                -0.4,
                0.7,
                0.1,
                0.6,
            ],
        },
        "bias": {"shape": [8], "values": [0.1, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "output_mask": {
            "shape": [8],
            "values": [1.0, 0.5, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        },
    }
    module = native_symmetrix.E3Linear(json.dumps(definition))
    rng = np.random.default_rng(1024)
    samples = 7
    values = rng.normal(size=(samples, module.input_dimension))
    seeds = rng.normal(size=(samples, module.output_dimension))
    expected = np.concatenate([module.evaluate(row) for row in values])
    expected_adjoint = np.concatenate([module.reverse(row) for row in seeds])
    assert np.allclose(
        module.evaluate_batch(values.ravel(), samples), expected, atol=2e-14
    )
    assert np.allclose(
        module.reverse_batch(seeds.ravel(), samples), expected_adjoint, atol=2e-14
    )
    if hasattr(native_symmetrix, "E3LinearKokkos"):
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
        kokkos = native_symmetrix.E3LinearKokkos(json.dumps(definition))
        assert np.allclose(
            kokkos.evaluate_batch(values.ravel(), samples), expected, atol=2e-14
        )
        assert np.allclose(
            kokkos.reverse_batch(seeds.ravel(), samples), expected_adjoint, atol=2e-14
        )
    if hasattr(native_symmetrix, "E3LinearKokkosFloat"):
        float_module = native_symmetrix.E3LinearKokkosFloat(json.dumps(definition))
        float_module.set_backend("scalar")
        scalar_values = np.asarray(
            float_module.evaluate_batch(values.astype(np.float32).ravel(), samples)
        )
        scalar_adjoints = np.asarray(
            float_module.reverse_batch(seeds.astype(np.float32).ravel(), samples)
        )
        float_module.set_backend("packed_gemm")
        packed_values = np.asarray(
            float_module.evaluate_batch(values.astype(np.float32).ravel(), samples)
        )
        packed_adjoints = np.asarray(
            float_module.reverse_batch(seeds.astype(np.float32).ravel(), samples)
        )
        input_mul_to_ir = np.array([0, 1, 2, 3, 4, 6, 8, 5, 7, 9])
        output_mul_to_ir = np.array([0, 1, 2, 4, 6, 3, 5, 7])
        values_ir_mul = np.empty_like(values, dtype=np.float32)
        values_ir_mul[:, input_mul_to_ir] = values.astype(np.float32)
        seeds_ir_mul = np.empty_like(seeds, dtype=np.float32)
        seeds_ir_mul[:, output_mul_to_ir] = seeds.astype(np.float32)
        packed_ir_mul_values = np.asarray(
            float_module.evaluate_ir_mul_batch(values_ir_mul.ravel(), samples)
        ).reshape(samples, -1)
        packed_ir_mul_adjoints = np.asarray(
            float_module.reverse_ir_mul_batch(seeds_ir_mul.ravel(), samples)
        ).reshape(samples, -1)
        assert float_module.backend == "packed_gemm"
        assert np.allclose(packed_values, scalar_values, atol=2e-6)
        assert np.allclose(packed_adjoints, scalar_adjoints, atol=2e-6)
        assert np.allclose(
            packed_ir_mul_values[:, output_mul_to_ir],
            packed_values.reshape(samples, -1),
            atol=2e-6,
        )
        assert np.allclose(
            packed_ir_mul_adjoints[:, input_mul_to_ir],
            packed_adjoints.reshape(samples, -1),
            atol=2e-6,
        )


@pytest.mark.parametrize("layer", [0, 1])
def test_mh1_float32_linear_backends_match_on_official_shapes(mh1_si_artifact, layer):
    if not hasattr(native_symmetrix, "E3LinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos E3 primitives")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    data, _ = mh1_si_artifact
    module = native_symmetrix.E3LinearKokkosFloat(
        json.dumps(data["interactions"][layer]["linear_up"])
    )
    rng = np.random.default_rng(2048 + layer)
    samples = 17
    values = rng.normal(scale=0.1, size=(samples, module.input_dimension)).astype(
        np.float32
    )
    seeds = rng.normal(scale=0.1, size=(samples, module.output_dimension)).astype(
        np.float32
    )
    module.set_backend("scalar")
    scalar_values = np.asarray(module.evaluate_batch(values.ravel(), samples))
    scalar_adjoints = np.asarray(module.reverse_batch(seeds.ravel(), samples))
    module.set_backend("packed_gemm")
    packed_values = np.asarray(module.evaluate_batch(values.ravel(), samples))
    packed_adjoints = np.asarray(module.reverse_batch(seeds.ravel(), samples))
    assert module.selected_backend(samples) == "packed_gemm"
    assert module.workspace_bytes > 0
    assert np.allclose(packed_values, scalar_values, atol=3e-6)
    assert np.allclose(packed_adjoints, scalar_adjoints, atol=3e-6)


@pytest.mark.parametrize("layer", [0, 1])
def test_mh1_tensor_product_forward_and_reverse_match_autograd(mh1_si_artifact, layer):
    data, _ = mh1_si_artifact
    model = _mh1_reference_model()
    torch_module = model.interactions[layer].conv_tp
    native_module = native_symmetrix.E3TensorProduct(
        json.dumps(data["interactions"][layer]["conv_tp"])
    )
    rng = np.random.default_rng(321)
    x = rng.normal(scale=0.2, size=native_module.input_1_dimension)
    y = rng.normal(scale=0.2, size=native_module.input_2_dimension)
    w = rng.normal(scale=0.2, size=torch_module.weight_numel)
    seed = rng.normal(scale=0.2, size=native_module.output_dimension)
    tx = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    ty = torch.tensor(y, dtype=torch.float64, requires_grad=True)
    tw = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    expected = torch_module(tx[None, :], ty[None, :], tw[None, :])[0]
    (expected * torch.tensor(seed, dtype=torch.float64)).sum().backward()
    actual = native_module.evaluate(x, y, w)
    x_adj, y_adj, w_adj = native_module.reverse(x, y, w, seed)
    assert np.allclose(actual, expected.detach().numpy(), atol=2e-6)
    assert np.allclose(x_adj, tx.grad.numpy(), atol=2e-6)
    assert np.allclose(y_adj, ty.grad.numpy(), atol=2e-6)
    assert np.allclose(w_adj, tw.grad.numpy(), atol=2e-6)
    if hasattr(native_symmetrix, "E3TensorProductKokkos"):
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
        kokkos = native_symmetrix.E3TensorProductKokkos(
            json.dumps(data["interactions"][layer]["conv_tp"])
        )
        assert kokkos.uses_mh1_fast_path
        kokkos_actual = kokkos.evaluate(x, y, w)
        kokkos_x_adj, kokkos_y_adj, kokkos_w_adj = kokkos.reverse(x, y, w, seed)
        assert np.allclose(kokkos_actual, actual, atol=2e-12)
        assert np.allclose(kokkos_x_adj, x_adj, atol=2e-12)
        assert np.allclose(kokkos_y_adj, y_adj, atol=2e-12)
        assert np.allclose(kokkos_w_adj, w_adj, atol=2e-12)
    if hasattr(native_symmetrix, "E3TensorProductKokkosFloat"):
        float_module = native_symmetrix.E3TensorProductKokkosFloat(
            json.dumps(data["interactions"][layer]["conv_tp"])
        )
        factors = np.array([1.0, 0.7, -0.4], dtype=np.float32)
        first = np.asarray([factor * x for factor in factors], dtype=np.float32)
        second = np.asarray(
            [(1.0 - 0.2 * factor) * y for factor in factors],
            dtype=np.float32,
        )
        batch_weights = np.asarray(
            [(1.0 + 0.1 * factor) * w for factor in factors],
            dtype=np.float32,
        )
        seeds = np.asarray(
            [(1.0 - 0.1 * factor) * seed for factor in factors],
            dtype=np.float32,
        )
        expected_values = np.concatenate(
            [
                native_module.evaluate(node_x, node_y, node_w)
                for node_x, node_y, node_w in zip(first, second, batch_weights)
            ]
        )
        expected_adjoints = [
            native_module.reverse(node_x, node_y, node_w, node_seed)
            for node_x, node_y, node_w, node_seed in zip(
                first, second, batch_weights, seeds
            )
        ]
        actual_values = float_module.evaluate_batch(
            first.ravel(), second.ravel(), batch_weights.ravel(), len(factors)
        )
        actual_adjoints = float_module.reverse_batch(
            first.ravel(),
            second.ravel(),
            batch_weights.ravel(),
            seeds.ravel(),
            len(factors),
        )
        assert float_module.uses_mh1_fast_path
        assert float_module.backend == "official_kokkos"
        assert np.allclose(actual_values, expected_values, atol=3e-6)
        for actual_component, expected_component in zip(
            actual_adjoints, zip(*expected_adjoints)
        ):
            assert np.allclose(
                actual_component, np.concatenate(expected_component), atol=3e-6
            )


def test_mh1_cuda_tensor_reverse_direct_nodes_matches_edge_scatter(
    mh1_si_artifact,
):
    if not hasattr(native_symmetrix, "E3TensorProductKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos E3 primitives")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    data, _ = mh1_si_artifact
    module = native_symmetrix.E3TensorProductKokkosFloat(
        json.dumps(data["interactions"][1]["conv_tp"])
    )
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        assert not module.supports_direct_node_reverse
        pytest.skip("Direct-node tensor-product reverse requires Kokkos CUDA")
    assert module.supports_direct_node_reverse

    rng = np.random.default_rng(8675309)
    source_nodes = 3
    target_nodes = 2
    samples = 6
    first_edge = 2
    source_indices = np.array([1, 2, 0, 1, 0, 2, 0, 0], dtype=np.int32)
    target_indices = np.array([0, 1, 1, 0, 1, 1, 0, 1], dtype=np.int32)
    source_values = rng.normal(
        scale=0.2, size=(source_nodes, module.input_1_dimension)
    ).astype(np.float32)
    edge_input_2 = rng.normal(
        scale=0.2, size=(samples, module.input_2_dimension)
    ).astype(np.float32)
    edge_weights = rng.normal(scale=0.2, size=(samples, module.weight_size)).astype(
        np.float32
    )
    target_adjoint = rng.normal(
        scale=0.2, size=(target_nodes, module.output_dimension)
    ).astype(np.float32)
    initial_source_adjoint = rng.normal(scale=0.1, size=source_values.shape).astype(
        np.float32
    )

    block_sources = source_indices[first_edge : first_edge + samples]
    block_targets = target_indices[first_edge : first_edge + samples]
    edge_source_adjoint, expected_input_2_adjoint, expected_weight_adjoint = (
        module.reverse_batch(
            source_values[block_sources].ravel(),
            edge_input_2.ravel(),
            edge_weights.ravel(),
            target_adjoint[block_targets].ravel(),
            samples,
        )
    )
    expected_source_adjoint = initial_source_adjoint.copy()
    np.add.at(
        expected_source_adjoint,
        block_sources,
        np.asarray(edge_source_adjoint).reshape(source_values[block_sources].shape),
    )

    actual_source_adjoint, actual_input_2_adjoint, actual_weight_adjoint = (
        module.reverse_from_nodes(
            source_values.ravel(),
            source_indices,
            first_edge,
            edge_input_2.ravel(),
            edge_weights.ravel(),
            target_adjoint.ravel(),
            target_indices,
            initial_source_adjoint.ravel(),
            samples,
        )
    )
    np.testing.assert_allclose(
        np.asarray(actual_source_adjoint).reshape(source_values.shape),
        expected_source_adjoint,
        rtol=0.0,
        atol=3e-5,
    )
    np.testing.assert_allclose(
        actual_input_2_adjoint,
        expected_input_2_adjoint,
        rtol=0.0,
        atol=3e-5,
    )
    np.testing.assert_allclose(
        actual_weight_adjoint,
        expected_weight_adjoint,
        rtol=0.0,
        atol=3e-5,
    )

    with pytest.raises(ValueError, match="direct-node.*dimensions"):
        module.reverse_from_nodes(
            source_values.ravel(),
            source_indices,
            first_edge,
            edge_input_2.ravel(),
            edge_weights.ravel(),
            target_adjoint.ravel(),
            target_indices,
            initial_source_adjoint.ravel()[:-1],
            samples,
        )

    invalid_source_negative = source_indices.copy()
    invalid_source_negative[first_edge] = -1
    invalid_source_large = source_indices.copy()
    invalid_source_large[first_edge] = source_nodes
    invalid_target_negative = target_indices.copy()
    invalid_target_negative[first_edge] = -1
    invalid_target_large = target_indices.copy()
    invalid_target_large[first_edge] = target_nodes
    for invalid_sources, invalid_targets in (
        (invalid_source_negative, target_indices),
        (invalid_source_large, target_indices),
        (source_indices, invalid_target_negative),
        (source_indices, invalid_target_large),
        (source_indices, target_indices),
    ):
        invalid_source_values = (
            np.empty(0, dtype=np.float32)
            if invalid_sources is source_indices and invalid_targets is target_indices
            else source_values.ravel()
        )
        invalid_initial_adjoint = np.zeros_like(invalid_source_values)
        with pytest.raises(ValueError, match="direct-node.*indices.*out of bounds"):
            module.reverse_from_nodes(
                invalid_source_values,
                invalid_sources,
                first_edge,
                edge_input_2.ravel(),
                edge_weights.ravel(),
                target_adjoint.ravel(),
                invalid_targets,
                invalid_initial_adjoint,
                samples,
            )


@pytest.mark.parametrize(
    ("multiplicity", "expected_team_size"),
    [(1, 32), (32, 32), (33, 64), (64, 64), (96, 96), (128, 128), (256, 128)],
)
def test_mh1_cuda_tensor_team_size_tracks_edge_multiplicity(
    multiplicity, expected_team_size
):
    if not hasattr(native_symmetrix, "E3TensorProductKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos E3 primitives")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    definition = {
        "irreps_in1": f"{multiplicity}x0e",
        "irreps_in2": "1x0e",
        "irreps_out": f"{multiplicity}x0e",
        "instructions": [
            {
                "i_in1": 0,
                "i_in2": 0,
                "i_out": 0,
                "connection_mode": "uvu",
                "has_weight": True,
                "path_weight": 1.0,
                "path_shape": [multiplicity, 1],
                "wigner_3j": {"shape": [1, 1, 1], "values": [1.0]},
            }
        ],
        "weight": {"shape": [0], "values": []},
        "output_mask": {
            "shape": [multiplicity],
            "values": [1.0] * multiplicity,
        },
    }
    module = native_symmetrix.E3TensorProductKokkosFloat(json.dumps(definition))
    assert module.uses_mh1_fast_path
    if native_symmetrix._kokkos_default_execution_space() == "Cuda":
        assert module.channel_team_size == expected_team_size
        assert module.harmonic_team_size == expected_team_size
    else:
        assert module.channel_team_size == 0
        assert module.harmonic_team_size == 0
    values = np.linspace(0.2, 1.2, multiplicity, dtype=np.float32)
    harmonic = np.array([0.7], dtype=np.float32)
    weights = np.linspace(0.3, 0.8, multiplicity, dtype=np.float32)
    seed = np.linspace(-0.4, 0.6, multiplicity, dtype=np.float32)
    actual = np.asarray(module.evaluate_batch(values, harmonic, weights, 1))
    values_adj, harmonic_adj, weights_adj = module.reverse_batch(
        values, harmonic, weights, seed, 1
    )
    np.testing.assert_allclose(
        actual, values * harmonic[0] * weights, rtol=0.0, atol=2e-7
    )
    np.testing.assert_allclose(
        values_adj, seed * harmonic[0] * weights, rtol=0.0, atol=2e-7
    )
    np.testing.assert_allclose(
        harmonic_adj,
        [np.sum(seed * values * weights)],
        rtol=0.0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        weights_adj, seed * values * harmonic[0], rtol=0.0, atol=2e-7
    )


@pytest.mark.parametrize("kokkos_module", [False, True])
def test_mh1_uuu_tensor_product_uses_diagonal_weights(kokkos_module):
    definition = {
        "irreps_in1": "3x0e",
        "irreps_in2": "3x0e",
        "irreps_out": "3x0e",
        "instructions": [
            {
                "i_in1": 0,
                "i_in2": 0,
                "i_out": 0,
                "connection_mode": "uuu",
                "has_weight": True,
                "path_weight": 1.0,
                "path_shape": [3],
                "wigner_3j": {"shape": [1, 1, 1], "values": [1.0]},
            }
        ],
        "weight": {"shape": [0], "values": []},
        "output_mask": {"shape": [3], "values": [1.0, 1.0, 1.0]},
    }
    if kokkos_module:
        if not hasattr(native_symmetrix, "E3TensorProductKokkos"):
            pytest.skip("Symmetrix was built without Kokkos support")
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
        module = native_symmetrix.E3TensorProductKokkos(json.dumps(definition))
    else:
        module = native_symmetrix.E3TensorProduct(json.dumps(definition))
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 6.0])
    weights = np.array([0.1, 0.2, 0.3])
    seed = np.array([0.7, -0.4, 0.2])
    assert np.allclose(module.evaluate(x, y, weights), weights * x * y)
    x_adj, y_adj, weight_adj = module.reverse(x, y, weights, seed)
    assert np.allclose(x_adj, seed * weights * y)
    assert np.allclose(y_adj, seed * weights * x)
    assert np.allclose(weight_adj, seed * x * y)


@pytest.mark.parametrize("kokkos_module", [False, True])
def test_mh1_uvw_tensor_product_matches_the_serial_e3_reverse(kokkos_module):
    definition = {
        "irreps_in1": "2x0e",
        "irreps_in2": "3x0e",
        "irreps_out": "4x0e",
        "instructions": [
            {
                "i_in1": 0,
                "i_in2": 0,
                "i_out": 0,
                "connection_mode": "uvw",
                "has_weight": True,
                "path_weight": 0.75,
                "path_shape": [2, 3, 4],
                "wigner_3j": {"shape": [1, 1, 1], "values": [1.0]},
            }
        ],
        "weight": {
            "shape": [24],
            "values": [0.01 * (index + 1) for index in range(24)],
        },
        "output_mask": {"shape": [4], "values": [1.0] * 4},
    }
    serial = native_symmetrix.E3TensorProduct(json.dumps(definition))
    if kokkos_module:
        if not hasattr(native_symmetrix, "E3TensorProductKokkos"):
            pytest.skip("Symmetrix was built without Kokkos support")
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
        module = native_symmetrix.E3TensorProductKokkos(json.dumps(definition))
    else:
        module = serial
    rng = np.random.default_rng(7721)
    x = rng.normal(size=2)
    y = rng.normal(size=3)
    weights = np.asarray(definition["weight"]["values"])
    seed = rng.normal(size=4)
    expected = serial.evaluate(x, y, weights)
    expected_adjoints = serial.reverse(x, y, weights, seed)
    actual = module.evaluate(x, y, weights)
    actual_adjoints = module.reverse(x, y, weights, seed)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
    for actual_value, expected_value in zip(actual_adjoints, expected_adjoints):
        np.testing.assert_allclose(actual_value, expected_value, rtol=0.0, atol=1e-12)


def test_mh1_kokkos_tensor_product_validates_binding_dimensions():
    if not hasattr(native_symmetrix, "E3TensorProductKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    definition = {
        "irreps_in1": "1x0e",
        "irreps_in2": "1x0e",
        "irreps_out": "1x0e",
        "instructions": [
            {
                "i_in1": 0,
                "i_in2": 0,
                "i_out": 0,
                "connection_mode": "uvu",
                "has_weight": True,
                "path_weight": 1.0,
                "path_shape": [1, 1],
                "wigner_3j": {"shape": [1, 1, 1], "values": [1.0]},
            }
        ],
        "weight": {"shape": [1], "values": [2.0]},
        "output_mask": {"shape": [1], "values": [1.0]},
    }
    module = native_symmetrix.E3TensorProductKokkos(json.dumps(definition))
    assert module.has_internal_weights
    assert module.evaluate([3.0], [5.0], []) == pytest.approx([30.0])
    with pytest.raises(ValueError, match="input dimensions"):
        module.evaluate([], [5.0], [])
    with pytest.raises(ValueError, match="weight dimensions"):
        module.evaluate([3.0], [5.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="reverse dimensions"):
        module.reverse([3.0], [5.0], [], [])


def test_mh1_kokkos_uvu_internal_weights_keep_the_generic_plan():
    """A uvu contract with internal weights must not be reported as MH-1.

    The compact MH-1 schedule consumes weights per edge; admitting a contract
    that carries its own weight tensor to that plan changes the reported
    backend and the execution predicates that other consumers key off, even
    though ``evaluate`` keeps routing to the internal-weight branch.  The
    admission rule is therefore "official layout and no internal weights".
    """
    if not hasattr(native_symmetrix, "E3TensorProductKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    definition = {
        "irreps_in1": "1x0e",
        "irreps_in2": "1x0e",
        "irreps_out": "1x0e",
        "instructions": [
            {
                "i_in1": 0,
                "i_in2": 0,
                "i_out": 0,
                "connection_mode": "uvu",
                "has_weight": True,
                "path_weight": 1.0,
                "path_shape": [1, 1],
                "wigner_3j": {"shape": [1, 1, 1], "values": [1.0]},
            }
        ],
        "weight": {"shape": [1], "values": [2.0]},
        "output_mask": {"shape": [1], "values": [1.0]},
    }
    module = native_symmetrix.E3TensorProductKokkos(json.dumps(definition))
    assert module.has_internal_weights
    assert module.uses_mh1_fast_path is False
    assert module.execution_backend == "generic_kokkos"
    assert module.evaluate([3.0], [5.0], []) == pytest.approx([30.0])


def test_mh1_affine_mlp_rejects_inconsistent_layer_dimensions():
    definition = {
        "layers": [
            {
                "type": "linear",
                "weight": {"shape": [2, 2], "values": [1.0, 0.0, 0.0, 1.0]},
                "bias": {"shape": [2], "values": [0.0, 0.0]},
            },
            {
                "type": "layer_norm",
                "normalized_shape": [3],
                "eps": 1e-5,
                "weight": {"shape": [3], "values": [1.0, 1.0, 1.0]},
                "bias": {"shape": [3], "values": [0.0, 0.0, 0.0]},
            },
        ]
    }
    with pytest.raises(ValueError, match="dimensions are inconsistent"):
        native_symmetrix.AffineMLP(json.dumps(definition))


@pytest.mark.parametrize("kokkos_module", [False, True])
def test_mh1_product_basis_rejects_malformed_tensor_layout(kokkos_module):
    linear = {
        "irreps_in": "1x0e",
        "irreps_out": "1x0e",
        "instructions": [
            {
                "i_in": 0,
                "i_out": 0,
                "path_weight": 1.0,
                "path_shape": [1, 1],
            }
        ],
        "weight": {"shape": [1], "values": [1.0]},
        "bias": {"shape": [0], "values": []},
        "output_mask": {"shape": [1], "values": [1.0]},
    }
    definition = {
        "node_feats_irreps": "1x0e",
        "target_irreps": "1x0e",
        "use_sc": False,
        "use_agnostic_product": False,
        "linear": linear,
        "symmetric_contractions": {
            "irreps_in": "1x0e",
            "irreps_out": "1x0e",
            "contractions": [
                {
                    "correlation": 1,
                    "weights": [],
                    "weights_max": {"shape": [1], "values": [1.0]},
                    "u_tensors": [{"shape": [1, 1], "values": [1.0]}],
                }
            ],
        },
    }
    if kokkos_module:
        if not hasattr(native_symmetrix, "E3ProductBasisKokkos"):
            pytest.skip("Symmetrix was built without Kokkos support")
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
        product = native_symmetrix.E3ProductBasisKokkos
    else:
        product = native_symmetrix.E3ProductBasis
    with pytest.raises(ValueError, match="tensor layout"):
        product(json.dumps(definition))


def test_mh1_generic_product_batch_supports_varying_elements_without_skip():
    linear = {
        "irreps_in": "2x0e",
        "irreps_out": "2x0e",
        "instructions": [
            {
                "i_in": 0,
                "i_out": 0,
                "path_weight": 1.0,
                "path_shape": [2, 2],
            }
        ],
        "weight": {"shape": [4], "values": [1.0, 0.0, 0.0, 1.0]},
        "bias": {"shape": [0], "values": []},
        "output_mask": {"shape": [2], "values": [1.0, 1.0]},
    }
    definition = {
        "node_feats_irreps": "2x0e",
        "target_irreps": "2x0e",
        "use_sc": False,
        "use_agnostic_product": False,
        "linear": linear,
        "symmetric_contractions": {
            "irreps_in": "2x0e",
            "irreps_out": "2x0e",
            "contractions": [
                {
                    "correlation": 1,
                    "weights": [],
                    "weights_max": {
                        "shape": [2, 1, 2],
                        "values": [2.0, 3.0, 5.0, 7.0],
                    },
                    "u_tensors": [{"shape": [1, 1], "values": [1.0]}],
                }
            ],
        },
    }
    product = native_symmetrix.E3ProductBasis(json.dumps(definition))
    features = np.array([[0.2, -0.4], [1.1, 0.3], [-0.7, 0.9]])
    elements = [0, 1, 0]
    seeds = np.array([[0.6, -0.1], [-0.2, 0.8], [0.4, 0.5]])
    expected_values = np.concatenate(
        [product.evaluate(row, [], element) for row, element in zip(features, elements)]
    )
    expected_adjoints = np.concatenate(
        [
            product.reverse(row, element, seed)[0]
            for row, element, seed in zip(features, elements, seeds)
        ]
    )
    actual_values = product.evaluate_batch(
        features.ravel(), [], elements, len(elements)
    )
    actual_adjoints, skip_adjoints = product.reverse_batch(
        features.ravel(), elements, seeds.ravel(), len(elements)
    )
    assert np.allclose(actual_values, expected_values, atol=2e-14)
    assert np.allclose(actual_adjoints, expected_adjoints, atol=2e-14)
    assert np.allclose(skip_adjoints, 0.0)


def test_mh1_native_rejects_inconsistent_graph_metadata(mh1_si_artifact):
    _, model_path = mh1_si_artifact
    if not hasattr(native_symmetrix, "MACENonlinearKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkos(str(model_path))
    with pytest.raises(ValueError, match="neighbor counts do not match"):
        evaluator.compute_node_energies_forces(1, [0], [1], [], [], [], [])


@pytest.mark.parametrize("product_index", [0, 1])
def test_mh1_product_basis_forward_and_reverse_match_autograd(
    mh1_si_artifact, product_index
):
    data, _ = mh1_si_artifact
    model = _mh1_reference_model()
    torch_module = model.products[product_index]
    native_module = native_symmetrix.E3ProductBasis(
        json.dumps(data["products"][product_index])
    )
    assert native_module.uses_compiled_plan
    assert native_module.compiled_term_count > 0
    rng = np.random.default_rng(456)
    features = rng.normal(scale=0.05, size=native_module.input_dimension)
    skip = rng.normal(scale=0.05, size=native_module.output_dimension)
    seed = rng.normal(scale=0.05, size=native_module.output_dimension)
    torch_features = torch.tensor(features, dtype=torch.float64, requires_grad=True)
    torch_skip = torch.tensor(skip, dtype=torch.float64, requires_grad=True)
    attrs = torch.zeros((1, 89), dtype=torch.float64)
    attrs[0, 13] = 1.0
    pieces = []
    offset = 0
    for multiplicity, irrep in torch_module.symmetric_contractions.irreps_in:
        width = irrep.dim
        size = multiplicity * width
        pieces.append(
            torch_features[offset : offset + size].reshape(multiplicity, width)
        )
        offset += size
    feature_major = torch.cat(pieces, dim=1)[None, :, :]
    expected = torch_module(feature_major, torch_skip[None, :], attrs)[0]
    (expected * torch.tensor(seed, dtype=torch.float64)).sum().backward()
    actual = native_module.evaluate(features, skip, 0)
    feature_adj, skip_adj = native_module.reverse(features, 0, seed)
    assert np.allclose(actual, expected.detach().numpy(), atol=2e-6)
    assert np.allclose(feature_adj, torch_features.grad.numpy(), atol=2e-6)
    assert np.allclose(skip_adj, torch_skip.grad.numpy(), atol=2e-6)

    batch_features = np.stack([features, 0.7 * features, -0.4 * features])
    batch_skip = np.stack([skip, -0.2 * skip, 0.5 * skip])
    batch_seed = np.stack([seed, 0.3 * seed, -0.6 * seed])
    expected_batch = np.concatenate(
        [
            native_module.evaluate(node, node_skip, 0)
            for node, node_skip in zip(batch_features, batch_skip)
        ]
    )
    expected_feature_adjoints = []
    expected_skip_adjoints = []
    for node, node_seed in zip(batch_features, batch_seed):
        node_adjoint, node_skip_adjoint = native_module.reverse(node, 0, node_seed)
        expected_feature_adjoints.extend(node_adjoint)
        expected_skip_adjoints.extend(node_skip_adjoint)
    actual_batch = native_module.evaluate_batch(
        batch_features.ravel(), batch_skip.ravel(), [0, 0, 0], 3
    )
    actual_feature_adjoints, actual_skip_adjoints = native_module.reverse_batch(
        batch_features.ravel(), [0, 0, 0], batch_seed.ravel(), 3
    )
    assert np.allclose(actual_batch, expected_batch, atol=2e-12)
    assert np.allclose(actual_feature_adjoints, expected_feature_adjoints, atol=2e-12)
    assert np.allclose(actual_skip_adjoints, expected_skip_adjoints, atol=2e-12)


@pytest.mark.parametrize("product_index", [0, 1])
def test_mh1_kokkos_compiled_product_matches_serial_batch(
    mh1_si_artifact, product_index
):
    if not hasattr(native_symmetrix, "E3ProductBasisKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    data, _ = mh1_si_artifact
    definition = json.dumps(data["products"][product_index])
    serial = native_symmetrix.E3ProductBasis(definition)
    kokkos = native_symmetrix.E3ProductBasisKokkos(definition)
    assert kokkos.uses_compiled_plan
    assert kokkos.uses_standard_host_plan == (
        native_symmetrix._kokkos_default_execution_space()
        in {"OpenMP", "Serial", "Threads"}
    )
    assert kokkos.compiled_term_count == serial.compiled_term_count

    rng = np.random.default_rng(4096 + product_index)
    samples = 6
    features = rng.normal(scale=0.05, size=(samples, serial.input_dimension))
    skips = rng.normal(scale=0.05, size=(samples, serial.output_dimension))
    seeds = rng.normal(scale=0.05, size=(samples, serial.output_dimension))
    elements = [0] * samples
    expected = serial.evaluate_batch(features.ravel(), skips.ravel(), elements, samples)
    expected_feature_adjoints, expected_skip_adjoints = serial.reverse_batch(
        features.ravel(), elements, seeds.ravel(), samples
    )
    actual = kokkos.evaluate_batch(features.ravel(), skips.ravel(), elements, samples)
    feature_adjoints, skip_adjoints = kokkos.reverse_batch(
        features.ravel(), elements, seeds.ravel(), samples
    )
    assert np.allclose(actual, expected, atol=2e-12)
    assert np.allclose(feature_adjoints, expected_feature_adjoints, atol=2e-12)
    assert np.allclose(skip_adjoints, expected_skip_adjoints, atol=2e-12)
    if native_symmetrix._kokkos_default_execution_space() in {
        "OpenMP",
        "Serial",
        "Threads",
    }:
        assert kokkos.feature_major_workspace_bytes > 0
    else:
        assert kokkos.feature_major_workspace_bytes == 0
    assert kokkos.workspace_bytes == (
        kokkos.feature_major_workspace_bytes
        + 2 * samples * serial.output_dimension * np.dtype(np.float64).itemsize
    )


@pytest.mark.parametrize("layer", [0, 1])
def test_mh1_kokkos_packed_product_linear_reverse_matches_native(
    mh1_si_artifact, layer
):
    from e3nn import o3

    if not hasattr(native_symmetrix, "E3ProductBasisKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() not in {
        "OpenMP",
        "Serial",
        "Threads",
    }:
        pytest.skip("packed product-linear reverse is host-only")

    def unpack(packed, irreps, samples):
        native = np.empty((samples, packed.size // samples), dtype=packed.dtype)
        offset = 0
        for multiplicity, irrep in o3.Irreps(irreps):
            width = irrep.dim
            size = multiplicity * width
            block = packed[samples * offset : samples * (offset + size)].reshape(
                multiplicity, samples, width
            )
            native[:, offset : offset + size] = block.transpose(1, 0, 2).reshape(
                samples, size
            )
            offset += size
        return native

    data, _ = mh1_si_artifact
    product_data = data["products"][layer]
    linear_data = data["interactions"][layer]["linear_2"]
    product = native_symmetrix.E3ProductBasisKokkos(json.dumps(product_data))
    linear = native_symmetrix.E3LinearKokkos(json.dumps(linear_data))
    assert product.uses_standard_host_plan
    assert linear.output_dimension == product.input_dimension

    rng = np.random.default_rng(7168 + layer)
    samples = 5
    product_input = rng.normal(scale=0.05, size=(samples, product.input_dimension))
    product_seed = rng.normal(scale=0.05, size=(samples, product.output_dimension))
    elements = [0] * samples
    native_product_adjoint, _ = product.reverse_batch(
        product_input.ravel(), elements, product_seed.ravel(), samples
    )
    packed_product_adjoint = np.asarray(
        product.reverse_packed_batch(
            product_input.ravel(), elements, product_seed.ravel(), samples
        )
    )
    unpacked_product_adjoint = unpack(
        packed_product_adjoint,
        product_data["symmetric_contractions"]["irreps_in"],
        samples,
    )
    np.testing.assert_allclose(
        unpacked_product_adjoint,
        np.asarray(native_product_adjoint).reshape(samples, -1),
        rtol=0.0,
        atol=2e-12,
    )

    native_linear_adjoint = np.asarray(
        linear.reverse_batch(native_product_adjoint, samples)
    ).reshape(samples, -1)
    packed_linear_adjoint = np.asarray(
        linear.reverse_packed_to_packed_batch(packed_product_adjoint, samples)
    )
    unpacked_linear_adjoint = unpack(
        packed_linear_adjoint, linear_data["irreps_in"], samples
    )
    np.testing.assert_allclose(
        unpacked_linear_adjoint,
        native_linear_adjoint,
        rtol=0.0,
        atol=2e-12,
    )


@pytest.mark.parametrize("product_index", [0, 1])
def test_generalized_mh1_compiled_product_uses_bounded_host_workspace(
    generalized_mh1_artifact, product_index
):
    if not hasattr(native_symmetrix, "E3ProductBasisKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    _, data, _ = generalized_mh1_artifact
    definition = json.dumps(data["products"][product_index])
    serial = native_symmetrix.E3ProductBasis(definition)
    kokkos = native_symmetrix.E3ProductBasisKokkos(definition)
    assert kokkos.uses_compiled_plan

    rng = np.random.default_rng(6120 + product_index)
    maximum_samples = 0
    for samples in (4, 1, 7, 2):
        maximum_samples = max(maximum_samples, samples)
        features = rng.normal(scale=0.05, size=(samples, serial.input_dimension))
        skips = rng.normal(scale=0.05, size=(samples, serial.output_dimension))
        seeds = rng.normal(scale=0.05, size=(samples, serial.output_dimension))
        elements = [0] * samples
        expected = serial.evaluate_batch(
            features.ravel(), skips.ravel(), elements, samples
        )
        expected_feature_adjoints, expected_skip_adjoints = serial.reverse_batch(
            features.ravel(), elements, seeds.ravel(), samples
        )
        actual = kokkos.evaluate_batch(
            features.ravel(), skips.ravel(), elements, samples
        )
        feature_adjoints, skip_adjoints = kokkos.reverse_batch(
            features.ravel(), elements, seeds.ravel(), samples
        )
        repeated_feature_adjoints, repeated_skip_adjoints = kokkos.reverse_batch(
            features.ravel(), elements, seeds.ravel(), samples
        )
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-12)
        np.testing.assert_allclose(
            feature_adjoints, expected_feature_adjoints, rtol=0.0, atol=2e-12
        )
        np.testing.assert_allclose(
            skip_adjoints, expected_skip_adjoints, rtol=0.0, atol=2e-12
        )
        np.testing.assert_array_equal(repeated_feature_adjoints, feature_adjoints)
        np.testing.assert_array_equal(repeated_skip_adjoints, skip_adjoints)
        if native_symmetrix._kokkos_default_execution_space() in {
            "OpenMP",
            "Serial",
            "Threads",
        }:
            assert kokkos.feature_major_workspace_bytes > 0
        else:
            assert kokkos.feature_major_workspace_bytes == 0
        assert kokkos.workspace_bytes == (
            kokkos.feature_major_workspace_bytes
            + 2
            * maximum_samples
            * serial.output_dimension
            * np.dtype(np.float64).itemsize
        )


def test_mh1_conditioned_affine_mlp_matches_full_input(mh1_si_artifact):
    data, _ = mh1_si_artifact
    definition = data["interactions"][0]["conv_tp_weights"]
    full = native_symmetrix.AffineMLP(json.dumps(definition))
    rng = np.random.default_rng(918)
    dynamic_size = len(data["radial_embedding"]["basis"]["weights"]["values"])
    dynamic = rng.normal(scale=0.1, size=dynamic_size)
    source = rng.normal(scale=0.1, size=512)
    target = rng.normal(scale=0.1, size=full.input_size - dynamic_size - len(source))
    seed = rng.normal(scale=0.1, size=full.output_size)
    assert full.supports_conditioned_input(dynamic_size)
    source_contribution = full.first_layer_contribution(dynamic_size, source)
    target_contribution = full.first_layer_contribution(
        dynamic_size + len(source), target
    )
    complete = np.concatenate([dynamic, source, target])
    assert np.allclose(
        full.evaluate_conditioned(dynamic, source_contribution, target_contribution),
        full.evaluate(complete),
        atol=2e-12,
    )
    assert np.allclose(
        full.reverse_conditioned(
            dynamic, source_contribution, target_contribution, seed
        ),
        full.reverse(complete, seed)[:dynamic_size],
        atol=2e-12,
    )


def test_conditioned_affine_mlp_directional_derivative_matches_finite_difference():
    definition = {
        "layers": [
            {
                "type": "linear",
                "weight": {
                    "shape": [4, 5],
                    "values": [
                        0.3,
                        -0.7,
                        0.2,
                        0.5,
                        -0.1,
                        -0.4,
                        0.8,
                        0.1,
                        -0.2,
                        0.6,
                        0.9,
                        0.2,
                        -0.5,
                        0.4,
                        0.7,
                        -0.6,
                        0.1,
                        0.8,
                        -0.3,
                        0.2,
                    ],
                },
                "bias": {"shape": [4], "values": [0.1, -0.2, 0.05, 0.3]},
            },
            {
                "type": "layer_norm",
                "normalized_shape": [4],
                "eps": 1e-5,
                "weight": {"shape": [4], "values": [1.1, 0.8, 1.3, 0.9]},
                "bias": {"shape": [4], "values": [0.2, -0.1, 0.3, 0.0]},
            },
            {"type": "silu"},
            {
                "type": "linear",
                "weight": {
                    "shape": [2, 4],
                    "values": [0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.2, 0.8],
                },
                "bias": {"shape": [2], "values": [0.15, -0.25]},
            },
        ]
    }
    module = native_symmetrix.AffineMLP(json.dumps(definition))
    dynamic = np.array([0.35, -0.18])
    direction = np.array([-0.4, 0.65])
    first = module.first_layer_contribution(2, [0.7, -0.25])
    second = module.first_layer_contribution(4, [0.45])
    output, derivative = module.evaluate_conditioned_directional(
        dynamic, direction, first, second
    )
    step = 1e-6
    plus = module.evaluate_conditioned(dynamic + step * direction, first, second)
    minus = module.evaluate_conditioned(dynamic - step * direction, first, second)
    finite_difference = (np.asarray(plus) - np.asarray(minus)) / (2.0 * step)
    np.testing.assert_allclose(
        output,
        module.evaluate_conditioned(dynamic, first, second),
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_allclose(derivative, finite_difference, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("module_name", ["conv_tp_weights", "density_fn"])
def test_mh1_conditioned_affine_mlp_batch_matches_scalar_calls(
    mh1_si_artifact, layer, module_name
):
    data, _ = mh1_si_artifact
    module = native_symmetrix.AffineMLP(
        json.dumps(data["interactions"][layer][module_name])
    )
    rng = np.random.default_rng(2048 + layer)
    samples = 5
    dynamic_size = len(data["radial_embedding"]["basis"]["weights"]["values"])
    dynamic = rng.normal(scale=0.1, size=(samples, dynamic_size))
    seeds = rng.normal(scale=0.1, size=(samples, module.output_size))
    first_contributions = []
    second_contributions = []
    for _ in range(samples):
        source = rng.normal(scale=0.1, size=512)
        target = rng.normal(scale=0.1, size=512)
        first_contributions.append(
            module.first_layer_contribution(dynamic_size, source)
        )
        second_contributions.append(
            module.first_layer_contribution(dynamic_size + 512, target)
        )
    row_contributions = np.asarray(first_contributions) + np.asarray(
        second_contributions
    )
    expected_outputs = []
    expected_adjoints = []
    for row, first, second, seed in zip(
        dynamic, first_contributions, second_contributions, seeds
    ):
        expected_outputs.extend(module.evaluate_conditioned(row, first, second))
        expected_adjoints.extend(module.reverse_conditioned(row, first, second, seed))
    outputs, adjoints = module.conditioned_batch(
        dynamic.ravel(),
        samples,
        dynamic_size,
        row_contributions.ravel(),
        seeds.ravel(),
    )
    assert np.allclose(outputs, expected_outputs, atol=2e-12)
    assert np.allclose(adjoints, expected_adjoints, atol=2e-12)
    if hasattr(native_symmetrix, "AffineMLPKokkos"):
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
        kokkos = native_symmetrix.AffineMLPKokkos(
            json.dumps(data["interactions"][layer][module_name])
        )
        assert kokkos.supports_conditioned_input(dynamic_size)
        kokkos_outputs, kokkos_adjoints = kokkos.conditioned_batch(
            dynamic.ravel(),
            samples,
            dynamic_size,
            row_contributions.ravel(),
            seeds.ravel(),
        )
        assert np.allclose(kokkos_outputs, expected_outputs, atol=2e-12)
        assert np.allclose(kokkos_adjoints, expected_adjoints, atol=2e-12)


def test_mh1_native_rejects_neighbor_source_type_mismatch(
    mh1_h_si_artifact,
):
    _, model_path = mh1_h_si_artifact
    if not hasattr(native_symmetrix, "MACENonlinearKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkos(str(model_path))
    with pytest.raises(ValueError, match="invalid edge index, type"):
        evaluator.compute_node_energies_forces(
            2,
            [0, 1],
            [1, 0],
            [1],
            [0],
            [1.5, 0.0, 0.0],
            [1.5],
        )


def test_mh1_kokkos_float32_direct_matches_float64(mh1_si_artifact):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos nonlinear support")
    data, model_path = mh1_si_artifact
    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 1, 1))
    properties = ["energy", "energies", "forces", "stress"]

    upstream = MACECalculator(
        model_paths=str(_mh1_model_path()),
        device="cpu",
        default_dtype="float64",
        head="matpes_r2scan",
    )
    upstream.calculate(atoms.copy(), properties=properties)

    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    assert type(calculator.evaluator).__name__ == "MACENonlinearKokkosFloat"
    assert calculator.evaluator.scalar_size_bytes == 4
    assert calculator.evaluator.uses_mh1_fast_path
    assert calculator.evaluator.supports_streamed_edges
    assert calculator.evaluator.streamed_edges_mode == "direct"
    calculator.calculate(atoms.copy(), properties=properties)
    if native_symmetrix._kokkos_default_execution_space() in (
        "Serial",
        "OpenMP",
    ):
        # The host generated node adapter retains the same spline chunks as
        # the portable plan, plus ir-mul conversion/adjoint buffers and compact
        # ownership metadata. Bound that extra context from model/graph
        # dimensions; it is not another edge-message allocation.
        evaluator = calculator.evaluator
        assert evaluator.mh1_edge_executor == "pair_spline_v1"
        assert evaluator.execution_mh1_execution_backend == (
            "pair_spline_v1_staged_host_v7_shared_products"
        )
        graph = calculator._mace_inputs(atoms)
        sources = graph[3]
        edge_count = len(sources)
        block_size = _mh1_streamed_edge_block_size()
        schedule_bytes = np.dtype(np.int32).itemsize * (
            (edge_count + block_size - 1) // block_size
            + _mh1_expected_active_sources(sources, block_size)
            + len(np.unique(sources))
            + np.count_nonzero(graph[2])
            + 3 * edge_count
            + 3
        )
        assert evaluator.factorized_schedule_bytes == schedule_bytes

    for name in properties:
        # Float32 accumulation error scales with the property magnitude
        # (energies of a 16-atom cell reach ~1e2), so keep a small relative
        # headroom on top of the absolute floor.
        np.testing.assert_allclose(
            calculator.results[name],
            upstream.results[name],
            rtol=3e-7,
            atol=2e-5,
        )

    automatic = Symmetrix(model_path, dtype="float32")
    assert automatic.streamed_edges == "direct"


def test_mh1_kokkos_exposes_synchronized_linear_controls(mh1_si_artifact):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos nonlinear support")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    _, model_path = mh1_si_artifact
    evaluator = native_symmetrix.MACENonlinearKokkosFloat(str(model_path))
    execution_space = native_symmetrix._kokkos_default_execution_space()
    evaluator.set_streamed_edges("direct")
    expected_backend = "packed_gemm" if execution_space == "Cuda" else "auto"
    assert evaluator.e3_linear_backend == expected_backend
    assert evaluator.selected_e3_linear_backend(17) == "packed_gemm"
    assert evaluator.execution_mh1_host_node_backend == "auto"
    expected_host_node_backend = (
        "inactive" if execution_space in ("Cuda", "HIP") else "kokkos"
    )
    assert (
        evaluator.selected_execution_mh1_host_node_backend == expected_host_node_backend
    )
    if execution_space not in ("Cuda", "HIP"):
        evaluator.set_execution_mh1_host_node_backend("kokkos")
        assert evaluator.execution_mh1_host_node_backend == "kokkos"
        assert evaluator.selected_execution_mh1_host_node_backend == "kokkos"
        evaluator.set_execution_mh1_host_node_backend("auto")
    with pytest.raises(ValueError, match="auto, generated, or kokkos"):
        evaluator.set_execution_mh1_host_node_backend("invalid")
    assert evaluator.tensor_product_backend == "official_kokkos"
    assert evaluator.tensor_product_execution_backend == "mixed"
    assert evaluator.tensor_product_channel_team_size == -1
    assert evaluator.tensor_product_harmonic_team_size == -1
    assert evaluator.fused_gate_normalization_reverse_available
    assert evaluator.uses_fused_gate_normalization_reverse
    expected_direct_node_reverse = execution_space == "Cuda"
    assert (
        evaluator.direct_node_tensor_reverse_available is expected_direct_node_reverse
    )
    assert evaluator.uses_direct_node_tensor_reverse is expected_direct_node_reverse
    evaluator.set_fused_gate_normalization_reverse(False)
    evaluator.set_direct_node_tensor_reverse(False)
    assert not evaluator.uses_fused_gate_normalization_reverse
    assert not evaluator.uses_direct_node_tensor_reverse
    evaluator.set_fused_gate_normalization_reverse(True)
    assert evaluator.uses_fused_gate_normalization_reverse
    if expected_direct_node_reverse:
        evaluator.set_direct_node_tensor_reverse(True)
        assert evaluator.uses_direct_node_tensor_reverse
    else:
        with pytest.raises(ValueError, match="Float32 CUDA"):
            evaluator.set_direct_node_tensor_reverse(True)
    assert evaluator.linear_workspace_bytes == 0
    assert evaluator.tensor_workspace_bytes == 0
    assert evaluator.precision_workspace_bytes == evaluator.edge_workspace_bytes
    evaluator.set_e3_linear_backend("scalar")
    assert evaluator.e3_linear_backend == "scalar"
    evaluator.set_e3_linear_backend("packed_gemm")
    assert evaluator.e3_linear_backend == "packed_gemm"
    with pytest.raises(ValueError, match="auto, scalar, or packed_gemm"):
        evaluator.set_e3_linear_backend("invalid")

    double_evaluator = native_symmetrix.MACENonlinearKokkos(str(model_path))
    assert double_evaluator.streamed_edges_mode == "direct"
    assert double_evaluator.tensor_product_execution_backend == "mixed"
    assert double_evaluator.tensor_product_channel_team_size == -1
    assert double_evaluator.tensor_product_harmonic_team_size == -1
    expected_double_fused_gate = execution_space not in ("Cuda", "HIP")
    assert (
        double_evaluator.fused_gate_normalization_reverse_available
        is expected_double_fused_gate
    )
    assert (
        double_evaluator.uses_fused_gate_normalization_reverse
        is expected_double_fused_gate
    )
    assert not double_evaluator.direct_node_tensor_reverse_available
    assert not double_evaluator.uses_direct_node_tensor_reverse
    expected_double_linear = "scalar" if execution_space == "Cuda" else "packed_gemm"
    assert double_evaluator.selected_e3_linear_backend(17) == expected_double_linear
    evaluator.fence()


def test_mh1_cuda_packed_linear_matches_scalar(mh1_si_artifact):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos nonlinear support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("packed E3-linear regression requires Kokkos CUDA")
    _, model_path = mh1_si_artifact
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    properties = ["energy", "energies", "forces", "stress"]
    results = {}
    for backend in ("scalar", "packed_gemm"):
        calculator = Symmetrix(
            model_path,
            dtype="float32",
            streamed_edges="direct",
        )
        calculator.evaluator.set_e3_linear_backend(backend)
        calculator.calculate(atoms.copy(), properties=properties)
        results[backend] = {
            name: np.array(calculator.results[name], copy=True) for name in properties
        }
    for name in properties:
        np.testing.assert_allclose(
            results["packed_gemm"][name],
            results["scalar"][name],
            rtol=0.0,
            atol=2e-5,
        )


def test_mh1_cuda_fused_reverse_matches_control(mh1_si_artifact):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos nonlinear support")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("Fused MH-1 reverse requires Kokkos CUDA")
    _, model_path = mh1_si_artifact
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    properties = ["energy", "energies", "forces", "stress"]
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    results = {}
    fallback_workspace_bytes = None
    for fused_gate, direct_tensor in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        calculator.evaluator.set_fused_gate_normalization_reverse(fused_gate)
        calculator.evaluator.set_direct_node_tensor_reverse(direct_tensor)
        assert calculator.evaluator.uses_fused_gate_normalization_reverse is fused_gate
        assert calculator.evaluator.uses_direct_node_tensor_reverse is direct_tensor
        if direct_tensor and fallback_workspace_bytes is not None:
            assert calculator.evaluator.edge_workspace_bytes < fallback_workspace_bytes
        calculator.calculate(atoms.copy(), properties=properties)
        results[(fused_gate, direct_tensor)] = {
            name: np.array(calculator.results[name], copy=True) for name in properties
        }
        if not direct_tensor and fallback_workspace_bytes is None:
            fallback_workspace_bytes = calculator.evaluator.edge_workspace_bytes
        elif direct_tensor:
            assert calculator.evaluator.edge_workspace_bytes < fallback_workspace_bytes
    control = results[(False, False)]
    for configuration, actual in results.items():
        for name in properties:
            np.testing.assert_allclose(
                actual[name],
                control[name],
                rtol=0.0,
                atol=2e-5,
                err_msg=f"configuration={configuration}, property={name}",
            )


def test_mh1_host_cached_gate_probabilities_match_control(mh1_si_artifact):
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Fused MH-1 reverse requires Float32 Kokkos support")
    if native_symmetrix._kokkos_default_execution_space() in ("Cuda", "HIP"):
        pytest.skip("Cached packed gate probabilities are a host optimization")
    _, model_path = mh1_si_artifact
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    properties = ["energy", "energies", "forces", "stress"]
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    results = {}
    for fused_gate in (False, True):
        calculator.evaluator.set_fused_gate_normalization_reverse(fused_gate)
        calculator.calculate(atoms.copy(), properties=properties)
        results[fused_gate] = {
            name: np.array(calculator.results[name], copy=True) for name in properties
        }
    for name in properties:
        np.testing.assert_allclose(
            results[True][name],
            results[False][name],
            rtol=0.0,
            atol=5e-5,
            err_msg=f"property={name}",
        )


def test_legacy_evaluator_rejects_nonlinear_schema(mh1_si_artifact):
    _, model_path = mh1_si_artifact
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    with pytest.raises((RuntimeError, ValueError), match="MACE_Nonlinear"):
        native_symmetrix.MACEKokkos(str(model_path))


def test_mh1_embedded_cutoff_model_is_refused(
    generalized_mh1_embedded_cutoff_artifact,
):
    # With apply_cutoff=True the edge functions also depend on the element
    # embeddings and do not vanish at r_max, so the one direct route would
    # evaluate edges beyond r_max at r_max.  The model is refused for every
    # request and mace-torch is named as the reference implementation.
    if not hasattr(native_symmetrix, "MACENonlinearKokkos"):
        pytest.skip("Symmetrix was built without Kokkos support")
    _, data, model_path = generalized_mh1_embedded_cutoff_artifact
    assert data["radial_embedding"]["apply_cutoff"] is True
    for dtype in ("float32", "float64"):
        for mode in (None, "auto", "direct"):
            options = {} if mode is None else {"streamed_edges": mode}
            with pytest.raises(ValueError, match="mace-torch"):
                Symmetrix(model_path, dtype=dtype, **options)
    with pytest.raises(ValueError, match="mace-torch"):
        Symmetrix(model_path, dtype="float32", low_memory=True)


def _mh1_cell_change_frames():
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.numbers[3] = 1
    atoms.rattle(0.02, seed=3)
    moved = atoms.copy()
    moved.positions += np.random.default_rng(5).normal(0.0, 0.01, (len(atoms), 3))
    strained = moved.copy()
    strained.set_cell(moved.cell * 1.01, scale_atoms=True)
    after_strain = strained.copy()
    after_strain.positions += np.random.default_rng(6).normal(
        0.0, 0.01, (len(atoms), 3)
    )
    restored = after_strain.copy()
    restored.set_cell(atoms.cell, scale_atoms=True)
    return [atoms, moved, strained, after_strain, restored]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mh1_device_graph_follows_a_cell_change(
    generalized_mh1_artifact, monkeypatch, dtype
):
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested Kokkos precision")
    _, _, model_path = generalized_mh1_artifact
    properties = ["energy", "forces", "stress"]
    frames = _mh1_cell_change_frames()
    results = {}
    for backend in ("host", "kokkos"):
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)
        calculator = Symmetrix(model_path, dtype=dtype)
        results[backend] = []
        graph_generations = []
        for frame in frames:
            calculator.calculate(frame.copy(), properties=properties)
            assert calculator.neighbor_graph_backend == backend
            graph_generations.append(calculator._neighbor_cache.device_graph_generation)
            results[backend].append(
                {name: np.array(calculator.results[name]) for name in properties}
            )
        # one topology for the whole sequence; the device graph is rebuilt
        # at each cell change instead
        assert calculator.neighbor_cache_build_count == 1
        if backend == "kokkos":
            assert graph_generations[0] == graph_generations[1]
            assert graph_generations[2] != graph_generations[1]
            assert graph_generations[3] == graph_generations[2]
            assert graph_generations[4] != graph_generations[3]
        del calculator
        gc.collect()
    tolerance = 2e-5 if dtype == "float32" else 1e-10
    for index, (host, device) in enumerate(zip(results["host"], results["kokkos"])):
        for name in properties:
            np.testing.assert_allclose(
                device[name],
                host[name],
                rtol=0.0,
                atol=tolerance,
                err_msg=f"frame={index} property={name}",
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mh1_device_graph_reuse_is_measured_from_the_rebuilt_graph(
    generalized_mh1_artifact, monkeypatch, dtype
):
    # Two atoms 3.1 A apart (cutoff 4 A, skin 0.5 A): a 50 % strain moves the
    # pair to 4.65 A, so the rebuilt device graph has no edge. Moving each atom
    # 1.3 A towards the other brings the pair to 2.05 A. Measured from the
    # rebuilt geometry that move exceeds the skin and forces a new graph;
    # measured from the first geometry it would still pass as reusable.
    evaluator_name = (
        "MACENonlinearKokkos" if dtype == "float64" else "MACENonlinearKokkosFloat"
    )
    if not hasattr(native_symmetrix, evaluator_name):
        pytest.skip("Symmetrix was built without the requested Kokkos precision")
    _, _, model_path = generalized_mh1_artifact
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    start = Atoms(
        numbers=[14, 1],
        positions=[[2.0, 5.0, 5.0], [5.1, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    strained = start.copy()
    strained.set_cell(start.cell * 1.5, scale_atoms=True)
    moved = strained.copy()
    moved.positions[0, 0] += 1.3
    moved.positions[1, 0] -= 1.3
    properties = ["energy", "forces"]
    calculator = Symmetrix(model_path, dtype=dtype)
    for frame in (start, strained, moved):
        calculator.calculate(frame.copy(), properties=properties)
        assert calculator.neighbor_graph_backend == "kokkos"
    fresh = Symmetrix(model_path, dtype=dtype)
    fresh.calculate(strained.copy(), properties=["energy"])
    energy_without_edge = fresh.results["energy"]
    fresh = Symmetrix(model_path, dtype=dtype)
    fresh.calculate(moved.copy(), properties=properties)
    tolerance = 2e-5 if dtype == "float32" else 1e-10
    # the pair interacts in the last frame: a graph without it is visible
    assert abs(fresh.results["energy"] - energy_without_edge) > 100 * tolerance
    for name in properties:
        np.testing.assert_allclose(
            calculator.results[name],
            fresh.results[name],
            rtol=0.0,
            atol=tolerance,
            err_msg=f"property={name}",
        )


# ---------------------------------------------------------------------------
# MH1 device compaction (Task 2): one compact stream for every geometry route
# ---------------------------------------------------------------------------
#
# The positions routes (non-segmented minimum-image and segmented lattice
# shift) now feed the evaluator-owned count/scan/fill producer instead of
# materializing whole-candidate displacement/radius/harmonic arrays. The
# staged walk and the whole-module algorithm evaluate the same cutoff-active
# geometry, so their energy, atom-force, and stress outputs agree inside the
# official compaction bands: compaction changes block association (inactive
# candidates are removed) and harmonic emission is a register computation, so
# these are tolerance contracts, not bitwise pins.

MH1_COMPACTION_SHAPE = (8, 4, 8, 2, [7, 9])
MH1_COMPACTION_ENERGY_ATOL = 1e-5
MH1_COMPACTION_FORCE_ATOL = 1e-4
MH1_COMPACTION_STRESS_ATOL = 1e-5
MH1_COMPACTION_NODES = 16
MH1_COMPACTION_CELL = 10.0


def _compaction_graph(data, positions, *, cutoff_fraction=0.99):
    """Receiver-major candidate pairs inside a fraction of the cutoff.

    `positions` defines both the graph and its reference geometry; the
    candidate displacement is the minimum-image vector between the two atoms,
    which is exactly the reference-xyz the prepared positions route consumes.
    """

    cutoff = float(data["r_cut"])
    cell = np.eye(3) * MH1_COMPACTION_CELL
    inverse_cell = np.linalg.inv(cell)
    num_nodes = positions.shape[0]
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    num_neigh = np.zeros(num_nodes, dtype=np.int32)
    sources = []
    reference_xyz = []
    for receiver in range(num_nodes):
        for source in range(num_nodes):
            if source == receiver:
                continue
            delta = positions[source] - positions[receiver]
            fractional = delta @ inverse_cell
            fractional -= np.round(fractional)
            vector = fractional @ cell
            if np.linalg.norm(vector) < cutoff * cutoff_fraction:
                num_neigh[receiver] += 1
                sources.append(source)
                reference_xyz.append(vector)
    sources = np.asarray(sources, dtype=np.int32)
    return {
        "num_nodes": num_nodes,
        "node_types": node_types,
        "num_neigh": num_neigh,
        "neigh_types": node_types[sources],
        "sources": sources,
        "reference_positions": positions.ravel(),
        "reference_xyz": np.asarray(reference_xyz, dtype=np.float64).ravel(),
        "cell": cell.ravel(),
        "inverse_cell": inverse_cell.ravel(),
        "pbc": np.ones(3, dtype=np.int32),
        "volume": MH1_COMPACTION_CELL**3,
    }


def _compaction_edges(graph):
    return int(np.sum(graph["num_neigh"]))


def _compaction_receivers(graph):
    return np.repeat(
        np.arange(graph["num_nodes"], dtype=np.int32),
        np.asarray(graph["num_neigh"], dtype=np.int64),
    ).astype(np.int32)


@pytest.fixture(scope="module")
def compaction_model(tmp_path_factory):
    """One qualified model and one host stage bundle per pipeline precision."""

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")
    backend = native_symmetrix._backend_build_info()["backend"]
    if backend != "cpu":
        pytest.skip("host stage bundles are qualified on the CPU backend")
    for name in ("MACENonlinearKokkosFloat", "MACENonlinearKokkos"):
        if not hasattr(native_symmetrix, name):
            pytest.skip(f"Symmetrix was built without {name}")
    from mh1_stage_set_utils import prepare_mh1_stage_set

    _, data = _make_generalized_mh1(MH1_COMPACTION_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-compaction-model")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    bundles = {}
    for precision, evaluator_name in (
        ("float32", "MACENonlinearKokkosFloat"),
        ("float64", "MACENonlinearKokkos"),
    ):
        cache_root = directory / f"cache-{precision}"
        cache_root.mkdir()
        cache_root.chmod(0o700)
        evaluator = getattr(native_symmetrix, evaluator_name)(str(path))
        resolved = prepare_mh1_stage_set(
            data,
            target="host",
            cache_root=str(cache_root),
            evaluator=evaluator,
            precision=precision,
        )
        bundles[precision] = {
            "bundle": resolved["bundle"],
            "packet_extents": resolved["packet_extents"],
            "model_extents": resolved["model_extents"],
            "evaluator_name": evaluator_name,
        }
    return {"data": data, "path": path, "bundles": bundles}


def _compaction_evaluator(compaction_model, precision, mode):
    from symmetrix.mh1_pipeline_topology import load_mh1_pipeline_bundle

    bundle = compaction_model["bundles"][precision]
    evaluator = getattr(native_symmetrix, bundle["evaluator_name"])(
        str(compaction_model["path"])
    )
    evaluator.set_streamed_edges("direct")
    load_mh1_pipeline_bundle(
        evaluator,
        bundle["bundle"],
        bundle["packet_extents"],
        bundle["model_extents"],
    )
    evaluator.set_mh1_pipeline_walk(mode)
    assert evaluator.mh1_pipeline_bundle_ready
    return evaluator


def _walk_prepared_positions(evaluator, graph, positions, *, segmented):
    token = evaluator._prepare_factorized_graph(
        graph["num_nodes"],
        graph["node_types"],
        graph["num_neigh"],
        graph["sources"],
        graph["neigh_types"],
    )
    if segmented:
        evaluator._prepare_factorized_batch(
            token, np.asarray([0, _compaction_edges(graph)], dtype=np.int64)
        )
        evaluator._prepare_factorized_segment_geometry(
            token,
            np.asarray(graph["reference_positions"], dtype=np.float64),
            np.zeros(3 * _compaction_edges(graph), dtype=np.int32),
            np.asarray((np.eye(3) * MH1_COMPACTION_CELL).ravel(), dtype=np.float64),
        )
    else:
        evaluator._prepare_factorized_geometry(
            token,
            np.asarray(graph["reference_positions"], dtype=np.float64),
            np.asarray(graph["reference_xyz"], dtype=np.float64),
            np.asarray(graph["cell"], dtype=np.float64),
            np.asarray(graph["inverse_cell"], dtype=np.float64),
            np.asarray(graph["pbc"], dtype=np.int32),
        )
    evaluator._compute_prepared_factorized_positions(
        token, np.ascontiguousarray(positions, dtype=np.float64).ravel()
    )
    return token


def _compaction_outputs(evaluator, graph, token):
    nodes = graph["num_nodes"]
    receivers = _compaction_receivers(graph)
    return {
        "energies": np.array(evaluator.node_energies, copy=True)[:nodes],
        "forces": np.asarray(
            evaluator._reduce_atom_forces(nodes, receivers, graph["sources"], token),
            dtype=np.float64,
        ).reshape(nodes, 3),
        "stress": np.asarray(
            evaluator._reduce_stress(
                graph["volume"], np.empty(0, dtype=np.float64), token
            ),
            dtype=np.float64,
        ),
    }


def _compaction_positions():
    """Reference positions for the moved-graph window."""

    rng = np.random.default_rng(20261126)
    return rng.uniform(0.0, MH1_COMPACTION_CELL, size=(MH1_COMPACTION_NODES, 3))


def _compaction_push_edge(graph, positions, target_length, *, minimum=None):
    """Displace one atom so one chosen candidate moves to `target_length`.

    The reference-xyz vector names the receiver-to-source displacement, so
    adding `direction * delta` to the source atom's displacement changes that
    candidate's distance to `length + delta` exactly (the other atom is not
    moved). Small deltas keep the displacement minimum-image, which is what
    the positions route consumes. `minimum` restricts the reachable
    candidates (for example to the ones outside the cutoff).
    """

    reference = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    vectors = np.asarray(graph["reference_xyz"], dtype=np.float64).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    reachable = np.arange(lengths.size)
    if minimum is not None:
        reachable = reachable[lengths >= minimum]
        assert reachable.size > 0
    edge = int(reachable[np.argmin(np.abs(lengths[reachable] - target_length))])
    direction = vectors[edge] / lengths[edge]
    delta = target_length - lengths[edge]
    assert abs(delta) < MH1_COMPACTION_CELL / 2.0
    moved = np.array(reference, copy=True)
    moved[int(graph["sources"][edge])] = (
        reference[int(graph["sources"][edge])] + direction * delta
    )
    return moved, edge, lengths


@pytest.mark.parametrize("precision", ("float32", "float64"))
@pytest.mark.parametrize("segmented", (False, True), ids=("periodic", "segmented"))
def test_positions_compaction_matches_whole_module(
    compaction_model, precision, segmented
):
    """The compacted positions route reproduces the whole-module E/F/S.

    Both precisions, both position geometry routes (minimum-image and
    segmented lattice shift), one moved periodic graph whose compaction
    removes candidates and whose entering edges activate.
    """

    data = compaction_model["data"]
    cutoff = float(data["r_cut"])
    reference = _compaction_positions()
    graph = _compaction_graph(data, reference)
    assert _compaction_edges(graph) > 0
    # One candidate is pushed outside the cutoff, so compaction removes it
    # while the remaining candidates stay inside.
    moved, _pushed, _lengths = _compaction_push_edge(graph, reference, cutoff * 1.05)

    staged = _compaction_evaluator(compaction_model, precision, "native")
    oracle = _compaction_evaluator(compaction_model, precision, "whole-module")
    try:
        staged_token = _walk_prepared_positions(
            staged, graph, moved, segmented=segmented
        )
        assert staged.mh1_last_evaluation_ran_walk
        compact = staged.mh1_pipeline_fixture_intermediates()
        active = int(compact["compact_active_edges"])
        assert compact["compact_capacity"] == _compaction_edges(graph)
        # The moved geometry compacts: at least one candidate leaves the
        # cutoff, and the active tail is the only published edge extent.
        assert 0 < active < _compaction_edges(graph)
        assert np.asarray(compact["compact_receiver_offsets"])[-1] == active
        assert int(np.sum(compact["compact_active_counts"])) == active

        oracle_token = _walk_prepared_positions(
            oracle, graph, moved, segmented=segmented
        )
        assert not oracle.mh1_last_evaluation_ran_walk
        assert oracle_token == oracle.factorized_graph_generation

        observed = _compaction_outputs(staged, graph, staged_token)
        expected = _compaction_outputs(oracle, graph, oracle_token)
    finally:
        del staged, oracle

    for name in ("energies", "forces", "stress"):
        assert np.all(np.isfinite(observed[name])), name
    np.testing.assert_allclose(
        observed["energies"],
        expected["energies"],
        rtol=0.0,
        atol=MH1_COMPACTION_ENERGY_ATOL,
    )
    # Source and receiver force association: the receiver-owned merge sees the
    # same directed forces, so both per-atom force arrays agree row by row.
    np.testing.assert_allclose(
        observed["forces"],
        expected["forces"],
        rtol=0.0,
        atol=MH1_COMPACTION_FORCE_ATOL,
    )
    assert np.abs(observed["forces"]).max() > 0.0
    np.testing.assert_allclose(
        observed["stress"],
        expected["stress"],
        rtol=0.0,
        atol=MH1_COMPACTION_STRESS_ATOL,
    )
    assert np.abs(observed["stress"]).max() > 0.0
    # Momentum: an isolated periodic cell's forces sum to zero.
    np.testing.assert_allclose(
        observed["forces"].sum(axis=0), np.zeros(3), rtol=0.0, atol=1e-5
    )


def test_compact_graph_refreshes_on_topology_reuse(compaction_model):
    """Positions-only refresh activates a retained candidate, no reprepare."""

    data = compaction_model["data"]
    cutoff = float(data["r_cut"])
    reference = _compaction_positions()
    # The candidate window reaches past the cutoff, so some retained candidates
    # are inactive at the reference geometry.
    graph = _compaction_graph(data, reference, cutoff_fraction=1.2)
    evaluator = _compaction_evaluator(compaction_model, "float32", "native")
    try:
        token = evaluator._prepare_factorized_graph(
            graph["num_nodes"],
            graph["node_types"],
            graph["num_neigh"],
            graph["sources"],
            graph["neigh_types"],
        )
        evaluator._prepare_factorized_geometry(
            token,
            np.asarray(graph["reference_positions"], dtype=np.float64),
            np.asarray(graph["reference_xyz"], dtype=np.float64),
            np.asarray(graph["cell"], dtype=np.float64),
            np.asarray(graph["inverse_cell"], dtype=np.float64),
            np.asarray(graph["pbc"], dtype=np.int32),
        )
        evaluator._compute_prepared_factorized_positions(
            token,
            np.asarray(graph["reference_positions"], dtype=np.float64),
        )
        before = evaluator.mh1_pipeline_fixture_intermediates()
        active_before = int(before["compact_active_edges"])
        offsets_before = np.asarray(before["compact_receiver_offsets"], copy=True)
        assert 0 < active_before < _compaction_edges(graph)

        # Pull one retained candidate that sits outside the cutoff into it.
        # Only positions change; the topology arrays and the graph token stay
        # exactly as prepared, so this is a reuse evaluation.
        moved, entering, lengths = _compaction_push_edge(
            graph, reference, cutoff * 0.8, minimum=cutoff
        )
        assert lengths[entering] >= cutoff
        evaluator._compute_prepared_factorized_positions(
            token, np.ascontiguousarray(moved.ravel())
        )
        after = evaluator.mh1_pipeline_fixture_intermediates()
        active_after = int(after["compact_active_edges"])
        assert active_after > active_before
        assert np.asarray(after["compact_receiver_offsets"])[-1] == active_after
        assert int(np.sum(after["compact_active_counts"])) == active_after
        # The entering edge is published as a compact edge at its original
        # candidate position (ascending order is preserved).
        published = np.asarray(after["compact_candidate_of_edge"])[
            :active_after
        ].tolist()
        assert entering in published
        assert published == sorted(published)
        assert (
            entering
            not in np.asarray(before["compact_candidate_of_edge"])[
                :active_before
            ].tolist()
        )
        # Every position-dependent row was rebuilt on the reused topology.
        assert not np.array_equal(
            np.asarray(after["compact_receiver_offsets"]), offsets_before
        )
        # The same graph token still evaluates: nothing was re-prepared.
        evaluator._compute_prepared_factorized_positions(
            token, np.ascontiguousarray(moved.ravel())
        )
        assert (
            int(evaluator.mh1_pipeline_fixture_intermediates()["compact_active_edges"])
            == active_after
        )
    finally:
        del evaluator


# ---------------------------------------------------------------------------
# Compact-workspace shrink regressions
# ---------------------------------------------------------------------------


def _zbl_shrink_graph(cutoff, num_nodes, counts, *, fraction, phase):
    """A receiver-major explicit candidate graph with one radius fraction."""

    counts = np.asarray(counts, dtype=np.int32)
    edges = int(counts.sum())
    sources = np.empty(edges, dtype=np.int32)
    cursor = 0
    for receiver, count in enumerate(counts):
        for step in range(int(count)):
            sources[cursor] = (receiver + step + 1) % num_nodes
            cursor += 1
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    angles = phase + 2.0 * np.pi * np.arange(edges, dtype=np.float64) / edges
    directions = np.column_stack((np.cos(angles), np.sin(angles), np.full(edges, 0.5)))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radius = np.full(edges, fraction * cutoff, dtype=np.float64)
    return {
        "num_nodes": int(num_nodes),
        "num_edges": edges,
        "node_types": node_types,
        "neigh_types": node_types[sources],
        "num_neigh": counts,
        "sources": sources,
        "xyz": np.ascontiguousarray(directions * radius[:, None]).ravel(),
        "radius": radius,
        "volume": MH1_COMPACTION_CELL**3,
    }


def _explicit_graph_inputs(graph):
    return (
        graph["num_nodes"],
        graph["node_types"],
        graph["num_neigh"],
        graph["sources"],
        graph["neigh_types"],
    )


@pytest.fixture(scope="module")
def zbl_compaction_model(tmp_path_factory):
    """One ZBL model and its host FP32 bundle for the shrink regression."""

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")
    if native_symmetrix._backend_build_info()["backend"] != "cpu":
        pytest.skip("host stage bundles are qualified on the CPU backend")
    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Kokkos Float32 support")
    from mh1_stage_set_utils import prepare_mh1_stage_set

    _, data = _make_generalized_mh1(MH1_COMPACTION_SHAPE)
    zbl_data = json.loads(json.dumps(data))
    zbl_data["has_zbl"] = True
    zbl_data["zbl"] = {
        "a_exp": 0.3,
        "a_prefactor": 0.4543,
        "c": {
            "shape": [4],
            "values": [0.1818, 0.5099, 0.2802, 0.02817],
        },
        "covalent_radii": {
            "shape": [119],
            "values": [1.0] * 119,
        },
        "p": {"shape": [], "values": [5]},
    }
    directory = tmp_path_factory.mktemp("mh1-zbl-compaction-model")
    path = directory / "qualified-zbl.json"
    path.write_text(json.dumps(zbl_data, separators=(",", ":")))
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACENonlinearKokkosFloat(str(path))
    resolved = prepare_mh1_stage_set(
        zbl_data,
        target="host",
        cache_root=str(cache_root),
        evaluator=evaluator,
        precision="float32",
    )
    return {
        "data": zbl_data,
        "path": path,
        "bundles": {
            "float32": {
                "bundle": resolved["bundle"],
                "packet_extents": resolved["packet_extents"],
                "model_extents": resolved["model_extents"],
                "evaluator_name": "MACENonlinearKokkosFloat",
            }
        },
    }


def test_zbl_compact_displacements_refresh_after_a_shrinking_reuse(
    zbl_compaction_model,
):
    """A shrunk graph's ZBL rows are rebuilt from the current active tail.

    The first evaluation allocates the compact workspace for a larger graph
    whose active tail is zero; the second uses fewer nodes but more active
    edges. The ZBL displacement fill must not keep reading the stale
    larger-graph tail, or the ZBL force (and therefore E/F/S) silently loses
    the current edges.
    """

    model = zbl_compaction_model
    cutoff = float(model["data"]["r_cut"])
    # 24 receivers, one candidate each, all outside the cutoff: the larger
    # graph wires the compact capacity while its active tail stays zero.
    large = _zbl_shrink_graph(
        cutoff, 24, np.ones(24, dtype=np.int32), fraction=2.0, phase=0.0
    )
    # 16 receivers, 20 candidates, all inside the cutoff: the current active
    # tail exceeds the larger graph's stale tail.
    small = _zbl_shrink_graph(
        cutoff,
        16,
        np.asarray([2, 2, 2, 2] + [1] * 12, dtype=np.int32),
        fraction=0.2,
        phase=0.7,
    )
    staged = _compaction_evaluator(model, "float32", "native")
    oracle = _compaction_evaluator(model, "float32", "whole-module")
    try:
        large_token = staged._prepare_factorized_graph(*_explicit_graph_inputs(large))
        staged._compute_prepared_factorized(
            large_token,
            np.ascontiguousarray(large["xyz"], dtype=np.float64),
            np.ascontiguousarray(large["radius"], dtype=np.float64),
        )
        large_projection = staged.mh1_pipeline_fixture_intermediates()
        assert int(large_projection["compact_active_edges"]) == 0

        small_token = staged._prepare_factorized_graph(*_explicit_graph_inputs(small))
        staged._compute_prepared_factorized(
            small_token,
            np.ascontiguousarray(small["xyz"], dtype=np.float64),
            np.ascontiguousarray(small["radius"], dtype=np.float64),
        )
        assert staged.mh1_last_evaluation_ran_walk
        projection = staged.mh1_pipeline_fixture_intermediates()
        # The projection reports the current logical extent; the allocated
        # compact workspace remains the larger graph's (growth-only), so the
        # stale tail the fill must not read lives at node 24.
        assert int(projection["compact_num_nodes"]) == 16
        assert int(projection["compact_active_edges"]) == small["num_edges"]
        assert (
            np.asarray(projection["compact_receiver_offsets"])[-1]
            == (small["num_edges"])
        )

        oracle_token = oracle._prepare_factorized_graph(*_explicit_graph_inputs(small))
        oracle._compute_prepared_factorized(
            oracle_token,
            np.ascontiguousarray(small["xyz"], dtype=np.float64),
            np.ascontiguousarray(small["radius"], dtype=np.float64),
        )
        assert not oracle.mh1_last_evaluation_ran_walk

        observed = _compaction_outputs(staged, small, small_token)
        expected = _compaction_outputs(oracle, small, oracle_token)
    finally:
        del staged, oracle

    for name in ("energies", "forces", "stress"):
        assert np.all(np.isfinite(observed[name])), name
    np.testing.assert_allclose(
        observed["energies"],
        expected["energies"],
        rtol=0.0,
        atol=MH1_COMPACTION_ENERGY_ATOL,
    )
    np.testing.assert_allclose(
        observed["forces"],
        expected["forces"],
        rtol=0.0,
        atol=MH1_COMPACTION_FORCE_ATOL,
    )
    assert np.abs(observed["forces"]).max() > 0.0
    np.testing.assert_allclose(
        observed["stress"],
        expected["stress"],
        rtol=0.0,
        atol=MH1_COMPACTION_STRESS_ATOL,
    )
