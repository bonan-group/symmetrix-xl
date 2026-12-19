"""MACE_Polar executes its backbone's stage bundle end to end.

The polar family has no stage recipe of its own: its model projects through the
shared MH-1 stage projection, so the bundle it mounts *is* the backbone's
depth-specific stage set in the same identity space, and the family's own native
whole-model transaction consumes it. These gates run the prepared bundle and
compare it against the same family's non-staged ``direct`` route, which loads
the whole-module backbone subprogram: nothing here rebuilds the polar physics,
and an energy-only agreement is not accepted.

The compact fixture exercises the two-layer MH-1 stage set (two
interactions, uniform edge channels, ``4x0e+4x1o`` node irreps, the polar
family's ``NonLinearBiasReadoutBlock`` head). Wider backbones project too,
because the packet carries each layer's own channel width; what still cannot
be sized is one layer whose tensor-product paths disagree with each other,
since no single width describes it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

import symmetrix

# The staged walk and the whole-module subprogram are the same algorithm at the
# same precision; what differs is summation order (the walk fuses the linear-up
# fold and reassociates the reductions). The bands are the MH-1 flip's own
# cross-route bands, scaled by the expected magnitude.
ENERGY_TOLERANCE = 4.0e-6
FORCE_TOLERANCE = 5.0e-4
STRESS_TOLERANCE = 5.0e-4

# Torch's own `NonLinearBiasReadoutBlock` readout on the uniform fixture's
# layer-1 features, in node order `Si, H, H`. It is the frozen oracle for the
# tests that run without the torch/mace stack; where torch is installed the
# module is evaluated instead and must agree with these values.
READOUT_NODE_REFERENCE = np.array(
    [0.329019118628, -0.053824697957, -0.053542458144], dtype=np.float64
)


def _polar_model_data(depth=2):
    pytest.importorskip("torch")
    pytest.importorskip("mace")
    from mace.modules.blocks import NonLinearBiasReadoutBlock
    from symmetrix.extract_mace_polar import extract_mace_polar_data
    from test_mace_polar_backbone import _build_polar_shaped_model

    model = _build_polar_shaped_model(
        num_interactions=depth,
        readout_cls=NonLinearBiasReadoutBlock,
        hidden_irreps={1: "4x0e", 2: "4x0e+4x1o", 3: "4x0e+4x1o+4x2e"}[depth],
        edge_irreps="2x0e+2x1o+2x2e" if depth == 3 else "2x0e+2x1o",
    )
    data = extract_mace_polar_data(model)
    assert data["model_type"] == "MACE_Polar"
    return data


def _atoms():
    from ase import Atoms

    return Atoms(
        numbers=[14, 1, 1],
        positions=[[0.0, 0.0, 0.0], [1.7, 0.2, 0.1], [0.3, 1.8, 0.4]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )


def _hydrogen_atoms():
    """A geometry the released-shaped 512/128 fixture can evaluate.

    That compact release-shaped backbone carries one element (hydrogen,
    ``atomic_numbers=[1]``), unlike the uniform fixture above, which spans
    Si and H. The asymmetric geometry keeps every force component moving.
    """

    from ase import Atoms

    return Atoms(
        numbers=[1, 1, 1],
        positions=[[0.0, 0.0, 0.0], [0.76, 0.11, -0.04], [0.21, 1.02, 0.37]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )


def _require_staged_admission():
    """The prepared MH-1 bundle is a host-and-device route.

    ``polar-mh1-backbone-bundle`` is declared for the host, CUDA, and HIP
    backends, and its stage target follows the loaded device. A backend without
    an admitting cell -- a compiler-free evaluator such as ``serial`` has no
    staged route at all -- has no staged cell to compare against, so it says so
    here instead of reporting the by-name refusal as a numerics failure.
    """

    from symmetrix.policy import explicit_stage_recipe

    loaded = str(symmetrix._backend_build_info()["backend"])
    backend = "host" if loaded == "cpu" else loaded
    if explicit_stage_recipe("MACE_Polar", backend) is None:
        pytest.skip(
            "the selection policy admits no MACE_Polar staged recipe on the "
            f"{backend!r} backend: the MH-1 backbone bundle is declared for "
            "host, cuda, and hip, so this backend has no staged cell"
        )
    return backend


@pytest.fixture(scope="module")
def staged_polar(tmp_path_factory):
    """One prepared polar stage bundle plus the model file it describes."""

    backend = _require_staged_admission()
    from symmetrix.prepare import prepare_model

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    root = tmp_path_factory.mktemp("polar-staged")
    cache_root = root / "jit-cache"
    cache_root.mkdir(mode=0o700)
    previous = os.environ.get("SYMMETRIX_JIT_CACHE")
    os.environ["SYMMETRIX_JIT_CACHE"] = str(cache_root)
    try:
        path = root / "polar.json"
        path.write_text(json.dumps(_polar_model_data(), separators=(",", ":")))
        report = prepare_model(path, backend=backend, stages=True)
        yield path, report, cache_root
    finally:
        if previous is None:
            os.environ.pop("SYMMETRIX_JIT_CACHE", None)
        else:
            os.environ["SYMMETRIX_JIT_CACHE"] = previous


@pytest.fixture(scope="module")
def staged_variable_width_polar(tmp_path_factory):
    """One prepared 512/128 polar bundle plus the model file it describes.

    The released-shaped backbone disagrees on both widths (node widths 512 and
    2048, edge widths 512 and 128), so it prepares at all only because the
    packet carries each layer's own value. It gets its own cache: the uniform
    fixture above must neither satisfy nor be satisfied by these artifacts.
    """

    _require_staged_admission()
    pytest.importorskip("torch")
    pytest.importorskip("mace")
    from polar_mh1_backbone_fixture import build_polar_mh1_backbone_definition
    from symmetrix.prepare import prepare_model

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    root = tmp_path_factory.mktemp("polar-variable-width")
    cache_root = root / "jit-cache"
    cache_root.mkdir(mode=0o700)
    previous = os.environ.get("SYMMETRIX_JIT_CACHE")
    os.environ["SYMMETRIX_JIT_CACHE"] = str(cache_root)
    try:
        path = root / "polar-variable.json"
        path.write_text(
            json.dumps(build_polar_mh1_backbone_definition(), separators=(",", ":"))
        )
        prepare_model(path, stages=True)
        yield path
    finally:
        if previous is None:
            os.environ.pop("SYMMETRIX_JIT_CACHE", None)
        else:
            os.environ["SYMMETRIX_JIT_CACHE"] = previous


def _calculate(path, *, staged, dtype, properties, atoms=None, **options):
    calculator = symmetrix.Symmetrix(
        str(path),
        dtype=dtype,
        streamed_edges="direct",
        execution_pipeline="staged" if staged else "whole-module",
        polar_electrostatics="direct_reciprocal",
        total_charge=1.0,
        total_spin=3.0,
        electric_field=[0.1, -0.04, 0.02],
        **options,
    )
    atoms = _atoms() if atoms is None else atoms
    atoms.calc = calculator
    calculator.calculate(atoms, properties=properties)
    return calculator


def test_prepare_writes_the_backbone_stage_set_for_the_polar_family(staged_polar):
    """The prepared bundle is the MH-1 sequence, hash-addressed in the cache."""

    from symmetrix.mh1_pipeline_stages import stage_order

    _, report, cache_root = staged_polar
    assert report.model_type == "MACE_Polar"
    assert report.pipeline == "polar"
    assert report.execution_path == "bundle"
    assert report.artifact_recipe == "polar-mh1-backbone-bundle"
    assert report.stages == list(stage_order())
    assert [
        entry["stage"]
        for entry in report.pending_slots
        if entry["status"] == "native-interlude"
    ] == ["e"]
    for artifact in report.artifacts:
        assert artifact.is_file() and artifact.stat().st_size > 0
        assert cache_root in artifact.parents


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_staged_polar_direct_matches_the_non_staged_route(staged_polar, dtype):
    """Energy and dipole agree between the two routes.

    The float64 energy band is ``ENERGY_TOLERANCE`` (`4e-6` relative). In
    float32 it is the repo's reassociation envelope, ``1024 * eps(float32)``
    (`1.22e-4` relative, `0.146` absolute here), not a fitted number. This
    fixture's `|E| = 1195.8` is a large polar chain term partially cancelled by
    the node sums, so two routes that merely sum in different order cannot meet
    the float64 band: measured on this tree, the mutual fp32 difference is
    `7.39e-2` (`6.18e-5` relative, 519 `eps`), and each route's own fp32 offset
    from its float64 answer is `7.54e-3` (53 `eps`, whole-module) and
    `8.15e-2` (572 `eps`, staged). The two roundings compose to the mutual
    difference (`625 eps`), which is why the envelope is their sum's order of
    magnitude rounded up to a power of two (`1024 eps`, `1.6x` headroom) rather
    than at the measurement or at the float64 cross-route band.

    The fp32 cell moved when the v0.3.0 line was merged into this branch, not
    when the retained basis became cursor steps: the same probe with that
    migration stashed reports this cell's numbers to the last digit, and the
    float64 mutual deviation is unchanged at `9.48e-11` (`7.93e-14` relative,
    357 `eps(float64)`). The moved quantity is the staged route's own fp32
    round-off (262 -> 572 `eps`), which the base's fused layer-0 normalization
    seam and its canonical-float-text render reassociate. Round-off, not logic:
    the fp64 deviation is the same 357-ulp number it was before, while the fp32
    one is now the nearer each precision's own round-off (357 vs 519 ulp) --
    a dtype-selected path would not scale with `eps`.

    The band still fails the defect this test guards. Before the bias-class
    readout repair the staged readout differed by `0.2952` eV on the Si node
    and `0.2864` eV on the isolated-atom control, all in float64: `2.5e-4`
    relative of `|E|`, 2070 `eps(float32)`, i.e. 2x this fp32 envelope and 60x
    the fp64 band. The per-node torch gate,
    ``test_staged_bias_class_readout_matches_the_torch_module``, is the
    primary regression guard; these route-wide bands are its sweep.
    """

    path, _, _ = staged_polar
    properties = ["energy", "forces", "stress", "dipole"]
    whole = _calculate(path, staged=False, dtype=dtype, properties=properties)
    whole_fallback_count = whole.polar_electrostatics_diagnostics["fallback_count"]
    bundle = _calculate(path, staged=True, dtype=dtype, properties=properties)

    # The staged route owns execution: the walk drove the backbone and the
    # whole-module subprogram was never loaded on this calculator.
    assert bundle._mh1_pipeline_active is False
    assert bundle._polar_pipeline_active is True
    assert bundle.evaluator.mh1_pipeline_bundle_ready is True
    assert bundle.evaluator.mh1_pipeline_walk == "native"
    assert bundle.evaluator.mh1_walk_evaluation_count > 0
    assert bundle.evaluator.mh1_walk_stage_launch_count > 0
    assert bundle.jit_status in ("built", "cached")
    assert bundle.jit_artifact_id.startswith("mh1-pipeline-bundle-")

    diagnostics = bundle.polar_electrostatics_diagnostics
    # The staged route never substitutes a fallback backbone evaluation. The
    # polar chain's own e3linear fallbacks are a property of the chain, not of
    # the mounting, so the gate is that its count is the whole-module route's.
    assert diagnostics["backbone_fallback_count"] == 0
    assert diagnostics["fallback_count"] == whole_fallback_count
    assert diagnostics["seeded_backbone_evaluation_count"] > 0
    assert diagnostics["polar_reverse_count"] > 0
    assert diagnostics["product_seed_cleared"] is True
    whole_diagnostics = whole.polar_electrostatics_diagnostics
    for key in (
        "requested_solver",
        "resolved_solver",
        "n_k",
        "cumulative_polar_reverse_count",
    ):
        assert diagnostics[key] == whole_diagnostics[key], key

    # Neither route may satisfy the parity by publishing a narrower surface:
    # this family publishes exactly these five properties on both routes, and
    # no delta output exists on either, so the reverse gate below cannot be
    # evaded by a route that silently stops attributing a term.
    expected_properties = {
        "energy",
        "free_energy",
        "forces",
        "stress",
        "dipole",
    }
    assert set(bundle.results) == expected_properties
    assert set(whole.results) == expected_properties

    tolerance = {
        "energy": ENERGY_TOLERANCE,
        "free_energy": ENERGY_TOLERANCE,
        "dipole": FORCE_TOLERANCE,
    }
    if dtype == "float32":
        tolerance["energy"] = 1024.0 * np.finfo(np.float32).eps
        tolerance["free_energy"] = tolerance["energy"]
    for name in ("energy", "free_energy", "dipole"):
        actual = np.asarray(bundle.results[name], dtype=np.float64)
        expected = np.asarray(whole.results[name], dtype=np.float64)
        assert actual.shape == expected.shape
        scale = max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=tolerance[name] * scale,
            err_msg=f"{name} {dtype}",
        )


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_staged_polar_direct_forces_and_stress_match_the_non_staged_route(
    staged_polar, dtype
):
    """Forces and stress agree between the two routes.

    The reverse's own seam: the walk accumulates a consumer's product seed into
    the carrier the layer's reverse reads. The layer-1 fold consumes the
    layer-0 record to build its seed, so a merge into that record after the
    fold is written where nothing reads. Measured on this fixture, dropping it
    moved forces and stress from 2e-13 to 2.8e-2 and 2.75e-2 of their maximum,
    identically in fp32 and fp64 (a missing term, not drift). A finite
    difference of this route's own forward energy -- exact against the
    whole-module route -- agrees with the analytical forces below to 6e-11
    relative, so the parity these bands check is the corrected one.

    The fp32 forces band is the reassociation envelope
    ``32768 * eps(float32)`` of force scale (`3.906e-3` relative; the test's
    `max(1, |force|)` scale on this fixture is `12409`, so `48.47`
    absolute), a power-of-two constant rather than a fit: the measured fp32
    mutual force difference is `0.4835` (`3.90e-5` relative, 327 `eps`), and
    the float64 band (`5e-4` of the same scale) passes at `1.5e-9`. The
    envelope is set at `32768 eps` rather than at the measurement because the
    mutual difference is the composition of two independent fp32 roundings
    and moves with the thread count. Stress keeps ``STRESS_TOLERANCE`` in both
    precisions: its fp32 difference is `1.69e-3` on the `43.3` scale (`12.8x`
    margin inside `5e-4`); the dipole this file's energy gate also checks is
    `2.42e-4` on `17.4`. The staged route's force is a different kernel from
    the whole route's, so the two fp32 roundings compose the mutual
    difference; the equal diagnostics the energy gate asserts are what keep
    the envelope from hiding a dtype-selected path.
    """
    path, _, _ = staged_polar
    properties = ["energy", "forces", "stress", "dipole"]
    whole = _calculate(path, staged=False, dtype=dtype, properties=properties)
    bundle = _calculate(path, staged=True, dtype=dtype, properties=properties)
    tolerance = {
        "forces": FORCE_TOLERANCE,
        "stress": STRESS_TOLERANCE,
    }
    if dtype == "float32":
        tolerance["forces"] = 32768.0 * np.finfo(np.float32).eps
    for name in tolerance:
        actual = np.asarray(bundle.results[name], dtype=np.float64)
        expected = np.asarray(whole.results[name], dtype=np.float64)
        assert actual.shape == expected.shape
        scale = max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=tolerance[name] * scale,
            err_msg=f"{name} {dtype}",
        )
    # The parity above must not be satisfied by both routes agreeing on zero:
    # the fixture's field and charges move both.
    assert float(np.abs(np.asarray(bundle.results["forces"])).max()) > 1.0e-4
    assert float(np.abs(np.asarray(bundle.results["stress"])).max()) > 1.0e-6


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_staged_polar_repeats_without_rebuilding(staged_polar, dtype):
    """A second evaluation reuses the loaded bundle and the walk's plan."""
    path, _, _ = staged_polar
    properties = ["energy", "forces", "stress", "dipole"]
    calculator = _calculate(path, staged=True, dtype=dtype, properties=properties)
    first = {
        name: np.asarray(calculator.results[name], dtype=np.float64)
        for name in properties
    }
    builds = calculator.evaluator.factorized_prepared_graph_count
    walks = calculator.evaluator.mh1_walk_evaluation_count
    atoms = _atoms()
    atoms.calc = calculator
    calculator.calculate(atoms, properties=properties)
    assert calculator.evaluator.factorized_prepared_graph_count == builds
    assert calculator.evaluator.mh1_walk_evaluation_count == walks + 1
    diagnostics = calculator.polar_electrostatics_diagnostics
    assert diagnostics["backbone_evaluation_count"] == 1
    assert diagnostics["seeded_backbone_evaluation_count"] == 1
    assert diagnostics["product_seed_cleared"] is True
    for name in properties:
        np.testing.assert_allclose(
            np.asarray(calculator.results[name], dtype=np.float64),
            first[name],
            rtol=0.0,
            atol=1.0e-12 if dtype == "float64" else 1.0e-6,
            err_msg=name,
        )


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_staged_polar_forward_only_then_seeded_reverse(staged_polar, dtype):
    path, _, _ = staged_polar
    calculator = _calculate(path, staged=True, dtype=dtype, properties=["energy"])
    diagnostics = calculator.polar_electrostatics_diagnostics
    assert diagnostics["reverse_executed"] is False
    assert diagnostics["seeded_backbone_evaluation_count"] == 0
    assert diagnostics["polar_reverse_count"] == 0
    energy = calculator.results["energy"]
    walks = calculator.evaluator.mh1_walk_evaluation_count
    launches = calculator.evaluator.mh1_walk_stage_launch_count
    calculator.calculate(_atoms(), properties=["energy", "forces", "stress", "dipole"])
    assert calculator.evaluator.mh1_walk_evaluation_count == walks + 1
    assert calculator.evaluator.mh1_walk_stage_launch_count > 2 * launches
    assert calculator.results["energy"] == pytest.approx(energy, rel=ENERGY_TOLERANCE)
    assert calculator.polar_electrostatics_diagnostics["product_seed_cleared"]


def test_staged_retained_layer_features_match_the_non_staged_route(staged_polar):
    """Both routes publish the same per-layer node features.

    The walk's h stage keeps each angular level as one slab over all nodes, the
    whole module writes node-major rows. Reading the slab as a row transposed
    every l=1 band against the in-process torch reference (maxdiff 0.87 on
    node 0 of layer 0 here, versus ~1e-9 for the whole-module route) and moved
    the polar chain's graph energy by 1.19e3, which is the whole of the energy
    disagreement between the two routes.
    """

    path, _, _ = staged_polar
    whole = _calculate(path, staged=False, dtype="float64", properties=["energy"])
    whole_layers = [
        np.asarray(layer, dtype=np.float64)
        for layer in whole.evaluator.layer_features()
    ]
    bundle = _calculate(path, staged=True, dtype="float64", properties=["energy"])
    staged_layers = [
        np.asarray(layer, dtype=np.float64)
        for layer in bundle.evaluator.layer_features()
    ]
    assert len(whole_layers) == len(staged_layers) == 2
    for index, (actual, expected) in enumerate(zip(staged_layers, whole_layers)):
        assert actual.shape == expected.shape == (3, 16)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=1.0e-12,
            err_msg=f"layer {index}",
        )
        # The l=1 band carries real amplitude: neither route may satisfy the
        # comparison by leaving the retained vector band at zero.
        assert float(np.abs(expected[:, 4:]).max()) > 1.0e-3


def _torch_readout_per_node(features):
    """Torch's own readout module on these features, or ``None`` without it."""

    import test_mace_polar_backbone as backbone

    if backbone.polar_import_error is not None:
        return None
    import torch
    from mace.modules.blocks import NonLinearBiasReadoutBlock

    model = backbone._build_polar_shaped_model(
        num_interactions=2,
        readout_cls=NonLinearBiasReadoutBlock,
        hidden_irreps="4x0e+4x1o",
    )
    with torch.no_grad():
        values = model.readouts[1](torch.tensor(features, dtype=torch.float64))
    return np.asarray(values, dtype=np.float64).reshape(-1)


def test_staged_bias_class_readout_matches_the_torch_module(staged_polar):
    """The staged readout reproduces torch's readout module node by node.

    The composed arena carries `linear_mid` as the folded `[input][output]`
    matrix the e3nn runtime applies, and the rendered stage multiplies it in
    that order. Evaluated that way the arena's mid tail on the staged `z`
    equals `products[1].readout` on the same features, and the staged route's
    per-node energy is the whole-module route's non-readout baseline plus that
    value. The fixture's mid block is asymmetric and its `path_weight` is not
    one, so the raw e3nn pack (unfolded, or multiplied transposed) fails here.
    """

    path, _, _ = staged_polar
    data = json.loads(path.read_text(encoding="utf-8"))
    bundle = _calculate(path, staged=True, dtype="float64", properties=["energy"])
    whole = _calculate(path, staged=False, dtype="float64", properties=["energy"])
    features = np.asarray(bundle.evaluator.layer_features()[1], dtype=np.float64)

    reference = _torch_readout_per_node(features)
    if reference is None:
        reference = READOUT_NODE_REFERENCE
    else:
        np.testing.assert_allclose(
            reference, READOUT_NODE_REFERENCE, rtol=0.0, atol=1.0e-9
        )

    # `z` is `linear_1`'s scalar output, read straight from the serialized
    # linear (its only instruction is the `0e -> 0e` block).
    linear_one = data["readouts"][1]["linear_1"]
    instruction = linear_one["instructions"][0]
    rows, columns = (int(extent) for extent in instruction["path_shape"])
    weight = np.asarray(linear_one["weight"]["values"], dtype=np.float64)
    weight = (weight * float(instruction["path_weight"])).reshape(rows, columns)
    bias = np.asarray(linear_one["bias"]["values"], dtype=np.float64)
    z = features[:, :rows] @ weight + (bias if bias.size else 0.0)

    from symmetrix.mh1_pipeline_walk import _reduced_model_arrays

    reduced = _reduced_model_arrays(data)
    arena = np.asarray(reduced["layer_1.readout"], dtype=np.float64)
    channels = np.asarray(reduced["layer_0.readout"]).size
    hidden = np.asarray(reduced["readout_2_weights_2"]).size
    species = len(data["atomic_numbers"])
    assert rows == channels
    offset = 2 * channels * hidden + species * hidden
    mid = arena[offset : offset + hidden * hidden].reshape(hidden, hidden)
    mid_bias = arena[offset + hidden * hidden : offset + hidden * hidden + hidden]
    w2 = arena[
        offset + hidden * hidden + hidden : offset + hidden * hidden + 2 * hidden
    ]
    constant = float(arena[-1])
    # Anchor the offset arithmetic: the tail after the mid block is the named
    # `w2` and the SiLU constant the composition emits.
    np.testing.assert_array_equal(w2, np.asarray(reduced["readout_2_weights_2"]))
    assert constant == float(np.asarray(reduced["readout_2_scale_factor"])[0])
    assert not np.allclose(mid, mid.T)

    def composed_silu(value):
        return constant * value / (1.0 + np.exp(-value))

    composed = composed_silu(composed_silu(z) @ mid + mid_bias) @ w2
    np.testing.assert_allclose(composed, reference, rtol=0.0, atol=1.0e-12)

    # The staged route's per-node energy is the whole-module route's
    # non-readout baseline plus exactly that readout value.
    whole_node = np.asarray(whole.evaluator.node_energies, dtype=np.float64)
    staged_node = np.asarray(bundle.evaluator.node_energies, dtype=np.float64)
    np.testing.assert_allclose(
        staged_node - (whole_node - reference), reference, rtol=0.0, atol=1.0e-8
    )
    assert float(np.abs(reference).max()) > 1.0e-2


@pytest.mark.parametrize(
    ("dtype", "neighbor_backend"),
    [
        pytest.param("float64", "automatic", id="float64"),
        pytest.param("float32", "automatic", id="float32"),
        pytest.param("float32", "kokkos", id="float32-periodic-kokkos"),
    ],
)
def test_staged_variable_width_matches_whole_module(
    staged_variable_width_polar, dtype, neighbor_backend, monkeypatch
):
    """A 512/128 model runs both routes and agrees on every published property.

    In float64 the two routes agree to 5e-13 of this model's energy. In fp32
    the polar energy cancels larger long-range terms, so each route's own
    fp32 reassociation is ~1e-4 of the 5.5-scale (measured on this fixture:
    staged 8.0e-5, whole-module 1.3e-4 against their common float64 value),
    and their mutual difference cannot fit the float64 energy band. The fp32
    energy band is therefore the repo's documented reassociation envelope,
    ``512 * eps(float32)`` of scale (`6.10e-5` relative, `3.36e-4` absolute
    here; cf. ``test_mh1_pipeline_reverse.py``). It is an envelope constant,
    not fitted: the recorded per-route offsets compose to a `~2.1e-4` mutual
    envelope, and the measured mutual difference is `2.44e-4` (`4.42e-5`
    relative, 371 `eps`), which the old `128 * eps` band (`8.41e-5`) could
    not admit even though the two lines above it record larger offsets. The
    float64 band stays ``ENERGY_TOLERANCE``.

    The fp32 forces band is the same family, ``32768 * eps(float32)`` of force
    scale (`3.906e-3` relative, `2.87e-2` absolute on scale `7.348`): the
    measured mutual fp32 difference is `8.939e-3`, and it is the composition
    of each route's own fp32 offset from the common float64 answer --
    whole-module `6.276e-3`, staged `2.663e-3`. The staged route is the *more
    accurate* arm in fp32 and the mutual difference is dominated by the whole
    route's own round-off, so the envelope is conservative, not permissive
    (3.2x the measurement). Stress and dipole keep ``FORCE_TOLERANCE`` and
    ``STRESS_TOLERANCE``; at the test's `max(1, |value|)` scale floor their
    bands are `5e-4` and their fp32 differences (`1.743e-5`, `2.331e-4`)
    pass.

    The wide fp32 bands are acceptable only because both routes run the same
    algorithm: the cross-route diagnostics below must name the same solver,
    the same `n_k` and the same reverse count, and neither route may take a
    fallback. A dtype-selected solver or fallback path cannot hide behind the
    envelope.
    """

    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", neighbor_backend)
    path = staged_variable_width_polar
    properties = ("energy", "free_energy", "forces", "stress", "dipole")
    staged = _calculate(
        path,
        staged=True,
        dtype=dtype,
        properties=properties,
        atoms=_hydrogen_atoms(),
    )
    whole = _calculate(
        path,
        staged=False,
        dtype=dtype,
        properties=properties,
        atoms=_hydrogen_atoms(),
    )

    if neighbor_backend == "kokkos":
        assert staged.neighbor_graph_backend == whole.neighbor_graph_backend == "kokkos"
    elif symmetrix._backend_build_info()["backend"] == "cuda":
        assert staged.neighbor_graph_backend == "kokkos"
        assert whole.neighbor_graph_backend == "host"
    if dtype == "float32" and symmetrix._backend_build_info()["backend"] == "cuda":
        # This fixture has 512 edge channels. A legacy R0 launch would bypass
        # the factored kernel's eight-warp shared tile and mask regressions.
        l0 = staged.evaluator.mh1_l0_diagnostics
        assert l0["factored_r0_launches"] > 0
        assert l0["reverse_factored_r0_reverse_launches"] > 0

    # The staged route ran the walk on this model: no consumer fell back to a
    # whole-module backbone evaluation to produce its result. The wide fp32
    # bands are only sound if both routes took the same algorithm, so the
    # solver decision, the reciprocal mode count and the reverse count must
    # match exactly and the fallback count must be the whole route's.
    staged_diagnostics = staged.polar_electrostatics_diagnostics
    whole_diagnostics = whole.polar_electrostatics_diagnostics
    assert staged_diagnostics["backbone_fallback_count"] == 0
    assert staged_diagnostics["fallback_count"] == whole_diagnostics["fallback_count"]
    for key in (
        "requested_solver",
        "resolved_solver",
        "n_k",
        "cumulative_polar_reverse_count",
    ):
        assert staged_diagnostics[key] == whole_diagnostics[key], key
    assert set(staged.results) == set(whole.results) == set(properties)
    tolerance = {
        "energy": ENERGY_TOLERANCE,
        "free_energy": ENERGY_TOLERANCE,
        "forces": FORCE_TOLERANCE,
        "stress": STRESS_TOLERANCE,
        "dipole": FORCE_TOLERANCE,
    }
    if dtype == "float32":
        tolerance["energy"] = 512.0 * np.finfo(np.float32).eps
        tolerance["free_energy"] = tolerance["energy"]
        tolerance["forces"] = 32768.0 * np.finfo(np.float32).eps
    for name in properties:
        actual = np.asarray(staged.results[name], dtype=np.float64)
        expected = np.asarray(whole.results[name], dtype=np.float64)
        assert actual.shape == expected.shape
        scale = max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=tolerance[name] * scale,
            err_msg=f"{name} {dtype}",
        )


def test_prepare_refuses_a_layer_the_packet_cannot_size(tmp_path):
    """A layer whose paths disagree is refused before a stage compiles.

    A cross-layer width difference is sizeable now: the packet carries each
    layer's own channel width. One layer whose tensor-product paths disagree
    with each other has no width to declare, so ``stages=True`` must refuse it
    before writing a single stage artifact into the user cache.
    """

    from symmetrix.prepare import prepare_model

    data = _polar_model_data()
    interaction = data["execution_contracts"]["MH1_UVU"]["interactions"][0]
    source = interaction["paths"][0]["input_1"]
    source["multiplicity"] = int(source["multiplicity"]) * 2
    path = tmp_path / "polar-unpreparable.json"
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

    cache_root = tmp_path / "jit-cache"
    cache_root.mkdir(mode=0o700)
    previous = os.environ.get("SYMMETRIX_JIT_CACHE")
    os.environ["SYMMETRIX_JIT_CACHE"] = str(cache_root)
    try:
        with pytest.raises(
            ValueError, match="tied channel width within each interaction layer"
        ):
            prepare_model(path, stages=True)
        compiled = sorted(cache_root.rglob("*.so"))
        assert compiled == [], [item.name for item in compiled]
    finally:
        if previous is None:
            os.environ.pop("SYMMETRIX_JIT_CACHE", None)
        else:
            os.environ["SYMMETRIX_JIT_CACHE"] = previous


def test_loader_refuses_a_stage_declaring_the_sibling_layer_width(
    staged_variable_width_polar,
):
    """A stage's declared width must be its own layer's, not the packet maximum.

    The packet carries both layers' widths and its top-level pair is their
    maximum, so a stage declaring the maximum instead of its own layer's value
    is the failure the per-layer split exists to catch: the artifact was
    rendered for one layer's arena and the walk would dereference it with the
    other's. This drives the real loader on the prepared 512/128 artifacts.
    """

    from symmetrix.mh1_pipeline_stages import (
        mh1_pipeline_artifact_stages,
        model_execution_contract,
    )
    from symmetrix.mh1_pipeline_topology import (
        mh1_model_extents,
        mh1_packet_extents,
        mh1_pipeline_bundle_json,
    )

    path = staged_variable_width_polar
    calculator = _calculate(
        path,
        staged=True,
        dtype="float64",
        properties=["energy"],
        atoms=_hydrogen_atoms(),
    )
    assert calculator.evaluator.mh1_pipeline_bundle_ready is True
    model_data = json.loads(path.read_text(encoding="utf-8"))
    packet_extents = mh1_packet_extents(model_execution_contract(model_data))
    model_extents = mh1_model_extents(model_data)
    assert packet_extents["layer_1"]["edge_channels"] == 128
    assert packet_extents["edge_channels"] == 512
    requests = []
    for stage in mh1_pipeline_artifact_stages():
        record = dict(calculator._mh1_pipeline_records[stage])
        record.setdefault(
            "artifact_sha256", record.get("so_sha256") or record.get("cubin_sha256")
        )
        requests.append(record)
    bundle = mh1_pipeline_bundle_json(packet_extents, requests)
    declared = {
        record["stage"]: record["topology"]["edge_channels"]
        for record in bundle["stages"]
    }
    # The control: the unmutated declaration is each layer's own width, which
    # is what the calculator just loaded.
    assert declared["r1_forward"] == 128
    assert declared["r0_forward"] == 512
    for record in bundle["stages"]:
        if record["stage"] == "r1_forward":
            record["topology"]["edge_channels"] = 512
    with pytest.raises(
        ValueError,
        match=r"MH1 stage 'r1_forward' topology 'edge_channels': 512 != 128",
    ):
        calculator.evaluator._load_mh1_pipeline_bundle(
            bundle, packet_extents, model_extents
        )


def test_the_seam_resolves_the_stage_set_the_family_mounts(staged_polar):
    """The polar family mounts the MH-1 declaration, so the seam serves it.

    ``MACE_Polar`` declares the backbone's MH-1 staged surface host-only
    rather than restating it, so the shared stage-set entry must reach the
    same resolver the backbone's own family declares and reproduce its
    selection for the polar model.
    """

    from symmetrix import family_registry
    from symmetrix import pipeline_artifacts
    from symmetrix.mh1_pipeline_artifact import resolve_mh1_stage_set_bundle

    path, _, cache_root = staged_polar
    model_data = json.loads(path.read_text(encoding="utf-8"))
    entry = family_registry.declared_registry().by_key("MACE_Polar")
    declaration = family_registry.staged_of(entry)
    assert declaration.cursor_family == "mh1"

    def resolve(compile_policy):
        return resolve_mh1_stage_set_bundle(
            model_data,
            evaluator=None,
            target="host",
            compile_policy=compile_policy,
            cache_root=cache_root,
            precision="float32",
        )

    warm = resolve("prepare-on-miss")
    assert warm["status"] == "ready", warm.get("reason")
    expected = resolve("package-only")
    assert expected["status"] == "ready", expected.get("reason")
    produced = pipeline_artifacts.resolve_staged_stage_set(
        entry,
        model_data,
        evaluator=None,
        target="host",
        precision="float32",
        cache_root=cache_root,
        compile_policy="package-only",
    )
    assert produced == expected


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_whole_module_excludes_rounded_skin_distance(staged_polar, dtype):
    """A retained candidate must stay inactive even after direction rescaling."""
    path, _, _ = staged_polar
    atoms = _atoms()
    atoms.cell = [12.0] * 3
    atoms.positions = [[0.0, 0.0, 0.0], [1.5, 0.2, 0.1], [4.27, 0.0, 0.0]]
    # The fixture cuts off at 4 Å. Rescaling the inactive edge's length
    # with (4 / 4.27) * 4.27 gives the double immediately below 4.
    properties = ["energy", "forces", "stress", "dipole"]
    reference, retained = (
        _calculate(
            path,
            staged=False,
            dtype=dtype,
            properties=properties,
            atoms=atoms.copy(),
            neighbor_skin=skin,
        )
        for skin in (0.0, 0.5)
    )
    tolerance = 128 * np.finfo(dtype).eps
    for key in properties:
        expected = np.asarray(reference.results[key])
        np.testing.assert_allclose(
            retained.results[key],
            expected,
            rtol=0,
            atol=tolerance * max(1.0, np.abs(expected).max()),
            equal_nan=False,
            err_msg=key,
        )


@pytest.fixture(scope="module", params=[1, 2, 3])
def compact_polar_backbone(request, tmp_path_factory):
    _require_staged_admission()
    depth = request.param
    if depth == 2:
        path, _, _ = request.getfixturevalue("staged_polar")
    else:
        path = tmp_path_factory.mktemp("polar-depth") / f"polar-{depth}.json"
        path.write_text(json.dumps(_polar_model_data(depth), separators=(",", ":")))
    return path, depth


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_polar_pipeline_transaction(compact_polar_backbone, dtype):
    from symmetrix.pipeline import Pipeline, PolarPipelineSession
    from symmetrix.pipeline_artifacts import _loaded_pipeline_target

    path, depth = compact_polar_backbone
    properties = ["energy", "forces", "stress", "dipole"]
    reference = _calculate(path, staged=False, dtype=dtype, properties=properties)
    pipeline = Pipeline(
        path,
        target=_loaded_pipeline_target(),
        precision=dtype,
        polar_electrostatics="direct_reciprocal",
    )
    assert pipeline.route == "polar"
    with pytest.raises(ValueError, match="stage overrides"):
        pipeline.override_stage("h0_forward", source_text="unused")
    atoms = _atoms()
    atoms.info.update(total_charge=1.0, total_spin=3.0)
    field = np.array([0.1, -0.04, 0.02])
    tolerance = {
        "energy": ENERGY_TOLERANCE,
        "forces": FORCE_TOLERANCE,
        "stress": STRESS_TOLERANCE,
        "dipole": FORCE_TOLERANCE,
    }
    if dtype == "float32":
        tolerance["energy"] = 512 * np.finfo(np.float32).eps
        tolerance["forces"] = 32768 * np.finfo(np.float32).eps
    with pipeline.prepare(atoms, electric_field=field) as session:
        assert isinstance(session, PolarPipelineSession)
        assert session.position == "initial"
        assert session.checkpoints == ("finalize",)
        assert len(session.stages) == 8 * depth + 1
        with pytest.raises(ValueError, match="finalize"):
            session.run_until("h0_forward")
        assert session.step().checkpoint == "finalize"
        assert session.finished
        first = session.finalize()
        assert session.state_summary()["solver"]["backbone_fallback_count"] == 0
        first["forces"][:] = np.nan
        assert np.isfinite(session.finalize()["forces"]).all()
        session.reset()
        assert not session.finished
        session.run_until("finalize")
        for result in (
            session.finalize(),
            session.evaluate(atoms, electric_field=field),
        ):
            for key in properties:
                expected = np.asarray(reference.results[key], dtype=np.float64)
                np.testing.assert_allclose(
                    result[key],
                    expected,
                    atol=tolerance[key] * max(1.0, np.abs(expected).max()),
                    rtol=0,
                    equal_nan=False,
                    err_msg=key,
                )
    with pytest.raises(RuntimeError, match="closed"):
        session.finalize()


@pytest.mark.parametrize("dtype", ("float64", "float32"))
@pytest.mark.parametrize(
    "policy", ["full-retention-v1", "retain-interaction-v1", "recompute-v1"]
)
def test_staged_polar_tiled_seeded_reverse(compact_polar_backbone, dtype, policy):
    path, depth = compact_polar_backbone
    properties = ["energy", "forces", "stress", "dipole"]
    whole = _calculate(path, staged=False, dtype=dtype, properties=properties)
    tiled = _calculate(
        path,
        staged=True,
        dtype=dtype,
        properties=properties,
        use_tiled_execution=True,
        execution_staged={"tile_rows": 2, "node_state_policy": policy},
    )
    # Three receivers span one full tile and a one-row tail. The reverse
    # has to consume both tiles after the graph-wide charge updates.
    for evaluation in range(2):
        if evaluation:
            tiled.calculate(_atoms(), properties=properties)
        report = tiled.evaluator.mh1_l0_diagnostics
        assert report["tile_rows"] == 2
        assert report["tile_count"] == 2
        assert report["tile_launches"] == [2] * depth
        assert report["radial_tile_launches"] == 2 * depth
        assert report["route"] == report["reverse_l0_route"] == "legacy"
        assert report["fallback_evaluations"] == 0
        assert tiled.polar_electrostatics_diagnostics["backbone_fallback_count"] == 0
        for name in properties:
            tolerance = {
                "energy": ENERGY_TOLERANCE,
                "forces": FORCE_TOLERANCE,
                "stress": STRESS_TOLERANCE,
                "dipole": FORCE_TOLERANCE,
            }[name]
            if dtype == "float32" and name in ("energy", "forces"):
                tolerance = (1024 if name == "energy" else 32768) * np.finfo(
                    np.float32
                ).eps
            expected = np.asarray(whole.results[name], dtype=np.float64)
            np.testing.assert_allclose(
                tiled.results[name],
                expected,
                atol=tolerance * max(1.0, np.abs(expected).max()),
                rtol=0,
                err_msg=name,
            )


@pytest.fixture(scope="module", params=["S", "M", "L"])
def released_polar_backbone(request, tmp_path_factory):
    from model_downloads import test_model_cache_dir

    _require_staged_admission()
    variant = request.param
    name = f"MACE-POLAR-1-{variant}"
    configured = os.environ.get(f"SYMMETRIX_POLAR_MODEL_{variant}")
    path = Path(configured) if configured else test_model_cache_dir() / f"{name}.model"
    if not configured and not path.is_file():
        path = path.with_suffix(".json")
    if not path.is_file():
        pytest.skip(f"set SYMMETRIX_POLAR_MODEL_{variant} to a checkpoint or export")
    if path.suffix != ".json":
        torch = pytest.importorskip("torch")
        pytest.importorskip("mace")
        pytest.importorskip("graph_longrange")
        from symmetrix.extract_mace_polar import extract_mace_polar_data

        # A cached JSON can predate the native product tree export. Derive
        # the current tree from the checkpoint once for both precisions.
        model = torch.load(path, map_location="cpu", weights_only=False)
        data = extract_mace_polar_data(model.to(torch.float64))
        path = tmp_path_factory.mktemp(name) / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
    return path, "SML".index(variant) + 1


@pytest.mark.extended
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_released_polar_staged_matches_whole_module(released_polar_backbone, dtype):
    _assert_staged_matches_whole_module(*released_polar_backbone, dtype)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_compact_polar_staged_matches_whole_module(compact_polar_backbone, dtype):
    _assert_staged_matches_whole_module(*compact_polar_backbone, dtype)


def _assert_staged_matches_whole_module(path, depth, dtype):
    properties = ["energy", "forces", "stress", "dipole"]
    whole = _calculate(path, staged=False, dtype=dtype, properties=properties)
    staged = _calculate(path, staged=True, dtype=dtype, properties=properties)

    assert staged._polar_pipeline_active
    assert staged.evaluator.mh1_layer_count == depth
    assert staged.evaluator.mh1_pipeline_bundle_ready
    assert staged.evaluator.mh1_walk_evaluation_count > 0
    diagnostics = staged.polar_electrostatics_diagnostics
    assert diagnostics["backbone_fallback_count"] == 0
    assert diagnostics["seeded_backbone_evaluation_count"] > 0
    assert diagnostics["product_seed_cleared"]
    for key in ("requested_solver", "resolved_solver", "n_k"):
        assert diagnostics[key] == whole.polar_electrostatics_diagnostics[key]

    # Use the same route reassociation bands as the 512/128 fixture.
    tolerance = {
        "energy": ENERGY_TOLERANCE,
        "forces": FORCE_TOLERANCE,
        "stress": STRESS_TOLERANCE,
        "dipole": FORCE_TOLERANCE,
    }
    if dtype == "float32":
        tolerance["energy"] = 512 * np.finfo(np.float32).eps
        tolerance["forces"] = 32768 * np.finfo(np.float32).eps
    for name in properties:
        expected = np.asarray(whole.results[name], dtype=np.float64)
        actual = np.asarray(staged.results[name], dtype=np.float64)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=tolerance[name] * max(1.0, np.abs(expected).max()),
            equal_nan=False,
            err_msg=name,
        )
