"""Staged MH0 hidden-width matrix: bounds, identity, and whole-module parity.

The R0 hidden width (``r0_basis``) and the scalar readout hidden width
(``readout_hidden``) are model-derived renderer specialisation constants,
bounded at 256 by ``foundation_pipeline_contract`` and by the native stage
registry. This module pins both bounds on both sides, proves that the
qualified default shape still renders byte-identical stage sources, and runs
the staged route against whole-module across the width grid.
"""

from __future__ import annotations

import copy
import json
import re
from hashlib import sha256

import numpy as np
import pytest

from foundation_stage_test_utils import _pipeline_capture_model
from test_cpp_stage_render_r0_readout import _cpp_render
from test_staged_tiled_walk import dimer_atoms  # noqa: F401 - registers a fixture

# SHA-256 of the default-shape (R0 hidden 64) baseline R0 stage sources on
# the integration tree, rendered by the binding for the capture model. They
# moved once when the alchemical edge-weight field joined the packet (ABI 5):
# every body scales its R0 contribution by the packet edge weight, and
# removing exactly those insertions restores the 22931bcc digests.
# They moved once more when the version-7 tile window bounded every stage body
# (seat T3b, Task 2): the row loop and guard bounds became
# packet.row_begin/row_count expressions.
# Moved once more by the commit-2 slab-edge origin (seat R1b): the r0 bodies
# localize the per-edge stream by packet.slab_edge_begin (audited by
# reversal — $TWOL/scratch/r1/audit.py; the old side green on the pre-edit
# install, $TWOL/logs/r1b-old-attest.log). The readout table below carries
# no edge localization and stands verbatim.
DEFAULT_R0_SOURCE_SHA256 = {
    "r0_forward": {
        "host": "6dfe8c0e71b7d5478482a72bc2565528098a3a7e87fd6328e3b2c58da6a17eff",
        "sm_120": "30bf0a4ba4f9b0414febd8ae7289c889d53df58d1d26a7fd99e72076897cead6",
    },
    "r0_reverse": {
        "host": "916da8627f3213c6ae5fe0f287e39205f2b7b1bd54011500cc1f6646be1049ce",
        "sm_120": "06d6b395310fe2c81431b424ebd86141554dddddfac0167cacf24b467be4a3dc",
    },
}


def test_r0_hidden_width_bound():
    from symmetrix.foundation_pipeline_contract import (
        R0_BASIS_MAX,
        validate_r0_basis_width,
    )

    assert R0_BASIS_MAX == 256
    assert validate_r0_basis_width(32) == 32
    assert validate_r0_basis_width(256) == 256
    for value in (0, 257, True, 64.0):
        with pytest.raises(ValueError, match="256"):
            validate_r0_basis_width(value)


def test_two_layer_model_with_r0_hidden_32_passes_python_admission():
    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    model = _pipeline_capture_model(r0_hidden=32)
    r0 = model["compact_radial"]["networks"]["R0"]
    assert r0["shape"][1] == 32
    assert len(r0["weights"][0]) == r0["shape"][0] * 32
    assert len(r0["weights"][1]) == 32 * r0["shape"][2]
    assert model["execution_contracts"]["R0"]["radial_embedding"] == 32
    validate_foundation_pipeline_model(model)


def test_default_shape_r0_stage_source_is_unchanged(tmp_path):
    model_path = tmp_path / "capture-default.json"
    model_path.write_text(json.dumps(_pipeline_capture_model()))
    for stage, targets in DEFAULT_R0_SOURCE_SHA256.items():
        for target, digest in targets.items():
            result = _cpp_render(stage, "baseline", model_path, target)
            assert result.returncode == 0, result.stderr
            assert sha256(result.stdout.encode()).hexdigest() == digest, (stage, target)


@pytest.mark.parametrize("basis", (32, 48, 128, 256))
@pytest.mark.parametrize("stage", ("r0_forward", "r0_reverse"))
@pytest.mark.parametrize("target", ("host", "sm_120"))
def test_r0_stage_source_follows_the_basis_width(tmp_path, basis, stage, target):
    """Every bounded width renders the basis constant it was asked for."""

    model_path = tmp_path / f"capture-r0-{basis}.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(r0_hidden=basis)))
    result = _cpp_render(stage, "baseline", model_path, target)
    assert result.returncode == 0, result.stderr
    assert f"constexpr int pipeline_r0_basis_width = {basis};" in result.stdout
    if stage == "r0_reverse" and target != "host" and basis not in (32, 64):
        # The tiled reverse kernel is compiled as its own stage on the
        # device: the tile count it indexes with must be defined inside the
        # stage, not in the fragment ahead of the launch-bounds marker. The
        # host target renders its own reverse body without tiles.
        tiles = (basis + 31) // 32
        assert f"constexpr int pipeline_r0_basis_tiles = {tiles};" in result.stdout, (
            basis,
            target,
        )


# SHA-256 of the default-shape (readout hidden 16) baseline readout stage
# source on the integration tree, rendered by the binding for the capture
# model. It moved once when the alchemical node-weight field joined the
# packet (ABI 5), and removing exactly those insertions restores the
# 22931bcc digests.
# It moved once more when the version-7 tile window bounded every stage body
# (seat T3b, Task 2).
DEFAULT_READOUT_SOURCE_SHA256 = {
    "host": "05c9b41d189dee1de0741eebf112541d3a46afc73fdf52f5c76acd5342e985e2",
    "sm_120": "2119661e1c26b85354ef4c88fb5d37b477c2db1dc76c58591c6ded59e16ad267",
}


def _single_layer_model_at_readout_hidden(hidden):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    model = _executable_single_layer_model()
    model.update(
        readout_2_hidden_size=hidden,
        readout_2_weights_1=[0.4] * (hidden * 128),
        readout_2_weights_2=[0.4] * hidden,
    )
    return model


def _assert_staged_matches_whole_module(directory, name, model, **expected_report):
    """Staged versus whole-module energy, forces, and stress on one model.

    The staged run must also report a ready bundle carrying the expected
    model-derived values: a refusal, or a silent whole-module fallback,
    fails here before any tolerance can absorb it.
    """

    from test_execution_pipeline_switch import (
        _assert_staged_results_match,
        _calculator,
        _molecule,
        _write_model,
    )

    path = _write_model(directory, name, model)
    atoms = _molecule()
    properties = ["energy", "energies", "forces", "stress"]
    native = _calculator(path)
    native.calculate(atoms, properties=properties)
    staged = _calculator(path, execution_pipeline="staged")
    staged.calculate(atoms, properties=properties)
    _assert_staged_results_match(native, staged, properties)
    report = staged.evaluator.foundation_pipeline_report
    assert report["ready"] == "true"
    for key, value in expected_report.items():
        assert report[key] == str(value), (key, report)


def test_readout_hidden_width_bound():
    from symmetrix.foundation_pipeline_contract import (
        READOUT_HIDDEN_MAX,
        validate_readout_hidden_width,
    )

    assert READOUT_HIDDEN_MAX == 256
    assert validate_readout_hidden_width(8) == 8
    assert validate_readout_hidden_width(128) == 128
    for value in (0, 257, True):
        with pytest.raises(ValueError, match="256"):
            validate_readout_hidden_width(value)


def test_readout_hidden_pins_accept_32_and_refuse_0_and_257():
    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    validate_foundation_pipeline_model(_pipeline_capture_model(readout_hidden=32))
    validate_foundation_pipeline_model(_single_layer_model_at_readout_hidden(32))
    two_layer = _pipeline_capture_model(readout_hidden=16)
    single_layer = _single_layer_model_at_readout_hidden(16)
    for value in (0, 257):
        with pytest.raises(ValueError, match="256"):
            validate_foundation_pipeline_model(
                {**two_layer, "readout_2_hidden_size": value}
            )
        with pytest.raises(ValueError, match="256"):
            validate_foundation_pipeline_model(
                {**single_layer, "readout_2_hidden_size": value}
            )


def test_readout_stage_source_follows_the_hidden_width(tmp_path):
    from symmetrix.foundation_pipeline_stages import (
        _READOUT_TOPOLOGY,
        _derived_topology,
    )

    default_path = tmp_path / "capture-readout-16.json"
    default_path.write_text(json.dumps(_pipeline_capture_model()))
    for target, digest in DEFAULT_READOUT_SOURCE_SHA256.items():
        result = _cpp_render("readout", "baseline", default_path, target)
        assert result.returncode == 0, result.stderr
        assert sha256(result.stdout.encode()).hexdigest() == digest, target

    wide = _pipeline_capture_model(readout_hidden=32)
    wide_path = tmp_path / "capture-readout-32.json"
    wide_path.write_text(json.dumps(wide))
    for target in ("host", "sm_120"):
        result = _cpp_render("readout", "baseline", wide_path, target)
        assert result.returncode == 0, result.stderr
        assert "for (int hidden = 0; hidden < 32; ++hidden)" in result.stdout, target
    assert _derived_topology(dict(_READOUT_TOPOLOGY), wide)["hidden"] == 32


@pytest.mark.parametrize("readout_hidden", (8, 32))
def test_staged_matches_whole_module_at_readout_hidden(tmp_path, readout_hidden):
    _assert_staged_matches_whole_module(
        tmp_path,
        f"capture-readout-{readout_hidden}",
        _pipeline_capture_model(readout_hidden=readout_hidden),
        readout_hidden=readout_hidden,
    )


def test_staged_single_layer_matches_whole_module_at_readout_hidden_32(tmp_path):
    """The five-stage bundle fuses its own readout: it follows the width too."""

    _assert_staged_matches_whole_module(
        tmp_path,
        "single-readout-32",
        _single_layer_model_at_readout_hidden(32),
        readout_hidden=32,
    )


# ---------------------------------------------------------------------------
# Width matrix, bound pins, and workspace bytes.
# ---------------------------------------------------------------------------

WIDTH_GRID = [
    (basis, hidden)
    for basis in (32, 48, 64, 128, 256)
    for hidden in (8, 16, 32, 64, 128)
]
# Default-profile points: the index-paired diagonal of ``WIDTH_GRID`` (it
# already holds the plan's ``(48, 16)``, ``(256, 128)`` and ``(32, 8)``), the
# qualified default shape, the Review Focus single-layer point, and the
# widest readout at the default basis. One function loops over them because
# ``conftest`` keeps only the first parametrisation of a function in the
# default profile.
DEFAULT_WIDTH_POINTS = (
    (32, 8),
    (48, 16),
    (64, 32),
    (128, 64),
    (256, 128),
    (64, 16),
    (32, 16),
    (64, 128),
)

# The capture fixture's sparse R0 weights sit on a width-dependent stride:
# at unit scale they move the energy by about 1e-5, and under one common
# scale the R0 pathway saturates at basis 32 (x1e3: energy 26, forces 580)
# while clearing the parity tolerance only 9x at basis 128; the single-layer
# readout overflows (x1e5 is NaN at every basis). The grid models therefore
# carry dense R0 weights, ``weight / sqrt(hidden)`` in both layers, so the
# per-channel R0 gain is ``weight ** 2`` at every basis. Each weight is the
# measured value at which the R0 contribution clears the parity tolerance by
# the factors below at every grid point while the energy stays within 3x of
# the R0-free model.
TWO_LAYER_GRID_R0_WEIGHT = 20.0
SINGLE_LAYER_GRID_R0_WEIGHT = 0.1
# The parity tolerance of ``_assert_staged_results_match``, and the factors
# by which the R0 contribution must exceed it before any parity is asserted.
_ENERGY_RTOL, _ENERGY_ATOL = 2.0e-4, 5.0e-4
_R0_ENERGY_VISIBILITY = 100
_R0_FORCE_VISIBILITY = 1000


def _with_dense_r0_weights(model, weight):
    """Give both R0 weight layers the dense value ``weight / sqrt(hidden)``."""

    r0 = model["compact_radial"]["networks"]["R0"]
    input_width, hidden_width, output_width = r0["shape"]
    value = weight / hidden_width**0.5
    r0["weights"] = [
        [value] * (input_width * hidden_width),
        [value] * (hidden_width * output_width),
    ]
    return model


def _grid_models(r0_hidden, readout_hidden):
    """The two-layer and single-layer grid models at one ``(basis, hidden)``.

    The single-layer model takes the R0 network and the R0 contract of the
    basis-``r0_hidden`` capture model, the way ``_executable_single_layer_model``
    takes them from the default one.
    """

    two_layer = _pipeline_capture_model(
        r0_hidden=r0_hidden, readout_hidden=readout_hidden
    )
    single_layer = _single_layer_model_at_readout_hidden(readout_hidden)
    single_layer["compact_radial"]["networks"]["R0"] = copy.deepcopy(
        two_layer["compact_radial"]["networks"]["R0"]
    )
    single_layer["execution_contracts"]["R0"] = copy.deepcopy(
        two_layer["execution_contracts"]["R0"]
    )
    return (
        _with_dense_r0_weights(two_layer, TWO_LAYER_GRID_R0_WEIGHT),
        _with_dense_r0_weights(single_layer, SINGLE_LAYER_GRID_R0_WEIGHT),
    )


def _assert_grid_point_matches_whole_module(directory, point, model):
    """One grid point: R0 visibly contributes, and staged matches whole-module.

    The R0 guard runs first. Against the same model with R0 weights at zero,
    the whole-module energy and forces must differ from the grid model's by
    more than the parity tolerance times the visibility factors, so a staged
    R0 kernel that is wrong but finite cannot hide inside the tolerance.
    Every assertion names the grid point.
    """

    from test_execution_pipeline_switch import (
        _assert_staged_results_match,
        _calculator,
        _molecule,
        _write_model,
    )

    basis, hidden = point
    label = f"grid-{basis}-{hidden}"
    path = _write_model(directory, label, model)
    r0_free = _write_model(
        directory,
        f"{label}-r0-free",
        _with_dense_r0_weights(copy.deepcopy(model), 0.0),
    )
    atoms = _molecule()
    properties = ["energy", "energies", "forces", "stress"]
    reference = _calculator(r0_free)
    reference.calculate(atoms, properties=["energy", "forces"])
    native = _calculator(path)
    native.calculate(atoms, properties=properties)
    staged = _calculator(path, execution_pipeline="staged")
    staged.calculate(atoms, properties=properties)
    try:
        report = dict(staged.evaluator.foundation_pipeline_report)
        assert report["ready"] == "true", (point, report)
        assert report["r0_basis_width"] == str(basis), (point, report)
        assert report["readout_hidden"] == str(hidden), (point, report)
        energy = float(native.results["energy"])
        energy_shift = abs(energy - float(reference.results["energy"]))
        assert energy_shift > _R0_ENERGY_VISIBILITY * (
            _ENERGY_ATOL + _ENERGY_RTOL * abs(energy)
        ), (point, energy_shift)
        force_shift = float(
            np.max(
                np.abs(
                    np.asarray(native.results["forces"], dtype=float)
                    - np.asarray(reference.results["forces"], dtype=float)
                )
            )
        )
        assert force_shift > _R0_FORCE_VISIBILITY * _ENERGY_ATOL, (point, force_shift)
        _assert_staged_results_match(native, staged, properties)
    except AssertionError as error:
        raise AssertionError(f"grid point {basis}-{hidden}: {error}") from error
    finally:
        for calculator in (reference, native, staged):
            calculator.evaluator = None


@pytest.mark.usefixtures("unpacked_r1")
def test_width_grid_two_layer_matches_whole_module(tmp_path):
    """The default-profile width-grid points on the two-layer model."""

    for point in DEFAULT_WIDTH_POINTS:
        two_layer, _ = _grid_models(*point)
        _assert_grid_point_matches_whole_module(tmp_path, point, two_layer)


@pytest.mark.hip
@pytest.mark.parametrize(("basis", "hidden"), WIDTH_GRID)
def test_bp8_two_layer_matches_whole_module(tmp_path, monkeypatch, basis, hidden):
    """Check lossy R1 separately from the unpacked stage parity contract."""
    from test_execution_pipeline_switch import _calculator, _molecule, _write_model

    monkeypatch.setenv("SYMMETRIX_R1_PACKED_BP8", "1")
    model, _ = _grid_models(basis, hidden)
    path = _write_model(tmp_path, "bp8", model)
    atoms = _molecule()
    whole = _calculator(path)
    packed = _calculator(path, execution_pipeline="staged")
    try:
        for calc in (whole, packed):
            calc.calculate(atoms, properties=["energy", "energies", "forces", "stress"])
        for name in ("energy", "energies", "forces", "stress"):
            expected = np.asarray(whole.results[name], dtype=float)
            # Quantizing the radial coefficients perturbs even components
            # that cancel. Bound max force error by 0.02% of the largest
            # component in this structure. Other fields keep pointwise parity.
            scale = np.max(np.abs(expected)) if name == "forces" else np.abs(expected)
            error = np.abs(np.asarray(packed.results[name], dtype=float) - expected)
            np.testing.assert_array_less(
                error, _ENERGY_ATOL + _ENERGY_RTOL * scale, err_msg=name
            )
    finally:
        whole.evaluator = packed.evaluator = None


def test_width_grid_single_layer_matches_whole_module(tmp_path):
    """The default-profile width-grid points: the five-stage bundle follows."""

    for point in DEFAULT_WIDTH_POINTS:
        _, single_layer = _grid_models(*point)
        _assert_grid_point_matches_whole_module(tmp_path, point, single_layer)


@pytest.mark.extended
@pytest.mark.parametrize(("basis", "hidden"), WIDTH_GRID)
@pytest.mark.usefixtures("unpacked_r1")
def test_extended_width_grid_two_layer_matches_whole_module(tmp_path, basis, hidden):
    two_layer, _ = _grid_models(basis, hidden)
    _assert_grid_point_matches_whole_module(tmp_path, (basis, hidden), two_layer)


@pytest.mark.extended
@pytest.mark.parametrize(("basis", "hidden"), WIDTH_GRID)
def test_extended_width_grid_single_layer_matches_whole_module(tmp_path, basis, hidden):
    _, single_layer = _grid_models(basis, hidden)
    _assert_grid_point_matches_whole_module(tmp_path, (basis, hidden), single_layer)


def test_bound_constants_agree_between_python_and_registry():
    """Python and the native stage registry name the same bound for a width.

    The native value is read from the registry's own refusal of an over-bound
    model on the stage-set resolver the calculator calls.
    """

    import symmetrix
    from symmetrix import foundation_pipeline_contract as contract
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
    from test_mh0_stage_registry import _policy

    registry = load_foundation_stage_registry(None)
    for name, bound, model, pattern in (
        (
            "R0_BASIS_MAX",
            contract.R0_BASIS_MAX,
            _pipeline_capture_model(r0_hidden=contract.R0_BASIS_MAX + 1),
            r"must be at most (\d+)",
        ),
        (
            "READOUT_HIDDEN_MAX",
            contract.READOUT_HIDDEN_MAX,
            _pipeline_capture_model(readout_hidden=contract.READOUT_HIDDEN_MAX + 1),
            r"scalar readout hidden width in 1\.\.(\d+)",
        ),
    ):
        policy = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
        with pytest.raises(ValueError) as excinfo:
            symmetrix._resolve_mh0_stage_set(model, policy)
        reported = re.search(pattern, str(excinfo.value))
        assert reported is not None, (name, str(excinfo.value))
        assert int(reported.group(1)) == bound, (name, str(excinfo.value))


def test_workspace_bytes_follow_the_r0_basis(tmp_path_factory):
    """Workspace bytes keep the basis-64 design pin and follow the basis.

    Only the ``nodes * harmonics * species * basis`` terms change: phi0 is
    retained twice (forward and adjoint) and reclaimed once under adjoint
    reuse, so the stream and map terms are untouched.
    """

    from test_foundation_pipeline_workspace import (
        RECLAIMED_NODE_STATE_BYTES,
        RETAINED_NODE_STATE_BYTES,
        _bound_node_bytes,
        _design_structure,
        _route_geometry,
        _staged_arm,
        _stream_bytes,
    )

    # One design cell: five atoms of all three species, so the design pins
    # (quoted for three active species) apply.
    atoms = _design_structure(6.0)[:5]
    nodes = len(atoms)
    arms = {}
    for basis in (32, 64, 128):
        model = _pipeline_capture_model((1, 6, 8), r0_hidden=basis)
        model_path = (
            tmp_path_factory.mktemp(f"workspace-basis-{basis}") / "capture.json"
        )
        model_path.write_text(json.dumps(model, separators=(",", ":")))
        for policy in ("full-retention-v1", "reuse-adjoints-v1"):
            with _staged_arm(model_path, atoms, policy) as (_, evaluator, edges):
                report = dict(evaluator.foundation_pipeline_report)
                arms[basis, policy] = (
                    int(report["logical_workspace_bytes"]),
                    int(report["reused_state_bytes"]),
                    edges,
                )
        types, hidden, phi_components, single_layer, declared = _route_geometry(model)
        assert declared == basis, basis

    def bound(at):
        return _bound_node_bytes(types, hidden, phi_components, single_layer, basis=at)

    full_64, _, edges = arms[64, "full-retention-v1"]
    reuse_64, reclaimed_64, _ = arms[64, "reuse-adjoints-v1"]
    stream = _stream_bytes(nodes, edges, types)
    assert full_64 == (
        RETAINED_NODE_STATE_BYTES * nodes + stream + 2 * nodes * 4
    ), "basis 64 full retention"
    assert arms[64, "full-retention-v1"][1] == 0, "basis 64 full retention"
    assert reclaimed_64 == RECLAIMED_NODE_STATE_BYTES * nodes, "basis 64 reuse"
    assert reuse_64 == (
        (RETAINED_NODE_STATE_BYTES - RECLAIMED_NODE_STATE_BYTES) * nodes
        + stream
        + 2 * nodes * 4
    ), "basis 64 reuse"
    for basis in (32, 128):
        reclaimed_delta = (bound(basis) - bound(64)) * nodes
        full, _, edges_at = arms[basis, "full-retention-v1"]
        reuse, reclaimed, _ = arms[basis, "reuse-adjoints-v1"]
        assert edges_at == edges, basis
        assert full - full_64 == 2 * reclaimed_delta, basis
        assert reclaimed - reclaimed_64 == reclaimed_delta, basis
        assert reuse - reuse_64 == reclaimed_delta, basis


def _retained_node_bytes(types, hidden, phi_components, basis, single_layer=False):
    """The retained node state per node at one R0 basis, in bytes.

    The estimator contract of ``test_foundation_pipeline_workspace``: the
    ``2*phi0 + 4*a0 + 4*m0 + 2*phi1 + 3*scalar`` node floats plus the four
    node scalars. Neither term carries the readout hidden width. The
    single-layer order reads no A1/M1 leg, so its float sum keeps two ``a``
    slabs (a0, a0_adj) and one scalar slab (m0_scalar_adj) -- the shape
    ``pipeline_workspace_bytes`` reports for one interaction since L0
    (b63f2039). The two-layer pin above proves the unchanged four/three
    form.
    """

    from test_foundation_pipeline_workspace import CHANNELS

    phi0 = 16 * types * basis
    a0 = 16 * CHANNELS
    m0 = hidden * CHANNELS
    phi1 = phi_components * CHANNELS
    a_slabs = 2 if single_layer else 4
    scalar_slabs = 1 if single_layer else 3
    return (
        4 * (2 * phi0 + a_slabs * a0 + 4 * m0 + 2 * phi1 + scalar_slabs * CHANNELS)
        + 4 * 4
    )


@pytest.mark.extended
@pytest.mark.parametrize(("basis", "hidden"), WIDTH_GRID)
def test_workspace_bytes_follow_the_r0_basis_at_every_point(
    tmp_path_factory, basis, hidden
):
    """Every width point reports the bytes of its own basis on both routes.

    Full retention keeps the whole retained node state and adjoint reuse
    subtracts the route's bound slabs, each computed from the point's
    ``r0_basis``; the readout hidden width adds no byte, so points that
    share a basis report equal bytes.
    """

    from test_execution_pipeline_switch import _molecule

    from test_foundation_pipeline_workspace import (
        RETAINED_NODE_STATE_BYTES,
        _bound_node_bytes,
        _route_geometry,
        _staged_arm,
        _stream_bytes,
    )

    # The arithmetic reproduces the basis-64 design pin for three species,
    # four hidden rows and 40 R1 components.
    assert (
        _retained_node_bytes(3, 4, 40, 64) == RETAINED_NODE_STATE_BYTES
    ), "the retained-node byte formula must reproduce the design pin"
    atoms = _molecule()
    nodes = len(atoms)
    # The planner counts the species present in the structure.
    types = len({int(number) for number in atoms.numbers})
    directory = tmp_path_factory.mktemp(f"workspace-grid-{basis}-{hidden}")
    two_layer, single_layer = _grid_models(basis, hidden)
    for route, model in (("two-layer", two_layer), ("single-layer", single_layer)):
        model_path = directory / f"{route}.json"
        model_path.write_text(json.dumps(model, separators=(",", ":")))
        declared_types, hidden_rows, phi_components, is_single, declared = (
            _route_geometry(model)
        )
        assert (declared_types, declared) == (types, basis), (route, basis, hidden)
        assert is_single == (route == "single-layer"), (route, basis, hidden)
        stream = None
        policy_edges = {}
        for policy in ("full-retention-v1", "reuse-adjoints-v1"):
            with _staged_arm(model_path, atoms, policy) as (_, evaluator, edges):
                report = dict(evaluator.foundation_pipeline_report)
                policy_edges[policy] = int(edges)
            if stream is None:
                stream = _stream_bytes(nodes, edges, types)
            retained = (
                _retained_node_bytes(
                    types,
                    hidden_rows,
                    phi_components,
                    basis,
                    single_layer=is_single,
                )
                * nodes
                + stream
                + 2 * nodes * 4
            )
            bound = _bound_node_bytes(
                types, hidden_rows, phi_components, is_single, basis
            )
            reuse = policy == "reuse-adjoints-v1"
            expected = {
                "ready": "true",
                "state_policy": policy,
                "r0_basis_width": str(basis),
                "readout_hidden": str(hidden),
                "logical_workspace_bytes": str(
                    retained - (bound * nodes if reuse else 0)
                ),
                "reused_state_bytes": str(bound * nodes if reuse else 0),
            }
            for key, value in expected.items():
                assert report[key] == value, (route, basis, hidden, policy, key, report)
        # Both policies run the same candidate graph: the reuse arm must not
        # carry a different edge count than the full-retention arm.
        assert policy_edges["reuse-adjoints-v1"] == policy_edges["full-retention-v1"], (
            route,
            basis,
            hidden,
            policy_edges,
        )


def _two_layer_tiled_expected_bytes(model, nodes, row_capacity, edges):
    """The tiled plan's two-layer allocation, from the estimator's terms.

    Every row slab is allocated at the tile's row count; the four density
    rows stay at the graph (the tile-sized planner counted them at the
    slab), and the second interaction's ``h1`` and ``h1_adj`` are two
    graph-sized slabs (the design's D2: ``r1_forward`` reads ``h1`` and
    ``r1_reverse`` adds into ``h1_adj`` at the graph's source rows). The
    readout's skip-seed carry adds one graph-sized scalar row per
    receiver (phase B writes each tile's ``m0_scalar_adj`` rows, phase C
    reads them back). The compact active stream and the cursor's
    per-edge geometry staging ride the largest tile's edge count, and the
    receiver/neighbour offsets and the row/node maps ride the graph.
    """

    from test_foundation_pipeline_workspace import (
        CHANNELS,
        _route_geometry,
        _stream_bytes,
    )

    types, hidden, phi_components, single_layer, basis = _route_geometry(model)
    assert not single_layer, "the tiled cells are the two-layer plan's"
    return (
        _retained_node_bytes(types, hidden, phi_components, basis) * row_capacity
        # The four node-indexed density rows (dots and inverses) at the graph.
        + 4 * (nodes - row_capacity) * 4
        # The second interaction's whole-graph h1 and h1_adj.
        + 2 * (nodes - row_capacity) * hidden * CHANNELS * 4
        # The readout's skip-seed carry: one graph-sized scalar row per
        # receiver, bridging phase B's per-tile writes to phase C's
        # per-tile reads beside the tile-sized m0_scalar_adj itself.
        + nodes * CHANNELS * 4
        + _stream_bytes(nodes, edges, types)
        # The cursor's per-edge geometry staging: four doubles per edge.
        + 32 * edges
        # The row/node maps, one int per graph row and feature node.
        + 2 * nodes * 4
    )


@pytest.mark.parametrize("tile_rows", (2, 4, 8))
def test_two_layer_tiled_workspace_bytes_follow_the_tile(
    tmp_path_factory, dimer_atoms, tile_rows
):
    """The two-layer tiled report's bytes are the tile allocation.

    The estimate and the accounted peak both count what the walk allocates:
    every row slab at the tile limit except the second interaction's two
    whole-graph H1 slabs, the four density rows and the maps at the graph,
    and the compact stream plus the cursor's staging at the largest tile.
    The estimate is the independent arithmetic here, not a native figure.
    """

    from test_staged_tiled_plan import TILED_PLAN, _tiled_plan

    model = _pipeline_capture_model()
    path = tmp_path_factory.mktemp(f"tiled-two-layer-{tile_rows}") / "capture.json"
    path.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    report = _tiled_plan(path, dimer_atoms, tile_rows)
    assert report["plan"] == TILED_PLAN
    nodes = int(report["logical_nodes"])
    row_capacity = min(tile_rows, nodes)
    assert int(report["workspace_nodes"]) == row_capacity
    expected = _two_layer_tiled_expected_bytes(
        model, nodes, row_capacity, int(report["workspace_edges"])
    )
    assert int(report["workspace_estimate_bytes"]) == expected
    assert int(report["measured_workspace_bytes"]) == expected


def test_shape_matrix_builder_follows_the_declared_r0_width():
    """The shape-matrix builder materializes the R0 width it is asked for."""

    from foundation_shape_matrix import make_shape_model
    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    default = make_shape_model(128, 3, 1, 2)
    assert default["execution_contracts"]["R0"]["radial_embedding"] == 64
    for width in (32, 48):
        model = make_shape_model(128, 3, 1, 2, radial_hidden_width=width)
        r0 = model["compact_radial"]["networks"]["R0"]
        input_width, hidden_width, output_width = r0["shape"]
        assert hidden_width == width, width
        assert len(r0["weights"][0]) == input_width * width, width
        assert len(r0["weights"][1]) == width * output_width, width
        contracts = model["execution_contracts"]
        assert contracts["R0"]["radial_embedding"] == width, width
        assert contracts["R1"]["radial_embedding"] == width, width
        validate_foundation_pipeline_model(model)
