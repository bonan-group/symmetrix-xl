"""The staged MH-1 walk publishes the model's product output, not its contraction.

MACE's ``EquivariantProductBasisBlock`` returns
``products[l].linear(symmetric_contractions(...)) + interactions[l].skip_tp(prev)``.
That tensor -- the product output -- is what the model's own per-layer readouts
consume, so it is the tensor ``layer_features()`` promises on both routes.  The
M2.2 composed tables fold the product linear into the backbone's own readout,
so the staged walk's h stage writes only the contraction; the retention tap
rebuilds the product layer by layer.  The reverse is the retention's twin: a
consumer's seed addresses the product, so it is folded back through the product
linear and this layer's skip into the contraction adjoint the reverse reads.

These gates pin both halves on a fixture that exercises them: two interactions,
``4x0e+4x1o`` node irreps (a nonzero vector band), and a ``skip_tp`` whose
contribution is O(1) -- none of which the qualified 512/128 fixture needs.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

import symmetrix

# The staged walk and the whole-module subprogram are the same algorithm; on a
# grid-free graph the only difference is summation order.
FP64_LAYER_TOLERANCE = 1.0e-12
FP32_LAYER_TOLERANCE = 128.0 * np.finfo(np.float32).eps
FORCE_TOLERANCE = 5.0e-4

# The extension is built for one backend per process, so the matrix is the
# backend this process loaded; the other cell skips as an unavailable build.
BACKENDS = ("cpu", "cuda")


def _require_polar_stack():
    try:
        import mace  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"mace-torch is not available: {exc}")


def _require_staged_admission():
    """The prepared MH-1 bundle is a host-and-device route, on both families.

    ``MACE_Polar`` has no stage recipe of its own: it mounts the backbone's
    bundle, and that recipe is declared for the host, CUDA, and HIP backends,
    with the stage target following the loaded device. A backend the selection
    policy does not admit has no staged cell, so it says so here instead of
    reporting the by-name refusal as a numerics failure.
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


def _model_data():
    from mace.modules.blocks import NonLinearBiasReadoutBlock
    from symmetrix.extract_mace_polar import extract_mace_polar_data
    from test_mace_polar_backbone import _build_polar_shaped_model

    model = _build_polar_shaped_model(
        num_interactions=2,
        readout_cls=NonLinearBiasReadoutBlock,
        hidden_irreps="4x0e+4x1o",
    )
    data = extract_mace_polar_data(model)
    assert data["model_type"] == "MACE_Polar"
    return data


def _one_atom():
    """A grid-free graph: no neighbours, so the spline cannot contribute."""

    from ase import Atoms

    return Atoms(numbers=[14], positions=[[0.0, 0.0, 0.0]], cell=[8.0] * 3, pbc=True)


def _bonded_atoms():
    """A graph with edges, so the reverse seed fold reaches the geometry."""

    from ase import Atoms

    return Atoms(
        numbers=[14, 1, 1],
        positions=[[0.0, 0.0, 0.0], [1.7, 0.2, 0.1], [0.3, 1.8, 0.4]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )


@pytest.fixture(scope="module", params=BACKENDS)
def backend(request):
    current = str(symmetrix._backend_build_info()["backend"])
    if request.param != current:
        pytest.skip(f"this process loaded the {current} backend build")
    return request.param


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    from symmetrix.prepare import prepare_model

    _require_polar_stack()
    _require_staged_admission()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    root = tmp_path_factory.mktemp("retained-product")
    cache_root = root / "jit-cache"
    cache_root.mkdir(mode=0o700)
    previous = os.environ.get("SYMMETRIX_JIT_CACHE")
    os.environ["SYMMETRIX_JIT_CACHE"] = str(cache_root)
    try:
        path = root / "polar.json"
        path.write_text(
            json.dumps(_model_data(), separators=(",", ":")), encoding="utf-8"
        )
        prepare_model(path, stages=True)
        yield path
    finally:
        if previous is None:
            os.environ.pop("SYMMETRIX_JIT_CACHE", None)
        else:
            os.environ["SYMMETRIX_JIT_CACHE"] = previous


def _calculate(path, *, staged, dtype, properties, atoms):
    calculator = symmetrix.Symmetrix(
        str(path),
        dtype=dtype,
        streamed_edges="direct",
        execution_pipeline="staged" if staged else "whole-module",
        polar_electrostatics="direct_reciprocal",
        total_charge=1.0,
        total_spin=3.0,
        electric_field=[0.1, -0.04, 0.02],
    )
    work = atoms.copy()
    work.calc = calculator
    calculator.calculate(work, properties=properties)
    return calculator


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_staged_retained_features_are_the_product_output(backend, prepared, dtype):
    """Both routes publish ``products[l].linear(contr) + skip(input)``.

    A missing product linear or skip term moves layer 0 by ~1.4 on this
    fixture, so the band separates the product from the contraction rather
    than accepting both routes agreeing on the wrong tensor.
    """

    tolerance = FP64_LAYER_TOLERANCE if dtype == "float64" else FP32_LAYER_TOLERANCE
    atoms = _one_atom()
    whole = _calculate(
        prepared, staged=False, dtype=dtype, properties=["energy"], atoms=atoms
    )
    staged = _calculate(
        prepared, staged=True, dtype=dtype, properties=["energy"], atoms=atoms
    )
    whole_layers = [
        np.asarray(layer, dtype=np.float64)
        for layer in whole.evaluator.layer_features()
    ]
    staged_layers = [
        np.asarray(layer, dtype=np.float64)
        for layer in staged.evaluator.layer_features()
    ]
    assert len(whole_layers) == len(staged_layers) == 2
    for index, (actual, expected) in enumerate(zip(staged_layers, whole_layers)):
        assert actual.shape == expected.shape == (1, 16)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=tolerance,
            err_msg=f"retained layer {index} {dtype}",
        )
        # On an edgeless graph the l=1 band is exactly zero, so the scalar band
        # is what proves the comparison is not between two zero tensors; the
        # bonded case below exercises the vector band.
        assert float(np.abs(expected[:, :4]).max()) > 1.0e-3


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_staged_force_seed_folds_the_product_linear(backend, prepared, dtype):
    """The consumer seed reaches the geometry through the product fold.

    Dropping the product fold changes forces by O(1) of the fixture's force
    scale, so this is a seed-gate, not a feature gate: the forward features
    above are already exact.
    """

    properties = ["energy", "forces", "dipole"]
    atoms = _bonded_atoms()
    whole = _calculate(
        prepared, staged=False, dtype=dtype, properties=properties, atoms=atoms
    )
    staged = _calculate(
        prepared, staged=True, dtype=dtype, properties=properties, atoms=atoms
    )
    diagnostics = staged.polar_electrostatics_diagnostics
    assert diagnostics["backbone_fallback_count"] == 0
    assert diagnostics["polar_reverse_count"] > 0
    assert diagnostics["product_seed_cleared"] is True

    # The same graph's retained features: with edges the l=1 band is alive, so
    # the band permutation the product composition depends on is compared, and
    # the two routes read the same extraction, so the band is the reuse
    # tolerance rather than the grid-free 1e-12.
    whole_layers = [
        np.asarray(layer, dtype=np.float64)
        for layer in whole.evaluator.layer_features()
    ]
    staged_layers = [
        np.asarray(layer, dtype=np.float64)
        for layer in staged.evaluator.layer_features()
    ]
    for index, (actual_layer, expected_layer) in enumerate(
        zip(staged_layers, whole_layers)
    ):
        np.testing.assert_allclose(
            actual_layer,
            expected_layer,
            rtol=0.0,
            atol=1.0e-9 if dtype == "float64" else FP32_LAYER_TOLERANCE,
            err_msg=f"bonded retained layer {index} {dtype}",
        )
        assert float(np.abs(expected_layer[:, 4:]).max()) > 1.0e-3

    actual = np.asarray(staged.results["forces"], dtype=np.float64)
    expected = np.asarray(whole.results["forces"], dtype=np.float64)
    assert actual.shape == expected.shape
    scale = max(1.0, float(np.abs(expected).max()))
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.0,
        atol=FORCE_TOLERANCE * scale,
        err_msg=f"forces {dtype}",
    )
    # The parity must not be satisfied by both routes agreeing on zero.
    assert float(np.abs(actual).max()) > 1.0e-4
