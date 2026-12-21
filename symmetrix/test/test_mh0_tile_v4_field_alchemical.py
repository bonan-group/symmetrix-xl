"""Tests for MACEField and Alchemical support in MH0 tile-v4 streaming.

Covers:
- MACEField 2L tile-v4 parity vs. untiled staged across energy, energies,
  node_energy, forces, stress, polarization, polarizability, and becs
  (in-tile 6-probe central differences, multiple tile sizes B, reuse-adjoints-v1
  and full-retention-v1, periodic orthorhombic, skewed small triclinic with
  self-images, non-periodic finite-box and zero-cell molecules, zero & nonzero
  electric_field, field updates & single-tile Verlet-skin cache).
- Alchemical 2L tile-v4 lazy per-tile virtual expansion parity vs. untiled
  staged (AlchemicalConfig single-slot & multi-slot, ElementMixture including
  candidate species absent from physical atoms, with and without ZBL, FP32 and
  FP64 on supported backends, skewed triclinic & non-periodic geometries,
  set_weights / set_fractions invalidation on both single-tile and multi-tile).
- Composed MACEField + Alchemical 2L tile-v4 parity vs. untiled staged
  (including node_energy, polarization, polarizability, becs, and set_weights).
- Bounded O(B) workspace scaling as N grows for both MACEField and Alchemical.
- Fail-closed refusals (1L alchemical, MACELES alchemical, MACEField FP64,
  deterministic, observers, parameter gradients, non-field electric_field).
"""

from __future__ import annotations

import copy
import gc
import json

import numpy as np
import pytest
from ase import Atoms
from foundation_stage_test_utils import _pipeline_capture_model
from symmetrix import AlchemicalConfig, ElementMixture, Symmetrix
from symmetrix import symmetrix as native
from symmetrix.policy import PolicyAdmissionError
from test_single_layer_foundation_pipeline import _executable_single_layer_model
from test_staged_les_d3 import _mace_les_model

FIELD_PROPERTIES = [
    "energy",
    "energies",
    "forces",
    "stress",
    "polarization",
    "polarizability",
    "becs",
]


def _init_kokkos():
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return native._kokkos_default_execution_space()


def _is_hip() -> bool:
    return _init_kokkos() in ("HIP", "Hip")


def _write_model(tmp_path_factory, name: str, model: dict):
    path = tmp_path_factory.mktemp(f"tile_v4_fa-{name}") / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    return path


def _release(calc):
    calc.close()
    calc.evaluator = None
    del calc
    gc.collect()


@pytest.fixture(scope="module")
def two_layer_field_model_path(tmp_path_factory):
    from test_batch_parity import _synthetic_macefield_v4_model

    return _write_model(
        tmp_path_factory,
        "two-layer-field-ho",
        _synthetic_macefield_v4_model(atomic_numbers=(1, 8)),
    )


@pytest.fixture(scope="module")
def two_layer_field_3sp_model_path(tmp_path_factory):
    from test_batch_parity import _synthetic_macefield_v4_model

    return _write_model(
        tmp_path_factory,
        "two-layer-field-hco",
        _synthetic_macefield_v4_model(atomic_numbers=(1, 6, 8)),
    )


@pytest.fixture(scope="module")
def two_layer_zbl_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory, "two-layer-zbl", _pipeline_capture_model(has_zbl=True)
    )


@pytest.fixture(scope="module")
def two_layer_no_zbl_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory, "two-layer-no-zbl", _pipeline_capture_model(has_zbl=False)
    )


@pytest.fixture(scope="module")
def two_layer_3sp_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory,
        "two-layer-3sp",
        _pipeline_capture_model(atomic_numbers=(1, 6, 8), has_zbl=True),
    )


@pytest.fixture(scope="module")
def single_layer_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory, "single-layer", _executable_single_layer_model()
    )


@pytest.fixture(scope="module")
def two_layer_les_model_path(tmp_path_factory):
    return _write_model(tmp_path_factory, "two-layer-les", _mace_les_model())


def _periodic_water_box(nx=2, ny=2, nz=2):
    water = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=float
    )
    spacing = 3.2
    positions = []
    symbols = []
    rng = np.random.default_rng(20261221)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                shift = np.array([ix * spacing, iy * spacing, iz * spacing])
                jitter = rng.uniform(-0.12, 0.12, size=(3, 3))
                for k, sym in enumerate(("O", "H", "H")):
                    positions.append(water[k] + shift + jitter[k])
                    symbols.append(sym)
    return Atoms(
        symbols=symbols,
        positions=positions,
        cell=[nx * spacing, ny * spacing, nz * spacing],
        pbc=True,
    )


def _skewed_small_periodic_cell():
    cell = np.array(
        [
            [2.6, 0.0, 0.0],
            [0.9, 2.5, 0.0],
            [0.5, 0.7, 2.4],
        ],
        dtype=float,
    )
    frac = np.array(
        [
            [0.10, 0.15, 0.20],
            [0.55, 0.40, 0.30],
            [0.25, 0.75, 0.65],
            [0.80, 0.20, 0.85],
            [0.45, 0.60, 0.15],
            [0.70, 0.85, 0.55],
        ],
        dtype=float,
    )
    return Atoms(
        symbols=["O", "H", "H", "O", "H", "H"],
        positions=frac @ cell,
        cell=cell,
        pbc=True,
    )


def _non_periodic_cluster(*, zero_cell: bool = False):
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.95, 0.10, 0.0],
            [-0.22, 0.91, 0.05],
            [2.40, 0.20, 0.15],
            [3.32, 0.30, -0.05],
            [2.18, 1.12, 0.10],
        ],
        dtype=float,
    )
    if zero_cell:
        return Atoms(
            symbols=["O", "H", "H", "O", "H", "H"], positions=positions, pbc=False
        )
    return Atoms(
        symbols=["O", "H", "H", "O", "H", "H"],
        positions=positions + 5.0,
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )


def _assert_efs_match(actual, ref, *, dtype: str, label: str):
    if dtype == "float64":
        rtol, atol = 1e-10, 1e-10
    else:
        rtol, atol = 2e-4, 2e-4
    np.testing.assert_allclose(
        actual["energy"],
        ref["energy"],
        rtol=rtol,
        atol=atol,
        err_msg=f"{label}: energy mismatch",
    )
    np.testing.assert_allclose(
        actual["energies"],
        ref["energies"],
        rtol=rtol,
        atol=atol,
        err_msg=f"{label}: energies mismatch",
    )
    np.testing.assert_allclose(
        actual["forces"],
        ref["forces"],
        rtol=rtol,
        atol=atol,
        err_msg=f"{label}: forces mismatch",
    )
    if "stress" in ref and "stress" in actual:
        np.testing.assert_allclose(
            actual["stress"],
            ref["stress"],
            rtol=rtol,
            atol=atol,
            err_msg=f"{label}: stress mismatch",
        )


def _assert_field_match(actual, ref, *, label: str):
    _assert_efs_match(actual, ref, dtype="float32", label=label)
    rtol, atol = 5e-4, 5e-4
    np.testing.assert_allclose(
        actual["node_energy"],
        ref["node_energy"],
        rtol=rtol,
        atol=atol,
        err_msg=f"{label}: node_energy mismatch",
    )
    if "polarization" in ref and "polarization" in actual:
        np.testing.assert_allclose(
            actual["polarization"],
            ref["polarization"],
            rtol=rtol,
            atol=atol,
            err_msg=f"{label}: polarization mismatch",
        )
    if "polarizability" in ref and "polarizability" in actual:
        np.testing.assert_allclose(
            actual["polarizability"],
            ref["polarizability"],
            rtol=1e-3,
            atol=1e-3,
            err_msg=f"{label}: polarizability mismatch",
        )
    if "becs" in ref and "becs" in actual:
        np.testing.assert_allclose(
            actual["becs"],
            ref["becs"],
            rtol=1e-3,
            atol=1e-3,
            err_msg=f"{label}: becs mismatch",
        )


def _eval_calc(calc, atoms, properties):
    calc.calculate(atoms, properties=list(properties))
    return {k: copy.deepcopy(v) for k, v in calc.results.items()}


# ---------------------------------------------------------------------------
# 1. MACEField tile-v4 parity, responses, geometries, caching, & O(B) memory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_policy", ["reuse-adjoints-v1", "full-retention-v1"])
@pytest.mark.parametrize("tile_atoms", [1, 5, 11, 24, 64])
def test_macefield_tile_v4_parity_tile_sizes(
    two_layer_field_model_path, state_policy, tile_atoms
):
    atoms = _periodic_water_box(2, 2, 2)
    field = np.array([0.04, -0.025, 0.03], dtype=np.float64)

    ref_calc = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        electric_field=field,
    )
    v4_calc = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={
            "tile_mode": "tile-v4",
            "tile_atoms": tile_atoms,
            "state_policy": state_policy,
        },
        electric_field=field,
    )
    try:
        ref = _eval_calc(ref_calc, atoms, FIELD_PROPERTIES)
        actual = _eval_calc(v4_calc, atoms, FIELD_PROPERTIES)
        _assert_field_match(
            actual, ref, label=f"macefield-{state_policy}-B{tile_atoms}"
        )

        # Also verify polarizability-only (skips full reverse on probes) and
        # becs-only requests independently.
        v4_pol_only = _eval_calc(
            v4_calc, atoms, ["energy", "forces", "polarization", "polarizability"]
        )
        np.testing.assert_allclose(
            v4_pol_only["polarizability"], ref["polarizability"], rtol=1e-3, atol=1e-3
        )
        v4_becs_only = _eval_calc(v4_calc, atoms, ["energy", "forces", "becs"])
        np.testing.assert_allclose(
            v4_becs_only["becs"], ref["becs"], rtol=1e-3, atol=1e-3
        )

        report = v4_calc.evaluator.tile_v4_report
        assert report["plan"] == "foundation-pipeline-v4-tiled"
        assert report["state_policy"] == state_policy
        assert int(report["system_atoms"]) == len(atoms)
    finally:
        _release(ref_calc)
        _release(v4_calc)


@pytest.mark.parametrize(
    "case_name,atoms_fn,field,props",
    [
        (
            "skewed-periodic",
            _skewed_small_periodic_cell,
            [0.03, 0.02, -0.04],
            FIELD_PROPERTIES,
        ),
        (
            "nonperiodic-box",
            lambda: _non_periodic_cluster(zero_cell=False),
            [-0.02, 0.05, 0.01],
            FIELD_PROPERTIES,
        ),
        (
            "nonperiodic-zero-cell",
            lambda: _non_periodic_cluster(zero_cell=True),
            [0.025, -0.03, 0.015],
            FIELD_PROPERTIES,
        ),
        (
            "periodic-zero-field",
            _skewed_small_periodic_cell,
            [0.0, 0.0, 0.0],
            FIELD_PROPERTIES,
        ),
    ],
)
def test_macefield_tile_v4_geometries_and_zero_field(
    two_layer_field_model_path, case_name, atoms_fn, field, props
):
    atoms = atoms_fn()
    ref_calc = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        electric_field=field,
    )
    v4_calc = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 3},
        electric_field=field,
    )
    try:
        ref = _eval_calc(ref_calc, atoms, props)
        actual = _eval_calc(v4_calc, atoms, props)
        _assert_field_match(actual, ref, label=f"macefield-{case_name}")
    finally:
        _release(ref_calc)
        _release(v4_calc)


@pytest.mark.parametrize("tile_atoms", [6, 64])
def test_macefield_tile_v4_field_mutation_and_cache(
    two_layer_field_model_path, tile_atoms
):
    atoms = _periodic_water_box(2, 2, 2)
    field1 = np.array([0.4, -0.25, 0.3], dtype=np.float64)
    field2 = np.array([-0.5, 0.6, -0.35], dtype=np.float64)

    ref_calc = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        electric_field=field1,
    )
    v4_calc = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": tile_atoms},
        electric_field=field1,
    )
    try:
        ref1 = _eval_calc(ref_calc, atoms, FIELD_PROPERTIES)
        act1 = _eval_calc(v4_calc, atoms, FIELD_PROPERTIES)
        _assert_field_match(act1, ref1, label=f"field-mut-1-B{tile_atoms}")

        # Change electric field with identical geometry (single-tile cache hit
        # when tile_atoms >= N).
        ref_calc.electric_field = field2
        v4_calc.electric_field = field2
        ref2 = _eval_calc(ref_calc, atoms, FIELD_PROPERTIES)
        act2 = _eval_calc(v4_calc, atoms, FIELD_PROPERTIES)
        _assert_field_match(act2, ref2, label=f"field-mut-2-B{tile_atoms}")
        np.testing.assert_allclose(v4_calc._macefield_electric_field, field2)
        assert not np.array_equal(act1["forces"], act2["forces"])
        assert act1["energy"] != act2["energy"]

        # Small coordinate displacement within Verlet skin -> single-tile cache hit.
        atoms_moved = atoms.copy()
        atoms_moved.positions += 0.01
        ref3 = _eval_calc(ref_calc, atoms_moved, FIELD_PROPERTIES)
        act3 = _eval_calc(v4_calc, atoms_moved, FIELD_PROPERTIES)
        _assert_field_match(act3, ref3, label=f"field-mut-3-B{tile_atoms}")
        if tile_atoms >= len(atoms):
            report = v4_calc.evaluator.tile_v4_report
            assert int(report["topology_cache_hits"]) >= 2
    finally:
        _release(ref_calc)
        _release(v4_calc)


def test_macefield_tile_v4_bounded_workspace_scaling(two_layer_field_model_path):
    # Both boxes exceed 2 * r_cut so each tile carries a full geometric halo;
    # growing N by 2.34x at fixed B=8 must keep workspace_peak_bytes flat O(B).
    medium = _periodic_water_box(4, 4, 4)  # 192 atoms
    large = _periodic_water_box(6, 5, 5)  # 450 atoms (2.34x larger)
    field = np.array([0.03, -0.02, 0.01], dtype=np.float64)

    calc_med = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
        electric_field=field,
    )
    calc_large = Symmetrix(
        str(two_layer_field_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
        electric_field=field,
    )
    try:
        _eval_calc(calc_med, medium, ["energy", "forces", "polarization"])
        rep_med = calc_med.evaluator.tile_v4_report
        ws_med = int(rep_med["workspace_peak_bytes"])
        _eval_calc(calc_large, large, ["energy", "forces", "polarization"])
        rep_large = calc_large.evaluator.tile_v4_report
        ws_large = int(rep_large["workspace_peak_bytes"])
        assert ws_med > 0
        assert int(rep_large["max_tile_owned"]) <= 8
        assert int(rep_large["max_tile_active_nodes"]) < len(large)
        assert ws_large < ws_med * 1.5, (
            f"MACEField tile-v4 workspace grew unexpectedly with N: "
            f"medium(192)={ws_med}, large(450)={ws_large}"
        )
    finally:
        _release(calc_med)
        _release(calc_large)


# ---------------------------------------------------------------------------
# 2. Alchemical tile-v4 lazy per-tile virtual expansion parity & O(B) memory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_zbl", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("tile_atoms", [1, 5, 24])
def test_alchemical_tile_v4_parity_zbl_and_no_zbl(
    two_layer_zbl_model_path,
    two_layer_no_zbl_model_path,
    with_zbl,
    dtype,
    tile_atoms,
):
    if dtype == "float64" and _is_hip():
        pytest.skip("HIP MH0 staged route is FP32-only")
    model_path = two_layer_zbl_model_path if with_zbl else two_layer_no_zbl_model_path
    atoms = _periodic_water_box(2, 2, 2)
    # Multi-slot config: atoms 0, 3, 9, 15 carry two competing slots (O vs H).
    groups = [
        [(0, 8), (3, 8), (9, 1), (15, 8)],
        [(0, 1), (3, 1), (9, 8), (15, 1)],
    ]
    weights = [0.35, 0.65]
    ref_cfg = AlchemicalConfig(groups=groups, weights=weights)
    v4_cfg = AlchemicalConfig(groups=groups, weights=weights)

    ref_calc = Symmetrix(
        str(model_path),
        dtype=dtype,
        execution_pipeline="staged",
        alchemical=ref_cfg,
    )
    v4_calc = Symmetrix(
        str(model_path),
        dtype=dtype,
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": tile_atoms},
        alchemical=v4_cfg,
    )
    try:
        props = ["energy", "energies", "forces", "stress"]
        ref = _eval_calc(ref_calc, atoms, props)
        actual = _eval_calc(v4_calc, atoms, props)
        _assert_efs_match(
            actual,
            ref,
            dtype=dtype,
            label=f"alch-zbl={with_zbl}-{dtype}-B{tile_atoms}",
        )
    finally:
        _release(ref_calc)
        _release(v4_calc)


@pytest.mark.parametrize(
    "case_name,atoms_fn,tile_atoms",
    [
        ("skewed-periodic", _skewed_small_periodic_cell, 2),
        ("nonperiodic-box", lambda: _non_periodic_cluster(zero_cell=False), 3),
        ("nonperiodic-zero-cell", lambda: _non_periodic_cluster(zero_cell=True), 2),
    ],
)
def test_alchemical_tile_v4_element_mixture_and_absent_candidate(
    two_layer_3sp_model_path, case_name, atoms_fn, tile_atoms
):
    # Physical atoms are only O and H; C (6) is an alchemical candidate species
    # absent from atoms.numbers, testing active-species preparation from
    # virtual_types.
    atoms = atoms_fn()
    ref_mix = ElementMixture("O", {"O": 0.4, "C": 0.6})
    v4_mix = ElementMixture("O", {"O": 0.4, "C": 0.6})

    ref_calc = Symmetrix(
        str(two_layer_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        alchemical=ref_mix,
    )
    v4_calc = Symmetrix(
        str(two_layer_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": tile_atoms},
        alchemical=v4_mix,
    )
    try:
        props = ["energy", "energies", "forces", "stress"]
        ref = _eval_calc(ref_calc, atoms, props)
        actual = _eval_calc(v4_calc, atoms, props)
        _assert_efs_match(actual, ref, dtype="float32", label=f"alch-mix-{case_name}")
    finally:
        _release(ref_calc)
        _release(v4_calc)


@pytest.mark.parametrize("tile_atoms", [5, 64])
def test_alchemical_tile_v4_set_weights_and_single_tile_cache(
    two_layer_3sp_model_path, tile_atoms
):
    atoms = _periodic_water_box(2, 2, 2)
    ref_mix = ElementMixture("O", {"O": 0.8, "C": 0.2})
    v4_mix = ElementMixture("O", {"O": 0.8, "C": 0.2})

    ref_calc = Symmetrix(
        str(two_layer_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        alchemical=ref_mix,
    )
    v4_calc = Symmetrix(
        str(two_layer_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": tile_atoms},
        alchemical=v4_mix,
    )
    props = ["energy", "energies", "forces", "stress"]
    try:
        ref1 = _eval_calc(ref_calc, atoms, props)
        act1 = _eval_calc(v4_calc, atoms, props)
        _assert_efs_match(act1, ref1, dtype="float32", label=f"mix-w1-B{tile_atoms}")

        # Small coordinate shift with unchanged weights -> cache hit on single-tile.
        atoms_moved = atoms.copy()
        atoms_moved.positions += 0.01
        ref_m = _eval_calc(ref_calc, atoms_moved, props)
        act_m = _eval_calc(v4_calc, atoms_moved, props)
        _assert_efs_match(
            act_m, ref_m, dtype="float32", label=f"mix-move-B{tile_atoms}"
        )
        if tile_atoms >= len(atoms):
            assert int(v4_calc.evaluator.tile_v4_report["topology_cache_hits"]) >= 1

        # Mutate weights -> must invalidate single-tile cache and match new weights.
        ref_mix.set_fractions({"O": 0.25, "C": 0.75})
        v4_mix.set_fractions({"O": 0.25, "C": 0.75})
        ref2 = _eval_calc(ref_calc, atoms_moved, props)
        act2 = _eval_calc(v4_calc, atoms_moved, props)
        _assert_efs_match(act2, ref2, dtype="float32", label=f"mix-w2-B{tile_atoms}")
        assert not np.isclose(act_m["energy"], act2["energy"], rtol=1e-4, atol=1e-4)
    finally:
        _release(ref_calc)
        _release(v4_calc)


def test_alchemical_tile_v4_bounded_workspace_scaling(two_layer_3sp_model_path):
    medium = _periodic_water_box(4, 4, 4)  # 192 atoms
    large = _periodic_water_box(6, 5, 5)  # 450 atoms (2.34x larger)

    calc_med = Symmetrix(
        str(two_layer_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
        alchemical=ElementMixture("O", {"O": 0.5, "C": 0.5}),
    )
    calc_large = Symmetrix(
        str(two_layer_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
        alchemical=ElementMixture("O", {"O": 0.5, "C": 0.5}),
    )
    props = ["energy", "energies", "forces", "stress"]
    try:
        _eval_calc(calc_med, medium, props)
        rep_med = calc_med.evaluator.tile_v4_report
        ws_med = int(rep_med["workspace_peak_bytes"])
        _eval_calc(calc_large, large, props)
        rep_large = calc_large.evaluator.tile_v4_report
        ws_large = int(rep_large["workspace_peak_bytes"])
        assert ws_med > 0
        assert int(rep_large["max_tile_active_nodes"]) < len(large)
        assert ws_large < ws_med * 1.5, (
            f"Alchemical tile-v4 workspace grew unexpectedly with N: "
            f"medium(192)={ws_med}, large(450)={ws_large}"
        )
    finally:
        _release(calc_med)
        _release(calc_large)


# ---------------------------------------------------------------------------
# 3. Composed MACEField + Alchemical in tile-v4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_atoms", [5, 64])
def test_macefield_alchemical_tile_v4_parity(
    two_layer_field_3sp_model_path, tile_atoms
):
    atoms = _periodic_water_box(2, 2, 2)
    field = np.array([0.035, -0.02, 0.025], dtype=np.float64)
    ref_mix = ElementMixture("O", {"O": 0.6, "C": 0.4})
    v4_mix = ElementMixture("O", {"O": 0.6, "C": 0.4})

    ref_calc = Symmetrix(
        str(two_layer_field_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        electric_field=field,
        alchemical=ref_mix,
    )
    v4_calc = Symmetrix(
        str(two_layer_field_3sp_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": tile_atoms},
        electric_field=field,
        alchemical=v4_mix,
    )
    try:
        ref1 = _eval_calc(ref_calc, atoms, FIELD_PROPERTIES)
        act1 = _eval_calc(v4_calc, atoms, FIELD_PROPERTIES)
        _assert_field_match(act1, ref1, label=f"field+alch-1-B{tile_atoms}")

        # Update both weights and electric field and re-verify.
        ref_mix.set_fractions({"O": 0.2, "C": 0.8})
        v4_mix.set_fractions({"O": 0.2, "C": 0.8})
        field2 = np.array([-0.02, 0.04, -0.01], dtype=np.float64)
        ref_calc.electric_field = field2
        v4_calc.electric_field = field2
        ref2 = _eval_calc(ref_calc, atoms, FIELD_PROPERTIES)
        act2 = _eval_calc(v4_calc, atoms, FIELD_PROPERTIES)
        _assert_field_match(act2, ref2, label=f"field+alch-2-B{tile_atoms}")
    finally:
        _release(ref_calc)
        _release(v4_calc)


# ---------------------------------------------------------------------------
# 4. Fail-closed checks
# ---------------------------------------------------------------------------


def test_tile_v4_field_alchemical_fail_closed(
    single_layer_model_path,
    two_layer_zbl_model_path,
    two_layer_les_model_path,
    two_layer_field_model_path,
):
    cfg = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.5, 0.5])

    # 1-layer standard MACE refuses alchemical under tile-v4.
    with pytest.raises((ValueError, PolicyAdmissionError)):
        Symmetrix(
            str(single_layer_model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4"},
            alchemical=cfg,
        )

    # MACELES refuses alchemical under tile-v4.
    with pytest.raises((ValueError, PolicyAdmissionError)):
        Symmetrix(
            str(two_layer_les_model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4"},
            alchemical=cfg,
        )

    # MACEField refuses FP64 under tile-v4.
    with pytest.raises((ValueError, PolicyAdmissionError)):
        Symmetrix(
            str(two_layer_field_model_path),
            dtype="float64",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4"},
        )

    # MACEField refuses execution_deterministic=True under tile-v4.
    with pytest.raises(ValueError, match="deterministic"):
        Symmetrix(
            str(two_layer_field_model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "deterministic": True},
        )

    # Field inputs passed to a field-free model fail closed natively.
    calc = Symmetrix(
        str(two_layer_zbl_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4"},
    )
    try:
        atoms = _periodic_water_box(1, 1, 1)
        pos, ntypes, cell, pbc, vol = calc._tile_v4_inputs(atoms, ["energy"])
        with pytest.raises(ValueError, match="MACEField"):
            native.compute_tile_v4_foundation_pipeline_evaluation(
                calc.evaluator,
                pos,
                ntypes,
                cell,
                pbc,
                4,
                vol,
                0,
                electric_field=np.zeros(3, dtype=np.float64),
            )
    finally:
        _release(calc)

    # Observers and parameter gradients remain fail-closed for MACEField & Alchemical.
    for model_path, extra in (
        (two_layer_field_model_path, {"electric_field": [0.01, 0.0, 0.0]}),
        (two_layer_zbl_model_path, {"alchemical": cfg}),
    ):
        calc = Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4"},
            **extra,
        )
        try:
            atoms = _periodic_water_box(1, 1, 1)
            calc.evaluator._set_factorized_observer(True)
            with pytest.raises((ValueError, PolicyAdmissionError), match="observer"):
                calc.calculate(atoms, properties=["energy"])
            calc.evaluator._set_factorized_observer(False)
            calc.evaluator.set_execution_parameter_gradients(True)
            with pytest.raises(
                (ValueError, PolicyAdmissionError), match="parameter gradients"
            ):
                calc.calculate(atoms, properties=["energy"])
        finally:
            _release(calc)
