"""TorchSim consumes the existing batch routes without changing model physics."""

import numpy as np
import pytest
from symmetrix import Symmetrix
from symmetrix.batch import _admit_route
from test_batch_parity import (
    _ADMITTED_MATRIX,
    _field_structures,
    _mh1_structures,
    _polar_structures,
    _water_structures,
    mh1_model_path,  # noqa: F401
    polar_batch_model_path,  # noqa: F401
    staged_mace_model_path,  # noqa: F401
    staged_macefield_model_path,  # noqa: F401
    staged_maceles_model_path,  # noqa: F401
)
from test_mace_alchemical import (
    _staged_config,
    _staged_water,
    alchemical_staged_model_path,  # noqa: F401
    staged_capture_path,  # noqa: F401
)
from test_torchsim_relax import (
    _ase_model,
    _assert_matches,
    _real_cells,
    _serial_fire,
    torchsim,  # noqa: F401
)

# The same route/precision arms exercised by the batch parity matrix, plus
# its field, LES and Polar extensions and the two native alchemical inputs.
_CASES = (
    *_ADMITTED_MATRIX,
    *(
        (family, pipeline, dtype)
        for family in ("MACEField", "MACELES")
        for pipeline, dtype in (
            ("staged", "float32"),
            ("whole-module", "float32"),
            ("whole-module", "float64"),
        )
    ),
    *(
        (family, pipeline, dtype)
        for family in ("MACE_Polar", "MACE_Polar_PME", "ElementMixture")
        for pipeline in ("staged", "whole-module")
        for dtype in ("float32", "float64")
    ),
    ("AlchemicalConfig", "staged", "float32"),
    ("AlchemicalConfig", "whole-module", "float32"),
    ("MACE-open", "staged", "float32"),
)


def _case(request, family):
    if family in ("MACE", "MACE-open"):
        path = request.getfixturevalue("staged_mace_model_path")
        cells = _real_cells()[1:]
        if family == "MACE-open":
            cells[0].pbc = False
            cells[1].pbc = [True, False, True]
        return path, cells, {}
    if family == "MACE_Nonlinear":
        return request.getfixturevalue("mh1_model_path"), _mh1_structures()[:2], {}
    if family == "MACEField":
        return (
            request.getfixturevalue("staged_macefield_model_path"),
            _field_structures(),
            {"electric_field": [0.05, -0.03, 0.08]},
        )
    if family == "MACELES":
        a, b = _water_structures()
        molecule = a[:3]
        molecule.pbc = False
        return request.getfixturevalue("staged_maceles_model_path"), [molecule, b], {}
    if family in ("MACE_Polar", "MACE_Polar_PME"):
        path = request.getfixturevalue("polar_batch_model_path")
        cells = _polar_structures()
        # The random synthetic polar recursion is ill-conditioned at the
        # original short distances after a FIRE step. Use stretched geometries
        # with moderate nonzero forces to exercise moving, refilled systems.
        cells[0].positions *= 2.0
        cells[1].positions *= 1.2
        cells[0].info["electric_field"] = [0.02, -0.01, 0.03]
        cells[1].info["total_charge"] = 1.0
        cells[1].info["total_spin"] = 1.0
        if family == "MACE_Polar_PME":
            from symmetrix import load_backend

            native = load_backend()
            if native._kokkos_default_execution_space() not in ("OpenMP", "Cuda"):
                pytest.skip("Polar PME requires OpenMP or CUDA")
            if not native._particle_mesh_capability()["available"]:
                pytest.skip("requires a particle-mesh FFT provider")
            cells[1].positions *= 1.6 / 1.2
            cell = np.array([[12, 0, 0], [0.5, 12.5, 0], [0.2, 0.4, 13]])
            cells[0].set_cell(cell)
            cells[1].set_cell(cell * 1.05)
            return (
                path,
                cells,
                {
                    "polar_electrostatics": "pme",
                    "polar_pme_mesh": (24, 26, 28),
                    "polar_pme_order": 6,
                },
            )
        return path, cells, {"polar_electrostatics": "direct_reciprocal"}
    path = request.getfixturevalue("alchemical_staged_model_path")
    a, b = _staged_water(), _staged_water()
    b.positions[1, 0] += 0.1
    if family == "ElementMixture":
        b.pbc = False
        b.set_cell([10, 11, 14])
        b += b[:1]
        b.positions[-1] = [0, 0, 5.0]
        return path, [a, b], {"alchemical": {"O": {"O": 0.35, "H": 0.65}}}
    assert family == "AlchemicalConfig"
    return path, [a, b], {"alchemical": _staged_config()}


@pytest.mark.parametrize("family,pipeline,dtype", _CASES)
def test_configured_calculator_in_flight_matches_independent(
    request, torchsim, family, pipeline, dtype, monkeypatch
):
    from symmetrix.torchsim import TorchSimModel, relax

    torch, device = torchsim
    path, samples, options = _case(request, family)

    def make_calculator(skin):
        kwargs = dict(options)
        if family == "AlchemicalConfig":
            kwargs["alchemical"] = _staged_config()
        return Symmetrix(
            str(path),
            dtype=dtype,
            streamed_edges="direct",
            execution_pipeline=pipeline,
            neighbor_skin=skin,
            joined_neighbor_skin=skin,
            **kwargs,
        )

    calc, reference_calc = make_calculator(0.5), make_calculator(0.0)
    _admit_route(calc)
    # Acquire a calculator with an already prepared single-structure graph.
    calc.calculate(samples[0].copy(), ["energy", "forces"])
    peaks = []
    for atoms in samples:
        reference_calc.calculate(atoms.copy(), ["energy", "forces"])
        peaks.append(
            float(np.linalg.norm(reference_calc.results["forces"], axis=1).max())
        )
    low, high = np.argsort(peaks)
    assert 0 <= peaks[low] < peaks[high]
    fmax = (peaks[low] + peaks[high]) / 2
    easy, hard = samples[low], samples[high]
    # Early completion, refill (including a second zero-step system), joined
    # surviving trajectories, and a final singleton with its own step limit.
    cells = [a.copy() for a in (easy, hard, easy, hard, hard)]
    for i, atoms in enumerate(cells):
        atoms.info["label"] = f"{family}-{i}"
        atoms.set_tags(np.arange(len(atoms)))
    originals = [a.copy() for a in cells]
    expect_native = family == "MACE" and pipeline == "staged" and dtype == "float32"
    if not expect_native:
        with pytest.raises(ValueError, match="native simulation"):
            TorchSimModel(calc, cells, bridge="native", device=device)
    with TorchSimModel(calc, cells, bridge="auto", device=device) as model:
        assert model.bridge == ("native" if expect_native else "host")
        if expect_native:
            assert model._simulation._calculator is calc
        else:
            assert model._joined.calculator is calc
            joined_calls = []
            evaluate = model._joined.evaluate

            def track_joined(frames, properties):
                joined_calls.append(tuple(a.info["label"] for a in frames))
                rows = evaluate(frames, properties)
                if family == "MACE_Polar_PME":
                    assert calc.evaluator.polar_pme_batch_groups == [len(frames)]
                return rows

            monkeypatch.setattr(model._joined, "evaluate", track_joined)
        forward = model.forward
        calls = []

        def track(state, **kwargs):
            calls.append(tuple(state.system_extras["trajectory"].tolist()))
            return forward(state, **kwargs)

        monkeypatch.setattr(model, "forward", track)
        output = relax(model, cells, fmax=fmax, steps=1, max_active=2)
        if not expect_native:
            assert joined_calls == [
                (f"{family}-0", f"{family}-1"),
                (f"{family}-1", f"{family}-3"),
            ]
    assert calls[0] == (0, 1)
    assert (2,) in calls and (3,) in calls
    assert (1, 3) in calls and calls[-1] == (4,)
    serial = _ase_model(reference_calc, torchsim, originals, dtype=torch.float64)
    reference = [
        _serial_fire(serial, atoms, i, fmax, 1) for i, atoms in enumerate(cells)
    ]
    scale = (
        1024 * np.finfo(np.float32).eps
        if family in ("MACE_Polar", "MACE_Polar_PME") and dtype == "float32"
        else 0.0
    )
    atol = 5e-5 if dtype == "float32" else 3e-10
    _assert_matches(output, originals, reference, atol, result_scale=scale)
    # Releasing the adapter returns the configured calculator to its usual
    # single-structure entry point, with no stale batch graph or cursor.
    calc.calculate(originals[0].copy(), ["energy", "forces"])
    for key in ("energy", "forces"):
        expected = reference[0][key]
        np.testing.assert_allclose(
            calc.results[key],
            expected,
            rtol=0,
            atol=max(atol, scale * np.max(np.abs(expected))),
        )
    assert [a.info["steps"] for a in output] == [0, 1, 0, 1, 1]
    for a, original, result in zip(cells, originals, output, strict=True):
        np.testing.assert_array_equal(a.positions, original.positions)
        assert a.info == original.info
        for key in original.info:
            np.testing.assert_equal(result.info[key], original.info[key])
