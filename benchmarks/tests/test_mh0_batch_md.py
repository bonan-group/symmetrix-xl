"""Check the example driver against independent ASE dynamics."""

from pathlib import Path

import numpy as np
import pytest
from ase.calculators.lj import LennardJones
from ase.md.verlet import VelocityVerlet


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import mh0_batch_md

    return mh0_batch_md


class Independent:
    def evaluate(self, cells, properties):
        results = []
        for cell in cells:
            calc = LennardJones()
            calc.calculate(cell, list(properties))
            results.append(calc.results)
        return results


def test_nve_matches_independent_verlet(driver):
    cells = driver.workload(1, 3, True)
    refs = [c.copy() for c in cells]
    for ref in refs:
        ref.calc = LennardJones()
    dynamics = [VelocityVerlet(ref, driver.DT) for ref in refs]
    for results in driver.joined_nve(Independent(), cells, 3):
        for c, d, r in zip(cells, dynamics, results, strict=True):
            d.run(1)
            np.testing.assert_allclose(
                c.positions, d.atoms.positions, atol=1e-13, rtol=0
            )
            np.testing.assert_allclose(
                c.get_momenta(), d.atoms.get_momenta(), atol=1e-13, rtol=0
            )
            np.testing.assert_allclose(r["forces"], d.atoms.get_forces())
            np.testing.assert_allclose(r["stress"], d.atoms.get_stress())
            assert r["energy"] == pytest.approx(d.atoms.get_potential_energy())


def test_reject_aliases_and_source_changes(driver):
    from symmetrix.batch import SOURCE_KEY

    cells = driver.workload(1, 2, False)
    with pytest.raises(ValueError, match="distinct cells"):
        next(driver.joined_nve(Independent(), cells[:1] * 2, 1))
    walk = driver.joined_nve(Independent(), cells, 2)
    next(walk)
    with pytest.raises(ValueError, match="distinct Source"):
        next(driver.joined_nve(Independent(), [cells[0], cells[0].copy()], 1))
    del cells[0].info[SOURCE_KEY]
    with pytest.raises(ValueError, match="identity"):
        next(walk)


def test_optional_bridge_packing_and_stress(driver):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from mh0_torchsim import JoinedModel
    from torch_sim.io import atoms_to_state

    cells = driver.workload(1, 3, True)
    model = JoinedModel(Independent(), cells, torch.device("cpu"))
    state = atoms_to_state(cells, device=model.device, dtype=model.dtype)
    state.system_extras["trajectory"] = torch.arange(len(cells))
    outputs = model(state)
    assert outputs["energy"].shape == (3,)
    assert outputs["forces"].shape == (30, 3)
    for atoms, stress in zip(cells, outputs["stress"], strict=True):
        atoms.calc = LennardJones()
        np.testing.assert_allclose(stress.numpy(), atoms.get_stress(voigt=False))
    state.system_extras["trajectory"] = torch.arange(len(cells)).flip(0)
    with pytest.raises(ValueError, match="repacking"):
        model(state)


def test_fixed_group_readmits_structure_changes(driver, monkeypatch):
    from types import SimpleNamespace

    from symmetrix import batch as batch_module
    from symmetrix.batch import SOURCE_KEY, Source

    monkeypatch.setattr(batch_module, "_admit_route", lambda calc: "staged")

    class CountingBatch(Independent):
        calculator = SimpleNamespace(alchemical=None)
        native_atoms = None
        admissions = 0

        def evaluate(self, cells, properties):
            self.admissions += 1
            return super().evaluate(cells, properties)

        def evaluate_joined(self, cells, properties, arm):
            assert arm == "staged"
            return super().evaluate(cells, properties)

    batch = CountingBatch()
    cells = driver.workload(1, 2, True)
    for c in cells:
        c.info[SOURCE_KEY] = Source()
    evaluate = driver._fixed_evaluation(batch)
    evaluate(cells)
    cells[0].positions[0, 0] += 0.01
    evaluate(cells)
    assert batch.admissions == 1
    cells.reverse()
    evaluate(cells)
    cells[1].pbc[0] = False
    evaluate(cells)
    cells[0].cell[1, 0] += 0.1
    evaluate(cells)
    cells[0].numbers[1] = 8
    evaluate(cells)
    cells[0].info[SOURCE_KEY] = Source()
    evaluate(cells)
    cells[0].info["total_charge"] = 1.0
    evaluate(cells)
    assert batch.admissions == 7


@pytest.mark.parametrize(
    ("route", "alchemical", "native_atoms"),
    [
        ("staged-field", None, None),
        ("mh1", None, None),
        ("whole-module", None, None),
        ("staged", object(), None),
        ("staged", None, 100),
    ],
)
def test_fixed_group_rejects_other_routes(
    driver, monkeypatch, route, alchemical, native_atoms
):
    from types import SimpleNamespace

    from symmetrix import batch as batch_module

    monkeypatch.setattr(batch_module, "_admit_route", lambda calc: route)
    batch = SimpleNamespace(
        calculator=SimpleNamespace(alchemical=alchemical), native_atoms=native_atoms
    )
    with pytest.raises(ValueError, match="fixed groups require staged MH0"):
        driver._fixed_evaluation(batch)


def test_joined_cache_reuse_counts_fixed_cell_shortcut(driver):
    assert driver.joined_cache_reuses(12, 3, 2) == 9
    assert driver.joined_cache_reuses(12, 3, 9) == 9
    with pytest.raises(AssertionError):
        driver.joined_cache_reuses(12, 3, 10)
    with pytest.raises(AssertionError):
        driver.joined_cache_reuses(12, 13, 0)
