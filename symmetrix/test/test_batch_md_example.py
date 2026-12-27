"""Exercise the downloadable batched MD driver and documented MD/relaxation patterns."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms, units
from ase.io import read, write

EXAMPLE = Path(__file__).resolve().parents[2] / "docs/user/examples/batch_md.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("batch_md_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _harmonic_result(atoms, include_stress=False):
    x = atoms.positions - np.array([1.0, 1.0, 1.0])
    result = {
        "energy": float(0.5 * np.sum(x**2)),
        "forces": -x,
    }
    if include_stress:
        result["stress"] = np.zeros(6, dtype=np.float64)
    return result


@pytest.fixture(scope="module")
def staged_mh0_model(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    path = tmp_path_factory.mktemp("batch-md-mh0") / "model.json"
    path.write_text(json.dumps(_pipeline_capture_model(atomic_numbers=(13, 7))))
    return path


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt"])
def test_atombatch_md_example_preserves_order_and_properties(tmp_path, ensemble):
    pytest.importorskip("atombatch")
    example = _load_example()
    from symmetrix.batch import SOURCE_KEY

    calls = []

    def evaluate(frames, properties=("energy", "forces")):
        calls.append((len(frames), tuple(properties)))
        want_stress = "stress" in properties
        return [_harmonic_result(a, include_stress=want_stress) for a in frames]

    cells = [
        Atoms(
            "H2",
            positions=[[0.8, 1.0, 1.0], [1.2, 1.0, 1.0]],
            cell=[6.0, 6.0, 6.0],
            pbc=True,
        ),
        Atoms(
            "H3",
            positions=[[0.9, 1.0, 1.0], [1.1, 1.0, 1.0], [1.0, 1.2, 1.0]],
            cell=[7.0, 7.0, 7.0],
            pbc=True,
        ),
    ]
    frames = example.run_atombatch_md(
        cells,
        evaluate,
        ensemble=ensemble,
        steps=3,
        timestep_fs=0.5,
        temperature_K=100.0,
    )
    assert len(frames) == 2
    assert any(count == 2 for count, _ in calls)
    if ensemble == "npt":
        assert all("stress" in props for _, props in calls)

    path = tmp_path / f"atombatch_{ensemble}.extxyz"
    write(path, frames, format="extxyz")
    reloaded = read(path, index=":")
    assert [a.info["input_index"] for a in reloaded] == [0, 1]
    assert [a.info["steps"] for a in reloaded] == [3, 3]
    for atoms in reloaded:
        assert SOURCE_KEY not in atoms.info
        assert np.isfinite(atoms.get_potential_energy())
        assert np.isfinite(atoms.get_forces()).all()
        if ensemble == "npt":
            assert np.isfinite(atoms.get_stress()).all()


@pytest.mark.parametrize("bridge", ["native", "host"])
@pytest.mark.parametrize("ensemble", ["nve", "nvt"])
def test_torchsim_md_example_with_synthetic_mh0_model(
    tmp_path, staged_mh0_model, bridge, ensemble
):
    pytest.importorskip("torch_sim")
    from symmetrix import Symmetrix

    example = _load_example()
    cells = [
        Atoms(
            "AlN",
            positions=[[0.2, 0.3, 0.4], [1.7, 0.6, 1.0]],
            cell=[4.5, 4.5, 4.5],
            pbc=True,
        ),
        Atoms(
            "AlNAl",
            positions=[[0.1, 0.2, 0.3], [1.5, 0.5, 0.7], [2.0, 2.1, 1.8]],
            cell=[[5.0, 0.0, 0.0], [0.3, 5.0, 0.0], [0.4, 0.0, 5.0]],
            pbc=True,
        ),
    ]
    calc = Symmetrix(
        str(staged_mh0_model),
        dtype="float32",
        execution_pipeline="staged",
        streamed_edges="direct",
        neighbor_skin=0.5,
        joined_neighbor_skin=0.5,
    )
    frames = example.run_torchsim_md(
        calc,
        cells,
        ensemble=ensemble,
        steps=3,
        timestep_fs=0.5,
        temperature_K=100.0,
        bridge=bridge,
    )
    assert len(frames) == 2
    path = tmp_path / f"torchsim_{bridge}_{ensemble}.extxyz"
    write(path, frames, format="extxyz")
    reloaded = read(path, index=":")
    assert [a.info["input_index"] for a in reloaded] == [0, 1]
    assert [a.info["steps"] for a in reloaded] == [3, 3]
    assert [len(a) for a in reloaded] == [2, 3]
    for atoms in reloaded:
        assert np.isfinite(atoms.get_potential_energy())
        assert np.isfinite(atoms.get_forces()).all()
        assert atoms.info["temperature_K"] >= 0.0


def test_documented_ase_md_and_atombatch_cell_relaxation(staged_mh0_model):
    atombatch = pytest.importorskip("atombatch")
    from ase.filters import FrechetCellFilter
    from ase.md.bussi import Bussi
    from ase.md.langevin import Langevin
    from ase.md.nose_hoover_chain import IsotropicMTKNPT
    from ase.md.velocitydistribution import Stationary, thermalize_momenta
    from ase.md.verlet import VelocityVerlet
    from symmetrix import JoinedBatchEvaluator, Symmetrix

    base = Atoms(
        "AlNAl",
        positions=[[0.1, 0.2, 0.3], [1.5, 0.5, 0.7], [2.0, 2.1, 1.8]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )

    # Exercise documented ASE MD integrators (NVE, Langevin, Bussi, MTK NPT) and tile-v4.
    for tile_mode in ("untiled", "tile-v4"):
        atoms = base.copy()
        staged_opts = (
            {"tile_mode": "tile-v4", "tile_atoms": 2} if tile_mode == "tile-v4" else {}
        )
        calc = Symmetrix(
            str(staged_mh0_model),
            dtype="float32",
            execution_pipeline="staged",
            neighbor_skin=0.5,
            execution_staged=staged_opts,
        )
        atoms.calc = calc
        rng = np.random.default_rng(7)
        thermalize_momenta(atoms, temperature_K=100.0, rng=rng)
        Stationary(atoms)
        VelocityVerlet(atoms, timestep=0.5 * units.fs, logfile=None).run(2)
        Langevin(
            atoms,
            timestep=0.5 * units.fs,
            temperature_K=100.0,
            friction=0.01 / units.fs,
            fixcm=False,
            rng=rng,
            logfile=None,
        ).run(2)
        Bussi(
            atoms,
            timestep=0.5 * units.fs,
            temperature_K=100.0,
            taut=100.0 * units.fs,
            rng=rng,
            logfile=None,
        ).run(2)
        IsotropicMTKNPT(
            atoms,
            timestep=0.5 * units.fs,
            temperature_K=100.0,
            pressure_au=0.0 * units.GPa,
            tdamp=100.0 * units.fs,
            pdamp=1000.0 * units.fs,
            logfile=None,
        ).run(2)
        assert np.isfinite(atoms.get_potential_energy())
        assert np.isfinite(atoms.get_forces()).all()
        assert np.isfinite(atoms.get_stress()).all()
        calc.close()

    # Exercise documented AtomBatch variable-cell relaxation with FrechetCellFilter.
    calc = Symmetrix(
        str(staged_mh0_model),
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=0.5,
        joined_neighbor_skin=0.5,
    )
    joined = JoinedBatchEvaluator(calc)

    def evaluate(frames, properties=("energy", "forces", "stress")):
        if len(frames) == 1:
            calc.calculate(frames[0], list(properties))
            return [calc.results]
        return joined.evaluate(frames, properties)

    cells = [base.copy(), base.repeat((1, 1, 2))]
    scheduler = atombatch.Scheduler(max_active=2)
    scheduler.add_model("symmetrix", atombatch.FunctionBackend(evaluate))
    for i, atoms in enumerate(cells):
        scheduler.submit(
            atombatch.relax(
                atoms,
                fmax=0.05,
                steps=2,
                cell_filter=FrechetCellFilter,
                filter_kwargs={"scalar_pressure": 0.0 * units.GPa},
            ),
            "symmetrix",
            name=str(i),
        )
    finished = list(scheduler.run())
    assert len(finished) == 2
    assert all(task.ok for task in finished)
    assert all(np.isfinite(task.value["stress"]).all() for task in finished)
    calc.close()


def test_batch_md_example_handles_single_cell_zero_steps_and_validation(
    staged_mh0_model,
):
    pytest.importorskip("atombatch")
    pytest.importorskip("torch_sim")
    from symmetrix import Symmetrix

    example = _load_example()
    single = [
        Atoms(
            "AlN",
            positions=[[0.2, 0.3, 0.4], [1.7, 0.6, 1.0]],
            cell=[4.5, 4.5, 4.5],
            pbc=True,
        )
    ]

    def evaluate(frames, properties=("energy", "forces")):
        want_stress = "stress" in properties
        return [_harmonic_result(a, include_stress=want_stress) for a in frames]

    # Single cell and steps=0 via AtomBatch.
    ab_frames = example.run_atombatch_md(
        single, evaluate, ensemble="npt", steps=0, timestep_fs=0.5, temperature_K=100.0
    )
    assert len(ab_frames) == 1
    assert ab_frames[0].info["input_index"] == 0
    assert ab_frames[0].info["steps"] == 0
    assert np.isfinite(ab_frames[0].get_stress()).all()

    # Single cell and steps=0 via TorchSim.
    calc = Symmetrix(
        str(staged_mh0_model),
        dtype="float32",
        execution_pipeline="staged",
        streamed_edges="direct",
        neighbor_skin=0.5,
        joined_neighbor_skin=0.5,
    )
    ts_frames = example.run_torchsim_md(
        calc, single, ensemble="nve", steps=0, timestep_fs=0.5, temperature_K=100.0
    )
    assert len(ts_frames) == 1
    assert ts_frames[0].info["input_index"] == 0
    assert ts_frames[0].info["steps"] == 0
    assert np.isfinite(ts_frames[0].get_potential_energy())
    assert np.isfinite(ts_frames[0].get_forces()).all()

    # Input validation and nonfinite stress checks.
    with pytest.raises(ValueError, match="at least one structure"):
        example.run_atombatch_md([], evaluate)
    with pytest.raises(ValueError, match="fixed-cell"):
        example.run_torchsim_md(calc, single, ensemble="npt")
    with pytest.raises(ValueError, match="nonnegative"):
        example.run_atombatch_md(single, evaluate, steps=-1)
    with pytest.raises(ValueError, match="timestep_fs"):
        example.run_atombatch_md(single, evaluate, timestep_fs=0.0)
    with pytest.raises(ValueError, match="Nonfinite stress"):
        example._snapshot(
            single[0],
            0.0,
            np.zeros((2, 3)),
            0,
            0,
            stress=np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0]),
        )
