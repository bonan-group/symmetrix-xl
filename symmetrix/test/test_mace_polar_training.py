"""Weight gradients of MACE-POLAR-1 energies for native training.

The gradients are compared with central finite differences of the energy, in
which single weights of the model JSON are perturbed and the model is loaded
again, so the check does not depend on the reverse code it tests.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from ase import Atoms
from symmetrix.calculator import Symmetrix
from test_mace_polar_frontend import (  # noqa: F401 (pytest fixtures)
    polar_jit_cache,
    polar_model_path,
    polar_models,
)


def _structures():
    rng = np.random.default_rng(7)
    cluster = Atoms(
        "SiHSiH",
        positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.6, 0], [0.2, 0.1, 1.5]],
        pbc=False,
    )
    cluster.positions += rng.normal(0.0, 0.05, (4, 3))
    cluster.center(vacuum=5.0)
    crystal = Atoms(
        "SiH",
        scaled_positions=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        cell=np.diag([3.4, 3.6, 3.8]),
        pbc=True,
    ).repeat((1, 1, 2))
    crystal.rattle(0.05, seed=3)
    return {"isolated": cluster, "periodic": crystal}


def _energy(model, atoms):
    atoms = atoms.copy()
    atoms.calc = Symmetrix(model, dtype="float64")
    return atoms.get_potential_energy()


def _mlp_parameters(model):
    """(layer index, field) of every parameter block in packed order."""

    blocks = []
    for index, layer in enumerate(
        model["polar"]["local_electron_energy"]["mlp"]["layers"]
    ):
        if layer["type"] in ("linear", "layer_norm"):
            blocks += [(index, "weight"), (index, "bias")]
    return blocks


@pytest.mark.parametrize("name", ("isolated", "periodic"))
def test_local_electron_mlp_gradients_match_finite_differences(
    polar_model_path, tmp_path, name
):
    atoms = _structures()[name]
    calculator = Symmetrix(str(polar_model_path), dtype="float64")
    calculator.evaluator.retain_local_electron_inputs = True
    probe = atoms.copy()
    probe.calc = calculator
    probe.get_potential_energy()
    gradients = np.asarray(calculator.evaluator._local_electron_mlp_energy_gradients())

    model = json.loads(polar_model_path.read_text())
    layers = model["polar"]["local_electron_energy"]["mlp"]["layers"]
    offset = 0
    checked = 0
    rng = np.random.default_rng(11)
    step = 1e-4
    for index, field in _mlp_parameters(model):
        count = len(layers[index][field]["values"])
        for element in rng.choice(count, size=min(2, count), replace=False):
            energies = []
            for sign in (1.0, -1.0):
                perturbed = copy.deepcopy(model)
                values = perturbed["polar"]["local_electron_energy"]["mlp"]["layers"][
                    index
                ][field]["values"]
                values[element] += sign * step
                path = tmp_path / f"perturbed-{index}-{field}-{element}-{sign}.json"
                path.write_text(json.dumps(perturbed))
                energies.append(_energy(str(path), atoms))
            expected = (energies[0] - energies[1]) / (2.0 * step)
            assert gradients[offset + element] == pytest.approx(
                expected, rel=1e-5, abs=1e-8
            ), (index, field, int(element))
            checked += 1
        offset += count
    assert offset == len(gradients)
    assert checked >= 8


@pytest.mark.extended
def test_gradients_cover_every_node_chunk(polar_model_path, tmp_path):
    # The Polar chain evaluates at most 2048 nodes per chunk; the gradient
    # must cover all chunks, not the last one only.
    atoms = _structures()["periodic"].repeat((8, 8, 17))
    assert len(atoms) > 2048
    calculator = Symmetrix(str(polar_model_path), dtype="float64")
    calculator.evaluator.retain_local_electron_inputs = True
    calculator.calculate(atoms.copy(), ["energy"])
    gradients = np.asarray(calculator.evaluator._local_electron_mlp_energy_gradients())

    model = json.loads(polar_model_path.read_text())
    index, field = _mlp_parameters(model)[-2]
    offset = sum(
        len(model["polar"]["local_electron_energy"]["mlp"]["layers"][i][f]["values"])
        for i, f in _mlp_parameters(model)[:-2]
    )
    step = 1e-4
    energies = []
    for sign in (1.0, -1.0):
        perturbed = copy.deepcopy(model)
        layer = perturbed["polar"]["local_electron_energy"]["mlp"]["layers"][index]
        layer[field]["values"][0] += sign * step
        path = tmp_path / f"perturbed-{sign}.json"
        path.write_text(json.dumps(perturbed))
        energies.append(_energy(str(path), atoms))
    expected = (energies[0] - energies[1]) / (2.0 * step)
    assert gradients[offset] == pytest.approx(expected, rel=1e-5, abs=1e-8)


def _labelled(model_path, seed):
    """Structures labelled by the model itself, shifted so the loss is nonzero."""

    rng = np.random.default_rng(seed)
    structures = []
    base = _structures()
    for name in ("isolated", "periodic", "isolated", "periodic"):
        atoms = base[name].copy()
        atoms.rattle(0.03, seed=int(rng.integers(1 << 30)))
        probe = atoms.copy()
        probe.calc = Symmetrix(str(model_path), dtype="float64")
        atoms.info["REF_energy"] = probe.get_potential_energy() + rng.normal(0, 0.2)
        atoms.arrays["REF_forces"] = probe.get_forces() + rng.normal(
            0, 0.1, (len(atoms), 3)
        )
        structures.append(atoms)
    return structures


def test_set_parameters_matches_a_model_with_those_weights(polar_model_path, tmp_path):
    from symmetrix.mace_polar_training import MacePolarTrainer

    trainer = MacePolarTrainer(polar_model_path)
    rng = np.random.default_rng(5)
    trainer.set_parameters(
        trainer.parameters * (1 + 0.05 * rng.standard_normal(trainer.parameters.size))
    )
    path = tmp_path / "trained.json"
    trainer.save_model(path)
    atoms = _structures()["periodic"]
    probe = atoms.copy()
    probe.calc = trainer.calculator
    assert probe.get_potential_energy() == pytest.approx(
        _energy(str(path), atoms), abs=1e-10
    )


def test_batch_node_seeds_select_each_structure(polar_model_path):
    calculator = Symmetrix(str(polar_model_path), dtype="float64")
    evaluator = calculator.evaluator
    evaluator.retain_local_electron_inputs = True
    structures = _labelled(polar_model_path, 1)
    singles = []
    for atoms in structures:
        calculator.calculate(atoms.copy(), ["energy"])
        singles.append(np.asarray(evaluator._local_electron_mlp_energy_gradients()))
    calculator.evaluate_batch(structures, ["energy"])
    offset = 0
    for atoms, single in zip(structures, singles):
        seed = np.zeros(sum(len(a) for a in structures))
        seed[offset : offset + len(atoms)] = 1.0
        offset += len(atoms)
        np.testing.assert_allclose(
            evaluator._local_electron_mlp_energy_gradients(seed),
            single,
            rtol=1e-9,
            atol=1e-11,
        )
    np.testing.assert_allclose(
        evaluator._local_electron_mlp_energy_gradients(),
        np.sum(singles, axis=0),
        rtol=1e-9,
        atol=1e-11,
    )


def test_gradients_need_retained_inputs(polar_model_path):
    calculator = Symmetrix(str(polar_model_path), dtype="float64")
    calculator.calculate(_structures()["periodic"], ["energy"])
    with pytest.raises(Exception, match="retain"):
        calculator.evaluator._local_electron_mlp_energy_gradients()


@pytest.mark.parametrize(
    "weights", ((1.0, 0.0), (0.0, 1.0), (1.0, 10.0)), ids=("energy", "forces", "both")
)
def test_loss_gradient_matches_a_directional_difference(polar_model_path, weights):
    from symmetrix.mace_polar_training import MacePolarTrainer

    energy_weight, forces_weight = weights
    trainer = MacePolarTrainer(
        polar_model_path, energy_weight=energy_weight, forces_weight=forces_weight
    )
    structures = _labelled(polar_model_path, 2)
    _, gradient = trainer.loss_and_gradient(structures)
    theta = trainer.parameters
    direction = np.random.default_rng(3).standard_normal(theta.size)
    direction /= np.linalg.norm(direction)
    step = 1e-4
    losses = []
    for sign in (1.0, -1.0):
        trainer.set_parameters(theta + sign * step * direction)
        losses.append(trainer.loss(structures)["loss"])
    trainer.set_parameters(theta)
    expected = (losses[0] - losses[1]) / (2 * step)
    assert gradient @ direction == pytest.approx(expected, rel=1e-4, abs=1e-9)


def test_training_approaches_a_teacher_model_and_saves_it(polar_model_path, tmp_path):
    from symmetrix.mace_polar_training import MacePolarTrainer

    # Labels from the same model with perturbed MLP weights, which the
    # trainable parameters can fit exactly.
    teacher = MacePolarTrainer(polar_model_path)
    rng = np.random.default_rng(0)
    teacher.set_parameters(
        teacher.parameters * (1 + 0.2 * rng.standard_normal(teacher.parameters.size))
    )
    teacher_path = tmp_path / "teacher.json"
    teacher.save_model(teacher_path)
    structures = []
    for index, atoms in enumerate([*_structures().values()] * 2):
        atoms = atoms.copy()
        atoms.rattle(0.03, seed=index)
        probe = atoms.copy()
        probe.calc = Symmetrix(str(teacher_path), dtype="float64")
        atoms.info["REF_energy"] = probe.get_potential_energy()
        atoms.arrays["REF_forces"] = probe.get_forces()
        structures.append(atoms)

    trainer = MacePolarTrainer(polar_model_path, learning_rate=3e-4)
    first = trainer.loss(structures)["loss"]
    for _ in range(20):
        trainer.step(structures)
    assert trainer.loss(structures)["loss"] < 0.1 * first
    assert len(trainer.history) == 20

    path = tmp_path / "trained.json"
    trainer.save_model(path)
    for atoms in structures[:2]:
        probe = atoms.copy()
        probe.calc = trainer.calculator
        assert probe.get_potential_energy() == pytest.approx(
            _energy(str(path), atoms), abs=1e-10
        )


def test_steps_reuse_each_structures_neighbor_list(polar_model_path):
    from symmetrix.mace_polar_training import MacePolarTrainer

    structures = _labelled(polar_model_path, 6)
    trainer = MacePolarTrainer(polar_model_path, learning_rate=1e-5)
    trainer.step(structures)
    # One joined graph, shared by the reference and both displaced
    # evaluations of the step and by later steps within the neighbor skin.
    assert trainer._batch.joined_graph_prepare_count == 1
    for _ in range(3):
        trainer.step(structures)
    assert trainer._batch.joined_graph_prepare_count == 1
