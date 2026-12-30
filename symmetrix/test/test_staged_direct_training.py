"""Loss-space checks on the native joined MH0 walk and its retained adjoints."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from symmetrix import DirectMACEEnergyTrainer, Symmetrix


@pytest.fixture(scope="module")
def training_dtype():
    from symmetrix import _backend_build_info

    # Staged MH0 serves FP64 on CPU/CUDA and FP32 on all three backends.
    return "float32" if _backend_build_info()["backend"] == "hip" else "float64"


@pytest.mark.hip
def test_hip_training_refuses_unserved_fp64(model_path):
    with pytest.raises(ValueError, match="FP64 staged route"):
        DirectMACEEnergyTrainer(model_path, dtype="float64")


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(channels=32, has_zbl=False)
    # Keep the second interaction observable even in FP32.
    for network in model["compact_radial"]["networks"].values():
        network["weights"] = [(np.array(w) * 20).tolist() for w in network["weights"]]
    model["readout_1_weights"] = np.linspace(-0.12, 0.12, 32).tolist()
    path = tmp_path_factory.mktemp("training") / "compact.json"
    path.write_text(json.dumps(model))
    return path


@pytest.fixture
def cells():
    return [
        Atoms(
            "OH2",
            positions=[[0, 0, 0], [0.93, 0.2, 0.1], [-0.1, 0.88, 0.1]],
            cell=[[5, 0, 0], [0.1, 5, 0], [0, 0, 5]],
            pbc=True,
        ),
        Atoms(
            "OH",
            positions=[[0.1, 0, 0.2], [1.2, 0.4, 0.3]],
            cell=[6.2, 5.7, 4.9],
            pbc=True,
        ),
    ]


def _predictions(trainer, cells):
    results = trainer._batch.evaluate(cells, ["energy", "forces", "stress"])
    return (
        np.array([r["energy"] for r in results]),
        [r["forces"] for r in results],
        np.array([r["stress"] for r in results]),
    )


def _targets(trainer, cells):
    e, f, s = _predictions(trainer, cells)
    rng = np.random.default_rng(42)
    return (
        e + [0.15, -0.2],
        [v + rng.normal(size=v.shape) * 0.1 for v in f],
        s + rng.normal(size=s.shape) * 0.05,
    )


def _losses(trainer, cells, targets):
    e, f, s = _predictions(trainer, cells)
    return 0.5 * np.array(
        [
            np.mean(((e - targets[0]) / list(map(len, cells))) ** 2),
            np.mean((np.concatenate(f) - np.concatenate(targets[1])) ** 2),
            np.mean((s - targets[2]) ** 2),
        ]
    )


@pytest.mark.parametrize(
    "dtype,exhaustive",
    [
        ("float32", False),
        ("float64", False),
        pytest.param("float64", True, marks=pytest.mark.extended),
    ],
)
def test_loss_derivatives(model_path, cells, dtype, exhaustive, training_dtype):
    if dtype == "float64" and training_dtype == "float32":
        pytest.skip("FP64 staged derivatives require CPU or CUDA")
    trainer = DirectMACEEnergyTrainer(model_path, dtype=dtype)
    targets = _targets(trainer, cells)
    weights = np.array([0.7, 0.3, 2.0])
    options = {
        "energy_normalization": "per_atom",
        "energy_weight": weights[0],
        "force_weight": weights[1],
        "stress_weight": weights[2],
    }
    parts = [
        trainer.loss_and_gradients(
            cells,
            *(v if j == i else None for j, v in enumerate(targets)),
            energy_normalization="per_atom",
        )[1]
        for i in range(3)
    ]
    info, grad = trainer.loss_and_gradients(cells, *targets, **options)
    np.testing.assert_allclose(info["loss"], weights @ _losses(trainer, cells, targets))
    params = trainer.get_parameters()
    fp32 = dtype == "float32"
    delta = 0.003 if fp32 else 1.0e-5
    for name, values in params.items():
        analytic = np.stack([g[name] for g in parts])
        np.testing.assert_allclose(
            grad[name], weights @ analytic, atol=1e-11 if not fp32 else 1e-6
        )
        indices = (
            range(values.size)
            if exhaustive
            else np.unique(abs(analytic).argmax(axis=1))
        )
        for index in indices:

            def evaluate(sign, values=values, index=index, name=name):
                candidate = values.copy()
                candidate[index] += sign * delta
                trainer.set_parameters({name: candidate})
                return _losses(trainer, cells, targets)

            numeric = (evaluate(1) - evaluate(-1)) / (2 * delta)
            np.testing.assert_allclose(
                analytic[:, index],
                numeric,
                rtol=0.04 if fp32 else 2.0e-4,
                atol=2.0e-6 if fp32 else 2.0e-9,
                err_msg=f"{name}[{index}]",
            )
        trainer.set_parameters({name: values})
    assert trainer._batch.joined_graph_prepare_count == 1
    _, seq = trainer.loss_and_gradients(
        cells, *targets, batch_mode="sequential", **options
    )
    for name in grad:
        np.testing.assert_allclose(
            grad[name], seq[name], rtol=0, atol=1e-6 if fp32 else 1.0e-12
        )


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "adamw"])
def test_resume_and_reporting(tmp_path, model_path, cells, optimizer, training_dtype):
    def make():
        return DirectMACEEnergyTrainer(
            model_path, trainable="readout-only", dtype=training_dtype
        )

    trainer = make()
    names = trainer.parameter_names
    assert len(names) == 3
    trainer.configure_optimizer(
        optimizer=optimizer,
        learning_rate=1e-4,
        gradient_clip_norm=1.0e-9,
        weight_decay=0.01,
        parameter_groups=[
            {"names": names[:1]},
            {"names": names[1:], "learning_rate": 2e-4},
        ],
    )
    trainer.configure_lr_scheduler("exponential", gamma=0.5)
    report = tmp_path / "log.jsonl"
    trainer.enable_reporting(jsonl_path=report)
    record = trainer.train_step(cells[0], 1.0)
    assert record["clipped"]
    trainer.record_validation(metrics={"loss": record["loss"]}, count=1)
    assert len(report.read_text().splitlines()) == 2
    assert trainer.scheduler_step() == (5e-5, 1e-4)
    checkpoint = tmp_path / "state.npz"
    trainer.save_training_state(checkpoint)
    resumed = make()
    resumed.load_training_state(checkpoint)
    assert resumed.global_step == trainer.global_step
    for t in (trainer, resumed):
        t.step_batch(cells, [0.2, 0.3])
    for name, p in trainer.get_parameters().items():
        np.testing.assert_array_equal(p, resumed.get_parameters()[name])


def test_refusals(model_path, cells, training_dtype):
    t = DirectMACEEnergyTrainer(model_path, dtype=training_dtype)
    e, f, s = _targets(t, cells)
    with pytest.raises(ValueError, match="neighbor_skin"):
        t.step_force_batch(cells, f, displacement=0.2)
    with pytest.raises(ValueError, match="neighbor_skin"):
        t.step_stress_batch(cells, s, strain=0.2)
    with pytest.raises(ValueError, match="Missing"):
        t.step_energy_force_stress_batch(cells, e, None, s)
    cells[0].pbc = False
    with pytest.raises(ValueError, match="periodic"):
        t.step_stress_batch(cells, s)
    assert t.global_step == 0


@pytest.mark.parametrize("family", ["MACE-MH-1", "MACEPolar", "MACELES"])
def test_refuse_other_families(family, tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"model_type": family}))
    with pytest.raises(ValueError, match="ordinary MACE"):
        DirectMACEEnergyTrainer(path)


def _round_trip(trainer, cells, tmp_path):
    path = tmp_path / "trained.json"
    trainer.save_model(path)
    e, f, s = _predictions(trainer, cells)
    for pipeline in ("staged", "whole-module"):
        calc = Symmetrix(str(path), dtype="float64", execution_pipeline=pipeline)
        for i, a in enumerate(cells):
            calc.calculate(a, properties=["energy", "forces", "stress"])
            for key, expected in (("energy", e[i]), ("forces", f[i]), ("stress", s[i])):
                np.testing.assert_allclose(
                    calc.results[key],
                    expected,
                    rtol=1.0e-11,
                    atol=1.0e-11,
                    err_msg=f"{pipeline} {key}",
                )


def test_joint_update_and_export(model_path, cells, tmp_path, training_dtype):
    if training_dtype == "float32":
        pytest.skip("The FP64 export round trip requires staged FP64 on CPU or CUDA")
    t = DirectMACEEnergyTrainer(model_path)
    e, f, s = _targets(t, cells)
    before = t.get_parameters()
    t.configure_optimizer(optimizer="adamw", learning_rate=1e-5)
    t.step_force_batch(cells, f)
    t.step_stress_batch(cells, s)
    t.step_energy_force_batch(cells, e, f)
    t.step_energy_force_stress_batch(cells, e, f, s)
    assert all(np.any(before[k] != v) for k, v in t.get_parameters().items())
    assert t._batch.joined_graph_prepare_count == 1
    _round_trip(t, cells, tmp_path)


def test_omat_eddp_finetuning(tmp_path):
    path = os.environ.get("SYMMETRIX_OMAT_TRAINING_MODEL")
    if not path or not Path(path).is_file():
        pytest.skip(
            "Set SYMMETRIX_OMAT_TRAINING_MODEL to a compact Sr/Ti/O OMAT-0 export"
        )
    a = Atoms(
        "SrTiO3",
        scaled_positions=[
            [0, 0, 0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0],
            [0.5, 0, 0.5],
            [0, 0.5, 0.5],
        ],
        cell=[3.96] * 3,
        pbc=True,
    )
    a.rattle(0.08, seed=3)
    b = a.copy()
    b.set_cell([4.1, 3.8, 4], scale_atoms=True)
    del b[-1]
    cells = [a, b]
    t = DirectMACEEnergyTrainer(path)
    assert t.model_data["h1_affine_mode"] == "m0_composite"
    e, f, s = _predictions(t, cells)
    targets = (e + 0.1, [v * 1.05 for v in f], s * 1.05)
    t.configure_optimizer(optimizer="adamw", learning_rate=1.0e-6)
    losses = []
    for _ in range(5):
        record = t.step_energy_force_stress_batch(
            cells, *targets, energy_normalization="per_atom", stress_weight=100.0
        )
        losses.append([record[key + "_loss"] for key in ("energy", "force", "stress")])
    assert np.all(np.diff(losses, axis=0) < 0), losses
    assert t._batch.joined_graph_prepare_count == 1
    _round_trip(t, cells, tmp_path)
