"""Wide MH0 launches and first-interaction skips on the loaded backend."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

import conftest
from foundation_shape_matrix import make_shape_model
from foundation_stage_test_utils import _water_atoms
from symmetrix import Symmetrix
from symmetrix.foundation_pipeline_artifact import validate_foundation_pipeline_model
from symmetrix.pipeline import Pipeline
from symmetrix.pipeline_artifacts import _loaded_pipeline_target
from symmetrix.pipeline_compare import LockstepComparison


def _shape_model(channels, layers):
    model = make_shape_model(channels, 3, 1, layers)
    # The matrix fixture's second interaction produces forces near 1e-10.
    # Scale both projections so a missing path exceeds the FP32 tolerances.
    for network in model["compact_radial"]["networks"].values():
        network["weights"][-1] = (3000 * np.asarray(network["weights"][-1])).tolist()
    return model


def _residual_model(channels, layers):
    model = _shape_model(channels, layers)
    rng = np.random.default_rng(721)
    product = rng.normal(scale=0.08, size=(2, channels, channels))
    up = rng.normal(scale=0.06, size=product.shape)
    if layers == 1:
        up[:] = np.eye(channels)
    model.update(
        first_interaction_residual=True,
        H1_product_weights=product.ravel().tolist(),
        H1_linear_up_weights=up.ravel().tolist(),
        H1_weights=(product @ up).ravel().tolist(),
        H1_first_residual_weights=rng.normal(scale=0.2, size=8 * channels).tolist(),
        symmetrix_format_version=4,
        h1_affine_version=1,
    )
    # Nonzero direct and nonlinear skip maps exercise both scalar adjoints.
    if layers == 2:
        model.update(
            h1_affine_mode="pre_linear_up",
            readout_1_weights_for_H1_pre_linear_up=rng.normal(
                scale=0.1, size=channels
            ).tolist(),
            H2_weights_for_H1_pre_linear_up=rng.normal(
                scale=0.04, size=(2, channels**2)
            ).tolist(),
        )
    else:
        model.update(
            h1_affine_mode="m0_composite",
            readout_1_weights_for_M0=model["readout_1_weights"],
            H2_weights_for_M0=model["H2_weights_for_H1"],
        )
    del model["readout_1_weights"], model["H2_weights_for_H1"]
    return model


def _assert_parity(path, precision, *, les=False):
    atoms = _water_atoms()
    if not les:
        target = _loaded_pipeline_target()
        retained = Pipeline(
            path,
            target=target,
            precision=precision,
            staged={"state_policy": "full-retention-v1"},
        )
        # Host force finalization scatters through double atomics. A dimer
        # has only two terms per atom, so the exact lockstep policy holds
        # for either addition order. Calculator parity uses all three atoms.
        control = atoms[:2] if target == "host" else atoms
        with (
            conftest.pin_deterministic_host_r1_reverse(),
            retained.prepare(control) as reference,
            retained.prepare(control) as candidate,
            LockstepComparison(reference, candidate) as run,
        ):
            report = run.run().to_dict()
            assert report["finished"] and not report["halted"], report["first_failure"]
            assert not report["omitted_checkpoints"]
    properties = ["energy", "energies", "forces", "stress"]
    if les:
        properties.extend(["latent_charges", "les_energy"])
    whole = Symmetrix(str(path), dtype=precision, execution_pipeline="whole-module")
    staged = Symmetrix(str(path), dtype=precision, execution_pipeline="staged")
    for calc in (whole, staged):
        calc.calculate(atoms, properties=properties)
    status = staged.evaluator.foundation_pipeline_report
    assert status["ready"] == "true", status["rejection_reason"]
    assert int(status["stage_launch_count"]) > 0
    assert staged.evaluator.factorized_fallback_evaluation_count == 0
    assert np.max(np.abs(whole.results["forces"])) > 1e-5
    assert np.max(np.abs(whole.results["stress"])) > 2e-7
    for name in properties:
        rtol, atol = (1e-9, 1e-10) if precision == "float64" else (2e-4, 1e-5)
        if precision == "float32" and name == "stress":
            atol = 2e-7
        np.testing.assert_allclose(
            staged.results[name],
            whole.results[name],
            rtol=rtol,
            atol=atol,
            err_msg=name,
        )


@pytest.mark.parametrize("channels", [98, 130, 288])
def test_invalid_channels(channels):
    with pytest.raises(ValueError, match="multiple of 32"):
        validate_foundation_pipeline_model(
            dict(l_max=3, L_max=1, num_channels=channels, num_interactions=2)
        )


@pytest.mark.parametrize("channels", [32, 96, 256])
def test_r1_cuda_row_schedules_in_lockstep(tmp_path, channels, monkeypatch):
    target = _loaded_pipeline_target()
    if not target.startswith("sm_"):
        pytest.skip("R1 warp and block row variants require CUDA")
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(_shape_model(channels, 2)))
    # Use enough neighbors to cross a warp tile and a non-power-of-two
    # receiver count so the last block spans multiple channel slices.
    atoms = _water_atoms()
    atoms.set_cell([3.0] * 3)
    atoms = atoms.repeat((3, 3, 3))
    del atoms[-1]
    atoms.rattle(stdev=0.05, seed=17)

    def pipeline(mode):
        return Pipeline(
            path, target=target, precision="float32", staged={"r1_schedule": mode}
        )

    reference = pipeline("block")
    monkeypatch.setenv("SYMMETRIX_R1_FORWARD_WARP_MIN_ROWS", str(len(atoms)))
    monkeypatch.setenv("SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS", str(len(atoms) + 1))
    for mode in ("block", "warp", "adaptive"):
        with (
            reference.prepare(atoms) as ref,
            pipeline(mode).prepare(atoms) as dev,
            LockstepComparison(ref, dev) as run,
        ):
            for stage in ("r1_forward", "r1_reverse"):
                assert dev.artifact_info(stage)["variant"] == f"{mode}_rows"
                assert dev.r1_schedule_report()[stage]["selected"] is None
            if mode == "adaptive":
                monkeypatch.setenv("SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS", "0")
            report = run.run().to_dict()
            assert report["ok"], report["first_failure"]
            assert report["finished"] and not report["omitted_checkpoints"]
            for stage in ("r1_forward", "r1_reverse"):
                record = dev.r1_schedule_report()[stage]
                assert record["channels"] == record["threads"] == channels
                assert record["rows"] == record["grid"][0] == len(atoms)
                assert record["edges"] > 0
                selected = mode
                entry = f"symmetrix_foundation_{stage}"
                if mode == "adaptive":
                    selected = "warp" if stage == "r1_forward" else "block"
                    if selected == "warp":
                        entry += "_warp"
                    assert record["threshold_source"] == "environment"
                else:
                    assert record["threshold_source"] == "explicit"
                    assert record["warp_min_rows"] is None
                assert record["entry_point"] == entry
                assert record["selected"] == selected
                assert record[f"{selected}_launches"] == 1
                assert record["block_launches"] + record["warp_launches"] == 1


def test_r1_adaptive_calculator_reuses_both_entries(tmp_path, monkeypatch):
    if not _loaded_pipeline_target().startswith("sm_"):
        pytest.skip("Adaptive R1 requires CUDA")
    path = tmp_path / "adaptive.json"
    path.write_text(json.dumps(_shape_model(96, 2)))
    atoms = _water_atoms()
    atoms.set_cell([4.0] * 3)
    atoms = atoms.repeat((2, 2, 2))
    atoms.rattle(stdev=0.05, seed=17)
    for direction in ("FORWARD", "REVERSE"):
        monkeypatch.setenv(f"SYMMETRIX_R1_{direction}_WARP_MIN_ROWS", str(len(atoms)))
    calc = Symmetrix(
        path,
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"r1_schedule": "adaptive"},
    )
    for i, frame in enumerate((atoms[:-1], atoms, atoms[:-1])):
        calc.calculate(frame, properties=["energy", "forces", "stress"])
        records = calc.r1_schedule_report()
        assert set(records) == {"r1_forward", "r1_reverse"}
        for record in records.values():
            assert record["selected"] == ("warp" if i == 1 else "block")
            assert record["rows"] == len(frame)
            assert record["block_launches"] == (1, 1, 2)[i]
            assert record["warp_launches"] == (0, 1, 1)[i]


def test_r1_adaptive_report_follows_live_swap(tmp_path, monkeypatch):
    target = _loaded_pipeline_target()
    if not target.startswith("sm_"):
        pytest.skip("Adaptive R1 requires CUDA")
    path = tmp_path / "swap.json"
    path.write_text(json.dumps(_shape_model(96, 2)))
    stage = "r1_reverse"
    key = "SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS"
    monkeypatch.setenv(key, "4")
    pipeline = Pipeline(
        path,
        target=target,
        precision="float32",
        staged={"r1_schedule": "adaptive"},
        cache_root=tmp_path / "jit",
    )
    with pipeline.prepare(_water_atoms()) as session:
        original = session.artifact_info(stage)
        source = Path(original["path"]).with_name("module.cu").read_text()
        assert session.r1_schedule_report()[stage]["warp_min_rows"] == 4
        broken = source.replace("r1_reverse_warp", "r1_reverse_broken", 1)
        with pytest.raises((RuntimeError, ValueError), match="entry point"):
            session.swap_stage(stage, source_text=broken)
        assert session.artifact_info(stage) == original
        monkeypatch.setenv(key, "0")
        session.swap_stage(stage, source_text=source)
        session.run_until("finalize")
        report = session.r1_schedule_report()[stage]
        assert report["warp_min_rows"] == 0
        assert report["selected"] == "warp"
        assert report["warp_launches"] == 1


def test_r1_adaptive_invalid_threshold_refused_on_load(tmp_path, monkeypatch):
    target = _loaded_pipeline_target()
    if not target.startswith("sm_"):
        pytest.skip("Adaptive R1 requires CUDA")
    path = tmp_path / "adaptive.json"
    path.write_text(json.dumps(_shape_model(96, 2)))
    key = "SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS"
    monkeypatch.setenv(key, "-1")
    pipeline = Pipeline(
        path, target=target, precision="float32", staged={"r1_schedule": "adaptive"}
    )
    with pytest.raises((ValueError, RuntimeError), match=key):
        pipeline.prepare(_water_atoms())


def test_r1_adaptive_tile_uses_window_length(tmp_path, monkeypatch):
    if not _loaded_pipeline_target().startswith("sm_"):
        pytest.skip("Adaptive R1 requires CUDA")
    path = tmp_path / "tiled.json"
    path.write_text(json.dumps(_shape_model(96, 2)))
    atoms = _water_atoms()
    atoms.set_cell([4.0] * 3)
    atoms = atoms.repeat((2, 1, 1))
    atoms.rattle(stdev=0.05, seed=17)
    properties = ["energy", "forces", "stress"]
    options = dict(dtype="float32", execution_pipeline="staged")
    reference = Symmetrix(path, **options)
    reference.calculate(atoms, properties=properties)
    for direction in ("FORWARD", "REVERSE"):
        monkeypatch.setenv(f"SYMMETRIX_R1_{direction}_WARP_MIN_ROWS", "4")
    calc = Symmetrix(
        path,
        **options,
        execution_staged={"r1_schedule": "adaptive"},
        use_tiled_execution=True,
    )
    calc.evaluator._set_single_layer_workspace_receiver_limit_for_testing(4)
    calc.calculate(atoms, properties=properties)
    for key in properties:
        np.testing.assert_allclose(
            calc.results[key], reference.results[key], rtol=2e-4, atol=5e-4
        )
    records = calc.r1_schedule_report()
    assert set(records) == {"r1_forward", "r1_reverse"}
    for record in records.values():
        assert record["rows"] == 2
        assert record["selected"] == "block"
        assert record["block_launches"] == record["warp_launches"] == 1


@pytest.mark.parametrize("channels", [160, 192, 224, 256])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_wide_staged(tmp_path, channels, precision):
    if precision == "float64" and _loaded_pipeline_target() not in ("host", "sm_120"):
        pytest.skip("FP64 foundation stages require host or sm_120")
    path = tmp_path / "wide.json"
    path.write_text(json.dumps(_shape_model(channels, 2)))
    _assert_parity(path, precision)


@pytest.mark.parametrize(
    "layers,precision", [(2, "float32"), (2, "float64"), (1, "float32"), (1, "float64")]
)
def test_residual_staged(tmp_path, layers, precision):
    if precision == "float64" and _loaded_pipeline_target() not in ("host", "sm_120"):
        pytest.skip("FP64 foundation stages require host or sm_120")
    path = tmp_path / "residual.json"
    path.write_text(json.dumps(_residual_model(160, layers)))
    _assert_parity(path, precision)


def test_residual_requires_weights_and_two_layer_split_basis():
    model = _residual_model(32, 2)
    model["h1_affine_mode"] = "m0_composite"
    with pytest.raises(ValueError, match="requires pre_linear_up"):
        validate_foundation_pipeline_model(model)
    model["h1_affine_mode"] = "pre_linear_up"
    del model["H1_first_residual_weights"]
    with pytest.raises(ValueError, match="residual weights"):
        validate_foundation_pipeline_model(model)


@pytest.mark.parametrize(
    "name,channels,residual",
    [
        ("OFF23_LARGE", 224, False),
        ("MP_EARLY", 128, True),
        ("LES_OFF_SMALL", 192, True),
    ],
)
def test_real_staged(name, channels, residual):
    key = f"SYMMETRIX_TEST_{name}_JSON"
    if key not in os.environ:
        pytest.skip(f"{key} requires an H/O export of {name}")
    path = Path(os.environ[key])
    model = json.loads(path.read_text())
    assert model["num_channels"] == channels
    assert model["first_interaction_residual"] is residual
    _assert_parity(path, "float32", les=name == "LES_OFF_SMALL")


@pytest.mark.parametrize("channels", [160, 192, 224, 256])
def test_wide_launch_bounds_and_edge_tiles(channels):
    import symmetrix
    from symmetrix.foundation_pipeline_stages import (
        effective_launch_topology,
        get_stage_spec,
    )

    model = make_shape_model(channels, 3, 1, 2)
    for stage, variant, tile in (
        ("m0_forward", "baseline", 64),
        ("m1_reverse", "warp_reduce_fp32", 64),
        ("readout", "warp_double", 64),
        ("r1_forward", "packed_edge", 128),
        ("r1_reverse", "packed_edge", 128),
        ("r1_reverse", "baseline", 64),
        ("r1_reverse", "deterministic", 64),
    ):
        launch, topology, effective = effective_launch_topology(
            get_stage_spec(stage),
            stage=stage,
            variant=variant,
            edge_tile=64,
            model_data=model,
        )
        assert effective == tile
        assert launch["threads"] == topology["channels"] == channels
        source = symmetrix._render_stage_source(stage, variant, model, "sm_120", tile)
        assert f"__launch_bounds__({channels})" in source
