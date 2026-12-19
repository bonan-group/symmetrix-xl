"""Cold trials, persistent R1 decisions and live stage isolation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from foundation_stage_test_utils import _pipeline_capture_model, _water_atoms
from symmetrix import Symmetrix
from symmetrix.pipeline import Pipeline
from symmetrix.pipeline_artifacts import _loaded_pipeline_target
from symmetrix.pipeline_compare import LockstepComparison


@pytest.fixture
def setup_tuning(tmp_path, monkeypatch):
    monkeypatch.delenv("SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD", raising=False)
    target = _loaded_pipeline_target()
    if not target.startswith("sm_"):
        pytest.skip("R1 event timing requires CUDA")
    model = tmp_path / "model.json"
    model.write_text(json.dumps(_pipeline_capture_model(channels=96)))
    cache = tmp_path / "private"
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "user"))
    # Adaptive overrides must have no effect on a measured schedule.
    monkeypatch.setenv("SYMMETRIX_R1_FORWARD_WARP_MIN_ROWS", "invalid")
    monkeypatch.setenv("SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS", "invalid")
    atoms = _water_atoms()
    atoms.set_cell([4.0] * 3)
    atoms = atoms.repeat((2, 2, 2))
    atoms.rattle(stdev=0.05, seed=17)

    def make(mode):
        return Pipeline(
            model,
            target=target,
            precision="float32",
            staged={"r1_schedule": mode},
            cache_root=cache,
        )

    return make, model, cache, atoms


def test_r1_autotune_persists_and_repairs_per_direction(setup_tuning):
    make, _, cache, atoms = setup_tuning
    records = {}

    def compare(mode, frame):
        with (
            make("block").prepare(frame) as reference,
            make(mode).prepare(frame) as candidate,
            LockstepComparison(reference, candidate) as comparison,
        ):
            report = comparison.run().to_dict()
            assert report["ok"], report["first_failure"]
            assert not report["reduced_coverage"]
            return candidate.r1_schedule_report()

    compare("block", atoms)
    assert not (cache / "schedules").exists()
    cold = compare("autotune", atoms)
    assert set(cold) == {"r1_forward", "r1_reverse"}
    for stage, info in cold.items():
        assert info["mode"] == "autotune"
        assert info["warp_min_rows"] is None
        assert info["block_launches"] + info["warp_launches"] == 1
        tuning = info["tuning"]
        assert tuning["status"] == "measured"
        result = tuning["result"]
        assert result["winner"] == info["selected"]
        assert result["parity"] is True and result["samples"] == 7
        assert result["workload"]["rows"] == len(atoms)
        times = result["median_us"]
        assert times["block"] > 0 and times["warp"] > 0
        default = (
            "warp" if stage == "r1_forward" or info["target"] == "sm_120" else "block"
        )
        candidates = result["candidates"]
        tile = 4 if stage == "r1_forward" else 3
        kernels = [
            ("block", 64, 0),
            ("warp", tile, 0),
            ("block", 16, 0),
            ("warp", 2, 0),
            ("warp", 8, 0),
            ("warp", tile, 2),
            ("block", 64, 2),
        ]
        assert [
            (c["schedule"], c["staging_edges"], c["unroll"], c["angular_groups"])
            for c in candidates
        ] == [(*kernel, groups) for groups in (1, 4) for kernel in kernels]
        assert all(c["median_us"] > 0 for c in candidates)
        assert times == {c["schedule"]: c["median_us"] for c in candidates[:2]}
        best = min(candidates, key=lambda c: c["median_us"])
        incumbent = candidates[int(default == "warp")]
        expected = best if best["median_us"] < 0.98 * times[default] else incumbent
        assert result["configuration"] == expected
        assert info["entry_point"] == expected["entry_point"]
        assert info["selected"] == expected["schedule"]
        assert info["grid"][1] == expected["angular_groups"]
        path = Path(tuning["cache_path"])
        assert path == cache / "schedules" / (tuning["cache_key"] + ".json")
        assert path.stat().st_mode & 0o077 == 0
        record = json.loads(path.read_text())
        assert record["identity"]["target"] == info["target"]
        assert "rows" not in record["identity"]
        records[stage] = path
    assert len(set(records.values())) == 2
    warm = compare("autotune", atoms[:-1])
    for stage, info in warm.items():
        assert info["reason"] == "cache_hit"
        assert info["tuning"]["result"] == cold[stage]["tuning"]["result"]
        assert info["rows"] == len(atoms) - 1

    # Even a well-formed record copied from another stage is a miss.
    records["r1_reverse"].write_bytes(records["r1_forward"].read_bytes())
    repaired = compare("autotune", atoms)
    assert repaired["r1_reverse"]["tuning"]["status"] == "measured"
    assert repaired["r1_forward"]["tuning"]["status"] == "hit"
    records["r1_forward"].write_text("{")
    repaired = compare("autotune", atoms)
    assert repaired["r1_forward"]["tuning"]["status"] == "measured"
    assert repaired["r1_reverse"]["tuning"]["status"] == "hit"


def test_r1_autotune_replays_split_unrolled_winner_and_honors_override(
    setup_tuning, monkeypatch
):
    make, _, _, atoms = setup_tuning

    def evaluate(mode):
        with (
            make("block").prepare(atoms) as reference,
            make(mode).prepare(atoms) as candidate,
            LockstepComparison(reference, candidate) as comparison,
        ):
            report = comparison.run().to_dict()
            assert report["ok"], report["first_failure"]
            assert not report["reduced_coverage"]
            return candidate.r1_schedule_report()

    evaluate("block")
    initial = evaluate("autotune")
    for info in initial.values():
        # Make the last valid candidate win regardless of GPU clock noise.
        path = Path(info["tuning"]["cache_path"])
        record = json.loads(path.read_text())
        result = record["result"]
        result["index"] = 13
        result["median_us"] = [10] * 13 + [5]
        record["result_sha256"] = hashlib.sha256(
            json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        path.write_text(json.dumps(record))
    replay = evaluate("autotune")
    for info in replay.values():
        assert info["tuning"]["status"] == "hit"
        assert info["grid"][1] == 4
        assert info["entry_point"] == "r1_bu2"
        assert info["selected"] == "block"
        assert info["tuning"]["result"]["configuration"]["unroll"] == 2

    for threshold, groups in [(0, 1), (1000, 4)]:
        monkeypatch.setenv(
            "SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD", str(threshold)
        )
        for stage, info in evaluate("autotune").items():
            tuning = info["tuning"]
            assert tuning["status"] == "measured"
            assert tuning["cache_key"] != initial[stage]["tuning"]["cache_key"]
            assert info["grid"][1] == groups
            candidates = tuning["result"]["candidates"]
            assert len(candidates) == 7
            assert all(c["angular_groups"] is None for c in candidates)


def test_r1_autotune_rejects_changed_kernel_before_publication(setup_tuning):
    make, _, _, atoms = setup_tuning
    stage = "r1_forward"
    with make("autotune").prepare(atoms) as session:
        session.run_until(stage)
        good = session.r1_schedule_report()[stage]["tuning"]
        session.reset()
        source = (
            Path(session.artifact_info(stage)["path"])
            .with_name("module.cu")
            .read_text()
        )
        entry = "void r1_bu2(SymmetrixFoundationPipelineArgsV1 packet)\n{"
        assert source.count(entry) == 1
        broken = source.replace(
            entry,
            entry
            + "\n    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)"
            + " packet.phi1[0] = __int_as_float(0x7fc00000);\n    return;",
        )
        session.swap_stage(stage, source_text=broken)
        pending = session.r1_schedule_report()[stage]["tuning"]
        assert pending["cache_key"] != good["cache_key"]
        assert pending["status"] == "pending"
        with pytest.raises(RuntimeError, match="autotune parity"):
            session.run_until(stage)
        assert not Path(pending["cache_path"]).exists()
        assert Path(good["cache_path"]).is_file()


@pytest.mark.parametrize("mode", ["auto", "autotune"])
def test_r1_autotune_private_scratch_on_tiled_calculator(setup_tuning, mode):
    _, model, _, atoms = setup_tuning
    properties = ["energy", "forces", "stress"]
    options = dict(dtype="float32", execution_pipeline="staged")
    reference = Symmetrix(model, **options)
    candidate = Symmetrix(
        model,
        **options,
        execution_staged={"r1_schedule": mode},
        use_tiled_execution=True,
    )
    candidate.evaluator._set_single_layer_workspace_receiver_limit_for_testing(9)
    for step in (1, 2):
        reference.calculate(atoms, properties=properties)
        candidate.calculate(atoms, properties=properties)
        for name in properties:
            np.testing.assert_allclose(
                candidate.results[name], reference.results[name], rtol=2e-4, atol=5e-4
            )
        report = candidate.r1_schedule_report()
        assert len(report) == 2
        for stage in report.values():
            assert stage["rows"] == 6
            if mode == "autotune":
                assert stage["tuning"]["result"]["workload"]["rows"] == 9
            else:
                assert "tuning" not in stage
            assert stage["block_launches"] + stage["warp_launches"] == 3 * step


def test_r1_autotune_empty_window_and_unavailable_cache(setup_tuning):
    make, _, cache, atoms = setup_tuning
    cache.mkdir(mode=0o700)
    (cache / "schedules").write_text("unavailable")
    with make("autotune").prepare(_water_atoms()[:1]) as session:
        session.run_until("finalize")
        for info in session.r1_schedule_report().values():
            assert info["tuning"]["status"] == "pending"
            assert info["reason"] == "empty_window"
    with make("autotune").prepare(atoms) as session:
        session.run_until("finalize")
        for info in session.r1_schedule_report().values():
            assert info["tuning"]["status"] == "memory_only"
            assert info["tuning"]["result"]["winner"] == info["selected"]
    assert (cache / "schedules").read_text() == "unavailable"
