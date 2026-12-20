"""Numerical qualification and architecture cache tests for staged R0 tuning."""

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


_R0_STAGES = ("r0_forward", "r0_reverse")
_ALL_STAGES = (*_R0_STAGES, "r1_forward", "r1_reverse")
_PROPERTIES = ("energy", "forces", "stress")


@pytest.fixture
def tuning_case(tmp_path, monkeypatch):
    target = _loaded_pipeline_target()
    if not target.startswith("sm_"):
        pytest.skip("stage event timing requires CUDA")
    for name in (
        "SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD",
        "SYMMETRIX_R1_FORWARD_WARP_MIN_ROWS",
        "SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "user"))
    cache = tmp_path / "private"
    atoms = _water_atoms()
    atoms.set_cell([4.0] * 3)
    atoms = atoms.repeat((2, 2, 2))
    atoms.rattle(stdev=0.05, seed=17)

    def model_file(hidden=64):
        path = tmp_path / f"model-{hidden}.json"
        if not path.exists():
            path.write_text(
                json.dumps(_pipeline_capture_model(channels=96, r0_hidden=hidden))
            )
        return path

    def make(selection, hidden=64):
        return Pipeline(
            model_file(hidden),
            target=target,
            precision="float32",
            staged={"autotune": selection},
            cache_root=cache,
        )

    return make, model_file, cache, atoms


def _compare(make, selection, atoms, hidden=64):
    with (
        make(False, hidden).prepare(atoms) as reference,
        make(selection, hidden).prepare(atoms) as candidate,
        LockstepComparison(reference, candidate) as comparison,
    ):
        report = comparison.run().to_dict()
        assert report["ok"], report["first_failure"]
        assert not report["reduced_coverage"]
        return candidate.autotune_report()


def _assert_measured_r0(info, stage, cache, rows):
    assert info["mode"] == "autotune"
    assert info["rows"] == rows
    assert info["launches"] == 1
    assert info["edges"] > 0
    tuning = info["tuning"]
    assert tuning["status"] == "measured"
    result = tuning["result"]
    assert result["parity"] is True
    assert result["samples"] == 7
    assert result["workload"]["rows"] == rows
    assert result["workload"]["edges"] > 0
    candidates = result["candidates"]
    assert [c["entry_point"] for c in candidates] == [
        f"symmetrix_foundation_{stage}",
        "r0_t16",
        "r0_t8",
        "r0_t64",
    ]
    assert [c["staging_edges"] for c in candidates] == [32, 16, 8, 64]
    assert all(np.isfinite(c["median_us"]) and c["median_us"] > 0 for c in candidates)
    best = min(candidates, key=lambda c: c["median_us"])
    incumbent = candidates[0]
    winner = best if best["median_us"] < 0.98 * incumbent["median_us"] else incumbent
    assert result["configuration"] == winner
    assert info["entry_point"] == winner["entry_point"]
    path = Path(tuning["cache_path"])
    assert path == cache / "schedules" / (tuning["cache_key"] + ".json")
    assert path.stat().st_mode & 0o077 == 0
    record = json.loads(path.read_text())
    assert record["identity"]["target"] == info["target"]
    assert "rows" not in record["identity"]
    return path


def test_r0_autotune_persists_and_isolates_stage_and_architecture(tuning_case):
    make, _, cache, atoms = tuning_case

    assert _compare(make, False, atoms) == {}
    assert not (cache / "schedules").exists()
    cold = _compare(make, list(_R0_STAGES), atoms)
    assert set(cold) == set(_R0_STAGES)
    paths = {
        stage: _assert_measured_r0(cold[stage], stage, cache, len(atoms))
        for stage in _R0_STAGES
    }
    assert paths["r0_forward"] != paths["r0_reverse"]

    warm = _compare(make, list(_R0_STAGES), atoms[:-1])
    for stage, info in warm.items():
        assert info["rows"] == len(atoms) - 1
        assert info["tuning"]["status"] == "hit"
        assert info["tuning"]["result"] == cold[stage]["tuning"]["result"]
        assert info["launches"] == 1

    # A valid result for another direction is never reused.
    paths["r0_reverse"].write_bytes(paths["r0_forward"].read_bytes())
    repaired = _compare(make, list(_R0_STAGES), atoms)
    assert repaired["r0_reverse"]["tuning"]["status"] == "measured"
    assert repaired["r0_forward"]["tuning"]["status"] == "hit"

    # A well-formed record whose identity names a different architecture
    # cannot be reused even if the same file is placed at this cache key.
    record = json.loads(paths["r0_forward"].read_text())
    record["identity"]["target"] = (
        "sm_80" if record["identity"]["target"] != "sm_80" else "sm_120"
    )
    paths["r0_forward"].write_text(json.dumps(record))
    repaired = _compare(make, list(_R0_STAGES), atoms)
    assert repaired["r0_forward"]["tuning"]["status"] == "measured"
    assert repaired["r0_reverse"]["tuning"]["status"] == "hit"


@pytest.mark.parametrize("hidden", [32, 64, 96, 128, 256])
def test_r0_autotune_replays_wide_tile_winner(tuning_case, hidden):
    make, _, cache, atoms = tuning_case
    if hidden == 64:
        # Exercise the second staged edge per lane and the trailing partial
        # tile. Use a box larger than twice the cutoff to make every image
        # in this dense environment unambiguous.
        from ase.neighborlist import neighbor_list

        atoms = _water_atoms()
        atoms.set_cell([2.2] * 3)
        atoms = atoms.repeat((5, 5, 5))
        atoms.rattle(stdev=0.05, seed=17)
        receiver, source = neighbor_list("ij", atoms, 4.5)
        _, types = np.unique(atoms.numbers, return_inverse=True)
        counts = np.bincount(receiver * 2 + types[source])
        assert counts.max() > 64
    selection = list(_R0_STAGES)
    cold = _compare(make, selection, atoms, hidden)
    for stage, info in cold.items():
        assert info["basis_width"] == hidden
        path = _assert_measured_r0(info, stage, cache, len(atoms))
        # Force the widest staging tile to win independent of GPU clock
        # noise. Replaying the cached winner exercises the production entry.
        record = json.loads(path.read_text())
        result = record["result"]
        result["index"] = 3
        result["median_us"] = [10, 10, 10, 5]
        record["result_sha256"] = hashlib.sha256(
            json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        path.write_text(json.dumps(record))

    warm = _compare(make, selection, atoms[:-1], hidden)
    for info in warm.values():
        assert info["basis_width"] == hidden
        assert info["tuning"]["status"] == "hit"
        assert info["entry_point"] == "r0_t64"
        assert info["tuning"]["result"]["configuration"]["staging_edges"] == 64
        assert info["launches"] == 1


@pytest.mark.parametrize("stage", _R0_STAGES)
def test_r0_autotune_rejects_changed_candidate_before_publication(tuning_case, stage):
    make, _, _, atoms = tuning_case
    with make([stage]).prepare(atoms) as session:
        session.run_until(stage)
        good = session.autotune_report()[stage]["tuning"]
        session.reset()
        source = (
            Path(session.artifact_info(stage)["path"])
            .with_name("module.cu")
            .read_text()
        )
        entry = "void r0_t16(SymmetrixFoundationPipelineArgsV1 packet)\n{"
        assert source.count(entry) == 1
        output = "phi0" if stage == "r0_forward" else "directed_forces"
        broken = source.replace(
            entry,
            entry
            + "\n    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)"
            + f" packet.{output}[0] = __int_as_float(0x7fc00000);\n    return;",
        )
        session.swap_stage(stage, source_text=broken)
        pending = session.autotune_report()[stage]["tuning"]
        assert pending["cache_key"] != good["cache_key"]
        assert pending["status"] == "pending"
        with pytest.raises(RuntimeError, match="autotune parity"):
            session.run_until(stage)
        assert not Path(pending["cache_path"]).exists()
        assert Path(good["cache_path"]).is_file()


def test_autotune_all_stages_lockstep(tuning_case):
    make, _, _, atoms = tuning_case
    cold = _compare(make, True, atoms)
    assert set(cold) == set(_ALL_STAGES)
    keys = set()
    for info in cold.values():
        tuning = info["tuning"]
        assert tuning["status"] == "measured"
        assert tuning["result"]["parity"] is True
        keys.add(tuning["cache_key"])
    assert len(keys) == len(_ALL_STAGES)
    warm = _compare(make, True, atoms)
    for stage in _ALL_STAGES:
        assert warm[stage]["tuning"]["status"] == "hit"
        assert warm[stage]["tuning"]["result"] == cold[stage]["tuning"]["result"]


def test_autotune_all_stages_tiled_private_scratch(tuning_case):
    _, model_file, _, atoms = tuning_case
    options = dict(dtype="float32", execution_pipeline="staged")
    reference = Symmetrix(model_file(), **options)
    candidate = Symmetrix(
        model_file(),
        **options,
        execution_staged={"autotune": True},
        use_tiled_execution=True,
    )
    try:
        candidate.evaluator._set_single_layer_workspace_receiver_limit_for_testing(9)
        for step in (1, 2):
            reference.calculate(atoms, properties=_PROPERTIES)
            candidate.calculate(atoms, properties=_PROPERTIES)
            for name in _PROPERTIES:
                np.testing.assert_allclose(
                    candidate.results[name],
                    reference.results[name],
                    rtol=2e-4,
                    atol=5e-4,
                )
            report = candidate.autotune_report()
            assert set(report) == set(_ALL_STAGES)
            for stage, info in report.items():
                assert info["rows"] == 6
                assert info["tuning"]["result"]["workload"]["rows"] == 9
                launches = (
                    info["launches"]
                    if stage.startswith("r0_")
                    else info["block_launches"] + info["warp_launches"]
                )
                # The two-layer tiled walk traverses all three tiles in
                # each of phases A, B, and C. R0 forward recomputes the
                # first-layer primal in each phase. Each other tuned stage
                # runs once per tile, so trial launches must not contribute
                # to any of these production-only counters.
                passes = 3 if stage == "r0_forward" else 1
                assert launches == passes * 3 * step
    finally:
        reference.close()
        candidate.close()


def test_r0_autotune_empty_window_and_unavailable_cache(tuning_case):
    make, _, cache, atoms = tuning_case
    cache.mkdir(mode=0o700)
    (cache / "schedules").write_text("unavailable")
    with make(list(_R0_STAGES)).prepare(_water_atoms()[:1]) as session:
        session.run_until("finalize")
        for info in session.autotune_report().values():
            assert info["tuning"]["status"] == "pending"
            assert info["reason"] == "empty_window"
    with make(list(_R0_STAGES)).prepare(atoms) as session:
        session.run_until("finalize")
        for info in session.autotune_report().values():
            assert info["tuning"]["status"] == "memory_only"
            assert info["tuning"]["result"]["parity"] is True
    assert (cache / "schedules").read_text() == "unavailable"
