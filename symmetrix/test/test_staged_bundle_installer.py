"""The shared production staged-bundle installer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ase import Atoms

from symmetrix import prepare
from symmetrix.staged_bundle import install_foundation_staged_bundle


def _write_model(directory: Path, model) -> Path:
    path = directory / "model.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture
def model_path(tmp_path):
    from foundation_stage_test_utils import _pipeline_capture_model

    return _write_model(tmp_path, _pipeline_capture_model())


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    root = tmp_path / "jit-cache"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(root))
    return root


def _calculator(model_path):
    from symmetrix import Symmetrix

    return Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        _defer_direct_jit=True,
    )


def _cache_files(root):
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}


def _backend():
    from symmetrix import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    space = native._kokkos_default_execution_space()
    if space == "Cuda":
        return "cuda"
    if space in ("Hip", "HIP"):
        return "hip"
    return "host"


def test_package_only_miss_names_cell_target_roots_and_policy(model_path, tmp_path):
    from symmetrix.policy import PolicyAdmissionError
    from symmetrix.staged_bundle import load_foundation_stage_bundle

    backend = _backend()
    target = prepare._foundation_target(backend)
    model_data = json.loads(model_path.read_text())
    _recipe, variants = prepare._stage_selection("MACE", backend)
    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir(mode=0o700)
    roots = tmp_path / "packages"
    roots.mkdir()
    calculator = _calculator(model_path)
    with pytest.raises(PolicyAdmissionError) as caught:
        load_foundation_stage_bundle(
            calculator.evaluator,
            model_data,
            target=target,
            stage_variants=variants,
            cache_root=empty_cache,
            compile_policy="package-only",
            policy_cell="cell-test/MACE",
            package_roots=[roots],
        )
    message = str(caught.value)
    assert "cell-test/MACE" in message
    assert target in message
    assert str(roots) in message
    assert "package-only" in message


def test_install_reports_the_requested_stage_identities(model_path, cache_root):
    backend = _backend()
    target = prepare._foundation_target(backend)
    model_data = json.loads(model_path.read_text())
    _recipe, variants = prepare._stage_selection("MACE", backend)
    calculator = _calculator(model_path)
    prepared = install_foundation_staged_bundle(
        calculator,
        model_data=model_data,
        stage_variants=variants,
        target=target,
        compile_policy="prepare-on-miss",
    )
    assert tuple(prepared["stages"]) == tuple(variants)
    for stage, variant in variants.items():
        assert prepared["stages"][stage]["variant"] == variant
        assert prepared["stages"][stage]["target"] == target
    assert calculator.evaluator.direct_foundation_pipeline_requested is True


def test_reinstall_for_new_geometry_compiles_nothing_new(model_path, cache_root):
    backend = _backend()
    target = prepare._foundation_target(backend)
    model_data = json.loads(model_path.read_text())
    _recipe, variants = prepare._stage_selection("MACE", backend)
    calculator = _calculator(model_path)
    first = install_foundation_staged_bundle(
        calculator,
        model_data=model_data,
        stage_variants=variants,
        target=target,
        compile_policy="prepare-on-miss",
    )
    first_files = _cache_files(cache_root)
    second = install_foundation_staged_bundle(
        calculator,
        model_data=model_data,
        stage_variants=variants,
        target=target,
        compile_policy="prepare-on-miss",
    )
    assert second["stages"] == first["stages"]
    assert _cache_files(cache_root) == first_files

    # A new geometry evaluates through the same admitted bundle.
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    calculator.calculate(atoms, properties=["energy"])
    assert (
        int(calculator.evaluator.foundation_pipeline_report["stage_launch_count"]) == 9
    )
