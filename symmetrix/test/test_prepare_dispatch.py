"""Dispatch tests for the public model-type prepare entry point.

``prepare_model`` validates the model JSON's top-level ``model_type`` against
the schema registry (``execution_schemas.schema_for``), resolves the pipeline
name from ``execution_schemas.PIPELINE_NAMES``, and routes to the prepare
machinery for that pipeline. The dispatch tests mock only the outermost branch
helper per branch (``_prepare_foundation_pipeline`` for MH0,
``_prepare_mh1_module`` / ``_prepare_mh1_stages`` for MH1); the machinery
underneath is exercised by the existing per-machinery suites.

MACEField and MACE_Polar retain their existing non-staged routes. MACELES
also retains generated R1 by default, while an explicit ``stages=True``
request selects its named MH0 bundle recipe.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from symmetrix import prepare
from symmetrix.prepare import prepare_model

# Imported so pytest resolves the fixture closure even when only this module
# is collected; ``mh1_node_definition`` is requested by the MH1 execution test.
from test_execution_mh1_contract import (  # noqa: F401
    mh1_definition,
    mh1_node_definition,
)


def test_prepare_dispatches_standard_mace_to_the_whole_module_route(
    tmp_path, monkeypatch
):
    """The MH0 host cell resolves pipeline ``whole-module``: prepare that artifact."""

    calls = {}

    def fake_r1(model_path, *, backend, precision):
        calls["whole-module"] = {
            "model_path": model_path,
            "backend": backend,
            "precision": precision,
        }
        return ["R1"], [Path("/fake/r1.so")]

    monkeypatch.setattr(prepare, "_prepare_r1_artifact", fake_r1)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = prepare_model(model)
    assert report.model_type == "MACE"
    assert report.pipeline == "mh0"
    assert report.execution_path == "whole-module"
    assert report.stages == ["R1"]
    assert report.artifacts == [Path("/fake/r1.so")]
    assert report.artifact_recipe == "mh0-whole-module"
    assert report.stage_variants == {}
    assert calls["whole-module"] == {
        "model_path": model,
        "backend": "host",
        "precision": "float64",
    }


def test_prepare_mace_stage_request_builds_the_explicit_foundation_bundle(
    tmp_path, monkeypatch
):
    from symmetrix.foundation_pipeline_stages import (
        DEFAULT_STAGE_VARIANTS,
        HOST_STAGE_VARIANTS,
    )

    calls = {}

    def fake_foundation(model_path, model_data, *, backend, precision, stage_variants):
        calls["stage_variants"] = stage_variants
        return ["readout"], [Path("/fake/readout.cubin")]

    monkeypatch.setattr(prepare, "_prepare_foundation_pipeline", fake_foundation)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = prepare_model(model, stages=True)
    assert report.execution_path == "bundle"
    assert report.artifact_recipe == "mh0-foundation-bundle"
    # A host bundle implements only the host stage matrix; the recipe's device
    # arithmetic variants are never forwarded to the host renderer, and the
    # host R1 defaults (``eb_tiled``) are not overridden by the device
    # recipe's expanded ``baseline``/``packed_edge`` defaults.
    assert report.stage_variants == dict(HOST_STAGE_VARIANTS)
    assert calls["stage_variants"] == dict(HOST_STAGE_VARIANTS)
    assert report.stage_variants != dict(DEFAULT_STAGE_VARIANTS)
    assert report.stage_variants["r1_forward"] == "eb_tiled"
    assert report.stage_variants["r1_reverse"] == "eb_tiled"
    assert report.stage_variants["r0_forward"] == "baseline"


def test_prepare_maceles_stage_request_uses_the_explicit_foundation_bundle(
    tmp_path, monkeypatch
):
    """Explicit staging dispatches MACELES without changing its retained default."""

    calls = {}

    def fake_foundation(model_path, model_data, *, backend, precision, stage_variants):
        calls.update(
            model_type=model_data["model_type"],
            backend=backend,
            precision=precision,
            stage_variants=stage_variants,
        )
        return ["readout"], [Path("/fake/readout.so")]

    monkeypatch.setattr(prepare, "_prepare_foundation_pipeline", fake_foundation)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACELES"}))
    report = prepare_model(model, stages=True, precision="float32")

    assert report.model_type == "MACELES"
    assert report.pipeline == "mh0"
    assert report.execution_path == "bundle"
    assert report.artifact_recipe == "mh0-les-foundation-bundle"
    assert report.stages == ["readout"]
    assert calls == {
        "model_type": "MACELES",
        "backend": "host",
        "precision": "float32",
        "stage_variants": report.stage_variants,
    }


def test_prepare_maceles_hip_stage_request_dispatches_the_explicit_bundle(
    tmp_path, monkeypatch
):
    """Explicit MACELES staging on HIP selects the same named foundation bundle."""

    calls = {}

    def fake_foundation(model_path, model_data, *, backend, precision, stage_variants):
        calls.update(
            model_type=model_data["model_type"],
            backend=backend,
            precision=precision,
            stage_variants=dict(stage_variants),
        )
        return ["readout"], [Path("/fake/readout.hsaco")]

    monkeypatch.setattr(prepare, "_prepare_foundation_pipeline", fake_foundation)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACELES"}))
    report = prepare_model(model, backend="hip", stages=True, precision="float32")

    assert report.model_type == "MACELES"
    assert report.pipeline == "mh0"
    assert report.execution_path == "bundle"
    assert report.artifact_recipe == "mh0-les-foundation-bundle"
    assert report.stages == ["readout"]
    assert report.artifacts == [Path("/fake/readout.hsaco")]
    assert calls["backend"] == "hip"
    assert calls["precision"] == "float32"


def test_prepare_maceles_hip_stage_request_refuses_fp64_by_name(tmp_path):
    """The FP32-only staged contract refuses an FP64 request on HIP first."""

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACELES"}))
    with pytest.raises(
        ValueError, match="MH0 foundation stage bundle requires precision='float32'"
    ):
        prepare_model(model, backend="hip", stages=True, precision="float64")
    assert list(tmp_path.iterdir()) == [model]


def test_host_foundation_variants_keep_only_explicit_recipe_overrides():
    """Host resolution starts from the host defaults, not the device defaults.

    The concrete device recipe expands to ``r1_forward=baseline`` and
    ``r1_reverse=packed_edge``. Forward ``baseline`` is admitted on the host,
    so treating device defaults as host overrides would silently undo the
    promoted ``eb_tiled`` default. Only an explicitly declared recipe
    override may replace a host default, and only when the host declares a
    body for it.
    """

    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS

    resolved = prepare._host_foundation_variants(
        {"r1_forward": "eb_tiled", "r1_reverse": "packed_edge"}
    )
    assert resolved == {**dict(HOST_STAGE_VARIANTS), "r1_forward": "eb_tiled"}
    assert resolved["r1_reverse"] == "eb_tiled"


def test_prepare_mace_device_stage_request_keeps_the_device_recipe(
    tmp_path, monkeypatch
):
    from symmetrix.foundation_pipeline_stages import DEFAULT_STAGE_VARIANTS

    calls = {}

    def fake_foundation(model_path, model_data, *, backend, precision, stage_variants):
        calls["stage_variants"] = stage_variants
        calls["precision"] = precision
        return ["r1_reverse"], [Path("/fake/r1_reverse.cubin")]

    monkeypatch.setattr(prepare, "_prepare_foundation_pipeline", fake_foundation)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = prepare_model(model, backend="cuda", precision="float32", stages=True)
    assert report.stage_variants == dict(DEFAULT_STAGE_VARIANTS)
    assert calls["stage_variants"] == dict(DEFAULT_STAGE_VARIANTS)
    assert report.stage_variants["r1_reverse"] == "packed_edge"
    assert calls["precision"] == "float32"


def test_prepare_mace_device_stage_request_defaults_to_the_double_r1_reverse(
    tmp_path, monkeypatch
):
    from symmetrix.foundation_pipeline_stages import DEFAULT_STAGE_VARIANTS

    calls = {}

    def fake_foundation(model_path, model_data, *, backend, precision, stage_variants):
        calls["stage_variants"] = stage_variants
        return ["r1_reverse"], [Path("/fake/r1_reverse.cubin")]

    monkeypatch.setattr(prepare, "_prepare_foundation_pipeline", fake_foundation)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    # The request's default precision is float64; the double R1 reverse body
    # must stay inside the CUDA shared-memory window.
    report = prepare_model(model, backend="cuda", stages=True)
    assert report.stage_variants == {
        **dict(DEFAULT_STAGE_VARIANTS),
        "r1_reverse": "baseline",
    }
    assert calls["stage_variants"] == {
        **dict(DEFAULT_STAGE_VARIANTS),
        "r1_reverse": "baseline",
    }


def test_hip_stage_preparation_targets_loaded_gfx_arch(monkeypatch):
    from symmetrix import symmetrix as native

    monkeypatch.setattr(
        native, "_backend_build_info", lambda: {"architecture": "gfx1151"}
    )
    assert prepare._foundation_target("hip") == "gfx1151"


def test_prepare_dispatches_hip_to_the_device_r1_adapter(tmp_path, monkeypatch):
    calls = {}

    def fake_device(model_path, *, precision, backend):
        calls.update(model_path=model_path, precision=precision, backend=backend)
        return SimpleNamespace(artifact_path=Path("/fake/r1.hsaco"))

    monkeypatch.setattr(
        "symmetrix.mace_jit_device_artifact.prepare_jit_device_artifact",
        fake_device,
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))

    report = prepare_model(model, backend="hip", precision="float32")

    assert report.execution_path == "whole-module"
    assert report.artifacts == [Path("/fake/r1.hsaco")]
    assert calls == {
        "model_path": model,
        "precision": "float32",
        "backend": "hip",
    }


def test_prepare_mace_stage_request_refuses_without_a_bundle_recipe(
    tmp_path, monkeypatch
):
    """No registry-default fallback: a family without an explicit bundle recipe
    refuses before any evaluator or compiler."""

    monkeypatch.setattr(
        prepare,
        "_stage_selection",
        lambda model_type, backend, **_: (_ for _ in ()).throw(
            ValueError(
                f"model_type {model_type!r} on backend {backend!r} has no "
                "admitted stage-bundle recipe"
            )
        ),
    )
    monkeypatch.setattr(
        prepare,
        "_prepare_foundation_pipeline",
        lambda *args, **kwargs: pytest.fail("no foundation bundle may be built"),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    with pytest.raises(ValueError, match="no admitted stage-bundle recipe"):
        prepare_model(model, stages=True)


def test_prepare_dispatches_mh1_to_whole_module_path(tmp_path, monkeypatch):
    calls = {}

    def fake_mh1(model_path, model_data, *, backend, precision):
        calls["mh1"] = {
            "model_path": model_path,
            "model_type": model_data.get("model_type"),
            "backend": backend,
            "precision": precision,
        }
        return ["MH1_UVU"], [Path("/fake/mh1.so")]

    monkeypatch.setattr(prepare, "_prepare_mh1_module", fake_mh1)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = prepare_model(model, backend="host", precision="float64")
    assert report.model_type == "MACE_Nonlinear"
    assert report.pipeline == "mh1"
    assert report.stages == ["MH1_UVU"]
    assert report.artifacts == [Path("/fake/mh1.so")]
    assert calls["mh1"]["model_type"] == "MACE_Nonlinear"
    assert calls["mh1"]["backend"] == "host"


def test_prepare_rejects_unknown_model_type(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Unlisted"}))
    with pytest.raises(ValueError, match="unknown model_type"):
        prepare_model(model)


@pytest.mark.parametrize(
    ("model_type", "route"),
    (
        ("MACEField", "generated R1 artifact"),
        ("MACELES", "generated R1 artifact"),
        ("MACE_Polar", "non-staged whole-model"),
    ),
)
def test_prepare_reports_the_retained_non_staged_route(tmp_path, model_type, route):
    """An unqualified request keeps each family's retained non-staged route.

    Nothing is invented for them and nothing is written: the refusal names the
    retained route before any compiler launch or filesystem output.
    ``MACE_Polar`` additionally declares an explicit stage recipe, so its
    retained route is the *unqualified* answer, not the family's only one --
    ``test_prepare_executes_real_polar_stage_bundle`` covers that route.
    """

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": model_type}))
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match=route) as caught:
        prepare_model(model)
    assert model_type in str(caught.value)
    assert "stage bundle" in str(caught.value)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == [model]


def _polar_mh1_backbone_model(tmp_path):
    """Write a two-layer polar model whose backbone the MH-1 stages admit.

    The architecture is the smallest one the MH1 stage renderers support
    (4x0e+4x1o node irreps, 2x0e+2x1o edge irreps, the polar family's
    ``NonLinearBiasReadoutBlock`` node head), so the real staged prepare runs
    in seconds instead of minutes while exercising the production projection,
    the released readout class, and every artifact slot.
    """

    pytest.importorskip("torch")
    pytest.importorskip("mace")
    from mace.modules.blocks import NonLinearBiasReadoutBlock
    from symmetrix.extract_mace_polar import extract_mace_polar_data
    from test_mace_polar_backbone import _build_polar_shaped_model

    model = _build_polar_shaped_model(
        num_interactions=2,
        readout_cls=NonLinearBiasReadoutBlock,
        hidden_irreps="4x0e+4x1o",
    )
    data = extract_mace_polar_data(model)
    assert data["model_type"] == "MACE_Polar"
    path = tmp_path / "polar-mh1-backbone.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


@pytest.mark.parametrize("precision", ("float32", "float64"))
def test_prepare_executes_real_polar_stage_bundle(tmp_path, monkeypatch, precision):
    """``stages=True`` on a polar model prepares its backbone's whole stage set."""

    import symmetrix
    from symmetrix.mh1_pipeline_stages import stage_order

    loaded = str(symmetrix._backend_build_info()["backend"])
    backend = "host" if loaded == "cpu" else loaded
    _, path = _polar_mh1_backbone_model(tmp_path)
    cache_root = tmp_path / "jit-cache"
    cache_root.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))
    monkeypatch.setenv("SYMMETRIX_JIT_HOST_TARGET", "portable")

    def unreachable_module(*args, **kwargs):
        raise AssertionError("the whole-module path must not run for --stages")

    monkeypatch.setattr(prepare, "_prepare_mh1_module", unreachable_module)
    report = prepare_model(path, backend=backend, stages=True, precision=precision)

    assert report.model_type == "MACE_Polar"
    assert report.pipeline == "polar"
    assert report.execution_path == "bundle"
    assert report.artifact_recipe == "polar-mh1-backbone-bundle"
    assert report.execution_profile is None
    assert report.stages == list(stage_order())
    assert len(report.artifacts) == len(report.stages)
    assert set(report.stage_variants) == set(report.stages)
    assert set(report.stage_variants.values()) == {"baseline"}
    suffix = {"host": ".so", "cuda": ".cubin", "hip": ".hsaco"}[backend]
    for artifact in report.artifacts:
        assert artifact.is_file() and artifact.stat().st_size > 0
        assert artifact.suffix == suffix
        # Hash-addressed under the task's own stage cache.
        assert cache_root in artifact.parents
    assert [
        entry["stage"]
        for entry in report.pending_slots
        if entry["status"] == "native-interlude"
    ] == ["e"]
    assert [
        entry["stage"]
        for entry in report.pending_slots
        if entry["status"] == "renderer-pending"
    ] == []


@pytest.mark.parametrize("precision", ("float32", "float64"))
def test_prepare_reuses_the_polar_stage_cache(tmp_path, monkeypatch, precision):
    """A second prepare resolves the same hash-addressed artifacts, without a rebuild."""

    import hashlib

    _, path = _polar_mh1_backbone_model(tmp_path)
    cache_root = tmp_path / "jit-cache"
    cache_root.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))
    monkeypatch.setenv("SYMMETRIX_JIT_HOST_TARGET", "portable")

    def snapshot(report):
        return {
            artifact: (
                hashlib.sha256(artifact.read_bytes()).hexdigest(),
                artifact.stat().st_mtime_ns,
            )
            for artifact in report.artifacts
        }

    first = prepare_model(path, stages=True, precision=precision)
    before = snapshot(first)
    second = prepare_model(path, stages=True, precision=precision)

    # The stage set is source-keyed, so the second run is a cache hit: the same
    # files, byte for byte, and no stage was rewritten. A compile-on-miss that
    # recompiled here would move the mtime even when the bytes agreed.
    assert snapshot(second) == before
    assert second.stages == first.stages
    assert second.stage_variants == first.stage_variants


def test_prepare_admits_a_polar_device_stage_bundle():
    """The polar backbone's bundle is admitted on both device backends.

    The policy's explicit stage table names ``MACE_Polar``/``cuda`` and
    ``MACE_Polar``/``hip`` beside the host entry, so a device stage request
    resolves the same recipe; only the stage *target* follows the loaded
    device. Nothing here reaches a compiler.
    """

    for backend in ("host", "cuda", "hip"):
        assert prepare._stage_selection("MACE_Polar", backend)[0] == (
            "polar-mh1-backbone-bundle"
        )


def test_prepare_rejects_unknown_pipeline_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prepare,
        "_prepare_foundation_pipeline",
        lambda *a, **k: ([], []),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    with pytest.raises(ValueError, match="backend"):
        prepare_model(model, backend="tpu")


def test_prepare_pipeline_names_registry():
    from symmetrix.execution_schemas import PIPELINE_NAMES

    assert PIPELINE_NAMES == {
        "MACE": "mh0",
        "MACE_Nonlinear": "mh1",
        "MACELES": "mh0",
        "MACE_Polar": "polar",
    }


def test_prepare_rejects_invalid_precision_before_dispatch(tmp_path):
    """An invalid precision is rejected before any pipeline dispatch, so MH0
    cannot silently select the wrong native evaluator."""

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    with pytest.raises(ValueError, match="precision"):
        prepare_model(model, precision="flaot32")


# --------------------------------------------------------------------------
# MH1 stage extraction: the per-stage bundle surface
# --------------------------------------------------------------------------


def test_prepare_requests_mh1_stage_bundle(tmp_path, monkeypatch):
    """``stages=True`` routes MH1 to the per-stage flow, not the module path."""
    calls = {}
    pending = [
        {
            "stage": "e",
            "kind": "embedding",
            "layer": 0,
            "direction": "forward",
            "status": "native-interlude",
        }
    ]

    def fake_stages(model_path, model_data, *, backend, precision, stage_variants=None):
        calls["stages"] = model_data.get("model_type")
        calls["backend"] = backend
        calls["precision"] = precision
        assert model_path == tmp_path / "model.json"
        return (
            ["r0_forward", "m0_forward"],
            [Path("/fake/r0.so"), Path("/fake/m0.so")],
            {"r0_forward": "baseline", "m0_forward": "baseline"},
            pending,
        )

    def unreachable_module(*args, **kwargs):
        raise AssertionError("the whole-module path must not run for --stages")

    monkeypatch.setattr(prepare, "_prepare_mh1_stages", fake_stages)
    monkeypatch.setattr(prepare, "_prepare_mh1_module", unreachable_module)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = prepare_model(model, stages=True)
    assert report.model_type == "MACE_Nonlinear"
    assert report.pipeline == "mh1"
    assert report.execution_path == "bundle"
    assert report.stages == ["r0_forward", "m0_forward"]
    assert report.artifacts == [Path("/fake/r0.so"), Path("/fake/m0.so")]
    assert report.stage_variants == {
        "r0_forward": "baseline",
        "m0_forward": "baseline",
    }
    assert report.pending_slots == pending
    assert calls == {
        "stages": "MACE_Nonlinear",
        "backend": "host",
        "precision": "float64",
    }


def test_prepare_whole_module_mh1_reports_no_stage_variants(tmp_path, monkeypatch):
    """The default MH1 execution path stays the whole-module plugin and says so."""
    monkeypatch.setattr(
        prepare,
        "_prepare_mh1_module",
        lambda *args, **kwargs: (["MH1_UVU"], [Path("/fake/mh1.so")]),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = prepare_model(model)
    assert report.execution_path == "whole-module"
    assert report.execution_profile == "capacity"
    assert report.artifact_recipe == "mh1-whole-module"
    assert report.stage_variants == {}
    assert report.pending_slots == []


def test_prepare_mh0_default_reports_the_whole_module_execution_path(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        prepare,
        "_prepare_r1_artifact",
        lambda *args, **kwargs: (["R1"], [Path("/fake/r1.so")]),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = prepare_model(model)
    assert report.execution_path == "whole-module"
    assert report.artifact_recipe == "mh0-whole-module"


def test_mh1_pending_slots_are_the_unprepared_sequence_slots():
    """Every artifact slot has a renderer, so the only pending slot is ``e``."""

    from symmetrix.mh1_pipeline_stages import registered_stages
    from symmetrix.mh1_pipeline_topology import mh1_pipeline_sequence_manifest

    prepared = set(registered_stages())
    slots = mh1_pipeline_sequence_manifest()["slots"]
    pending = prepare._mh1_pending_slots(prepared)
    assert [entry["stage"] for entry in pending] == [
        slot["stage"] for slot in slots if slot["stage"] not in prepared
    ]
    assert {entry["status"] for entry in pending} == {"native-interlude"}
    assert [
        entry["stage"] for entry in pending if entry["status"] == "native-interlude"
    ] == ["e"]
    without_radial = prepared - {stage for stage in prepared if stage.startswith("r")}
    entries = prepare._mh1_pending_slots(without_radial)
    radial = [entry for entry in entries if entry["kind"] == "radial"]
    assert radial and {entry["status"] for entry in radial} == {"renderer-pending"}


def test_prepare_executes_real_mh1_stage_bundle(tmp_path, monkeypatch):
    """Run the real MH1 stage branch through the native bundle prepare."""
    from symmetrix.mh1_pipeline_stages import registered_stages

    _, path = _qualified_mh1_model(tmp_path)
    cache_root = tmp_path / "jit-cache"
    cache_root.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))
    monkeypatch.setenv("SYMMETRIX_JIT_HOST_TARGET", "portable")
    report = prepare_model(path, stages=True)
    assert report.pipeline == "mh1"
    assert report.execution_path == "bundle"
    assert report.stages == list(registered_stages())
    assert len(report.artifacts) == len(report.stages)
    for artifact in report.artifacts:
        assert artifact.is_file() and artifact.stat().st_size > 0
    assert set(report.stage_variants) == set(report.stages)
    assert set(report.stage_variants.values()) == {"baseline"}
    interlude = [
        entry["stage"]
        for entry in report.pending_slots
        if entry["status"] == "native-interlude"
    ]
    assert interlude == ["e"]
    assert [
        entry["stage"]
        for entry in report.pending_slots
        if entry["status"] == "renderer-pending"
    ] == []


def _qualified_mh1_model(tmp_path):
    """Write the (8, 4, 8, 2, [7, 9]) generalized MH1 model the parity suites use."""
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    path = tmp_path / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


# --------------------------------------------------------------------------
# CLI reporting: stage variants and pending slots
# --------------------------------------------------------------------------


def _dry_run(capsys, model_path, *extra):
    from symmetrix.cli import main as cli

    status = cli.main(["prepare", str(model_path), "--dry-run", *extra])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    return json.loads(captured.out)


def test_prepare_cli_dry_run_lists_mh1_stage_variants(tmp_path, capsys):
    from symmetrix.mh1_pipeline_stages import (
        get_stage_spec,
        registered_stages,
        stage_order,
    )

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = _dry_run(capsys, model, "--stages")
    assert report["pipeline"] == "mh1"
    assert report["execution_path"] == "bundle"
    assert report["stages"] == list(stage_order())
    assert report["stage_variants"] == {
        stage: get_stage_spec(stage).variants[0] for stage in registered_stages()
    }
    assert {entry["status"] for entry in report["pending_slots"]} == {
        "native-interlude"
    }
    assert report["dry_run"] is True


def test_prepare_cli_dry_run_keeps_whole_module_mh1_default(tmp_path, capsys):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = _dry_run(capsys, model)
    assert report["execution_path"] == "whole-module"
    assert report["execution_profile"] == "capacity"
    assert report["artifact_recipe"] == "mh1-whole-module"
    assert report["stage_variants"] == {}
    assert report["pending_slots"] == []


@pytest.mark.parametrize(
    ("model_data", "options", "message"),
    [
        ({"model_type": "MACEField"}, [], "generated R1 artifact"),
        ({"model_type": "MACELES"}, [], "generated R1 artifact"),
        ({"model_type": "MACE_Polar"}, [], "non-staged whole-model"),
        ({"model_type": "MACEField"}, ["--stages"], "has no FP64 staged route"),
        ({"model_type": "MACE", "num_interactions": 1}, ["--stages"], "float32"),
        ({"model_type": "MACE"}, ["--stages", "--backend", "hip"], "float32"),
        ({"model_type": "MACE_Nonlinear"}, ["--backend", "cuda"], "host backend only"),
    ],
    ids=[
        "field-default",
        "les-default",
        "polar-default",
        "field-fp64",
        "single-layer-fp64",
        "hip-fp64",
        "mh1-whole-cuda",
    ],
)
def test_prepare_cli_dry_run_matches_request_refusals(
    tmp_path, capsys, monkeypatch, model_data, options, message
):
    from symmetrix.cli import main as cli

    model = tmp_path / "model.json"
    model.write_text(json.dumps(model_data))
    cache = tmp_path / "jit"
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache))
    args = ["prepare", str(model), *options]

    assert cli.main([*args, "--dry-run"]) == 1
    dry_run = capsys.readouterr()
    assert message in dry_run.err
    assert not dry_run.out
    assert cli.main(args) == 1
    assert capsys.readouterr() == dry_run
    assert list(tmp_path.iterdir()) == [model]


@pytest.fixture
def single_layer_prepare_model(tmp_path, monkeypatch):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    model = tmp_path / "model.json"
    model.write_text(json.dumps(_executable_single_layer_model()))
    cache = tmp_path / "jit"
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache))
    monkeypatch.setenv("SYMMETRIX_JIT_HOST_TARGET", "portable")
    return model, cache


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("host", marks=pytest.mark.host),
        pytest.param("cuda", marks=pytest.mark.cuda),
    ],
)
def test_prepare_cli_dry_run_matches_real_single_layer_bundle(
    tmp_path, capsys, single_layer_prepare_model, backend
):
    from symmetrix.cli import main as cli
    from symmetrix.jit import stage_package_roots

    model, cache = single_layer_prepare_model
    options = ["--stages", "--precision", "float32", "--backend", backend]
    planned = _dry_run(capsys, model, *options)
    assert list(tmp_path.iterdir()) == [model]
    assert planned.pop("dry_run") is True
    assert planned["stages"] == [
        "r0_forward",
        "m0_forward",
        "readout",
        "m0_reverse",
        "r0_reverse",
    ]
    assert set(planned["stage_variants"]) == set(planned["stages"])

    assert cli.main(["prepare", str(model), *options]) == 0
    actual = json.loads(capsys.readouterr().out)
    artifacts = [Path(path) for path in actual.pop("artifacts")]
    assert len(artifacts) == len(planned["stages"])
    allowed_roots = (cache, *stage_package_roots())
    assert all(
        path.is_file() and any(path.is_relative_to(root) for root in allowed_roots)
        for path in artifacts
    )
    assert actual == planned


@pytest.mark.cuda
def test_prepare_cli_cuda_evaluator_refuses_default_host_bundle(
    capsys, single_layer_prepare_model
):
    from symmetrix.cli import main as cli

    model, _ = single_layer_prepare_model
    assert cli.main(["prepare", str(model), "--stages", "--precision", "float32"]) == 1
    assert "target does not match the CUDA device" in capsys.readouterr().err


@pytest.mark.parametrize("already_initialized", [False, True])
def test_prepare_console_finalizes_only_its_own_runtime(
    monkeypatch, already_initialized
):
    import sys

    from symmetrix import backend_loader
    from symmetrix.cli import main as cli

    finalized = []
    native = SimpleNamespace(
        _kokkos_is_initialized=lambda: True,
        _finalize_kokkos=lambda: finalized.append(True),
    )
    monkeypatch.setattr(
        backend_loader, "_native_module", native if already_initialized else None
    )

    def prepare_stages(args, parser):
        monkeypatch.setattr(backend_loader, "_native_module", native)
        return 0

    monkeypatch.setattr(cli, "_prepare_command", prepare_stages)
    monkeypatch.setattr(sys, "argv", ["symmetrix", "prepare", "model.json", "--stages"])
    assert cli.main() == 0
    assert finalized == ([] if already_initialized else [True])


def test_prepare_cli_dry_run_accepts_hip_backend(tmp_path, capsys):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))

    report = _dry_run(capsys, model, "--backend", "hip", "--precision", "float32")

    assert report["execution_path"] == "whole-module"
    assert report["artifact_recipe"] == "mh0-whole-module"


def test_stage_package_cli_accepts_gfx_target():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools._symmetrix_build import cli as build_cli

    args = build_cli._parser().parse_args(
        [
            "stage-package",
            "--model",
            "model.json",
            "--pipeline",
            "mh1",
            "--target",
            "gfx1151",
            "--output-root",
            "package",
        ]
    )

    assert args.target == "gfx1151"


def test_prepare_cli_dry_run_staged_field_reports_its_foundation_recipe(
    tmp_path, capsys
):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACEField"}))
    report = _dry_run(capsys, model, "--stages", "--precision", "float32")
    assert report["execution_path"] == "bundle"
    assert report["artifact_recipe"] == "macefield-foundation-bundle"
    assert len(report["stages"]) == 9


def test_prepare_cli_dry_run_reports_polar_backbone_recipe(tmp_path, capsys):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Polar"}))
    staged = _dry_run(capsys, model, "--stages", "--precision", "float32")
    assert staged["model_type"] == "MACE_Polar"
    assert staged["pipeline"] == "polar"
    assert staged["execution_path"] == "bundle"
    assert staged["artifact_recipe"] == "polar-mh1-backbone-bundle"
    assert "r0_forward" in staged["stage_variants"]


def test_prepare_cli_dry_run_reports_maceles_foundation_recipe(tmp_path, capsys):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACELES"}))

    staged = _dry_run(capsys, model, "--stages", "--precision", "float32")
    assert staged["model_type"] == "MACELES"
    assert staged["pipeline"] == "mh0"
    assert staged["execution_path"] == "bundle"
    assert staged["artifact_recipe"] == "mh0-les-foundation-bundle"


def test_prepare_cli_reports_stage_bundle(tmp_path, monkeypatch, capsys):
    from symmetrix.cli import main as cli

    def fake_prepare(model_path, *, backend, precision, stages, execution_profile=None):
        assert stages is True
        return prepare.PrepareReport(
            model_type="MACE_Nonlinear",
            pipeline="mh1",
            stages=["r0_forward"],
            artifacts=[Path("/fake/r0.so")],
            execution_path="bundle",
            stage_variants={"r0_forward": "baseline"},
            pending_slots=[
                {
                    "stage": "e",
                    "kind": "embedding",
                    "layer": 0,
                    "direction": "forward",
                    "status": "native-interlude",
                }
            ],
        )

    monkeypatch.setattr("symmetrix.prepare.prepare_model", fake_prepare)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    status = cli.main(["prepare", str(model), "--stages"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    report = json.loads(captured.out)
    assert report["execution_path"] == "bundle"
    assert report["stage_variants"] == {"r0_forward": "baseline"}
    assert report["pending_slots"][0]["status"] == "native-interlude"
    assert report["artifacts"] == ["/fake/r0.so"]


# --------------------------------------------------------------------------
# Execution-profile recipe selection
# --------------------------------------------------------------------------


def test_prepare_model_routes_the_explicit_bundle_recipe_to_the_stage_bundle(
    tmp_path, monkeypatch
):
    """The exact explicit-recipe map reaches the stage build; the cell's
    runtime recipe is never substituted."""

    from symmetrix.mh1_pipeline_stages import DEFAULT_STAGE_VARIANTS, stage_order

    selected = dict(DEFAULT_STAGE_VARIANTS)
    selected[stage_order()[0]] = "future-registry-variant"
    selection = ("mh1-host-bundle", selected)
    monkeypatch.setattr(prepare, "_stage_selection", lambda *args, **kwargs: selection)
    calls = {}

    def fake_stages(model_path, model_data, *, backend, precision, stage_variants):
        calls["stage_variants"] = stage_variants
        return (
            list(selected),
            [Path("/fake/stage.so")],
            dict(selected),
            [],
        )

    monkeypatch.setattr(prepare, "_prepare_mh1_stages", fake_stages)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = prepare_model(model, stages=True, execution_profile="speed")
    assert calls["stage_variants"] == selected
    assert calls["stage_variants"] != dict(DEFAULT_STAGE_VARIANTS)
    assert report.execution_profile == "speed"
    assert report.artifact_recipe == "mh1-host-bundle"
    assert report.stage_variants == selected


def test_prepare_model_defaults_to_the_promoted_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prepare,
        "_prepare_mh1_stages",
        lambda *args, **kwargs: (["r0_forward"], [Path("/fake/r0.so")], {}, []),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = prepare_model(model, stages=True)
    assert report.execution_profile == "capacity"
    # The explicit stage recipe, not the cell's whole-module runtime recipe.
    assert report.artifact_recipe == "mh1-host-bundle"


@pytest.mark.parametrize(
    ("model_type", "recipe"),
    [
        ("MACE", "mh0-foundation-bundle"),
        ("MACELES", "mh0-les-foundation-bundle"),
        ("MACE_Nonlinear", "mh1-host-bundle"),
        ("MACE_Polar", "polar-mh1-backbone-bundle"),
    ],
)
def test_prepare_cli_dry_run_admits_hip_stage_bundles(
    tmp_path, capsys, model_type, recipe
):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": model_type}))
    report = _dry_run(
        capsys, model, "--backend", "hip", "--stages", "--precision", "float32"
    )
    assert report["execution_path"] == "bundle"
    assert report["artifact_recipe"] == recipe


def test_prepare_model_dispatches_hip_foundation_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prepare,
        "_prepare_foundation_pipeline",
        lambda *args, **kwargs: (["r0_forward"], [Path("/fake/r0.hsaco")]),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = prepare_model(model, backend="hip", stages=True, precision="float32")
    assert report.execution_path == "bundle"
    assert report.artifacts == [Path("/fake/r0.hsaco")]


def test_prepare_model_dispatches_hip_mh1_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prepare,
        "_prepare_mh1_stages",
        lambda *args, **kwargs: (
            ["r0_forward"],
            [Path("/fake/r0.hsaco")],
            {"r0_forward": "baseline"},
            [],
        ),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = prepare_model(model, backend="hip", stages=True)
    assert report.execution_path == "bundle"
    assert report.artifacts == [Path("/fake/r0.hsaco")]


def test_prepare_model_refuses_an_unknown_execution_profile(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    with pytest.raises(ValueError, match="execution_profile must be"):
        prepare_model(model, stages=True, execution_profile="turbo")


def test_prepare_cli_dry_run_reports_the_explicit_bundle_recipe(tmp_path, capsys):
    """The profile is provenance; the bundle recipe is the explicit stage path."""

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    report = _dry_run(capsys, model, "--stages", "--execution-profile", "speed")
    assert report["execution_profile"] == "speed"
    assert report["artifact_recipe"] == "mh1-host-bundle"
    from symmetrix.mh1_pipeline_stages import DEFAULT_STAGE_VARIANTS

    assert report["stage_variants"] == dict(DEFAULT_STAGE_VARIANTS)


def test_prepare_cli_dry_run_reports_the_mh0_whole_module_route(tmp_path, capsys):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = _dry_run(capsys, model)
    assert report["execution_path"] == "whole-module"
    assert report["stages"] == ["R1"]
    assert report["stage_variants"] == {}
    assert report["artifact_recipe"] == "mh0-whole-module"


def test_prepare_cli_dry_run_reports_the_mh0_bundle_recipe(tmp_path, capsys):
    from symmetrix.foundation_pipeline_stages import (
        DEFAULT_STAGE_VARIANTS,
        HOST_STAGE_VARIANTS,
        STAGE_ORDER,
    )

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = _dry_run(capsys, model, "--stages")
    assert report["execution_path"] == "bundle"
    assert report["stages"] == list(STAGE_ORDER)
    assert report["artifact_recipe"] == "mh0-foundation-bundle"
    assert report["stage_variants"] == dict(HOST_STAGE_VARIANTS)
    assert report["stage_variants"] != dict(DEFAULT_STAGE_VARIANTS)


def test_prepare_cli_passes_the_execution_profile_to_the_api(
    tmp_path, monkeypatch, capsys
):
    from symmetrix.cli import main as cli

    calls = {}

    def fake_prepare(model_path, *, backend, precision, stages, execution_profile=None):
        calls["execution_profile"] = execution_profile
        calls["stages"] = stages
        return prepare.PrepareReport(
            model_type="MACE_Nonlinear",
            pipeline="mh1",
            stages=["r0_forward"],
            artifacts=[Path("/fake/r0.so")],
            execution_path="bundle",
            stage_variants={"r0_forward": "baseline"},
            pending_slots=[],
            execution_profile=execution_profile,
            artifact_recipe="mh1-host-bundle-speed",
        )

    monkeypatch.setattr("symmetrix.prepare.prepare_model", fake_prepare)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    status = cli.main(
        ["prepare", str(model), "--stages", "--execution-profile", "speed"]
    )
    captured = capsys.readouterr()
    assert status == 0, captured.err
    report = json.loads(captured.out)
    assert calls == {"execution_profile": "speed", "stages": True}
    assert report["execution_profile"] == "speed"
    assert report["artifact_recipe"] == "mh1-host-bundle-speed"
    assert report["stage_variants"] == {"r0_forward": "baseline"}
    assert report["artifacts"] == ["/fake/r0.so"]


def test_prepare_mace_whole_module_route_uses_its_own_cell_recipe(
    tmp_path, monkeypatch
):
    """A non-MH1 prepare resolves its own cell, not a synthetic MH1 one."""

    monkeypatch.setattr(
        prepare,
        "_prepare_r1_artifact",
        lambda *args, **kwargs: (["R1"], [Path("/fake/r1.so")]),
    )
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    report = prepare_model(model, execution_profile="speed")
    assert report.execution_path == "whole-module"
    assert report.execution_profile == "speed"
    assert report.artifact_recipe == "mh0-whole-module"
    assert report.stage_variants == {}


def test_prepare_stage_bundle_refuses_without_an_admitted_bundle_recipe():
    """A family/backend with no admitted stage-bundle recipe refuses by name.

    The device backends now admit ``MACE_Polar``'s backbone recipe; the
    refusal is pinned on the compiler-free ``serial`` evaluator, which has no
    staged route at all, so no stage bundle may be built there and no
    registry default is substituted.
    """

    with pytest.raises(ValueError) as caught:
        prepare._stage_selection("MACE_Polar", "serial")
    message = str(caught.value)
    assert "no admitted stage-bundle recipe" in message
    assert "MACE_Polar" in message
    assert "'serial'" in message
    for backend in ("host", "cuda", "hip"):
        assert prepare._stage_selection("MACE_Polar", backend)[0] == (
            "polar-mh1-backbone-bundle"
        )


def test_prepare_requires_the_native_prepare_engine(tmp_path, monkeypatch):
    """The public API never falls back to the legacy Python renderer."""

    monkeypatch.setenv("SYMMETRIX_JIT_PREPARE_BACKEND", "python")
    monkeypatch.setattr(
        prepare,
        "_prepare_r1_artifact",
        lambda *args, **kwargs: pytest.fail("no artifact may be prepared"),
    )
    monkeypatch.setattr(
        prepare,
        "_prepare_foundation_pipeline",
        lambda *args, **kwargs: pytest.fail("no foundation bundle may be built"),
    )
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "cache"))
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE"}))
    with pytest.raises(RuntimeError, match="native prepare engine"):
        prepare_model(model, stages=True)
    assert not (tmp_path / "cache").exists()
    assert list(tmp_path.iterdir()) == [model]


def test_prepare_cli_dry_run_admits_the_cuda_mh1_stage_recipe(tmp_path, capsys):
    from symmetrix.cli import main as cli

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model_type": "MACE_Nonlinear"}))
    status = cli.main(
        [
            "prepare",
            str(model),
            "--stages",
            "--backend",
            "cuda",
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()
    assert status == 0, captured.err
    report = json.loads(captured.out)
    assert report["execution_path"] == "bundle"
    assert report["artifact_recipe"] == "mh1-host-bundle"
    assert len(report["stages"]) == 17
