"""Calculator forwarding of the selected recipe to source-keyed stage lookup.

These pin the runtime consumer slice: the calculator resolves the explicit
MH-1 stage recipe to its complete concrete variant map, forwards that map to
the shared source-keyed lookup, loads the returned per-stage records without a
bundle manifest or a second compile, and refuses a package-only miss by name.
The whole-module owner stays the default; nothing here promotes the staged
route.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from symmetrix import calculator
from symmetrix.mh1_pipeline_stages import stage_order
from symmetrix.policy import (
    PolicyAdmissionError,
    concrete_stage_variants,
    explicit_stage_recipe,
    resolve_policy,
)

HEX64 = "a" * 64


class _Evaluator:
    r_cut = 4.0
    mh1_pipeline_bundle_ready = True
    mh1_pipeline_table_generation = 7

    def __init__(self):
        self.reduction = object()

    def _mh1_walk_model_reduction(self):
        return self.reduction


def _bundle_calculator(*, compile_policy="prepare-on-miss"):
    resolution = resolve_policy("MACE_Nonlinear", "host", "float32")
    recipe = explicit_stage_recipe("MACE_Nonlinear", "host")
    assert recipe is not None
    calculator_under_test = calculator.Symmetrix.__new__(calculator.Symmetrix)
    calculator_under_test.policy_resolution = replace(
        resolution, compile_policy=compile_policy
    )
    # ``__init__`` sets the family before it reaches the staged lookup, and
    # the mounted-family gate reads it to decide whether the bundle is this
    # family's own backbone or the MH-1 compute dispatch.
    calculator_under_test._native_model_type = "MACE_Nonlinear"
    calculator_under_test.staged_recipe = recipe.id
    calculator_under_test.staged_stage_variants = dict(concrete_stage_variants(recipe))
    calculator_under_test.mh1_pipeline_walk = calculator._MH1_WALK_PYTHON
    calculator_under_test.evaluator = _Evaluator()
    # A calculator built through ``__new__`` still carries the runtime scalar
    # width its ``__init__`` would have set; the staged lookup and the walk
    # preparation both read it.
    calculator_under_test._kernel_launch_dtype = resolution.precision
    calculator_under_test.jit_status = "unresolved"
    calculator_under_test.jit_reason = None
    calculator_under_test.jit_artifact_id = None
    calculator_under_test.jit_variant_id = None
    calculator_under_test._mh1_pipeline_bundle_source = None
    calculator_under_test._mh1_pipeline_active = False
    calculator_under_test._mh1_pipeline_records = {}
    calculator_under_test._mh1_pipeline_model_data = None
    calculator_under_test._mh1_pipeline_target = None
    calculator_under_test._mh1_pipeline_generation = 0
    calculator_under_test._mh1_pipeline_preparation = None
    calculator_under_test._mh1_pipeline_native = None
    calculator_under_test.execution_mh1_node_state_policy = "full-retention-v1"
    # The staged lookup retires any retained session; a calculator built
    # through ``__new__`` carries that state as these explicit nulls.
    calculator_under_test._mh1_session = None
    calculator_under_test._mh1_session_pipeline = None
    calculator_under_test._mh1_session_identity = None
    calculator_under_test._mh1_session_thread = None
    calculator_under_test._mh1_pipeline_prepared = None
    calculator_under_test._mh1_pipeline_packet_extents = None
    return calculator_under_test, resolution, recipe


def _ready_selection(source, stages, *, build_status=None):
    statuses = dict(build_status or {})
    return {
        "status": "ready",
        "source": source,
        "policy": {},
        "resolution": {},
        "lookup": {
            "status": "ready",
            "source": source,
            "outcomes": [
                {
                    "stage": stage,
                    "source": source,
                    "status": statuses.get(
                        stage, "built" if source == "compiled" else "cached"
                    ),
                    "record": {
                        "stage": stage,
                        "stage_fingerprint": f"fp-{stage}",
                        "so_sha256": HEX64,
                        "cache_key": HEX64,
                        "build_status": statuses.get(
                            stage, "built" if source == "compiled" else "cached"
                        ),
                    },
                    "failed": False,
                }
                for stage in stages
            ],
        },
    }


def _patch_configuration(monkeypatch, tmp_path):
    from symmetrix import jit
    from symmetrix import mace_nonlinear_execution_contract
    from symmetrix import mh1_pipeline_artifact as artifact
    from symmetrix import mh1_pipeline_topology as topology
    from symmetrix import mh1_pipeline_walk as walk

    captured = {"lookup": [], "load": [], "prepare": []}
    package_root = tmp_path / "package"
    cache_root = tmp_path / "cache"

    monkeypatch.setattr(jit, "stage_package_roots", lambda: (package_root,))
    monkeypatch.setattr(jit, "jit_cache_root", lambda *a, **k: cache_root)
    monkeypatch.setattr(
        mace_nonlinear_execution_contract,
        "make_execution_mh1_v4_contract",
        lambda model: {},
    )
    monkeypatch.setattr(topology, "mh1_packet_extents", lambda contract: {"layers": 2})
    monkeypatch.setattr(topology, "mh1_model_extents", lambda model: {})

    def fake_prepare_walk(model, *, precision, reduction):
        captured["prepare"].append((precision, reduction))
        return SimpleNamespace(layouts=())

    monkeypatch.setattr(walk, "prepare_walk", fake_prepare_walk)

    def fake_resolve(model_data, **kwargs):
        captured["lookup"].append(kwargs)
        return _ready_selection("package", list(stage_order()))

    def fake_load(evaluator, bundle, packet, model, *, return_manifest=True):
        assert return_manifest is False
        captured["load"].append((bundle, packet, model))

    monkeypatch.setattr(artifact, "resolve_mh1_stage_set_bundle", fake_resolve)
    monkeypatch.setattr(topology, "load_mh1_pipeline_bundle", fake_load)
    return captured, cache_root, package_root


def test_calculator_forwards_the_explicit_recipe_map_to_lookup(monkeypatch, tmp_path):
    calculator_under_test, _resolution, recipe = _bundle_calculator()
    captured, cache_root, _package_root = _patch_configuration(monkeypatch, tmp_path)
    expected = dict(concrete_stage_variants(recipe))
    assert set(expected) == set(stage_order())

    calculator_under_test._configure_mh1_pipeline_bundle(
        model_data={}, model_identity=HEX64, target="host"
    )

    lookup = captured["lookup"][0]
    assert lookup["stage_variants"] == expected
    assert lookup["compile_policy"] == "prepare-on-miss"
    assert lookup["target"] == "host"
    assert lookup["precision"] == "float32"
    assert lookup["cache_root"] == cache_root
    assert captured["load"], "a ready lookup must load its records"
    assert captured["prepare"] == [
        ("float32", calculator_under_test.evaluator.reduction)
    ]
    assert calculator_under_test._mh1_pipeline_bundle_source == "package"
    assert calculator_under_test._mh1_pipeline_active is True
    assert calculator_under_test.jit_artifact_id.startswith("mh1-pipeline-bundle-")


def test_ready_lookup_loads_without_a_second_compile(monkeypatch, tmp_path):
    calculator_under_test, _resolution, _recipe = _bundle_calculator()
    captured, _cache_root, _package_root = _patch_configuration(monkeypatch, tmp_path)

    calculator_under_test._configure_mh1_pipeline_bundle(
        model_data={}, model_identity=HEX64, target="host"
    )

    assert len(captured["load"]) == 1
    bundle, _packet, _model = captured["load"][0]
    assert [record["stage"] for record in bundle["stages"]] == list(stage_order())
    for record in bundle["stages"]:
        assert record["artifact_sha256"] == HEX64
    assert calculator_under_test.jit_status == "cached"


def test_mixed_selection_preserves_per_record_build_status(monkeypatch, tmp_path):
    from symmetrix import mh1_pipeline_artifact as artifact

    calculator_under_test, _resolution, _recipe = _bundle_calculator()
    captured, _cache_root, _package_root = _patch_configuration(monkeypatch, tmp_path)
    stages = list(stage_order())
    mixed = _ready_selection(
        "mixed",
        stages,
        build_status={stages[0]: "built", stages[1]: "cached"},
    )

    monkeypatch.setattr(artifact, "resolve_mh1_stage_set_bundle", lambda *a, **k: mixed)

    calculator_under_test._configure_mh1_pipeline_bundle(
        model_data={}, model_identity=HEX64, target="host"
    )

    assert captured["load"], "a mixed selection still loads its records"
    assert calculator_under_test._mh1_pipeline_bundle_source == "mixed"
    assert calculator_under_test.jit_status == "built"


def test_package_only_miss_is_loud_naming_cell_target_and_roots(monkeypatch, tmp_path):
    from symmetrix import mh1_pipeline_artifact as artifact

    calculator_under_test, resolution, _recipe = _bundle_calculator(
        compile_policy="package-only"
    )
    captured, cache_root, package_root = _patch_configuration(monkeypatch, tmp_path)

    def failed_lookup(model_data, **kwargs):
        return {
            "status": "failed",
            "source": "",
            "policy": {},
            "resolution": {},
            "lookup": {"diagnostics": ["no candidate"], "reason": "miss"},
            "reason": "no source-keyed stage candidate matches",
        }

    monkeypatch.setattr(artifact, "resolve_mh1_stage_set_bundle", failed_lookup)
    with pytest.raises(PolicyAdmissionError) as error:
        calculator_under_test._configure_mh1_pipeline_bundle(
            model_data={}, model_identity=HEX64, target="host"
        )
    message = str(error.value)
    assert resolution.cell_id in message
    assert "'host'" in message
    assert str(package_root) in message
    assert str(cache_root) in message
    assert "package-only" in message
    assert not captured["load"]
    assert not captured["prepare"]
    assert calculator_under_test._mh1_pipeline_active is False
