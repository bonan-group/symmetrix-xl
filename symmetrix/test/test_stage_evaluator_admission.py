"""Native evaluator surface and family admission for staged pipelines."""

from __future__ import annotations

import json

import pytest
import symmetrix

from test_mh1 import _make_generalized_mh1, mace_import_error


def test_mh0_stage_binding_surface_exists():
    evaluator = symmetrix.MACEKokkosFloat
    for name in (
        "_set_direct_foundation_pipeline",
        "_load_foundation_pipeline_bundle",
        "direct_foundation_pipeline_requested",
        "foundation_pipeline_ready",
        "foundation_pipeline_report",
    ):
        assert hasattr(evaluator, name), name


def test_mh1_stage_binding_surface_exists():
    evaluator = symmetrix.MACENonlinearKokkosFloat
    for name in (
        "_load_mh1_pipeline_bundle",
        "mh1_pipeline_bundle_ready",
        "mh1_pipeline_module_count",
        "set_mh1_pipeline_walk",
        "mh1_pipeline_walk",
    ):
        assert hasattr(evaluator, name), name


@pytest.mark.skipif(mace_import_error is not None, reason="mace-torch is required")
def test_bundle_loading_does_not_change_whole_module_default(tmp_path):
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    if symmetrix._kokkos_default_execution_space() not in ("OpenMP", "Serial"):
        pytest.skip("host MH1 bundle qualification requires a host backend")
    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    path = tmp_path / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    calculator = symmetrix.Symmetrix(str(path), streamed_edges="direct")
    assert calculator.evaluator.mh1_pipeline_walk == "whole-module"

    from mh1_pipeline_flip_utils import configure_mh1_bundle

    configure_mh1_bundle(calculator, path)
    assert calculator.evaluator.mh1_pipeline_bundle_ready
    assert calculator.evaluator.mh1_pipeline_walk == "whole-module"
    calculator.evaluator.set_mh1_pipeline_walk("native")
    assert calculator.evaluator.mh1_pipeline_walk == "native"


@pytest.mark.skipif(mace_import_error is not None, reason="mace-torch is required")
def test_one_layer_mh1_rejects_malformed_bundle(tmp_path):
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]), num_interactions=1)
    path = tmp_path / "variable.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    evaluator = symmetrix.MACENonlinearKokkos(str(path))
    with pytest.raises(ValueError, match="mh1 pipeline bundle must be an object"):
        evaluator._load_mh1_pipeline_bundle([], {}, {})


@pytest.mark.skipif(mace_import_error is not None, reason="mace-torch is required")
def test_mh1_bundle_load_admits_the_polar_schema_and_refuses_a_malformed_bundle(
    tmp_path,
):
    """The polar backbone mounts the MH-1 stage set, so its request is admitted.

    The polar family's layers now carry their own channel widths (the
    released-shaped fixture is 512 then 128), so this evaluator admits the
    MH-1 stage schema and the two-layer request where it used to refuse the
    schema by name. The refusal that remains is the bundle admission's own: a
    bundle must be a declared object, never a bare list, so a request the
    loader cannot admit still fails closed before any stage is loaded.
    """

    from polar_mh1_backbone_fixture import build_polar_mh1_backbone_definition

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    data = build_polar_mh1_backbone_definition()
    path = tmp_path / "polar.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    evaluator = symmetrix.MACEPolarKokkosFloat(str(path))
    with pytest.raises(ValueError, match="mh1 pipeline bundle must be an object"):
        evaluator._load_mh1_pipeline_bundle([], {}, {})
