"""Public Pipeline sessions and source overrides over the native cursors."""

from __future__ import annotations

import hashlib
import json
import operator
import threading
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

import conftest
from symmetrix import symmetrix as native
from symmetrix.jit import default_jit_cache_root
from symmetrix.pipeline import Pipeline, PipelineSession
from symmetrix.pipeline_artifacts import (
    MACEFIELD_NATIVE_ONLY,
    _loaded_pipeline_target,
    validate_target_precision,
)


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    directory = tmp_path_factory.mktemp("pipeline-two-layer")
    return _write_model(directory, "model", _pipeline_capture_model())


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    directory = tmp_path_factory.mktemp("pipeline-single-layer")
    return _write_model(directory, "model", _executable_single_layer_model())


@pytest.fixture(scope="module")
def mh1_path(tmp_path_factory):
    from test_mh1 import _make_generalized_mh1
    from test_mh1_pipeline_forward import QUALIFIED_SHAPE

    directory = tmp_path_factory.mktemp("pipeline-mh1")
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    return _write_model(directory, "model", data)


@pytest.fixture(scope="module")
def macefield_path(tmp_path_factory, macefield_model_path):
    from symmetrix.extract_mace_data import extract_mace_data

    directory = tmp_path_factory.mktemp("pipeline-macefield")
    data = extract_mace_data(
        macefield_model_path, species=[7, 13], head="mp-dielectric"
    )
    return _write_model(directory, "model", data)


@pytest.fixture
def cache_root(tmp_path):
    root = tmp_path / "cache"
    root.mkdir(mode=0o700)
    return root


def _atoms(two_layer=True):
    if two_layer:
        return Atoms(
            "OH2",
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            cell=[12.0, 12.0, 12.0],
            pbc=True,
        )
    return Atoms(
        "SiH2",
        positions=[[0.0, 0.0, 0.0], [1.48, 0.0, 0.0], [-0.37, 1.43, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _macefield_atoms():
    from ase.build import bulk

    return bulk("AlN", "wurtzite", a=3.112, c=4.982)


def _pipeline(path, cache_root, **kwargs):
    target = _loaded_pipeline_target()
    return Pipeline(
        path, target=target, precision="float32", cache_root=cache_root, **kwargs
    )


def _native_compare(reference, development, policy=None, fields=None):
    return development._cursor.compare(
        reference._cursor.capture_state(), policy, fields
    )


# -- configuration ---------------------------------------------------------


def test_override_requires_exactly_one_source_form(two_layer_path, cache_root):
    pipeline = _pipeline(two_layer_path, cache_root)
    with pytest.raises(ValueError, match="exactly one source form"):
        pipeline.override_stage("r0_forward")
    with pytest.raises(ValueError, match="exactly one source form"):
        pipeline.override_stage("r0_forward", source="x.cu", source_text="// text")


def test_unknown_and_native_only_stages_fail_by_name(
    two_layer_path, macefield_path, cache_root
):
    pipeline = _pipeline(two_layer_path, cache_root)
    with pytest.raises(ValueError, match="unknown or route-invalid stage"):
        pipeline.override_stage("not_a_stage", source_text="// text")
    field_pipeline = _pipeline(macefield_path, cache_root)
    with pytest.raises(ValueError, match="native MACEField H1 transition"):
        field_pipeline.override_stage("field_composition", source_text="// text")
    with pytest.raises(ValueError, match="valid stages"):
        field_pipeline.override_stage("h1_product_forward", source_text="// text")


def test_override_requires_owner_private_task_cache(two_layer_path):
    pipeline = Pipeline(two_layer_path, target="host", precision="float32")
    with pytest.raises(ValueError, match="requires an explicit"):
        pipeline.override_stage("r0_forward", source_text="// text")
    production = default_jit_cache_root()
    pipeline = Pipeline(
        two_layer_path,
        target="host",
        precision="float32",
        cache_root=production,
    )
    with pytest.raises(ValueError, match="production cache root"):
        pipeline.override_stage("r0_forward", source_text="// text")


def test_unknown_target_and_precision_fail_at_preparation(two_layer_path, cache_root):
    # A well-formed sm_<arch> spelling is a valid CUDA target that this host
    # build simply does not serve; the malformed spelling is the unknown one.
    bad_target = Pipeline(
        two_layer_path, target="cuda", precision="float32", cache_root=cache_root
    )
    with pytest.raises(ValueError, match="unknown pipeline target"):
        bad_target.prepare(_atoms())
    well_formed_unavailable = Pipeline(
        two_layer_path, target="sm_999", precision="float32", cache_root=cache_root
    )
    with pytest.raises(ValueError, match="does not match the loaded backend"):
        well_formed_unavailable.prepare(_atoms())
    bad_precision = Pipeline(
        two_layer_path, target="host", precision="float16", cache_root=cache_root
    )
    with pytest.raises(ValueError, match="unknown pipeline precision"):
        bad_precision.prepare(_atoms())
    wrong_target = (
        "host" if native._kokkos_default_execution_space() == "Cuda" else "sm_120"
    )
    wrong_backend = Pipeline(
        two_layer_path, target=wrong_target, precision="float32", cache_root=cache_root
    )
    with pytest.raises(ValueError, match="does not match the loaded backend"):
        wrong_backend.prepare(_atoms())


def test_gfx_target_on_cpu_names_the_host_target(
    two_layer_path, cache_root, monkeypatch
):
    monkeypatch.setattr(native, "_kokkos_is_initialized", lambda: True)
    monkeypatch.setattr(native, "_kokkos_default_execution_space", lambda: "OpenMP")
    pipeline = Pipeline(
        two_layer_path, target="gfx1151", precision="float32", cache_root=cache_root
    )

    with pytest.raises(ValueError, match="does not match the loaded backend") as caught:
        pipeline.prepare(_atoms())

    assert "pipeline target 'gfx1151'" in str(caught.value)
    assert "use target 'host'" in str(caught.value)


def test_unknown_gfx_target_names_the_target_and_expected_vocabulary(
    two_layer_path, cache_root
):
    pipeline = Pipeline(
        two_layer_path, target="gfx_bad", precision="float32", cache_root=cache_root
    )

    with pytest.raises(ValueError, match="unknown pipeline target") as caught:
        pipeline.prepare(_atoms())

    message = str(caught.value)
    assert "gfx_bad" in message
    assert "'sm_<arch>'" in message
    assert "'gfx<arch>'" in message


def test_open_gfx_target_matches_loaded_hip_backend(
    two_layer_path, cache_root, monkeypatch
):
    monkeypatch.setattr(native, "_kokkos_is_initialized", lambda: True)
    monkeypatch.setattr(native, "_kokkos_default_execution_space", lambda: "Hip")
    monkeypatch.setattr(
        native, "_backend_build_info", lambda: {"architecture": "gfx950"}
    )
    pipeline = Pipeline(
        two_layer_path, target="gfx950", precision="float32", cache_root=cache_root
    )

    assert validate_target_precision(pipeline._route, "gfx950", "float32") == (
        "gfx950",
        "float32",
    )


def test_sm_target_on_hip_names_the_loaded_gfx_target(
    two_layer_path, cache_root, monkeypatch
):
    monkeypatch.setattr(native, "_kokkos_is_initialized", lambda: True)
    monkeypatch.setattr(native, "_kokkos_default_execution_space", lambda: "Hip")
    monkeypatch.setattr(
        native, "_backend_build_info", lambda: {"architecture": "gfx1151"}
    )
    pipeline = Pipeline(
        two_layer_path, target="sm_120", precision="float32", cache_root=cache_root
    )

    with pytest.raises(ValueError, match="does not match the loaded backend") as caught:
        pipeline.prepare(_atoms())

    message = str(caught.value)
    assert "pipeline target 'sm_120'" in message
    assert "loaded backend 'Hip'" in message
    assert "use target 'gfx1151'" in message


def test_gfx_session_reports_the_gfx_backend():
    session = object.__new__(PipelineSession)
    session._pipeline = type("ConfiguredPipeline", (), {"target": "gfx1151"})()

    assert session.target_backend() == "gfx1151"


def test_configuration_freezes_but_sessions_stay_independent(
    two_layer_path, cache_root
):
    pipeline = _pipeline(two_layer_path, cache_root)
    first = pipeline.prepare(_atoms())
    try:
        assert pipeline.frozen is True
        with pytest.raises(RuntimeError, match="frozen"):
            pipeline.override_stage("r0_forward", source_text="// text")
        second = pipeline.prepare(_atoms())
        try:
            assert first is not second
            first.step()
            assert first.position == "active_stream"
            assert second.position == "initial"
            second.step()
            assert second.position == "active_stream"
            assert first.position == "active_stream"
            assert first._cursor is not second._cursor
            assert first._handle.evaluator is not second._handle.evaluator
        finally:
            second.close()
    finally:
        first.close()


def test_latest_override_wins_before_freeze(two_layer_path, cache_root):
    plain = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        body = _production_source(plain, "r0_forward")
    finally:
        plain.close()
    marker = "// SYMMETRIX_STAGE_METADATA_BEGIN"
    head, _, tail = body.partition(marker)
    first = f"{head}// first pending candidate\n{marker}{tail}"
    second = f"{head}// second pending candidate\n{marker}{tail}"
    pipeline = _pipeline(two_layer_path, cache_root)
    pipeline.override_stage("r0_forward", source_text=first)
    pipeline.override_stage("r0_forward", source_text=second)
    session = pipeline.prepare(_atoms())
    try:
        info = session.artifact_info("r0_forward")
        assert info["source_origin"] == "override"
        assert info["source_sha256"] == hashlib.sha256(second.encode()).hexdigest()
    finally:
        session.close()


# -- session lifecycle -----------------------------------------------------


def test_step_run_until_and_stop_iteration(two_layer_path, cache_root):
    session = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        assert session.position == "initial"
        report = session.step()
        assert report.checkpoint == "active_stream"
        assert session.position == "active_stream"
        with pytest.raises(ValueError, match="advance only"):
            session.run_until("active_stream")
        with pytest.raises(ValueError, match="unknown pipeline checkpoint"):
            session.run_until("not_a_checkpoint")
        session.run_until("readout")
        assert session.position == "readout"
        session.run_until("finalize")
        assert session.finished is True
        with pytest.raises(StopIteration):
            session.step()
        with pytest.raises(StopIteration):
            session.step()
    finally:
        session.close()


def test_run_until_refuses_before_native_work(two_layer_path, cache_root):
    session = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        before = session.position
        with pytest.raises(ValueError):
            session.run_until("nope")
        assert session.position == before
        session.run_until("zbl")
        with pytest.raises(ValueError):
            session.run_until("active_stream")
        assert session.position == "zbl"
    finally:
        session.close()


def test_reset_reuses_artifacts_and_model_tables(two_layer_path, cache_root):
    session = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        info = session.artifact_info("r0_forward")
        session.run_until("readout")
        session.reset()
        assert session.position == "initial"
        assert session.finished is False
        assert session.artifact_info("r0_forward") == info
        session.run_until("readout")
        assert session.position == "readout"
        assert session.artifact_info("r0_forward") == info
    finally:
        session.close()


def test_context_manager_and_after_close_failures(two_layer_path, cache_root):
    pipeline = _pipeline(two_layer_path, cache_root)
    with pipeline.prepare(_atoms()) as session:
        session.step()
        assert session.position == "active_stream"
    with pytest.raises(RuntimeError, match="closed"):
        _ = session.position
    with pytest.raises(RuntimeError, match="closed"):
        session.step()
    session.close()
    session.close()


def test_session_is_thread_confined(two_layer_path, cache_root):
    session = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    failures = []

    def worker():
        try:
            session.step()
        except Exception as error:  # noqa: BLE001 - asserted below
            failures.append(error)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    try:
        assert len(failures) == 1
        assert "confined to the thread" in str(failures[0])
        assert session.position == "initial"
    finally:
        session.close()


# -- artifacts and state summaries ----------------------------------------


def test_artifact_provenance_and_generation(two_layer_path, cache_root):
    session = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        info = session.artifact_info("r0_forward")
        assert info["stage"] == "r0_forward"
        assert info["source_origin"] == "renderer"
        assert len(info["source_sha256"]) == 64
        assert len(info["artifact_sha256"]) == 64
        assert info["variant"] == "baseline"
        assert info["target"] == session.target_backend()
        assert info["cache_key"]
        assert info["generation"] > 0
        summary = session.state_summary()
        assert summary["route"] == "two_layer"
        assert summary["checkpoint"] == "initial"
        assert summary["generation"]["artifacts"]["r0_forward"] == info["generation"]
    finally:
        session.close()


def test_macefield_native_only_transitions_are_inspectable_not_artifacts(
    macefield_path, cache_root
):
    session = _pipeline(macefield_path, cache_root).prepare(
        _macefield_atoms(), electric_field=np.array([0.01, -0.02, 0.03])
    )
    try:
        assert session.state_summary()["route"] == "macefield"
        summary = session.state_summary()
        assert set(summary["native_only_transitions"]) == set(
            MACEFIELD_NATIVE_ONLY & set(session.checkpoints)
        )
        for name in MACEFIELD_NATIVE_ONLY & set(session.checkpoints):
            with pytest.raises(ValueError, match="native MACEField H1 transition"):
                session.artifact_info(name)
    finally:
        session.close()


@pytest.mark.host
def test_host_state_array_is_read_only_and_stale_after_step_or_reset(
    two_layer_path, cache_root
):
    from symmetrix.pipeline import StaleStateViewError

    session = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        session.run_until("readout")
        summary = session.state_summary()
        name = "node_energies"
        assert name in summary["valid_fields"]
        view = session.state_array(name)
        assert view.flags.writeable is False
        assert tuple(view.shape) == tuple(summary["valid_fields"][name]["shape"])
        expected = np.array(view, copy=True)
        durable = np.asarray(view)
        assert np.all(np.isfinite(expected))
        with pytest.raises(ValueError, match="copy=False"):
            np.array(view, copy=False)
        np.testing.assert_array_equal(np.negative(view), -expected)
        np.testing.assert_array_equal(-view, -expected)
        alias = view.astype(view.dtype, copy=False)
        matrix = view.reshape(1, -1)
        transposed = matrix.T
        np.testing.assert_array_equal(np.asarray(alias), expected)
        np.testing.assert_array_equal(np.asarray(matrix), expected.reshape(1, -1))
        assert transposed.shape == (expected.size, 1)
        np.testing.assert_allclose(view.sum(), expected.sum())
        piece = view[: max(1, len(view) // 2)]
        np.testing.assert_array_equal(np.asarray(piece), expected[: len(piece)])
        assert view.tolist()
        session.step()
        np.testing.assert_array_equal(durable, expected)
        with pytest.raises(StaleStateViewError, match="stale"):
            np.asarray(view)
        with pytest.raises(StaleStateViewError, match="stale"):
            np.array(view)
        with pytest.raises(StaleStateViewError, match="stale"):
            np.negative(view)
        with pytest.raises(StaleStateViewError, match="stale"):
            operator.neg(view)
        with pytest.raises(StaleStateViewError, match="stale"):
            view.sum()
        for retained in (alias, matrix, transposed):
            with pytest.raises(StaleStateViewError, match="stale"):
                np.asarray(retained)
        with pytest.raises(StaleStateViewError, match="stale"):
            np.asarray(piece)
        with pytest.raises(StaleStateViewError, match="stale"):
            piece.copy()
        session.reset()
        session.run_until("readout")
        second = session.state_array(name)
        session.reset()
        with pytest.raises(StaleStateViewError, match="stale"):
            np.asarray(second)
    finally:
        session.close()


@pytest.mark.host
def test_host_state_array_is_stale_after_cursor_replacement(two_layer_path, cache_root):
    from symmetrix.pipeline import StaleStateViewError

    atoms = _atoms()
    with _pipeline(two_layer_path, cache_root).prepare(atoms) as session:
        session.evaluate(atoms, neighbor_backend="host")
        view = session.state_array("node_energies")
        alias = view[:]
        cursor = session._cursor
        token = cursor._state_field_token()

        atoms.numbers[0] = 1
        session.evaluate(atoms, neighbor_backend="host")

        assert session._cursor is not cursor
        assert session._cursor._state_field_token() == token
        assert np.all(np.isfinite(np.asarray(session.state_array("node_energies"))))
        for stale in (view, alias):
            with pytest.raises(StaleStateViewError, match="stale"):
                np.asarray(stale)


def test_state_array_rejects_unknown_and_invalid_fields(two_layer_path, cache_root):
    session = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        with pytest.raises(ValueError, match="unknown|invalid"):
            session.state_array("not_a_field")
        with pytest.raises(ValueError, match="invalid"):
            session.state_array("node_energies")
        with pytest.raises(ValueError):
            session.state_array("")
    finally:
        session.close()


@pytest.mark.skipif(
    native._kokkos_default_execution_space() != "Cuda",
    reason="CUDA one-field copy requires the sm_120 backend",
)
def test_cuda_state_array_copies_only_one_field(macefield_path, cache_root):
    session = Pipeline(
        macefield_path, target="sm_120", precision="float32", cache_root=cache_root
    ).prepare(_macefield_atoms(), electric_field=np.array([0.01, -0.02, 0.03]))
    try:
        session.run_until("readout")
        summary = session.state_summary()
        name = "node_energies"
        view = session.state_array(name)
        assert view.flags.writeable is False
        assert tuple(view.shape) == tuple(summary["valid_fields"][name]["shape"])
        expected = np.array(view, copy=True)
        assert np.all(np.isfinite(expected))
        session.step()
        # A CUDA inspection copy is independent of the next transition.
        np.testing.assert_array_equal(np.asarray(view), expected)
    finally:
        session.close()


# -- global electric field ------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        np.array([0.1, 0.2], dtype=np.float64),
        np.zeros((2, 3), dtype=np.float64),
        np.array([0.1, np.nan, 0.3], dtype=np.float64),
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
    ],
)
def test_macefield_rejects_malformed_fields(macefield_path, cache_root, value):
    pipeline = _pipeline(macefield_path, cache_root)
    with pytest.raises(ValueError):
        pipeline.prepare(_macefield_atoms(), electric_field=value)


def test_non_field_route_rejects_a_field(two_layer_path, cache_root):
    pipeline = _pipeline(two_layer_path, cache_root)
    with pytest.raises(ValueError, match="field-free"):
        pipeline.prepare(_atoms(), electric_field=np.zeros(3))


def test_macefield_none_is_zero_field_and_reset_clears_adjoint(
    macefield_path, cache_root
):
    pipeline = _pipeline(macefield_path, cache_root)
    session = pipeline.prepare(_macefield_atoms())
    try:
        assert session.position == "initial"
        session.run_until("finalize")
        summary = session.state_summary()
        assert "electric_field_adj" in summary["valid_fields"]
        session.reset()
        assert session.position == "initial"
        assert session.state_summary()["valid_fields"] == {}
    finally:
        session.close()


def test_macefield_different_field_needs_a_new_session(macefield_path, cache_root):
    pipeline = _pipeline(macefield_path, cache_root)
    first = pipeline.prepare(
        _macefield_atoms(), electric_field=np.array([0.01, 0.0, 0.0])
    )
    second = pipeline.prepare(
        _macefield_atoms(), electric_field=np.array([0.0, 0.02, 0.0])
    )
    try:
        assert first is not second
        assert first._field is not second._field
        assert not np.shares_memory(first._field, second._field)
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda model: model.update(num_interactions=1, has_field_coupling=True),
            "single-layer field coupling",
        ),
        (
            lambda model: model.update(has_field_coupling=False),
            "family and field flags disagree",
        ),
    ],
)
def test_family_field_flag_disagreement_is_refused(
    two_layer_path, tmp_path, mutation, message
):
    model = json.loads(two_layer_path.read_text())
    mutation(model)
    if message.startswith("family"):
        model["model_type"] = "MACEField"
    path = _write_model(tmp_path, "mutated", model)
    with pytest.raises(ValueError, match=message):
        Pipeline(path, target="host", precision="float32")


def test_nonlinear_field_coupling_is_refused(mh1_path, tmp_path):
    model = json.loads(mh1_path.read_text())
    model["has_field_coupling"] = True
    path = _write_model(tmp_path, "mutated-mh1", model)
    with pytest.raises(ValueError, match="family and field flags disagree"):
        Pipeline(path, target="host", precision="float32")


def test_maceles_model_is_refused_by_name_at_construction(two_layer_path, tmp_path):
    """MACELES has no pipeline-session route; refuse it before any session work.

    The staged MACELES contract is the calculator route (its LES geometry and
    readout hooks are wired there). A MACELES model admitted into the
    two-layer cursor route would fail late, after bundle compilation, with
    the LES-geometry freshness error, so the route refuses by name first.
    """

    model = json.loads(two_layer_path.read_text())
    model["model_type"] = "MACELES"
    path = _write_model(tmp_path, "mutated-maceles", model)
    with pytest.raises(ValueError, match="MACELES"):
        Pipeline(path, target="host", precision="float32")


# -- routes and overrides --------------------------------------------------


def _production_source(session, stage):
    directory = Path(session.artifact_info(stage)["path"]).parent
    # The prepared stage source keeps the compile route's name: `plugin.cpp`
    # on host, `module.cu` on CUDA, `module.hip` on gfx targets.
    for filename in ("plugin.cpp", "module.cu", "module.hip"):
        source = directory / filename
        if source.is_file():
            return source.read_text()
    raise FileNotFoundError(f"no generated stage source in {directory}")


def _bump_first_weight(source):
    marker = "weights[0*channels+lane]*x[4][lane]"
    if marker in source:
        return source.replace(marker, marker + " + 0.001f", 1)
    marker = "weights[0*channels+lane]"
    if marker in source:
        return source.replace(marker, marker + " + 0.001f", 1)
    marker = "+= weight * (beta1 * s[lm]);"
    if marker in source:
        return source.replace(marker, "+= weight * (beta1 * s[lm] + 0.001f);", 1)
    marker = "+= q.weight * (beta1 * S[lm]);"
    if marker in source:
        return source.replace(marker, "+= q.weight * (beta1 * S[lm] + 0.001f);", 1)
    for marker in (
        "result_0_0 += ",
        "value_0 += ",
        "radial_value_0 += ",
        "value_0[lane] += ",
    ):
        if marker in source:
            return source.replace(marker, marker + "Scalar(0.001) + ", 1)
    raise AssertionError("no synthetic weight expression found")


def _assert_development_only(reference, development, policy=None):
    report = _native_compare(reference, development, policy)
    assert report["structural_errors"] == []
    assert report["failing_fields"], report
    reference_again = _native_compare(reference, reference, policy)
    assert reference_again["failing_fields"] == []


@pytest.mark.parametrize("route", ["two_layer", "single_layer", "macefield", "mh1"])
def test_output_changing_override_changes_only_development_state(
    route, two_layer_path, single_layer_path, macefield_path, mh1_path, cache_root
):
    path = {
        "two_layer": two_layer_path,
        "single_layer": single_layer_path,
        "macefield": macefield_path,
        "mh1": mh1_path,
    }[route]
    atoms = _macefield_atoms() if route == "macefield" else _atoms(route != "mh1")
    electric_field = np.array([0.01, -0.02, 0.03]) if route == "macefield" else None
    reference_pipeline = _pipeline(path, cache_root)
    reference = reference_pipeline.prepare(atoms, electric_field=electric_field)
    reference_stage = "r0_forward"
    reference_source = _production_source(reference, reference_stage)
    development_pipeline = _pipeline(path, cache_root)
    development_pipeline.override_stage(
        reference_stage, source_text=_bump_first_weight(reference_source)
    )
    development = None
    try:
        development = development_pipeline.prepare(atoms, electric_field=electric_field)
        checkpoint = "r0_forward"
        reference.run_until(checkpoint)
        development.run_until(checkpoint)
        _assert_development_only(reference, development)
        reference_info = reference.artifact_info(reference_stage)
        development_info = development.artifact_info(reference_stage)
        assert development_info["source_origin"] == "override"
        assert development_info["source_sha256"] != reference_info["source_sha256"]
        assert development_info["cache_key"] != reference_info["cache_key"]
        assert development_info["generation"] == reference_info["generation"]
    finally:
        if development is not None:
            development.close()
        reference.close()


def test_identical_source_sessions_agree(
    two_layer_path, single_layer_path, macefield_path, mh1_path, cache_root
):
    field = np.array([0.01, -0.02, 0.03])
    for path, atoms, electric_field, final, uses_r1_reverse in (
        (two_layer_path, _atoms(), None, "finalize", True),
        (single_layer_path, _atoms(), None, "finalize", False),
        (macefield_path, _macefield_atoms(), field, "finalize", True),
        (mh1_path, _atoms(two_layer=False), None, "finished", False),
    ):
        pipeline = _pipeline(path, cache_root)
        # The routes with an R1 stage load the deterministic host r1_reverse: the
        # default host body drifts bitwise at two or more threads (see
        # conftest.pin_deterministic_host_r1_reverse).
        with conftest.pin_deterministic_host_r1_reverse(uses_r1_reverse) as pinned:
            first = pipeline.prepare(atoms, electric_field=electric_field)
            second = pipeline.prepare(atoms, electric_field=electric_field)
        if pinned:
            reverse_variants = [
                session.artifact_info("r1_reverse")["variant"]
                for session in (first, second)
            ]
            assert reverse_variants == ["deterministic"] * 2
        try:
            first.run_until(final)
            second.run_until(final)
            fields = None
            if path == mh1_path:
                fields = [
                    name
                    for name in first.state_summary()["valid_fields"]
                    if "generation" not in name and name != "finished"
                ]
            report = _native_compare(first, second, fields=fields)
            assert report["structural_errors"] == []
            assert report["failing_fields"] == []
            assert report["ok"] is True
        finally:
            first.close()
            second.close()


def test_single_layer_and_macefield_routes_prepare(
    single_layer_path, macefield_path, cache_root
):
    single = _pipeline(single_layer_path, cache_root).prepare(_atoms())
    try:
        assert single.state_summary()["route"] == "single_layer"
        single.run_until("finalize")
        assert single.finished is True
    finally:
        single.close()
    field = _pipeline(macefield_path, cache_root).prepare(
        _macefield_atoms(), electric_field=np.array([0.01, -0.02, 0.03])
    )
    try:
        assert field.state_summary()["route"] == "macefield"
        field.run_until("finalize")
        assert field.finished is True
        assert "polarization" in field._final_result
    finally:
        field.close()


# -- transactional live swap ----------------------------------------------


def _annotate_source(source, note):
    """Insert a harmless comment ahead of the source's emitted metadata block."""

    marker = "// SYMMETRIX_STAGE_METADATA_BEGIN"
    head, separator, tail = source.partition(marker)
    assert separator, "a generated stage source must carry its metadata block"
    return f"{head}{note}\n{separator}{tail}"


def _mh1_comparison_fields(session):
    return [
        name
        for name in session.state_summary()["valid_fields"]
        if "generation" not in name and name != "finished"
    ]


_SWAP_COVERAGE = {
    "r0_forward": ["r0_forward"],
    "readout": ["readout"],
    "h1_forward": ["h1_up", "h1_probe", "h1_forward"],
    "h1_reverse": ["h1_reverse", "fold"],
}


@pytest.mark.parametrize(
    ("route", "stage", "start", "final", "numeric"),
    [
        ("two_layer", "r0_forward", "initial", "finalize", True),
        ("single_layer", "readout", "initial", "finalize", False),
        ("macefield", "r0_forward", "initial", "finalize", True),
        ("mh1", "h1_forward", "h0_forward", "h1_forward", False),
        ("mh1", "h1_reverse", "forward_complete", "finished", False),
    ],
)
def test_swap_before_first_launch_updates_only_future_artifact(
    route,
    stage,
    start,
    final,
    numeric,
    two_layer_path,
    single_layer_path,
    macefield_path,
    mh1_path,
    cache_root,
):
    path = {
        "two_layer": two_layer_path,
        "single_layer": single_layer_path,
        "macefield": macefield_path,
        "mh1": mh1_path,
    }[route]
    atoms = _macefield_atoms() if route == "macefield" else _atoms(route != "mh1")
    electric_field = np.array([0.01, -0.02, 0.03]) if route == "macefield" else None
    pipeline = _pipeline(path, cache_root)
    reference = pipeline.prepare(atoms, electric_field=electric_field)
    development = None
    try:
        development = pipeline.prepare(atoms, electric_field=electric_field)
        if start != "initial":
            reference.run_until(start)
            development.run_until(start)
        before_summary = development.state_summary()
        before_signatures = development._cursor.field_signatures()
        before_info = development.artifact_info(stage)
        before_generations = dict(before_summary["generation"]["artifacts"])
        source = _production_source(development, stage)
        candidate = (
            _bump_first_weight(source)
            if numeric
            else _annotate_source(source, "// live swap candidate")
        )

        swapped = development.swap_stage(stage, source_text=candidate)

        # Position, logical state, model identity, and every unrelated
        # artifact generation survive the swap.
        assert development.position == start
        after_summary = development.state_summary()
        assert after_summary["checkpoint"] == before_summary["checkpoint"]
        assert after_summary["valid_fields"] == before_summary["valid_fields"]
        assert after_summary["logical_extents"] == before_summary["logical_extents"]
        assert after_summary["fallback"] == before_summary["fallback"]
        assert (
            after_summary["generation"]["bundle"]
            == (before_summary["generation"]["bundle"])
        )
        assert development._cursor.field_signatures() == before_signatures
        after_generations = dict(after_summary["generation"]["artifacts"])
        assert after_generations[stage] == before_generations[stage] + 1
        assert {
            name: value for name, value in after_generations.items() if name != stage
        } == {
            name: value for name, value in before_generations.items() if name != stage
        }
        assert after_summary["generation"] == {
            **before_summary["generation"],
            "artifacts": after_generations,
        }

        # The returned info is the existing artifact-info convention with the
        # new provenance, generation, and served-transition coverage.
        assert swapped["stage"] == stage
        assert swapped["generation"] == before_info["generation"] + 1
        assert swapped["coverage"] == _SWAP_COVERAGE[stage]
        assert swapped["source_origin"] == "override"
        assert swapped["cache_key"] != before_info["cache_key"]
        assert swapped["source_sha256"] != before_info["source_sha256"]
        assert development.artifact_info(stage) == swapped
        assert development._cursor._artifact_generation(stage) == 1
        assert development._cursor._consumed_transitions(stage) == []
        # Committing is not launching: no evidence exists before the artifact's
        # future transition actually runs.
        assert development._cursor._launched_module_path(stage) == ""

        reference.run_until(final)
        development.run_until(final)
        # The committed replacement is the module that actually served the
        # artifact's transitions (not merely a provenance entry).
        assert development._cursor._launched_module_path(stage) == swapped["path"]
        fields = _mh1_comparison_fields(reference) if route == "mh1" else None
        report = _native_compare(reference, development, fields=fields)
        assert report["structural_errors"] == []
        if numeric:
            # The candidate is the only implementation change; the state it
            # produced must be observably different from the reference.
            assert report["failing_fields"], report
        else:
            assert report["failing_fields"] == []
            assert report["ok"] is True
    finally:
        if development is not None:
            development.close()
        reference.close()


def test_swap_rejects_every_consumed_multi_launch_artifact(mh1_path, cache_root):
    boundaries = (
        ("h1_up", ["h1_up"]),
        ("h1_probe", ["h1_up", "h1_probe"]),
        ("h1_forward", ["h1_up", "h1_probe", "h1_forward"]),
    )
    for boundary, expected in boundaries:
        session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
        try:
            session.run_until(boundary)
            assert session._cursor._consumed_transitions("h1_forward") == expected
            with pytest.raises(RuntimeError) as refused:
                session.swap_stage(
                    "h1_forward",
                    source_text=_production_source(session, "h1_forward"),
                )
            message = str(refused.value)
            for name in expected:
                assert f"'{name}'" in message
        finally:
            session.close()

    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        session.run_until("h1_reverse")
        assert session._cursor._consumed_transitions("h1_reverse") == ["h1_reverse"]
        with pytest.raises(RuntimeError, match="h1_reverse"):
            session.swap_stage(
                "h1_reverse", source_text=_production_source(session, "h1_reverse")
            )
        session.run_until("fold")
        assert set(session._cursor._consumed_transitions("h1_reverse")) == {
            "h1_reverse",
            "fold",
        }
        with pytest.raises(RuntimeError) as refused:
            session.swap_stage(
                "h1_reverse", source_text=_production_source(session, "h1_reverse")
            )
        assert "'h1_reverse'" in str(refused.value)
        assert "'fold'" in str(refused.value)
    finally:
        session.close()


def test_swap_failure_preserves_module_state_and_position(
    mh1_path, macefield_path, cache_root
):
    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        session.run_until("h1_up")
        position = session.position
        info = session.artifact_info("h1_forward")
        signatures = session._cursor.field_signatures()
        view = session.state_array("node_embeddings")
        durable = np.array(view, copy=True)
        with pytest.raises((ValueError, RuntimeError)):
            session.swap_stage(
                "h1_forward", source_text="// candidate without a metadata block"
            )
        assert session.position == position
        assert session.artifact_info("h1_forward") == info
        assert session._cursor.field_signatures() == signatures
        np.testing.assert_array_equal(np.asarray(view), durable)
        # A consumed-artifact refusal is also non-mutating.
        with pytest.raises(RuntimeError, match="h1_up"):
            session.swap_stage(
                "h1_forward", source_text=_production_source(session, "h1_forward")
            )
        assert session.position == position
        assert session.artifact_info("h1_forward") == info
        np.testing.assert_array_equal(np.asarray(view), durable)
    finally:
        session.close()

    # A native load failure after a successful compile leaves the MACEField
    # field state untouched: the candidate's descriptor is not a readout.
    field = np.array([0.01, -0.02, 0.03])
    macefield = _pipeline(macefield_path, cache_root).prepare(
        _macefield_atoms(), electric_field=field
    )
    try:
        macefield.run_until("finalize")
        position = macefield.position
        info = macefield.artifact_info("readout")
        signatures = macefield._cursor.field_signatures()
        adjoint = np.array(macefield.state_array("electric_field_adj"), copy=True)
        with pytest.raises((ValueError, RuntimeError)):
            macefield.swap_stage(
                "readout",
                source_text=_production_source(macefield, "r0_forward"),
            )
        assert macefield.position == position
        assert macefield.artifact_info("readout") == info
        assert macefield._cursor.field_signatures() == signatures
        np.testing.assert_array_equal(
            np.asarray(macefield.state_array("electric_field_adj")), adjoint
        )
    finally:
        macefield.close()


def test_foundation_swap_survives_species_change(two_layer_path, cache_root):
    atoms = _atoms()
    stage = "r0_forward"
    with _pipeline(two_layer_path, cache_root).prepare(atoms) as session:
        candidate = _bump_first_weight(_production_source(session, stage))
        swapped = session.swap_stage(stage, source_text=candidate)
        session.evaluate(atoms, neighbor_backend="host")
        cursor = session._cursor
        atoms.numbers[0] = 1
        result = session.evaluate(atoms, neighbor_backend="host")

        assert session._cursor is not cursor
        assert session._cursor._launched_module_path(stage) == swapped["path"]
        assert session.artifact_info(stage) == swapped

    reference = _pipeline(two_layer_path, cache_root)
    reference.override_stage(stage, source_text=candidate)
    with reference.prepare(atoms) as session:
        expected = session.evaluate(atoms, neighbor_backend="host")
    for key in ("node_energies", "atom_forces", "stress"):
        np.testing.assert_allclose(result[key], expected[key], atol=1e-6)


def test_foundation_calculator_tunes_before_single_walk(two_layer_path, monkeypatch):
    from symmetrix import Symmetrix
    from symmetrix.pipeline import PipelineSession

    calls = []
    publish_final = PipelineSession._publish_final

    def record_walk(session):
        calls.append("walk")
        return publish_final(session)

    def tune(num_nodes, num_edges, properties):
        assert num_nodes == 3
        assert num_edges > 0
        calls.append("tune")
        calculator.evaluator._clear_kernel_launch_profile_overrides()
        return True

    calculator = Symmetrix(
        str(two_layer_path), dtype="float32", execution_pipeline="staged"
    )
    monkeypatch.setattr(calculator, "_apply_kernel_launch_tuning", tune)
    monkeypatch.setattr(PipelineSession, "_publish_final", record_walk)
    calculator.calculate(_atoms(), properties=("energy", "forces", "stress"))

    assert calls == ["tune", "walk"]
    assert np.isfinite(calculator.results["energy"])
    assert np.isfinite(calculator.results["forces"]).all()
    assert np.isfinite(calculator.results["stress"]).all()


def test_swap_invalidates_only_associated_probes(mh1_path, cache_root):
    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        # Warm every memo, then return to initial without recompiling.
        session.run_until("finished")
        session.reset()
        bundle_generation = session._cursor.state_metadata()["bundle_generation"]
        session.run_until("h1_up")
        probe = session.step()
        assert probe.checkpoint == "h1_probe"
        assert probe.memoized is True

        # Swapping the h1 forward artifact invalidates only its own probe memo;
        # the model-derived packs survive.
        session.reset()
        session.swap_stage(
            "h1_forward",
            source_text=_annotate_source(
                _production_source(session, "h1_forward"), "// probe candidate"
            ),
        )
        session.run_until("h1_up")
        probe = session.step()
        assert probe.checkpoint == "h1_probe"
        assert probe.executed is True
        assert probe.memoized is False
        metadata = session._cursor.state_metadata()
        assert metadata["l1_pack_generation"] == metadata["bundle_generation"]
        assert metadata["h1_probe_generation"] == metadata["bundle_generation"]
        assert metadata["h1_artifact_generation"] == 1
        assert metadata["h1_probe_artifact_generation"] == 1
        assert metadata["l0_pack_generation"] == bundle_generation

        # A message-reverse swap is admitted, but the slot is superseded: its
        # checkpoint launches nothing (the zero-adjoint proof is CI-only), the
        # h1 probe stays warm, and the h1 artifact generation is unchanged.
        session.reset()
        proof_source = _annotate_source(
            _production_source(session, "m1_reverse"), "// proof candidate"
        )
        proof_info = session.swap_stage("m1_reverse", source_text=proof_source)
        session.run_until("h1_up")
        probe = session.step()
        assert probe.checkpoint == "h1_probe"
        assert probe.memoized is True
        session.run_until("h1_reverse")
        proof = session.step()
        assert proof.checkpoint == "m1_reverse"
        assert proof.executed is False
        assert proof.memoized is False
        assert session._cursor._launched_module_path("m1_reverse") == ""
        # The CI-only proof at that checkpoint is what serves the swapped
        # candidate, over the session's whole graph.
        assert session._cursor.prove_message_zero_adjoint(1)["num_edges"] > 0
        assert proof_info["path"]
        metadata = session._cursor.state_metadata()
        assert metadata["h1_artifact_generation"] == 1
        assert metadata["h1_probe_artifact_generation"] == 1
    finally:
        session.close()


def test_swap_replacement_modules_serve_radial_launches(mh1_path, cache_root):
    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        radial = session.swap_stage(
            "r1_forward",
            source_text=_annotate_source(
                _production_source(session, "r1_forward"), "// radial candidate"
            ),
        )
        # Committing a candidate is not launch evidence.
        assert session._cursor._launched_module_path("r1_forward") == ""
        session.run_until("r1_forward")
        assert session._cursor._launched_module_path("r1_forward") == radial["path"]
        radial_reverse = session.swap_stage(
            "r1_reverse",
            source_text=_annotate_source(
                _production_source(session, "r1_reverse"), "// radial reverse"
            ),
        )
        assert session._cursor._launched_module_path("r1_reverse") == ""
        session.run_until("r1_reverse")
        assert (
            session._cursor._launched_module_path("r1_reverse")
            == radial_reverse["path"]
        )
    finally:
        session.close()


@pytest.mark.parametrize(
    ("family", "key", "value"),
    [
        ("foundation", "launch", {"edge_tile": 128}),
        ("foundation", "access", '{"mode":"tampered"}'),
        ("foundation", "target", "sm_999"),
        ("foundation", "stage_fingerprint", "0" * 64),
        ("mh1", "topology", {"tampered": 1}),
        ("mh1", "access", '{"mode":"tampered"}'),
        ("mh1", "stage_fingerprint", "0" * 64),
    ],
)
def test_swap_rejects_route_access_topology_and_precision_changes(
    family, key, value, two_layer_path, mh1_path, cache_root, monkeypatch
):
    if family == "foundation":
        from symmetrix import foundation_pipeline_artifact as compiler

        stage = "r0_forward"
        path = two_layer_path
        real = compiler.prepare_foundation_stage_artifact

        def tampered(*args, **kwargs):
            record = real(*args, **kwargs)
            record[key] = value
            return record

        monkeypatch.setattr(compiler, "prepare_foundation_stage_artifact", tampered)
        atoms = _atoms()
    else:
        from symmetrix import mh1_pipeline_artifact as compiler

        stage = "h1_forward"
        path = mh1_path
        real = compiler.prepare_mh1_pipeline_stage_artifact

        def tampered(*args, **kwargs):
            record = real(*args, **kwargs)
            record[key] = value
            return record

        monkeypatch.setattr(compiler, "prepare_mh1_pipeline_stage_artifact", tampered)
        atoms = _atoms(False)

    session = _pipeline(path, cache_root).prepare(atoms)
    try:
        before = session.artifact_info(stage)
        signatures = session._cursor.field_signatures()
        with pytest.raises(ValueError, match="artifact contract"):
            session.swap_stage(stage, source_text=_production_source(session, stage))
        assert session.position == "initial"
        assert session.artifact_info(stage) == before
        assert session._cursor.field_signatures() == signatures
    finally:
        session.close()


def test_swap_rejects_native_macefield_transitions_by_name(macefield_path, cache_root):
    session = _pipeline(macefield_path, cache_root).prepare(
        _macefield_atoms(), electric_field=np.array([0.01, -0.02, 0.03])
    )
    try:
        for name in sorted(MACEFIELD_NATIVE_ONLY):
            with pytest.raises(ValueError, match="native MACEField H1 transition"):
                session.swap_stage(name, source_text="// not an artifact")
    finally:
        session.close()


def test_swap_native_failure_after_contract_is_transactional(
    mh1_path, cache_root, monkeypatch
):
    from symmetrix import pipeline_artifacts as artifacts

    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        # Warm every memo, then keep nontrivial state before the swap.
        session.run_until("finished")
        session.reset()
        session.run_until("h1_forward")
        position = session.position
        info = session.artifact_info("readout")
        native_generation = session._cursor._artifact_generation("readout")
        metadata = session._cursor.state_metadata()
        signatures = session._cursor.field_signatures()
        token = session._cursor._state_field_token()
        generation = session.state_summary()["generation"]
        view = session.state_array("node_embeddings")
        durable = np.array(view, copy=True)

        source = _production_source(session, "readout")
        real = artifacts.build_swap_request

        def corrupt(route, stage, record):
            request = real(route, stage, record)
            request["path"] = request["path"] + ".missing"
            return request

        # The candidate compiles and passes every Python contract check; only
        # the native load sees the unusable artifact identity.
        monkeypatch.setattr(artifacts, "build_swap_request", corrupt)
        with pytest.raises((ValueError, RuntimeError)):
            session.swap_stage("readout", source_text=source)
        assert session.position == position
        assert session.artifact_info("readout") == info
        assert session._cursor._artifact_generation("readout") == native_generation
        assert session._cursor.state_metadata() == metadata
        assert session._cursor.field_signatures() == signatures
        assert session.state_summary()["generation"] == generation
        assert session._cursor._state_field_token() == token
        np.testing.assert_array_equal(np.asarray(view), durable)

        # A successful swap advances the host-view token exactly once.
        monkeypatch.undo()
        swapped = session.swap_stage("readout", source_text=source)
        assert session._cursor._state_field_token() == token + 1
        assert session.artifact_info("readout") == swapped
        assert session._cursor._artifact_generation("readout") == (
            native_generation + 1
        )
        assert session._cursor._launched_module_path("readout") == ""
        session.run_until("readout")
        assert session._cursor._launched_module_path("readout") == swapped["path"]
    finally:
        session.close()


def test_swap_rejects_opposite_precision_candidate(mh1_path, cache_root, monkeypatch):
    from symmetrix import mh1_pipeline_artifact as compiler

    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        session.run_until("h1_forward")
        position = session.position
        info = session.artifact_info("readout")
        metadata = session._cursor.state_metadata()
        signatures = session._cursor.field_signatures()
        token = session._cursor._state_field_token()
        generation = session.state_summary()["generation"]
        source = _production_source(session, "readout")
        precision = session._pipeline.precision
        other = "float64" if precision == "float32" else "float32"
        real = compiler.prepare_mh1_pipeline_stage_artifact

        def opposite(model_data, stage, **kwargs):
            # Render the stage's own body at the opposite scalar precision while
            # keeping the admitted stage fingerprint/variant/target/access
            # identity, so only the native scalar check can refuse it.
            kwargs = dict(kwargs)
            kwargs["precision"] = other
            kwargs["source_override"] = None
            return real(model_data, stage, **kwargs)

        monkeypatch.setattr(compiler, "prepare_mh1_pipeline_stage_artifact", opposite)
        with pytest.raises((ValueError, RuntimeError)):
            session.swap_stage("readout", source_text=source)
        assert session.position == position
        assert session.artifact_info("readout") == info
        assert session._cursor.state_metadata() == metadata
        assert session._cursor.field_signatures() == signatures
        assert session._cursor._state_field_token() == token
        assert session.state_summary()["generation"] == generation
        assert session._cursor._launched_module_path("readout") == ""
    finally:
        session.close()


def test_reset_allows_replacement_after_consumption(
    two_layer_path, mh1_path, cache_root
):
    reference = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    development = _pipeline(two_layer_path, cache_root).prepare(_atoms())
    try:
        reference.run_until("r0_forward")
        development.run_until("r0_forward")
        with pytest.raises(RuntimeError, match="r0_forward"):
            development.swap_stage(
                "r0_forward",
                source_text=_production_source(development, "r0_forward"),
            )
        development.reset()
        reference.reset()
        assert development.position == "initial"
        swapped = development.swap_stage(
            "r0_forward",
            source_text=_bump_first_weight(
                _production_source(development, "r0_forward")
            ),
        )
        assert swapped["generation"] == 2
        development.run_until("finalize")
        reference.run_until("finalize")
        _assert_development_only(reference, development)
    finally:
        development.close()
        reference.close()

    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        session.run_until("h1_up")
        with pytest.raises(RuntimeError, match="h1_up"):
            session.swap_stage(
                "h1_forward",
                source_text=_production_source(session, "h1_forward"),
            )
        session.reset()
        swapped = session.swap_stage(
            "h1_forward",
            source_text=_annotate_source(
                _production_source(session, "h1_forward"), "// reset candidate"
            ),
        )
        assert swapped["generation"] == 2
        assert session.position == "initial"
        session.run_until("h1_up")
        probe = session.step()
        assert probe.checkpoint == "h1_probe"
        assert probe.memoized is False
    finally:
        session.close()


def test_native_h1_probe_cold_path_binds_the_tree(mh1_path, cache_root):
    """The first h1_probe launch binds the tree, not a skipped checkpoint."""

    session = _pipeline(mh1_path, cache_root).prepare(_atoms(False))
    try:
        assert session.position == "initial"
        session.run_until("h1_up")
        probe = session.step()
        assert probe.checkpoint == "h1_probe"
        assert probe.executed is True
        assert probe.memoized is False
        assert session.position == "h1_probe"
    finally:
        session.close()


# -- candidate neighbor skin ----------------------------------------------


def _skin_wide_dimer_atoms():
    from foundation_stage_test_utils import _wide_dimer_atoms

    return _wide_dimer_atoms()


def _skin_mh1_atoms():
    # The Si-H pair at 4.2 A is a candidate edge (4 A cutoff, 0.5 A skin)
    # but outside the active model cutoff; the second H keeps an active pair.
    return Atoms(
        "SiH2",
        positions=[[0.0, 0.0, 0.0], [4.2, 0.0, 0.0], [-0.37, 1.43, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _mh1_candidate_active_rows(atoms, cutoff, skin):
    # The candidate-row mask a skinned MH-1 session keeps active: the same
    # host neighbor list the payload builds, filtered to radius < cutoff.
    from symmetrix.neighbor_graph import build_host_neighbor_graph

    graph = build_host_neighbor_graph(atoms, cutoff + skin)
    return (
        graph.edge_distances(
            np.asarray(atoms.positions, dtype=np.float64),
            np.asarray(atoms.cell, dtype=np.float64),
        )
        < cutoff
    )


def test_neighbor_skin_reports_candidate_and_active_graph_extents(
    two_layer_path, cache_root
):
    session = _pipeline(two_layer_path, cache_root, neighbor_skin=0.5).prepare(
        _skin_wide_dimer_atoms()
    )
    try:
        summary = session.state_summary()
        extents = summary["logical_extents"]
        graph = summary["graph"]
        assert graph["candidate_edges"] > graph["active_edges"] > 0
        assert extents["candidate_edges"] == graph["candidate_edges"]
        assert extents["active_edges"] == graph["active_edges"]
        assert extents["edges"] == graph["active_edges"]
        assert graph["neighbor_skin"] == pytest.approx(0.5)
        assert graph["cutoff"] > 0.0
        assert graph["effective_cutoff"] == pytest.approx(graph["cutoff"] + 0.5)
        assert len(graph["identity"]) == 64

        session.reset()
        reset = session.state_summary()
        assert reset["graph"] == graph
        assert reset["logical_extents"] == extents

        session.run_until("finalize")
        final = session.state_summary()
        assert final["graph"] == graph
        assert final["logical_extents"] == extents
    finally:
        session.close()


def test_candidate_graph_identity_is_computed_on_first_read(
    two_layer_path, cache_root, monkeypatch
):
    """Preparing a graph must not hash it; the summary's read must."""

    from symmetrix import pipeline_artifacts as artifacts

    calls = []
    digest = artifacts._candidate_graph_identity

    def counting(*arguments):
        calls.append(arguments)
        return digest(*arguments)

    monkeypatch.setattr(artifacts, "_candidate_graph_identity", counting)
    pipeline = _pipeline(two_layer_path, cache_root, neighbor_skin=0.5)
    session = pipeline.prepare(_skin_wide_dimer_atoms())
    try:
        assert calls == [], "graph preparation hashed the candidate graph"
        first = session._graph.identity
        assert len(first) == 64
        assert len(calls) == 1
        assert session._graph.identity == first
        assert session.state_summary()["graph"]["identity"] == first
        assert len(calls) == 1, "identity was recomputed after its first read"
    finally:
        session.close()
        pipeline.close()


def test_candidate_graph_identity_stays_content_addressed(two_layer_path, cache_root):
    pipeline = _pipeline(two_layer_path, cache_root, neighbor_skin=0.5)
    atoms = _skin_wide_dimer_atoms()
    moved = atoms.copy()
    moved.positions = moved.positions + np.array([0.01, 0.0, 0.0])
    identities = []
    try:
        for frame in (atoms, atoms.copy(), moved):
            session = pipeline.prepare(frame)
            try:
                identities.append(session._graph.identity)
            finally:
                session.close()
    finally:
        pipeline.close()
    assert identities[0] == identities[1]
    assert identities[2] != identities[0]


def test_default_neighbor_skin_keeps_the_exact_model_cutoff(two_layer_path, cache_root):
    plain = _pipeline(two_layer_path, cache_root).prepare(_skin_wide_dimer_atoms())
    skinned = _pipeline(two_layer_path, cache_root, neighbor_skin=0.5).prepare(
        _skin_wide_dimer_atoms()
    )
    try:
        graph = plain.state_summary()["graph"]
        assert graph["neighbor_skin"] == 0.0
        assert graph["effective_cutoff"] == graph["cutoff"]
        assert graph["candidate_edges"] == graph["active_edges"] > 0
        assert graph["identity"] != skinned.state_summary()["graph"]["identity"]
    finally:
        plain.close()
        skinned.close()


@pytest.mark.parametrize(
    "value",
    [True, -0.5, float("nan"), float("inf"), float("-inf"), [0.5]],
)
def test_neighbor_skin_requires_a_finite_nonnegative_number(
    two_layer_path, cache_root, value
):
    with pytest.raises(
        ValueError, match="neighbor_skin must be a finite non-negative number"
    ):
        _pipeline(two_layer_path, cache_root, neighbor_skin=value)


def test_skin_preserves_active_foundation_numerics(two_layer_path, cache_root):
    atoms = _skin_wide_dimer_atoms()
    plain = _pipeline(two_layer_path, cache_root).prepare(atoms)
    skinned = _pipeline(two_layer_path, cache_root, neighbor_skin=0.5).prepare(atoms)
    try:
        plain.run_until("finalize")
        skinned.run_until("finalize")
        skinned_summary = skinned.state_summary()
        assert (
            skinned_summary["graph"]["candidate_edges"]
            > (plain.state_summary()["graph"]["candidate_edges"])
        )
        # The native compact stream exposes exactly the active edge count.
        assert (
            skinned_summary["valid_fields"]["original_edges"]["active_elements"]
            == skinned_summary["graph"]["active_edges"]
        )
        # original_edges maps active edges into the candidate index space, so
        # it legitimately changes with the candidate topology. Every numerical
        # field must still agree within roundoff.
        fields = [
            name
            for name in plain.state_summary()["valid_fields"]
            if name != "original_edges"
        ]
        report = _native_compare(plain, skinned, fields=fields)
        assert report["structural_errors"] == []
        assert report["failing_fields"] == []
        assert report["ok"] is True
        for name in ("node_energies", "node_forces", "stress"):
            if name in plain.state_summary()["valid_fields"]:
                # Native compaction may change summation order, never the
                # admitted edge set; 1e-15 is far below any out-of-cutoff
                # interaction change.
                np.testing.assert_allclose(
                    np.asarray(plain.state_array(name)),
                    np.asarray(skinned.state_array(name)),
                    rtol=0.0,
                    atol=1e-15,
                    err_msg=f"field={name}",
                )
    finally:
        plain.close()
        skinned.close()


def test_skin_preserves_active_mh1_numerics(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    plain = _pipeline(mh1_path, cache_root).prepare(atoms)
    skinned = _pipeline(mh1_path, cache_root, neighbor_skin=0.5).prepare(atoms)
    try:
        plain.run_until("finished")
        skinned.run_until("finished")
        plain_graph = plain.state_summary()["graph"]
        skinned_graph = skinned.state_summary()["graph"]
        assert skinned_graph["candidate_edges"] > skinned_graph["active_edges"] > 0
        assert plain_graph["candidate_edges"] == plain_graph["active_edges"]
        # directed_forces is candidate-indexed with zero padding, so a
        # skinned session legitimately publishes more rows than the plain
        # session; its active rows are compared explicitly below.
        fields = [
            name for name in _mh1_comparison_fields(plain) if name != "directed_forces"
        ]
        report = _native_compare(plain, skinned, fields=fields)
        assert report["structural_errors"] == []
        assert report["failing_fields"] == []
        assert report["ok"] is True
        for name in ("node_energies", "node_forces", "stress"):
            if name in plain.state_summary()["valid_fields"]:
                np.testing.assert_array_equal(
                    np.asarray(plain.state_array(name)),
                    np.asarray(skinned.state_array(name)),
                    err_msg=f"field={name}",
                )
        active_rows = _mh1_candidate_active_rows(
            atoms, plain_graph["cutoff"], skinned_graph["neighbor_skin"]
        )
        plain_directed = np.asarray(plain.state_array("directed_forces"))
        skinned_directed = np.asarray(skinned.state_array("directed_forces"))
        assert skinned_directed.shape == (skinned_graph["candidate_edges"], 3)
        assert plain_directed.shape == (plain_graph["candidate_edges"], 3)
        np.testing.assert_array_equal(
            skinned_directed[active_rows],
            plain_directed,
            err_msg="active directed forces",
        )
        np.testing.assert_array_equal(
            skinned_directed[~active_rows],
            np.zeros((int(np.count_nonzero(~active_rows)), 3)),
            err_msg="inactive directed forces must be zero",
        )
    finally:
        plain.close()
        skinned.close()


# -- shared admission ---------------------------------------------------


def _admitted_mh1(path, cache_root):
    """One admitted evaluator, bundle, and packet extents, as a caller owns."""

    from symmetrix import pipeline_artifacts as artifacts

    model_path, model_data = artifacts.load_model(path)
    route = artifacts.resolve_route(model_data)
    target = _loaded_pipeline_target()
    handle = artifacts.make_evaluator(
        model_path,
        model_data,
        route,
        target=target,
        precision="float32",
        cache_root=cache_root,
    )
    prepared, packet_extents = artifacts.prepare_mh1_artifacts(
        handle,
        model_path,
        model_data,
        route,
        target=target,
        precision="float32",
        cache_root=cache_root,
        overrides={},
    )
    return model_data, handle, prepared, packet_extents


def _shared_pipeline(path, cache_root, model_data, **kwargs):
    return Pipeline(
        path,
        target=_loaded_pipeline_target(),
        precision="float32",
        cache_root=cache_root,
        model_data=model_data,
        **kwargs,
    )


def test_a_session_over_a_shared_handle_does_not_release_it(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    model_data, handle, prepared, packet_extents = _admitted_mh1(mh1_path, cache_root)
    session = _shared_pipeline(mh1_path, cache_root, model_data).prepare(
        atoms,
        handle=handle,
        prepared=prepared,
        packet_extents=packet_extents,
    )
    session.run_until("finished")
    assert np.asarray(session.state_array("node_energies")).shape == (3,)
    session.close()
    assert handle.evaluator is not None
    assert handle.evaluator.mh1_pipeline_bundle_ready is True


def test_sessions_over_one_handle_share_the_admission(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    model_data, handle, prepared, packet_extents = _admitted_mh1(mh1_path, cache_root)
    first = _shared_pipeline(mh1_path, cache_root, model_data).prepare(
        atoms, handle=handle, prepared=prepared, packet_extents=packet_extents
    )
    second = _shared_pipeline(mh1_path, cache_root, model_data).prepare(
        atoms, handle=handle, prepared=prepared, packet_extents=packet_extents
    )
    try:
        first.run_until("finished")
        first_energies = np.array(
            np.asarray(first.state_array("node_energies")), copy=True
        )
        first.close()
        second.run_until("finished")
        np.testing.assert_array_equal(
            np.asarray(second.state_array("node_energies")), first_energies
        )
    finally:
        second.close()


def test_a_shared_handle_refuses_stage_overrides(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    model_data, handle, prepared, packet_extents = _admitted_mh1(mh1_path, cache_root)
    pipeline = _shared_pipeline(mh1_path, cache_root, model_data)
    pipeline.override_stage("r0_reverse", source_text="// candidate")
    with pytest.raises(ValueError, match="shared handle"):
        pipeline.prepare(
            atoms, handle=handle, prepared=prepared, packet_extents=packet_extents
        )


def test_prepare_refuses_half_an_admission(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    model_data, handle, prepared, packet_extents = _admitted_mh1(mh1_path, cache_root)
    pipeline = _shared_pipeline(mh1_path, cache_root, model_data)
    with pytest.raises(ValueError, match="together with the handle"):
        pipeline.prepare(atoms, prepared=prepared, packet_extents=packet_extents)
    with pytest.raises(ValueError, match="requires the admitted prepared artifacts"):
        pipeline.prepare(atoms, handle=handle)


# -- stress denominator -------------------------------------------------


def test_prepare_volume_sets_the_reverse_stress_denominator(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    cell_volume = float(abs(np.linalg.det(np.asarray(atoms.cell.array))))
    tight = _shared_pipeline(mh1_path, cache_root, None).prepare(
        atoms, volume=cell_volume
    )
    loose = _shared_pipeline(mh1_path, cache_root, None).prepare(
        atoms, volume=2.0 * cell_volume
    )
    try:
        tight.run_until("finished")
        loose.run_until("finished")
        np.testing.assert_allclose(
            np.asarray(tight.state_array("stress")),
            2.0 * np.asarray(loose.state_array("stress")),
            rtol=1.0e-5,
            atol=1.0e-8,
        )
        assert np.any(np.asarray(tight.state_array("stress")) != 0.0)
    finally:
        tight.close()
        loose.close()


def test_geometry_update_without_a_cell_keeps_the_prepared_volume(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    moved = atoms.copy()
    moved.positions[0] += [0.05, 0.0, 0.0]
    volume = 0.5 * float(abs(np.linalg.det(np.asarray(atoms.cell.array))))
    updated = _shared_pipeline(mh1_path, cache_root, None, neighbor_skin=0.5).prepare(
        atoms, volume=volume
    )
    fresh = _shared_pipeline(mh1_path, cache_root, None, neighbor_skin=0.5).prepare(
        moved, volume=volume
    )
    try:
        updated.update_geometry(moved.positions)
        updated.run_until("finished")
        fresh.run_until("finished")
        np.testing.assert_allclose(
            np.asarray(updated.state_array("stress")),
            np.asarray(fresh.state_array("stress")),
            rtol=1.0e-5,
            atol=1.0e-8,
        )
    finally:
        updated.close()
        fresh.close()


def test_geometry_update_with_a_cell_uses_the_passed_volume(mh1_path, cache_root):
    atoms = _skin_mh1_atoms()
    resized = atoms.copy()
    resized.set_cell([12.5, 12.5, 12.5], scale_atoms=False)
    volume = 0.5 * float(abs(np.linalg.det(np.asarray(resized.cell.array))))
    updated = _shared_pipeline(mh1_path, cache_root, None, neighbor_skin=0.5).prepare(
        atoms, volume=volume
    )
    fresh = _shared_pipeline(mh1_path, cache_root, None, neighbor_skin=0.5).prepare(
        resized, volume=volume
    )
    try:
        updated.update_geometry(resized.positions, resized.cell.array, volume=volume)
        updated.run_until("finished")
        fresh.run_until("finished")
        np.testing.assert_allclose(
            np.asarray(updated.state_array("stress")),
            np.asarray(fresh.state_array("stress")),
            rtol=1.0e-5,
            atol=1.0e-8,
        )
    finally:
        updated.close()
        fresh.close()


# -- mh0 state policy ------------------------------------------------------


def test_pipeline_rejects_unknown_mh0_state_policy(two_layer_path, cache_root):
    with pytest.raises(ValueError, match="mh0_state_policy"):
        _pipeline(two_layer_path, cache_root, mh0_state_policy="retained-v0")


def test_pipeline_rejects_mh0_state_policy_for_mh1_route(mh1_path, cache_root):
    with pytest.raises(ValueError, match="mh0_state_policy"):
        _pipeline(mh1_path, cache_root, mh0_state_policy="full-retention-v1")


def test_pipeline_default_sessions_inherit_staged_reuse(two_layer_path, cache_root):
    pipeline = _pipeline(two_layer_path, cache_root)
    try:
        session = pipeline.prepare(_atoms())
        try:
            assert session._handle.evaluator.mh0_state_policy == "reuse-adjoints-v1"
        finally:
            session.close()
    finally:
        pipeline.close()


def test_pipeline_mh0_state_policy_pins_every_session(two_layer_path, cache_root):
    pipeline = _pipeline(
        two_layer_path, cache_root, mh0_state_policy="full-retention-v1"
    )
    try:
        for _ in range(2):
            session = pipeline.prepare(_atoms())
            try:
                evaluator = session._handle.evaluator
                assert evaluator.mh0_state_policy == "full-retention-v1"
                assert evaluator.mh0_state_policy_request == "full-retention-v1"
            finally:
                session.close()
    finally:
        pipeline.close()


# -- staged options --------------------------------------------------------


def test_pipeline_staged_resolves_the_family_option_table(two_layer_path, cache_root):
    pipeline = _pipeline(
        two_layer_path, cache_root, staged={"state_policy": "full-retention-v1"}
    )
    assert pipeline.staged_options["state_policy"] == "full-retention-v1"
    assert pipeline._mh0_state_policy == "full-retention-v1"
    # The declared defaults fill every unrequested knob of this family.
    assert pipeline.staged_options["stage_variants"] is None
    assert pipeline.staged_options["compile_policy"] == "prepare-on-miss"
    assert pipeline.staged_options["policy_cell"] is None
    assert pipeline.staged_options["deterministic"] is False


def test_pipeline_staged_rejects_a_foreign_key(two_layer_path, cache_root):
    with pytest.raises(ValueError) as excinfo:
        _pipeline(two_layer_path, cache_root, staged={"tile_rows": 64})
    assert "mace" in str(excinfo.value)
    assert "tile_rows" in str(excinfo.value)


def test_pipeline_staged_rejects_a_non_mapping(two_layer_path, cache_root):
    with pytest.raises(ValueError, match="must be a mapping"):
        _pipeline(two_layer_path, cache_root, staged=["tile_rows"])


def test_pipeline_deprecated_staged_keyword_warns_once(two_layer_path, cache_root):
    with pytest.warns(DeprecationWarning) as record:
        pipeline = _pipeline(
            two_layer_path, cache_root, mh0_state_policy="full-retention-v1"
        )
    assert len(record) == 1
    assert "state_policy" in str(record[0].message)
    assert pipeline._mh0_state_policy == "full-retention-v1"


def test_pipeline_staged_and_its_legacy_alias_conflict(two_layer_path, cache_root):
    with pytest.raises(ValueError, match="both"):
        _pipeline(
            two_layer_path,
            cache_root,
            staged={"state_policy": "full-retention-v1"},
            mh0_state_policy="reuse-adjoints-v1",
        )


def test_pipeline_staged_resolves_the_mh1_option_table(mh1_path, cache_root):
    pipeline = _pipeline(
        mh1_path,
        cache_root,
        staged={"tile_mode": "tiled", "tile_rows": 128},
    )
    assert pipeline.mh1_tile_mode == "tiled"
    assert pipeline.mh1_tile_rows == 128
    assert pipeline.staged_options["node_state_policy"] == "full-retention-v1"
    # An unrequested MH-1 knob keeps this Pipeline's own unset default, so the
    # carrier's memory-space default is not overridden.
    assert pipeline.mh1_node_state_policy is None


def test_pipeline_staged_refuses_its_unconsumed_keys(mh1_path, cache_root):
    """Keys Pipeline resolves but never threads into a session are refused.

    ``pipeline_walk``, ``node_arena_policy``, and ``scratch_budget_bytes``
    are declared by the MH-1 family table, but no session this frontend
    prepares consumes them: an explicit request is refused by name, pointing
    at the calculator's ``execution_staged`` mapping, the surface that
    honors them.
    """

    with pytest.raises(ValueError) as excinfo:
        _pipeline(
            mh1_path,
            cache_root,
            staged={"node_arena_policy": "capacity-v1"},
        )
    message = str(excinfo.value)
    assert "node_arena_policy" in message
    assert "execution_staged" in message
    # The first offending key in sorted order is the one the refusal names.
    with pytest.raises(ValueError) as several:
        _pipeline(
            mh1_path,
            cache_root,
            staged={"scratch_budget_bytes": 1024, "pipeline_walk": "native"},
        )
    assert "pipeline_walk" in str(several.value)
    assert "scratch_budget_bytes" not in str(several.value)


def test_session_rejects_exhausted_skin_after_strain(mh1_path, cache_root):
    from symmetrix.pipeline import NeighborGraphStaleError

    atoms = Atoms(
        "SiH2",
        positions=[[0, 0, 0], [4.51, 0, 0], [-0.37, 1.43, 0]],
        cell=[12] * 3,
        pbc=True,
    )
    pipeline = Pipeline(
        mh1_path,
        target=_loaded_pipeline_target(),
        precision="float32",
        cache_root=cache_root,
        neighbor_skin=0.5,
    )
    with pipeline.prepare(atoms) as session:
        atoms.set_cell(atoms.cell * 0.90, scale_atoms=True)
        session.update_geometry(atoms.positions, atoms.cell.array)
        atoms.positions[:2, 0] += [0.13, -0.13]
        with pytest.raises(NeighborGraphStaleError):
            session.update_geometry(atoms.positions)
