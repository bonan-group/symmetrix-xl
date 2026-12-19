"""The one ``execution_pipeline`` switch and its per-family dispatch."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix import Symmetrix, pipeline_artifacts, prepare
from symmetrix.neighbor_graph import build_host_neighbor_graph
from symmetrix.policy import PolicyAdmissionError

MH1_SHAPE = (8, 4, 8, 2, [7, 9])


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def model_paths(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model
    from test_mh1 import _make_generalized_mh1
    from test_single_layer_foundation_pipeline import _executable_single_layer_model
    from test_staged_les_d3 import _mace_les_model

    directory = tmp_path_factory.mktemp("execution-pipeline")
    _, mh1_model = _make_generalized_mh1(MH1_SHAPE)
    return {
        "two_layer": _write_model(directory, "two", _pipeline_capture_model()),
        "single_layer": _write_model(
            directory, "single", _executable_single_layer_model()
        ),
        "maceles": _write_model(directory, "les", _mace_les_model()),
        "mh1": _write_model(directory, "mh1", mh1_model),
    }


@pytest.fixture(scope="module")
def macefield_path(tmp_path_factory, macefield_model_path):
    from symmetrix.extract_mace_data import extract_mace_data

    directory = tmp_path_factory.mktemp("execution-pipeline-field")
    return _write_model(
        directory,
        "field",
        extract_mace_data(macefield_model_path, species=[7, 13], head="mp-dielectric"),
    )


@pytest.fixture(scope="module")
def polar_path():
    from model_downloads import test_model_cache_dir

    path = test_model_cache_dir() / "MACE-POLAR-1-S.json"
    if not path.is_file():
        pytest.skip(
            "the MACE_Polar admission needs the extracted MACE-POLAR-1-S contract; "
            f"{path} is absent"
        )
    return path


def _molecule():
    # A finite cell supplies the graph/stress volume; pbc=False keeps the
    # molecule non-periodic. neighbor_skin=0.0 means stress is not implied.
    return Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )


def _dielectric_atoms():
    from ase.build import bulk

    return bulk("AlN", "wurtzite", a=3.112, c=4.982)


def _backend_key():
    from symmetrix import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    space = native._kokkos_default_execution_space()
    if space == "Cuda":
        return "cuda"
    if space in ("Hip", "HIP"):
        return "hip"
    return "host"


def _calculator(path, **kwargs):
    return Symmetrix(
        str(path),
        dtype="float32",
        neighbor_skin=0.0,
        **kwargs,
    )


def test_choices_and_default(model_paths):
    default = _calculator(model_paths["two_layer"])
    assert default.execution_pipeline == "whole-module"
    assert default.staged_mechanism is None
    assert default.staged_recipe is None
    assert default.staged_stage_variants == {}
    assert default.staged_target is None

    staged = _calculator(model_paths["two_layer"], execution_pipeline="staged")
    assert staged.execution_pipeline == "staged"
    assert staged.staged_mechanism == "foundation-cursor"
    assert staged.staged_recipe == "mh0-foundation-bundle"
    assert len(staged.staged_stage_variants) == 9
    assert staged.staged_target == prepare._foundation_target(_backend_key())

    with pytest.raises(ValueError, match="staged.*whole-module|whole-module.*staged"):
        _calculator(model_paths["two_layer"], execution_pipeline="bundle")


def test_environment_precedence(model_paths, monkeypatch):
    monkeypatch.setenv("SYMMETRIX_EXECUTION_PIPELINE", "staged")
    from_environment = _calculator(model_paths["two_layer"])
    assert from_environment.execution_pipeline == "staged"
    assert from_environment.staged_mechanism == "foundation-cursor"

    explicit = _calculator(model_paths["two_layer"], execution_pipeline="whole-module")
    assert explicit.execution_pipeline == "whole-module"
    assert explicit.staged_mechanism is None

    monkeypatch.setenv("SYMMETRIX_EXECUTION_PIPELINE", "turbo")
    with pytest.raises(ValueError, match="SYMMETRIX_EXECUTION_PIPELINE must be one of"):
        _calculator(model_paths["two_layer"])


def test_every_family_resolves_or_refuses(model_paths):
    expected = {
        "two_layer": "foundation-cursor",
        "single_layer": "foundation-cursor",
        "maceles": "foundation-in-evaluator",
        "mh1": "mh1-bundle",
    }
    for family, mechanism in expected.items():
        calculator = _calculator(model_paths[family], execution_pipeline="staged")
        assert calculator.staged_mechanism == mechanism, family
        if mechanism == "foundation-cursor":
            assert calculator._mh0_staged_pipeline is not None
        if mechanism == "mh1-bundle":
            assert calculator.execution_pipeline == "staged"


def test_macefield_staged_resolves(macefield_path):
    calculator = _calculator(macefield_path, execution_pipeline="staged")
    assert calculator.staged_mechanism == "foundation-cursor"
    assert calculator._mh0_staged_pipeline is not None


def test_staged_one_layer_evaluates_the_five_stage_bundle(model_paths):
    atoms = _molecule()
    calculator = _calculator(model_paths["single_layer"], execution_pipeline="staged")
    calculator.calculate(atoms, properties=["energy", "forces"])
    assert np.isfinite(calculator.results["energy"])
    assert np.asarray(calculator.results["forces"]).shape == (len(atoms), 3)
    assert (
        int(calculator.evaluator.foundation_pipeline_report["stage_launch_count"]) == 5
    )


def test_staged_single_layer_field_is_refused(model_paths):
    from symmetrix import pipeline_artifacts as artifacts

    model = json.loads(model_paths["single_layer"].read_text())
    model.update(model_type="MACEField", has_field_coupling=True)
    with pytest.raises(ValueError, match="single-layer field coupling"):
        artifacts.resolve_route(model)


def test_staged_foundation_serves_float64(model_paths):
    """``dtype='float64'`` staged runs the two-layer MACE route on host and sm_120.

    The FP64 staged route is an availability route: the calculator admits
    the double staged selection and loads the double stage bundle. Parity
    against whole-module ``dtype='float64'`` (``MACEKokkos<double>``) is
    recorded in ``test_staged_fp64_parity.py``.
    """

    if _backend_key() == "hip":
        pytest.skip(
            "the FP64 staged calculator arm serves the host and sm_120 "
            "targets only; the loaded hip backend's gfx target keeps its "
            "named refusal (pinned in "
            "test_fp64_staged_refuses_unserved_families_by_name)"
        )

    calculator = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float64",
        execution_pipeline="staged",
    )
    try:
        assert calculator.staged_mechanism == "foundation-cursor"
        assert calculator._mh0_staged_pipeline is not None
        assert type(calculator.evaluator).__name__ == "MACEKokkos"
        assert calculator._mh0_pipeline_prepared.scalar == (2, 8)
        calculator.calculate(_molecule(), properties=["energy", "forces"])
        assert np.isfinite(calculator.results["energy"])
        report = dict(calculator.evaluator.foundation_pipeline_report)
        assert report["ready"] == "true"
    finally:
        calculator.evaluator = None


def test_fp64_staged_refuses_unserved_families_by_name(model_paths, macefield_path):
    """Every family or device target the native FP64 seam does not serve refuses.

    ``MACEField`` and ``MACELES`` keep their named FP64 staged refusals on
    the host target the seam serves, and the gfx device targets keep their
    own; every arm names the target it asserts about, so the refusals are
    the same text on every backend. The standard ``MACE`` host and sm_120
    route is the served arm, and the single-layer route keeps its named
    native refusal.
    """

    with pytest.raises(ValueError, match=r"'MACEField' has no FP64 staged route"):
        prepare.prepare_model(
            macefield_path, backend="host", stages=True, precision="float64"
        )
    with pytest.raises(ValueError, match=r"'MACELES' has no FP64 staged route"):
        prepare.prepare_model(
            model_paths["maceles"], backend="host", stages=True, precision="float64"
        )
    route = pipeline_artifacts.resolve_route(
        json.loads(model_paths["two_layer"].read_text())
    )
    with pytest.raises(
        ValueError, match="FP64 staged route runs on the host and CUDA targets only"
    ):
        pipeline_artifacts.validate_target_precision(route, "gfx1151", "float64")
    # A device-derived CUDA sm_<arch> target is admitted for standard MACE FP64.
    pipeline_artifacts._refuse_unserved_foundation_fp64("MACE", "sm_80", "float64")


def test_staged_kokkos_backend_is_admitted_on_the_calculator(model_paths, monkeypatch):
    """An explicit ``kokkos`` request builds the staged graph on the device."""

    from symmetrix import neighbor_graph
    from symmetrix import pipeline_artifacts
    from test_staged_device_neighbor_graph import (
        _FakeEvaluator,
        _periodic_atoms,
        _refuse_host_graph,
        _stub_cursors,
    )

    evaluator = _FakeEvaluator()
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)
    monkeypatch.setattr(pipeline_artifacts, "make_foundation_cursor", _stub_cursors([]))
    calculator = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float32",
        neighbor_skin=0.3,
        execution_pipeline="staged",
    )
    calculator.evaluator = evaluator
    atoms = _periodic_atoms(4)

    calculator.calculate(atoms, properties=["energy", "forces"])

    assert len(evaluator.graph_calls) == 1
    assert evaluator.host_graph_calls == []
    assert calculator._mh0_staged_session.graph_backend == "device"
    assert calculator.neighbor_graph_backend == "kokkos"
    assert calculator.results["energy"] == pytest.approx(-6.0)
    assert np.asarray(calculator.results["forces"]).shape == (4, 3)


def test_staged_refuses_a_fixed_workspace_or_y_only_plan(model_paths):
    # One test rather than a parametrize: the conftest marks every
    # parametrized case after the first as extended, which would keep the
    # dual-layer id and the y-only branch out of the default profile.
    for plan in (
        "mh0-single-layer-tiled-v1",
        "mh0-dual-layer-tiled-v1",
    ):
        with pytest.raises(PolicyAdmissionError, match=plan) as record:
            _calculator(
                model_paths["two_layer"],
                execution_pipeline="staged",
                streamed_edges="direct",
                execution_profile="capacity",
                _debug_execution_plan=plan,
            )
        assert "whole-module" in str(record.value), plan
    # The y-only plan id is not a staged plan of any kind: the y-only stage
    # variants own that storage decision, so the refusal points there.
    with pytest.raises(
        PolicyAdmissionError,
        match="y-only staged execution is not a plan; use the y-only stage variants",
    ):
        _calculator(
            model_paths["two_layer"],
            execution_pipeline="staged",
            streamed_edges="direct",
            execution_profile="capacity",
            _debug_execution_plan="mh0-direct-capacity-y-only",
        )


def test_staged_tiled_request_pins_retention(model_paths):
    calculator = _calculator(
        model_paths["single_layer"],
        execution_pipeline="staged",
        use_tiled_execution=True,
    )
    try:
        assert calculator.execution_mh0_state_policy == "full-retention-v1"
        assert calculator.evaluator.use_tiled_execution
    finally:
        calculator.evaluator = None


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"tile_mode": "untiled"}, "conflicts with tile_mode"),
        ({"pipeline_walk": "python"}, "requires the native MH1 walk"),
    ],
)
def test_mh1_tiled_request_refuses_conflicts(model_paths, options, reason):
    with pytest.raises(ValueError, match=reason):
        _calculator(
            model_paths["mh1"],
            execution_pipeline="staged",
            use_tiled_execution=True,
            execution_staged=options,
        )


def test_polar_staged_refuses_conflicting_tile_mode(polar_path):
    with pytest.raises(ValueError, match="conflicts with tile_mode"):
        _calculator(
            polar_path,
            execution_pipeline="staged",
            use_tiled_execution=True,
            execution_staged={"tile_mode": "untiled"},
        )


def test_staged_automatic_capacity_selects_capacity_retained(model_paths):
    calculator = _calculator(model_paths["two_layer"], execution_pipeline="staged")
    assert calculator.execution_profile == "capacity"
    calculator.calculate(_molecule(), properties=["energy", "forces"])
    assert (
        calculator.execution_plan["selected_id"] == "foundation-pipeline-v2-active-csr"
    )
    # Backend-neutral: on a device backend whose speed estimate fits, the
    # selection takes the speed arm with retained harmonics and reports the
    # policy as "speed"; on the host it is "capacity-retained".
    assert calculator.evaluator.harmonic_storage_policy == "retained"


def _speed_threshold_lattice():
    """A periodic water lattice at the 40,960 directed-edge speed threshold.

    The compact model's cutoff is 4.5 A. Eight by eight by five cells of the
    three-atom basis at 3.1 A spacing give 960 atoms and 46,080 directed
    candidate edges, so the planner's speed policy sees a graph at or above
    the throughput threshold.
    """

    spacing = 3.1
    basis = (
        (8, (0.0, 0.0, 0.0)),
        (1, (0.96, 0.0, 0.0)),
        (1, (-0.24, 0.93, 0.0)),
    )
    numbers = []
    positions = []
    for i in range(8):
        for j in range(8):
            for k in range(5):
                for number, (x, y, z) in basis:
                    numbers.append(number)
                    positions.append(
                        (i * spacing + x, j * spacing + y, k * spacing + z)
                    )
    return Atoms(
        numbers=numbers,
        positions=positions,
        cell=[8 * spacing, 8 * spacing, 5 * spacing],
        pbc=True,
    )


def _query_device_memory(calculator):
    # The host has no device-memory query, so the automatic capacity request
    # takes the capacity arm before any speed estimate is compared. The
    # test-only override makes the host reach the device arm that a
    # memory-queried backend exercises under the staged planner.
    total = 16 * 1024**3
    calculator.evaluator._set_low_memory_device_memory_info_for_testing(total, total)


def test_staged_keeps_retained_harmonics_at_the_speed_threshold(model_paths):
    """Staged planning retains harmonics at and above the 40,960-edge band.

    The default whole-module route selects Y-only storage on the host at this
    graph size; the whole-module comparison pins the retained-harmonics plan
    so both routes run the same storage policy.
    """

    atoms = _speed_threshold_lattice()
    graph = build_host_neighbor_graph(atoms, 4.5)
    assert len(graph.sources) >= 40960
    properties = ["energy", "forces", "stress"]
    staged = Symmetrix(
        str(model_paths["two_layer"]), dtype="float32", execution_pipeline="staged"
    )
    retained = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float32",
        execution_profile="capacity",
        streamed_edges="direct",
        _debug_execution_plan="mh0-direct-capacity-retained",
    )
    try:
        _query_device_memory(staged)
        staged.calculate(atoms, properties=properties)
        retained.calculate(atoms, properties=properties)
        assert staged.execution_plan["selected_id"] == (
            "foundation-pipeline-v2-active-csr"
        )
        assert staged.evaluator.harmonic_storage_policy == "retained"
        for name in ("forces", "stress"):
            np.testing.assert_allclose(
                np.asarray(staged.results[name], dtype=float),
                np.asarray(retained.results[name], dtype=float),
                rtol=2.0e-4,
                atol=5.0e-4,
                err_msg=name,
            )
        assert staged.results["energy"] == pytest.approx(
            retained.results["energy"], rel=2.0e-4, abs=5.0e-4
        )
    finally:
        staged.evaluator = None
        retained.evaluator = None


def test_staged_speed_request_is_admitted_at_the_speed_threshold(model_paths):
    """A control cell: the planner change leaves an explicit speed request alone.

    Only the automatic request derived the Y-only throughput plan. An explicit
    ``execution_profile="speed"`` request at this graph size is admitted on the
    staged pipeline with retained harmonics, before and after the native change.
    """

    atoms = _speed_threshold_lattice()
    calculator = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float32",
        execution_pipeline="staged",
        execution_profile="speed",
        streamed_edges="direct",
    )
    try:
        calculator.calculate(atoms, properties=["energy"])
        assert calculator.execution_plan["selected_id"] == (
            "foundation-pipeline-v2-active-csr"
        )
        assert calculator.evaluator.low_memory_policy == "speed"
        assert calculator.evaluator.harmonic_storage_policy == "retained"
    finally:
        calculator.evaluator = None


def test_staged_field_response_is_served(macefield_path):
    """Staged publishes `becs` on the field route in whole-module's shape."""
    atoms = _dielectric_atoms()
    calculator = _calculator(macefield_path, execution_pipeline="staged")
    try:
        calculator.calculate(atoms, properties=["energy", "becs"])
        becs = np.asarray(calculator.results["becs"])
        assert becs.shape == (len(atoms), 9)
        assert np.all(np.isfinite(becs))
    finally:
        calculator.evaluator = None


def test_polar_staged_is_admitted_by_name_on_device_backends(polar_path, monkeypatch):
    """The polar backbone mounts the MH-1 stage set on every backend.

    The selection policy admits ``MACE_Polar`` through ``MACE_Nonlinear``'s
    cells, whose device cells are ``whole-module`` and admitted, so the
    device backends select the same ``polar-mh1-backbone-bundle`` the host
    selects and the staged target follows the loaded device.
    """

    from symmetrix import calculator as calculator_module
    from symmetrix.policy import explicit_stage_recipe, load_policy_tables

    admitted = dict(load_policy_tables().explicit_stage_recipes)
    for device in ("cuda", "hip"):
        assert admitted[("MACE_Polar", device)] == "polar-mh1-backbone-bundle"
        recipe = explicit_stage_recipe("MACE_Polar", device)
        assert recipe.id == "polar-mh1-backbone-bundle"
        assert recipe.pipeline == "bundle"

    # Stop at the compiler boundary so the policy test needs no device.
    class BundleRequested(Exception):
        pass

    def capture_request(self, *, model_data, model_identity, target):
        assert self.staged_recipe == "polar-mh1-backbone-bundle"
        assert len(model_data["interactions"]) == 1
        raise BundleRequested(target)

    monkeypatch.setattr(Symmetrix, "_configure_mh1_pipeline_bundle", capture_request)
    for device, target in (("cuda", "sm_120"), ("hip", "gfx90a")):
        monkeypatch.setattr(
            calculator_module, "_policy_backend_key", lambda _, key=device: key
        )
        monkeypatch.setattr(
            Symmetrix, "_mh1_pipeline_bundle_target", lambda _, key=target: key
        )
        with pytest.raises(BundleRequested, match=target):
            _calculator(
                polar_path, execution_pipeline="staged", streamed_edges="direct"
            )


def test_polar_staged_refuses_a_malformed_gfx_target(polar_path, monkeypatch):
    """A malformed HIP architecture names no target.

    The policy admits the device request, so the target is what decides next:
    it follows the loaded device, and a malformed architecture fails closed
    with the family and backend named rather than selecting another route. A
    well-formed gfx architecture is the positive control.
    """

    from types import SimpleNamespace

    from symmetrix import calculator as calculator_module
    from symmetrix import symmetrix as native

    build_info = dict(native._backend_build_info())
    monkeypatch.setattr(
        calculator_module, "_policy_backend_key", lambda _, key="hip": key
    )
    monkeypatch.setattr(native, "_kokkos_default_execution_space", lambda: "Hip")

    def loaded_on(architecture):
        monkeypatch.setattr(
            native,
            "_backend_build_info",
            lambda: {**build_info, "architecture": architecture},
        )

    loaded_on("gfx_bad")
    with pytest.raises(
        PolicyAdmissionError,
        match="MACE_Polar on backend 'hip'.*offers no staged target",
    ):
        _calculator(polar_path, execution_pipeline="staged", streamed_edges="direct")

    loaded_on("gfx90a")
    assert (
        Symmetrix._mh1_pipeline_bundle_target(SimpleNamespace(policy_resolution=None))
        == "gfx90a"
    )


def test_retired_names_are_gone(model_paths):
    parameters = inspect.signature(Symmetrix.__init__).parameters
    assert "execution_pipeline" in parameters
    assert "execution_mh1_pipeline" not in parameters
    with pytest.raises(ValueError, match="execution_pipeline must be one of"):
        _calculator(model_paths["two_layer"], execution_pipeline="bundle")


def test_execution_staged_resolves_the_family_option_table(model_paths):
    calculator = _calculator(
        model_paths["mh1"],
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tiled", "tile_rows": 128},
    )
    try:
        assert calculator.execution_mh1_tile_mode == "tiled"
        assert calculator.execution_mh1_tile_rows == 128
    finally:
        calculator.evaluator = None


def test_execution_staged_rejects_a_foreign_key(model_paths):
    with pytest.raises(ValueError) as excinfo:
        _calculator(model_paths["two_layer"], execution_staged={"tile_rows": 64})
    assert "family 'mace' declares" in str(excinfo.value)
    assert "tile_rows" in str(excinfo.value)


def test_execution_staged_rejects_a_non_mapping(model_paths):
    with pytest.raises(ValueError, match="execution_staged must be a mapping"):
        _calculator(model_paths["two_layer"], execution_staged=["tile_rows"])


def test_execution_staged_refuses_the_recipe_derived_admission_knobs(model_paths):
    """The admission knobs the calculator derives are refused by name.

    ``stage_variants``, ``compile_policy``, and ``policy_cell`` resolve
    through the family table but reach the bundle through the model's
    artifact recipe (the policy resolution and its concrete stage map),
    never through ``execution_staged``: an explicit request is refused
    naming the key and the surface that honors it, ``Pipeline``'s ``staged``
    mapping.
    """

    with pytest.raises(ValueError) as excinfo:
        _calculator(
            model_paths["two_layer"],
            execution_staged={"compile_policy": "package-only"},
        )
    message = str(excinfo.value)
    assert "compile_policy" in message
    assert "Pipeline" in message
    for key, value in (
        ("stage_variants", {"r0_reverse": "deterministic"}),
        ("policy_cell", "a-policy-cell"),
    ):
        with pytest.raises(ValueError) as per_key:
            _calculator(model_paths["two_layer"], execution_staged={key: value})
        assert key in str(per_key.value)
    # The first offending key in sorted order is the one the refusal names.
    with pytest.raises(ValueError) as several:
        _calculator(
            model_paths["two_layer"],
            execution_staged={"stage_variants": None, "policy_cell": "a-policy-cell"},
        )
    assert "policy_cell" in str(several.value)
    assert "stage_variants" not in str(several.value)


def test_a_deprecated_staged_keyword_warns_once(model_paths):
    with pytest.warns(DeprecationWarning) as record:
        calculator = _calculator(
            model_paths["two_layer"],
            execution_mh0_state_policy="full-retention-v1",
        )
    try:
        assert len(record) == 1
        assert "state_policy" in str(record[0].message)
        assert calculator.execution_mh0_state_policy == "full-retention-v1"
        assert calculator.mh0_state_policy == "full-retention-v1"
    finally:
        calculator.evaluator = None


def test_a_cross_family_deprecated_keyword_resolves_through_its_publisher(
    model_paths,
):
    """The MH-1 tile keyword still works on an MH-0 model for its release.

    The deprecated prefixed keywords keep working on every model for their
    deprecation release, so ``execution_mh1_tile_rows`` on a foundation
    model resolves through the family that publishes it: exactly one
    ``DeprecationWarning`` naming the canonical key, the legacy attribute
    set, and construction succeeds.  It must not regress to a family
    refusal.
    """

    with pytest.warns(DeprecationWarning) as record:
        calculator = _calculator(model_paths["two_layer"], execution_mh1_tile_rows=64)
    try:
        assert len(record) == 1
        assert "tile_rows" in str(record[0].message)
        assert calculator.execution_mh1_tile_rows == 64
    finally:
        calculator.evaluator = None


def test_a_canonical_staged_key_and_its_alias_conflict(model_paths):
    with pytest.raises(ValueError, match="both"):
        _calculator(
            model_paths["mh1"],
            execution_staged={"tile_rows": 64},
            execution_mh1_tile_rows=64,
        )


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_modes_are_peers(pipeline, model_paths):
    atoms = _molecule()
    calculator = _calculator(model_paths["two_layer"], execution_pipeline=pipeline)
    calculator.calculate(atoms, properties=["energy", "energies", "forces"])
    results = calculator.results
    assert set(results) == {"energy", "free_energy", "energies", "forces"}
    assert len(results["energies"]) == len(atoms)
    assert np.asarray(results["forces"]).shape == (len(atoms), 3)
    assert "stress" not in results
    # The plain ASE surface reads the same published results.
    assert calculator.get_potential_energy(atoms) == pytest.approx(
        float(np.sum(results["energies"]))
    )
    calculator.evaluator = None


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_stress_is_published_when_requested(pipeline, model_paths):
    atoms = _molecule()
    calculator = _calculator(model_paths["two_layer"], execution_pipeline=pipeline)
    calculator.calculate(atoms, properties=["energy", "forces", "stress"])
    assert np.asarray(calculator.results["stress"]).shape == (6,)
    calculator.evaluator = None


def test_staged_matches_whole_module_with_default_skin(model_paths):
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    properties = ["energy", "energies", "forces"]
    native = Symmetrix(str(model_paths["two_layer"]), dtype="float32")
    native.calculate(atoms, properties=properties)
    staged = Symmetrix(
        str(model_paths["two_layer"]), dtype="float32", execution_pipeline="staged"
    )
    staged.calculate(atoms, properties=properties)
    for name in ("energies", "forces"):
        np.testing.assert_allclose(
            np.asarray(staged.results[name], dtype=float),
            np.asarray(native.results[name], dtype=float),
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg=name,
        )
    assert staged.results["energy"] == pytest.approx(
        native.results["energy"], rel=2.0e-4, abs=5.0e-4
    )


def test_retired_keyword_is_rejected(model_paths):
    with pytest.raises(TypeError, match="execution_mh1_pipeline.*execution_pipeline"):
        Symmetrix(str(model_paths["two_layer"]), execution_mh1_pipeline="bundle")


@pytest.mark.parametrize("streamed", ["reference", "non-compiled"])
def test_staged_refuses_removed_streamed_edges_spellings(streamed, model_paths):
    # The retired spellings never reach staged admission: the vocabulary
    # refusal fires first and names the reference implementation.
    with pytest.raises(ValueError, match="mace-torch"):
        _calculator(
            model_paths["two_layer"],
            execution_pipeline="staged",
            streamed_edges=streamed,
        )


def test_staged_zero_cell_stress_matches_whole_module(model_paths):
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    properties = ["energy", "forces", "stress"]
    native = Symmetrix(str(model_paths["two_layer"]), dtype="float32")
    native.calculate(atoms, properties=properties)
    staged = Symmetrix(
        str(model_paths["two_layer"]), dtype="float32", execution_pipeline="staged"
    )
    staged.calculate(atoms, properties=properties)
    np.testing.assert_allclose(
        np.asarray(staged.results["stress"], dtype=float),
        np.asarray(native.results["stress"], dtype=float),
        rtol=1.0e-3,
        atol=1.0e-8,
    )


def _assert_staged_results_match(native, staged, properties):
    for name in ("energies", "forces", "stress"):
        np.testing.assert_allclose(
            np.asarray(staged.results[name], dtype=float),
            np.asarray(native.results[name], dtype=float),
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg=name,
        )
    assert staged.results["energy"] == pytest.approx(
        native.results["energy"], rel=2.0e-4, abs=5.0e-4
    )
    if "polarization" in properties:
        np.testing.assert_allclose(
            staged.results["polarization"],
            native.results["polarization"],
            rtol=1.0e-4,
            atol=2.0e-7,
        )
        np.testing.assert_allclose(
            staged.results["node_energy"],
            native.results["node_energy"],
            rtol=1.0e-4,
            atol=5.0e-5,
        )


def _assert_staged_reuse_active(calculator):
    """The staged run must actually be executing adjoint reuse.

    The report, not the request, is the evidence: a silent admission
    fallback to retention fails here before any numerical tolerance can
    absorb it, and a binding that reclaims nothing is not reuse.
    """

    assert calculator.mh0_state_policy == "reuse-adjoints-v1", (
        calculator.mh0_state_policy,
        calculator.mh0_state_policy_reason,
    )
    assert calculator.mh0_state_policy_reason is None
    report = calculator.evaluator.foundation_pipeline_report
    assert report["state_policy"] == "reuse-adjoints-v1"
    assert int(report["reused_state_bytes"]) > 0


def _assert_staged_matches(native, staged, properties):
    _assert_staged_results_match(native, staged, properties)
    _assert_staged_reuse_active(staged)
    native.evaluator = None
    staged.evaluator = None


def test_staged_single_layer_reuse_results_match_whole_module(model_paths):
    """Single-layer staged reuse matches whole-module direct on E/F/S.

    Single-layer binds only phi0_adj/a0_adj/m0_adj, so this is the parity
    gate for the reduced binding table, including the readout that keeps
    h1_adj distinct from h1.
    """

    atoms = _molecule()
    properties = ["energy", "energies", "forces", "stress"]
    native = _calculator(model_paths["single_layer"])
    native.calculate(atoms, properties=properties)
    staged = _calculator(model_paths["single_layer"], execution_pipeline="staged")
    staged.calculate(atoms, properties=properties)
    _assert_staged_matches(native, staged, properties)


def test_staged_reuse_repeat_evaluations_after_reset_match_whole_module(model_paths):
    """Three post-reset evaluations on new geometry stay in parity.

    Reuse parks adjoints in the primals' slabs, so every new evaluation
    must overwrite the previous run's adjoint bytes before the forward
    pass reads them; a stale slab surfaces as a force or stress drift
    against whole-module direct on the next geometry.
    """

    base = _molecule()
    properties = ["energy", "energies", "forces", "stress"]
    native = _calculator(model_paths["two_layer"])
    staged = _calculator(model_paths["two_layer"], execution_pipeline="staged")
    energies = []
    try:
        for drift in (0.0, 0.09, -0.06):
            moved = base.copy()
            moved.positions[2] = moved.positions[2] + np.array(
                [drift, 0.5 * drift, 0.0]
            )
            staged.reset()
            staged.calculate(moved, properties=properties)
            native.calculate(moved, properties=properties)
            _assert_staged_results_match(native, staged, properties)
            _assert_staged_reuse_active(staged)
            energies.append(float(staged.results["energy"]))
        assert min(abs(a - b) for a, b in zip(energies, energies[1:])) > 1.0e-9
    finally:
        native.evaluator = None
        staged.evaluator = None


def test_staged_results_match_whole_module(model_paths):
    atoms = _molecule()
    properties = ["energy", "energies", "forces", "stress"]
    native = _calculator(model_paths["two_layer"])
    native.calculate(atoms, properties=properties)
    staged = _calculator(model_paths["two_layer"], execution_pipeline="staged")
    staged.calculate(atoms, properties=properties)
    _assert_staged_matches(native, staged, properties)


def test_staged_macefield_results_match_whole_module(macefield_path):
    atoms = _dielectric_atoms()
    properties = ["energy", "energies", "forces", "stress", "polarization"]
    native = _calculator(macefield_path)
    native.calculate(atoms, properties=properties)
    staged = _calculator(macefield_path, execution_pipeline="staged")
    staged.calculate(atoms, properties=properties)
    _assert_staged_matches(native, staged, properties)


def test_staged_macefield_serves_the_execution_observer(macefield_path):
    """A staged field model publishes the walk's retained fields.

    The staged observer refusal is gated on the LES section, so a MACEField
    model reaches the observer without an admission test of its own. This pins
    that a field walk captures every canonical field, and that enabling the
    observer (which pins full retention) leaves the default staged evaluation's
    energy and forces in place.
    """

    atoms = _dielectric_atoms()
    properties = ["energy", "forces"]
    staged = _calculator(macefield_path, execution_pipeline="staged")
    try:
        staged.calculate(atoms, properties=properties)
        assert "factorized_observer" not in staged.results
        energy = float(staged.results["energy"])
        forces = np.array(staged.results["forces"], dtype=float)
        staged.evaluator._set_factorized_observer(True)
        assert staged.evaluator.factorized_observer_enabled
        staged.calculate(atoms, properties=properties)
        published = staged.results["factorized_observer"]
        assert tuple(published) == pipeline_artifacts.FOUNDATION_OBSERVER_FIELDS
        for name, entry in published.items():
            assert entry["ready"], name
            assert np.asarray(entry["array"]).size > 0, name
        assert float(staged.results["energy"]) == pytest.approx(
            energy, rel=2.0e-4, abs=5.0e-4
        )
        np.testing.assert_allclose(
            np.asarray(staged.results["forces"], dtype=float),
            forces,
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg="forces",
        )
    finally:
        staged.evaluator = None


# -- staged MH-0 state policy default --------------------------------------


@pytest.mark.parametrize("route", ("two_layer", "single_layer"))
def test_staged_defaults_to_adjoint_reuse(model_paths, route):
    """The staged route reports reuse with no fallback reason.

    The default lives in the native predicate, so the calculator attribute
    and the evaluator report agree whether or not the capacity plan has
    re-applied its implied request.
    """

    calculator = _calculator(model_paths[route], execution_pipeline="staged")
    try:
        assert calculator.mh0_state_policy == "reuse-adjoints-v1"
        assert calculator.mh0_state_policy_reason is None
        calculator.calculate(_molecule(), properties=["energy"])
        assert calculator.mh0_state_policy == "reuse-adjoints-v1"
        assert calculator.mh0_state_policy_reason is None
        assert (
            calculator.evaluator.foundation_pipeline_report["state_policy"]
            == "reuse-adjoints-v1"
        )
    finally:
        calculator.evaluator = None


def test_staged_unpinned_retention_request_still_reuses(model_paths):
    """An unpinned retention request on the staged route is no decision.

    Only a pinned request selects retention there; the staged default is a
    property of the predicate, so unpinning restores reuse without any
    further call.
    """

    calculator = _calculator(model_paths["two_layer"], execution_pipeline="staged")
    evaluator = calculator.evaluator
    try:
        evaluator._set_mh0_state_policy("full-retention-v1", pin=False)
        assert evaluator.mh0_state_policy == "reuse-adjoints-v1"
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        assert evaluator.mh0_state_policy == "full-retention-v1"
    finally:
        calculator.evaluator = None


def test_staged_explicit_retention_survives_the_capacity_plan(model_paths):
    """An explicit policy argument pins and is never overwritten.

    The implied capacity plan overwrites the stored request today; the pin
    must hold across activation, ``configure_direct_jit()``, and a full
    evaluation.
    """

    calculator = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float32",
        neighbor_skin=0.0,
        execution_pipeline="staged",
        execution_mh0_state_policy="full-retention-v1",
        _defer_direct_jit=True,
    )
    try:
        assert calculator.mh0_state_policy == "full-retention-v1"
        assert calculator.execution_mh0_state_policy == "full-retention-v1"
        calculator.configure_direct_jit()
        assert calculator.mh0_state_policy == "full-retention-v1"
        calculator.calculate(_molecule(), properties=["energy"])
        assert calculator.mh0_state_policy == "full-retention-v1"
        assert calculator.mh0_state_policy_reason is None
        assert (
            calculator.evaluator.foundation_pipeline_report["state_policy"]
            == "full-retention-v1"
        )
    finally:
        calculator.evaluator = None


def test_staged_speed_profile_stays_retained_with_admission_reason(model_paths):
    """Speed does not admit reuse on the host: retained, reason named.

    The speed plan keeps the state-free M0 implementation out of the host
    admission (M1 still resolves to recompute there), so the staged default
    is refused by admission, not by an exception.
    """

    calculator = _calculator(
        model_paths["two_layer"],
        execution_pipeline="staged",
        execution_profile="speed",
    )
    try:
        assert calculator.mh0_state_policy == "full-retention-v1"
        assert calculator.mh0_state_policy_reason in (
            "M1 polynomial recomputation is not active",
            "a state-free R0 implementation is not active",
            "a state-free M0 implementation is not active",
        )
        calculator.calculate(_molecule(), properties=["energy"])
        assert calculator.mh0_state_policy == "full-retention-v1"
    finally:
        calculator.evaluator = None


def test_whole_module_policy_surface_is_unchanged(model_paths):
    """The whole-module default keeps its capacity request; a pin survives.

    The implied capacity plan still requests reuse for the default route,
    and an explicit full-retention argument now survives it instead of
    being overwritten.
    """

    default = _calculator(model_paths["two_layer"])
    try:
        assert default.mh0_state_policy == "reuse-adjoints-v1"
        assert default.mh0_state_policy_reason is None
    finally:
        default.evaluator = None
    pinned = _calculator(
        model_paths["two_layer"],
        execution_mh0_state_policy="full-retention-v1",
    )
    try:
        assert pinned.mh0_state_policy == "full-retention-v1"
        assert pinned.mh0_state_policy_reason is None
    finally:
        pinned.evaluator = None


# -- staged refusals that stay, each pinned by name --------------------------------


def test_staged_maceles_refuses_observers_by_name(model_paths):
    """The staged MACELES route installs no observer capture; it refuses.

    ``MACELES`` under ``execution_pipeline="staged"`` serves the foundation
    bundle from the evaluator (``foundation-in-evaluator``), not the cursor
    whose retained fields the observer copies. Accepting the setter there
    left it enabled and inert, so the staged arm refuses by name instead;
    whole-module admission is untouched.
    """

    staged = _calculator(model_paths["maceles"], execution_pipeline="staged")
    try:
        assert staged.staged_mechanism == "foundation-in-evaluator"
        with pytest.raises(ValueError) as refused:
            staged.evaluator._set_factorized_observer(True)
        assert str(refused.value) == (
            "Foundation pipeline evaluation does not support observers on the "
            "MACELES route."
        )
        assert not staged.evaluator.factorized_observer_enabled
    finally:
        staged.evaluator = None


def test_staged_native_serves_observers_and_parameter_gradients(model_paths):
    """The observer and every gradient group are served on staged.

    Neither capability has a calculator keyword, so both live in the native
    setters. The observer copies the cursor's retained fields and pins full
    retention; the gradient setter admits the staged route and its replay
    publishes whole-module's complete group set after the walk
    (`test_staged_parameter_gradients.py` pins the group set, the refusals
    and the parity).
    """
    model_path = model_paths["two_layer"]
    staged = _calculator(model_path, execution_pipeline="staged")
    try:
        staged.evaluator._set_factorized_observer(True)
        assert staged.evaluator.factorized_observer_enabled
        staged.calculate(_molecule(), properties=["energy", "forces"])
        assert staged.results["factorized_observer"]["a0"]["ready"]
        with pytest.raises(ValueError, match="full-retention-v1"):
            staged.evaluator._set_mh0_state_policy("reuse-adjoints-v1")
        staged.evaluator.set_execution_parameter_gradients(True)
        assert staged.evaluator.execution_parameter_gradients_enabled
        staged.calculate(_molecule(), properties=["energy", "forces"])
        result = staged.evaluator.execution_parameter_gradients()
        assert result["ready"]
        assert {group["name"] for group in result["groups"]} == {
            "H0_weights",
            "A0_weights.l0",
            "A0_weights.l1",
            "A0_weights.l2",
            "A0_weights.l3",
            "A1_weights.l0",
            "A1_weights.l1",
            "A1_weights.l2",
            "A1_weights.l3",
            "compact_radial.R0.weights.0",
            "compact_radial.R0.weights.1",
            "compact_radial.R1.weights.0",
            "compact_radial.R1.weights.1",
        }
    finally:
        staged.evaluator = None


def test_staged_publishes_the_whole_module_field_response_keys(macefield_path):
    """Staged and whole-module publish `becs` and `polarizability` alike.

    Neither property refuses on the staged field route any more; the staged
    values are the gated field differences, pinned on the oracle cases in
    `test_macefield_foundation_stage.py`.
    """
    atoms = _dielectric_atoms()
    properties = ["energy", "becs", "polarizability"]
    staged = _calculator(macefield_path, execution_pipeline="staged")
    whole_module = _calculator(macefield_path)
    try:
        staged.calculate(atoms, properties=properties)
        whole_module.calculate(atoms, properties=properties)
        for name in ("becs", "polarizability"):
            assert (
                np.asarray(staged.results[name]).shape
                == np.asarray(whole_module.results[name]).shape
            )
    finally:
        whole_module.evaluator = None
        staged.evaluator = None


@pytest.fixture(scope="module")
def alchemical_strong_path(tmp_path_factory):
    """The staged-admissible two-interaction model the native weight suite uses."""

    import json

    from foundation_stage_test_utils import _pipeline_capture_model
    from test_staged_alchemical_native import _strong_model

    directory = tmp_path_factory.mktemp("execution-pipeline-alchemical")
    source = directory / "capture.json"
    source.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return _strong_model(source, directory / "strong.json")


@pytest.mark.parametrize("slot_weights", [(1.0, 0.0), (0.35, 0.65), (0.0, 1.0)])
def test_staged_alchemical_matches_whole_module(alchemical_strong_path, slot_weights):
    """Staged publishes the whole-module alchemical keys within its tolerance."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    calculators = {}
    try:
        for mode in ("whole-module", "staged"):
            config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=slot_weights)
            calculators[mode] = _calculator(
                alchemical_strong_path, execution_pipeline=mode, alchemical=config
            )
            calculators[mode].calculate(
                _molecule(), properties=["energy", "energies", "forces", "stress"]
            )
            results = calculators[mode].results
            assert set(results) == {
                "energy",
                "free_energy",
                "energies",
                "forces",
                "stress",
            }
            assert results["energies"].shape == (3,)
            assert results["forces"].shape == (3, 3)
            assert results["stress"].shape == (6,)
        _assert_staged_results_match(
            calculators["whole-module"],
            calculators["staged"],
            ["energies", "forces", "stress"],
        )
        # The whole-module float32 alchemical tolerance is the ceiling.
        for name in ("energies", "forces", "stress"):
            np.testing.assert_allclose(
                calculators["staged"].results[name],
                calculators["whole-module"].results[name],
                rtol=0,
                atol=3e-5,
                err_msg=name,
            )
        _assert_staged_reuse_active(calculators["staged"])
    finally:
        for calculator in calculators.values():
            calculator.evaluator = None


def test_staged_joined_neighbor_skin_rule(model_paths):
    """Staged joined batches admit a wider joined skin than neighbor_skin."""

    wider = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=1.0,
        joined_neighbor_skin=2.0,
    )
    try:
        assert wider.neighbor_skin == 1.0
        assert wider.joined_neighbor_skin == 2.0
        assert wider._mh0_staged_pipeline is not None
    finally:
        wider.evaluator = None
    admitted = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=1.0,
        joined_neighbor_skin=1.0,
    )
    try:
        assert admitted.neighbor_skin == admitted.joined_neighbor_skin == 1.0
        assert admitted._mh0_staged_pipeline is not None
    finally:
        admitted.evaluator = None


def test_staged_serves_alchemical_weights(model_paths):
    """A two-layer model with an AlchemicalConfig publishes physical energies."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65])
    staged = _calculator(
        model_paths["two_layer"], execution_pipeline="staged", alchemical=config
    )
    try:
        staged.calculate(_molecule(), properties=["energy", "energies", "forces"])
        energies = np.asarray(staged.results["energies"], dtype=float)
        forces = np.asarray(staged.results["forces"], dtype=float)
        # One row per physical atom: the expanded graph has four nodes.
        assert len(staged._alchemical_topology.node_atomic_numbers) == 4
        assert energies.shape == (3,)
        assert forces.shape == (3, 3)
        assert np.all(np.isfinite(energies))
        assert np.all(np.isfinite(forces))
        assert staged.evaluator.alchemical_weights_active
        assert staged.evaluator.foundation_pipeline_report["weights_active"] == "true"
    finally:
        staged.evaluator = None


def test_staged_alchemical_refuses_num_neigh_that_does_not_sum(
    model_paths, monkeypatch
):
    """A num_neigh disagreeing with the edge stream is refused by name.

    The whole-module route checks the neighbor counts against the edge
    stream before any cast; the staged alchemical preparation must refuse
    the same mismatch before its int32 cast, so a wrong count cannot
    silently reshape the expanded graph.
    """

    from symmetrix.mace_alchemical import AlchemicalConfig

    config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65])
    staged = _calculator(
        model_paths["two_layer"], execution_pipeline="staged", alchemical=config
    )
    try:
        atoms = _molecule()
        (
            num_nodes,
            node_types,
            num_neigh,
            sources,
            neigh_types,
            xyz,
            radius,
            receivers,
        ) = staged._mace_inputs(atoms)
        mismatched = np.asarray(num_neigh, dtype=np.int64).copy()
        mismatched[0] += 1
        monkeypatch.setattr(
            staged,
            "_mace_inputs",
            lambda atoms: (
                num_nodes,
                node_types,
                mismatched,
                sources,
                neigh_types,
                xyz,
                radius,
                receivers,
            ),
        )
        with pytest.raises(
            ValueError,
            match=r"num_neigh sums to \d+ but the graph carries \d+ edges",
        ):
            staged.calculate(atoms, properties=["energy", "energies", "forces"])
    finally:
        staged.evaluator = None


def test_staged_alchemical_refuses_fractional_num_neigh(model_paths, monkeypatch):
    """A non-integer num_neigh is refused before the int32 cast truncates it."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65])
    staged = _calculator(
        model_paths["two_layer"], execution_pipeline="staged", alchemical=config
    )
    try:
        atoms = _molecule()
        (
            num_nodes,
            node_types,
            num_neigh,
            sources,
            neigh_types,
            xyz,
            radius,
            receivers,
        ) = staged._mace_inputs(atoms)
        fractional = np.asarray(num_neigh, dtype=np.float64)
        fractional[0] += 0.5
        monkeypatch.setattr(
            staged,
            "_mace_inputs",
            lambda atoms: (
                num_nodes,
                node_types,
                fractional,
                sources,
                neigh_types,
                xyz,
                radius,
                receivers,
            ),
        )
        with pytest.raises(ValueError, match=r"num_neigh must be an integer array"):
            staged.calculate(atoms, properties=["energy", "energies", "forces"])
    finally:
        staged.evaluator = None


# -- execution_deterministic default and keyword contract ---------------------


def test_execution_deterministic_defaults_off_and_keeps_the_selection(model_paths):
    """Without the switch the recorded selection is the recipe's, verbatim.

    The default ``False`` changes no variant, reason, or mechanism: the
    admitted map equals the policy's explicit stage recipe for the loaded
    backend, exactly as before the switch existed.
    """

    staged = _calculator(model_paths["two_layer"], execution_pipeline="staged")
    try:
        assert staged.execution_deterministic is False
        _recipe, variants = prepare._stage_selection("MACE", _backend_key())
        assert staged.staged_stage_variants == dict(variants)
        assert "deterministic" not in staged.staged_selection_reason
    finally:
        staged.evaluator = None


def test_execution_deterministic_must_be_a_bool(model_paths):
    with pytest.raises(ValueError, match="execution_deterministic must be a bool"):
        _calculator(model_paths["two_layer"], execution_deterministic="yes")


def test_execution_deterministic_admits_the_parameter_gradient_replay(model_paths):
    """The deterministic switch and the gradient replay coexist on host.

    The switch orders the walk's energy, forces and stress. The replay is
    fixed-order by its own construction on both replay modes (`host` is a
    serial host loop, `kokkos` the fixed-order two-phase reduce) and does not
    change with the switch, so gradients enabled beside
    ``execution_deterministic=True`` are admitted rather than refused, the
    groups are published, and two evaluations are bitwise equal, the walk's
    energy, forces and stress included.
    """

    atoms = _molecule()
    properties = ["energy", "forces", "stress"]
    staged = _calculator(
        model_paths["two_layer"],
        execution_pipeline="staged",
        execution_deterministic=True,
    )
    try:
        staged.evaluator.set_execution_parameter_gradients(True)
        assert staged.evaluator.execution_parameter_gradients_enabled
        samples = []
        for _ in range(2):
            staged.calculate(atoms, properties=properties)
            samples.append(
                (
                    float(np.asarray(staged.results["energy"])),
                    np.array(staged.results["forces"], copy=True),
                    np.array(staged.results["stress"], copy=True),
                )
            )
        assert staged.staged_stage_variants["r0_reverse"] == "deterministic"
        assert staged.staged_stage_variants["r1_reverse"] == "deterministic"
        result = staged.evaluator.execution_parameter_gradients()
        assert result["ready"]
        assert {group["name"] for group in result["groups"]} == {
            "H0_weights",
            "A0_weights.l0",
            "A0_weights.l1",
            "A0_weights.l2",
            "A0_weights.l3",
            "A1_weights.l0",
            "A1_weights.l1",
            "A1_weights.l2",
            "A1_weights.l3",
            "compact_radial.R0.weights.0",
            "compact_radial.R0.weights.1",
            "compact_radial.R1.weights.0",
            "compact_radial.R1.weights.1",
        }
        first = samples[0]
        assert samples[1][0] == first[0], "the energy drifted"
        np.testing.assert_array_equal(samples[1][1], first[1])
        np.testing.assert_array_equal(samples[1][2], first[2])
    finally:
        staged.evaluator = None


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("depth", [1, 3])
def test_variable_depth_mh1_native_calculator(depth, dtype, tmp_path):
    from test_mh1 import _make_generalized_mh1

    _, model = _make_generalized_mh1(MH1_SHAPE, num_interactions=depth)
    path = _write_model(tmp_path, "mh1", model)
    atoms = Atoms(
        "SiH2",
        positions=[[0.2, 0.0, 0.0], [1.3, 0.2, 0.1], [0.3, 1.6, 0.4]],
        cell=[6.0, 6.0, 6.0],
        pbc=True,
    )
    properties = ["energy", "forces", "stress"]
    options = {"dtype": dtype, "streamed_edges": "direct"}
    whole = Symmetrix(str(path), **options, execution_pipeline="whole-module")
    staged = Symmetrix(str(path), **options, execution_pipeline="staged")
    assert staged.evaluator.mh1_pipeline_bundle_ready
    assert staged.evaluator.mh1_pipeline_walk == "native"
    for _ in range(2):
        staged.calculate(atoms, properties=properties)
        whole.calculate(atoms, properties=properties)
        for name in properties:
            np.testing.assert_allclose(
                staged.results[name],
                whole.results[name],
                atol=5e-4 if dtype == "float32" else 2e-8,
                rtol=5e-4 if dtype == "float32" else 2e-8,
                equal_nan=False,
                err_msg=name,
            )
        atoms.positions[1, 0] += 0.02
    assert staged.evaluator.mh1_walk_evaluation_count == 2
