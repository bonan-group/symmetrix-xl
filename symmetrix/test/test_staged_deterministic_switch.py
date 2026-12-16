"""The ``execution_deterministic`` switch and the deterministic staged route.

``Symmetrix(..., execution_pipeline="staged", execution_deterministic=True)``
selects the ``deterministic`` variant of every reverse radial stage the
model's stage order declares (``r0_reverse``, and ``r1_reverse`` for a
two-layer model), on top of the admitted stage recipe.  With the ordered
finalize and the ordered stress fold the selection follows (seats X4 and
XF1), ten evaluations of one positions set are bitwise in energy, forces
and stress on host and CUDA ``sm_120``.  The default is ``False`` and
changes nothing; every arm the route does not serve refuses by name.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from symmetrix import Symmetrix

MH1_SHAPE = (8, 4, 8, 2, [7, 9])
EVALUATIONS = 10
PROPERTIES = ["energy", "forces", "stress"]
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def model_paths(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model
    from test_mh1 import _make_generalized_mh1
    from test_single_layer_foundation_pipeline import _executable_single_layer_model
    from test_staged_alchemical_native import _strong_model
    from test_staged_les_d3 import _mace_les_model

    directory = tmp_path_factory.mktemp("deterministic-switch")
    capture = _write_model(directory, "two", _pipeline_capture_model())
    strong = directory / "strong.json"
    _strong_model(capture, strong)
    _, mh1_model = _make_generalized_mh1(MH1_SHAPE)
    return {
        "two_layer": capture,
        "single_layer": _write_model(
            directory, "single", _executable_single_layer_model()
        ),
        "alchemical": strong,
        "mh1": _write_model(directory, "mh1", mh1_model),
        "maceles": _write_model(directory, "les", _mace_les_model()),
    }


@pytest.fixture(scope="module")
def macefield_path(tmp_path_factory, request):
    from symmetrix.extract_mace_data import extract_mace_data

    # The conftest session fixture skips this parameter, not the module, when
    # mace-field is absent.
    checkpoint = request.getfixturevalue("macefield_model_path")
    directory = tmp_path_factory.mktemp("deterministic-switch-field")
    return _write_model(
        directory,
        "field",
        extract_mace_data(checkpoint, species=[7, 13], head="mp-dielectric"),
    )


def _molecule():
    # A finite cell supplies the graph/stress volume.
    from foundation_stage_test_utils import _water_atoms

    return _water_atoms()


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


def _bundle_stages(calculator):
    prepared = calculator._mh0_pipeline_prepared
    assert prepared is not None
    return prepared.full_records


def _observe(calculator, atoms):
    calculator.calculate(atoms, properties=PROPERTIES)
    return (
        float(np.asarray(calculator.results["energy"])),
        np.array(calculator.results["forces"], copy=True),
        np.array(calculator.results["stress"], copy=True),
    )


@pytest.mark.parametrize("model", ["single_layer", "two_layer"])
def test_execution_deterministic_selects_the_reverse_variants(model, model_paths):
    """The switch overlays the deterministic variant on the reverse stages.

    ``r0_reverse`` takes the ``deterministic`` variant on both routes;
    ``r1_reverse`` takes it on the two-layer route and is absent from the
    single-layer bundle, so the overlay names only stages the model's
    stage order declares.  The calculator records the same selection and
    a reason that names the deterministic variants.
    """

    calculator = _calculator(
        model_paths[model], execution_pipeline="staged", execution_deterministic=True
    )
    try:
        stages = _bundle_stages(calculator)
        assert stages["r0_reverse"]["artifact_id"].endswith(":deterministic")
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        if model == "two_layer":
            assert stages["r1_reverse"]["artifact_id"].endswith(":deterministic")
            assert calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        else:
            assert "r1_reverse" not in stages
            assert calculator.staged_stage_variants["r1_reverse"] != "deterministic"
        reason = calculator.staged_selection_reason
        assert "execution_deterministic" in reason
        assert "deterministic" in reason
        assert "r0_reverse" in reason
        assert ("r1_reverse" in reason) == (model == "two_layer")
    finally:
        calculator.evaluator = None


@pytest.mark.parametrize("model", ["single_layer", "two_layer", "alchemical"])
def test_execution_deterministic_is_bitwise_across_evaluations(
    model, model_paths, monkeypatch
):
    """Ten evaluations of one positions set are bitwise in E, F and S.

    The single-layer case keeps the host graph (the control); the two-layer
    case requests the Kokkos graph, which is the device-graph drifting case
    on a device backend; the alchemical case is the strong two-layer model
    with slot weights.  With the switch on, all three are bitwise on every
    backend the route serves.
    """

    if model == "two_layer":
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
        path = model_paths["two_layer"]
        kwargs = {"neighbor_skin": 0.5}
    else:
        monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
        path = model_paths[model]
        kwargs = {}
    if model == "alchemical":
        from symmetrix.mace_alchemical import AlchemicalConfig

        kwargs["alchemical"] = AlchemicalConfig(
            groups=[[(0, 8)], [(0, 1)]], weights=(0.35, 0.65)
        )
    calculator = Symmetrix(
        str(path),
        dtype="float32",
        execution_pipeline="staged",
        execution_deterministic=True,
        **kwargs,
    )
    atoms = _molecule()
    try:
        samples = [_observe(calculator, atoms) for _ in range(EVALUATIONS)]
        # The switch reached the loaded bundle, not a default one.
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        if model == "single_layer":
            assert calculator.staged_stage_variants["r1_reverse"] != "deterministic"
        else:
            assert calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        first = samples[0]
        for index, (energy, forces, stress) in enumerate(samples[1:], start=2):
            assert energy == first[0], f"round {index}: the energy drifted"
            np.testing.assert_array_equal(forces, first[1], err_msg=f"round {index}")
            np.testing.assert_array_equal(stress, first[2], err_msg=f"round {index}")
    finally:
        calculator.evaluator = None


def test_execution_deterministic_refuses_by_name(model_paths, macefield_path):
    """Every arm the deterministic route does not serve refuses by name."""

    # Whole-module: the switch is a staged-route selection.
    with pytest.raises(ValueError, match="execution_deterministic"):
        _calculator(model_paths["two_layer"], execution_deterministic=True)
    # An MH1 family: the MH1 stage set has no deterministic variants. The
    # match is the by-name text, so a family-level alias refusal cannot
    # satisfy it.
    with pytest.raises(ValueError, match="not available for"):
        _calculator(
            model_paths["mh1"],
            execution_pipeline="staged",
            execution_deterministic=True,
        )
    # MACEField and MACELES: their staged routes are not qualified.
    with pytest.raises(ValueError, match="execution_deterministic"):
        _calculator(
            macefield_path, execution_pipeline="staged", execution_deterministic=True
        )
    with pytest.raises(ValueError, match="execution_deterministic"):
        _calculator(
            model_paths["maceles"],
            execution_pipeline="staged",
            execution_deterministic=True,
        )
    # The tiled plan: use_tiled_execution and the debug tiled plans.
    with pytest.raises(ValueError, match="execution_deterministic"):
        _calculator(
            model_paths["two_layer"],
            execution_pipeline="staged",
            streamed_edges="direct",
            execution_profile="capacity",
            use_tiled_execution=True,
            execution_deterministic=True,
        )
    for plan in ("mh0-single-layer-tiled-v1", "mh0-dual-layer-tiled-v1"):
        with pytest.raises(ValueError, match="execution_deterministic"):
            _calculator(
                model_paths["two_layer"],
                execution_pipeline="staged",
                streamed_edges="direct",
                execution_profile="capacity",
                _debug_execution_plan=plan,
                execution_deterministic=True,
            )


def test_execution_deterministic_follows_a_replaced_evaluator(model_paths):
    """The selection is recomputed at admission, not cached at construction.

    The suite's cleanup drops a calculator's evaluator
    (``calculator.evaluator = None``); a caller that replaces it does the
    reverse and re-runs the staged admission, so the deterministic overlay
    must be re-applied to the new evaluator's bundle from the model's
    stage order.
    """

    from symmetrix import pipeline_artifacts

    calculator = _calculator(
        model_paths["two_layer"],
        execution_pipeline="staged",
        execution_deterministic=True,
    )
    try:
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        # The cleanup's half: drop the original evaluator.
        calculator.evaluator = None
        # The replacement's half: a fresh evaluator over the same model,
        # admitted the way the constructor admits it.
        path, model_data = pipeline_artifacts.load_model(model_paths["two_layer"])
        route = pipeline_artifacts.resolve_route(model_data)
        handle = pipeline_artifacts.make_evaluator(
            path,
            model_data,
            route,
            target=calculator.staged_target,
            precision="float32",
            cache_root=None,
        )
        calculator.evaluator = handle.evaluator
        handle.evaluator._set_direct_foundation(True)
        handle.evaluator._set_direct_foundation_pipeline(True)
        handle.evaluator.set_streamed_edges("direct")
        calculator._configure_staged_pipeline()
        stages = _bundle_stages(calculator)
        assert stages["r0_reverse"]["artifact_id"].endswith(":deterministic")
        assert stages["r1_reverse"]["artifact_id"].endswith(":deterministic")
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        assert calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        assert "execution_deterministic" in calculator.staged_selection_reason
    finally:
        calculator.evaluator = None


def test_execution_deterministic_serves_float64_on_the_host_and_sm120_targets(
    model_paths,
):
    """The FP64 host and sm_120 targets render the deterministic variants.

    The FP64 staged route is served on the host and ``sm_120`` targets; the
    stage bodies are emitted in the FP32 spelling and routed through the
    scalar-spelling pass, so the same deterministic variants are admitted in
    FP64 on the host target and on the CUDA ``sm_120`` device (the plan's
    Review Focus float64 case).
    """

    if _backend_key() not in ("host", "cuda"):
        pytest.skip(
            "the FP64 staged route is served on the host and sm_120 targets, "
            "and the loaded backend is neither cpu nor cuda"
        )
    calculator = Symmetrix(
        str(model_paths["two_layer"]),
        dtype="float64",
        execution_pipeline="staged",
        execution_deterministic=True,
    )
    try:
        stages = _bundle_stages(calculator)
        assert stages["r0_reverse"]["artifact_id"].endswith(":deterministic")
        assert stages["r1_reverse"]["artifact_id"].endswith(":deterministic")
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        calculator.calculate(_molecule(), properties=PROPERTIES)
        assert np.isfinite(calculator.results["energy"])
        assert np.all(np.isfinite(calculator.results["forces"]))
        assert np.all(np.isfinite(calculator.results["stress"]))
    finally:
        calculator.evaluator = None


def test_documents_state_how_to_select_the_deterministic_route():
    """The user and reference documents state the switch's contract.

    The plan's Review Focus: no ``SYMMETRIX_*`` environment variable
    selects the switch, and the documents say so.
    """

    sentence = "No `SYMMETRIX_*` environment variable selects it"
    for relative in ("docs/user/execution.md", "docs/reference/python_api.md"):
        # Whitespace is normalized the way the publication documentation
        # tests normalize it: the documents wrap the sentence across lines.
        text = " ".join((REPOSITORY_ROOT / relative).read_text().split())
        assert "execution_deterministic" in text, relative
        assert sentence in text, relative
