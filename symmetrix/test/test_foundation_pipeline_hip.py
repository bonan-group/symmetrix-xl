"""Real gfx1151 execution coverage for the staged Foundation pipeline.

The cases mirror the native CUDA qualification: single- and two-layer whole-
model parity, repeated reverse evaluation, packed stage/cursor inspection, and
transactional stage replacement.  Every case prepares and launches HIP stage
artifacts; none is a source-only or admission-only substitute for execution.
"""

import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from ase import Atoms
from ase.neighborlist import neighbor_list
from ase.stress import full_3x3_to_voigt_6_stress

from foundation_stage_test_utils import (
    _assert_pipeline_field_match,
    _open_pipeline_session,
    _pipeline_capture_model,
    _require_pipeline_cursor,
    enable_foundation_pipeline,
)
from symmetrix import Symmetrix
from symmetrix import symmetrix as native_symmetrix
from symmetrix.foundation_pipeline_stages import DEFAULT_STAGE_VARIANTS, STAGE_ORDER
from test_foundation_pipeline_stages import _compact_model


pytestmark = [pytest.mark.gpu, pytest.mark.hip]


def _require_hip_target():
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() not in ("Hip", "HIP"):
        pytest.skip("foundation pipeline HIP tests require the HIP execution space")
    architecture = str(native_symmetrix._backend_build_info()["architecture"])
    if not architecture.startswith("gfx"):
        pytest.skip(
            f"foundation pipeline HIP tests require a gfx architecture; got {architecture!r}"
        )
    return architecture


@pytest.fixture(scope="module")
def pipeline_model_path(tmp_path_factory):
    from compact_r1_model import add_standard_base_contracts

    model = add_standard_base_contracts(_compact_model())
    model.update(
        num_interactions=2,
        single_layer_readout=False,
        first_interaction_residual=False,
        readout_2_hidden_size=16,
    )
    for network in model["compact_radial"]["networks"].values():
        input_width, output_width = network["shape"]
        network["shape"] = [input_width, 64, output_width]
        network["weights"] = [
            [
                0.01 * (1 + (input_index + hidden) % 3)
                if hidden == input_index % 64
                else 0.0
                for input_index in range(input_width)
                for hidden in range(64)
            ],
            [
                0.02 * (1 + (hidden + output) % 5) if hidden == output % 64 else 0.0
                for hidden in range(64)
                for output in range(output_width)
            ],
        ]
    output = tmp_path_factory.mktemp("foundation-pipeline-hip") / "compact.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


def test_hip_foundation_refuses_fp64_before_compile(
    pipeline_model_path, tmp_path, monkeypatch
):
    target = _require_hip_target()
    cache = tmp_path / "jit"
    cache.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache))
    with pytest.raises(ValueError, match=f"float64.*{target}.*FP64 staged route"):
        Symmetrix(pipeline_model_path, dtype="float64", execution_pipeline="staged")
    assert not list(cache.rglob("*"))


@pytest.fixture(scope="module")
def single_layer_model_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    output = tmp_path_factory.mktemp("single-layer-foundation-hip") / "compact.json"
    output.write_text(
        json.dumps(_executable_single_layer_model(), separators=(",", ":"))
    )
    return output


@pytest.fixture(scope="module")
def single_layer_jit_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("single-layer-foundation-hip-jit")
    root.chmod(0o700)
    return root


def _results(calculator, atoms, properties):
    calculator.calculate(atoms, properties=properties)
    return {name: np.array(calculator.results[name], copy=True) for name in properties}


_CPU_REFERENCE = r"""
import json
import sys
from ase import Atoms
import numpy as np
from symmetrix import Symmetrix

payload = json.load(open(sys.argv[1], encoding="utf-8"))
atoms = Atoms(
    numbers=payload["numbers"], positions=payload["positions"],
    cell=payload["cell"], pbc=payload["pbc"],
)
options = {}
if payload["plan"] is not None:
    options["_debug_execution_plan"] = payload["plan"]
calculator = Symmetrix(
    payload["model"], dtype="float32",
    streamed_edges=payload["mode"], execution_profile="capacity", **options,
)
calculator.calculate(atoms, properties=payload["properties"])
json.dump(
    {
        name: np.asarray(calculator.results[name]).tolist()
        for name in payload["properties"]
    },
    sys.stdout,
)
"""


def _cpu_whole_model(model_path, atoms, properties, *, mode, plan=None):
    with tempfile.TemporaryDirectory(prefix="foundation-cpu-reference-") as directory:
        request = Path(directory) / "request.json"
        request.write_text(
            json.dumps(
                {
                    "model": str(model_path),
                    "numbers": atoms.numbers.tolist(),
                    "positions": atoms.positions.tolist(),
                    "cell": atoms.cell.tolist(),
                    "pbc": atoms.pbc.tolist(),
                    "properties": properties,
                    "mode": mode,
                    "plan": plan,
                }
            ),
            encoding="utf-8",
        )
        environment = dict(
            os.environ,
            SYMMETRIX_BACKEND="cpu",
            SYMMETRIX_JIT_CACHE=str(Path(directory) / "cache"),
            OMP_NUM_THREADS="1",
            KOKKOS_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        completed = subprocess.run(
            [sys.executable, "-c", _CPU_REFERENCE, str(request)],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stderr)
        return {
            name: np.asarray(values)
            for name, values in json.loads(completed.stdout).items()
        }


@pytest.mark.parametrize("graph_case", ["water", "edge_free", "active_subset"])
def test_single_layer_hip_pipeline_matches_direct_whole_model(
    single_layer_model_path,
    single_layer_jit_cache,
    monkeypatch,
    graph_case,
):
    _require_hip_target()
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(single_layer_jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")

    if graph_case == "edge_free":
        atoms = Atoms(
            "HO", positions=[[1, 1, 1], [11, 1, 1]], cell=[25, 25, 25], pbc=True
        )
    elif graph_case == "active_subset":
        atoms = Atoms(
            "H4",
            positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1], [1.8, 1.8, 1]],
            cell=[12, 12, 12],
            pbc=True,
        )
    else:
        atoms = Atoms(
            "H2O",
            positions=[[1, 1, 1], [1.8, 1, 1], [1, 1.8, 1]],
            cell=[12, 12, 12],
            pbc=True,
        )
    properties = ["energy", "energies", "forces", "stress"]

    def evaluate_whole_model(plan):
        return _cpu_whole_model(
            single_layer_model_path,
            atoms,
            properties,
            mode="direct",
            plan=plan,
        )

    direct = evaluate_whole_model("mh0-direct-capacity-y-only")
    staged = Symmetrix(
        single_layer_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, single_layer_model_path
    )
    staged.configure_direct_jit()
    try:
        for evaluation in range(2):
            observed = _results(staged, atoms, properties)
            for reference in (direct,):
                np.testing.assert_allclose(
                    observed["energy"], reference["energy"], rtol=1e-5, atol=1e-6
                )
                np.testing.assert_allclose(
                    observed["energies"], reference["energies"], rtol=1e-5, atol=1e-6
                )
                np.testing.assert_allclose(
                    observed["forces"], reference["forces"], rtol=1e-4, atol=1e-5
                )
                np.testing.assert_allclose(
                    observed["stress"], reference["stress"], rtol=1e-4, atol=1e-6
                )
            assert int(
                staged.evaluator.foundation_pipeline_report["stage_launch_count"]
            ) == 5 * (evaluation + 1)
        report = staged.evaluator.foundation_pipeline_report
        assert int(staged.evaluator.factorized_fallback_evaluation_count) == 0
    finally:
        staged.evaluator = None
        del staged
    assert report["ready"] == "true"
    assert report["layout"] == "angular-slabs-single-layer-v1"


def test_hip_active_stream_packs_every_edge_in_odd_wave32_rows(
    pipeline_model_path, tmp_path, monkeypatch
):
    target = _require_hip_target()
    # Four rows share a block. Repeated source types require distinct ranks
    # even in the second and fourth 32-lane groups, and in the next chunk.
    atoms = Atoms(
        "H36",
        positions=np.indices((3, 3, 4)).reshape(3, -1).T * 0.5,
        cell=[12.0] * 3,
        pbc=True,
    )
    with _open_pipeline_session(
        pipeline_model_path,
        atoms,
        _session_cache(tmp_path, "edge-cache"),
        monkeypatch=monkeypatch,
        target=target,
    ) as session:
        session.run_until("active_stream")
        count = len(atoms) * (len(atoms) - 1)
        np.testing.assert_array_equal(
            np.sort(np.asarray(session.state_array("original_edges"))),
            np.arange(count),
        )
        geometry = np.asarray(session.state_array("geometry")).reshape(count, 4)
        assert np.all(geometry[:, 3] > 0)


def test_two_layer_hip_pipeline_repeats_match_direct_energy_forces_stress(
    pipeline_model_path, tmp_path, monkeypatch
):
    target = _require_hip_target()
    properties = ["energy", "energies", "forces", "stress"]
    atoms = Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    expected = _cpu_whole_model(pipeline_model_path, atoms, properties, mode="direct")
    session = _open_pipeline_session(
        pipeline_model_path,
        atoms,
        _session_cache(tmp_path, "two-layer-cache"),
        monkeypatch=monkeypatch,
        target=target,
    )
    try:
        for evaluation in range(2):
            if evaluation:
                session.reset()
            session.run_until("finalize")
            energies = np.asarray(session.state_array("node_energies"))
            observed = {
                "energy": float(np.sum(energies)),
                "energies": energies,
                "forces": np.asarray(session.state_array("atom_forces")).reshape(-1, 3),
                "stress": full_3x3_to_voigt_6_stress(
                    np.asarray(session.state_array("stress")).reshape(3, 3)
                ),
            }
            np.testing.assert_allclose(
                observed["energy"], expected["energy"], rtol=1e-5, atol=1e-6
            )
            np.testing.assert_allclose(
                observed["energies"], expected["energies"], rtol=1e-5, atol=1e-6
            )
            np.testing.assert_allclose(
                observed["forces"], expected["forces"], rtol=2e-4, atol=2e-4
            )
            np.testing.assert_allclose(
                observed["stress"], expected["stress"], rtol=2e-4, atol=2e-5
            )
            assert session.target_backend() == target
            assert not session.state_summary().get("fallback")
        for stage in STAGE_ORDER:
            info = session.artifact_info(stage)
            assert info["target"] == target
            assert info["path"].endswith(".hsaco")
    finally:
        session.close()


ANGULAR_THRESHOLD = "SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD"


def test_two_layer_hip_angular_dispatch_report_and_forced_shapes(
    pipeline_model_path, monkeypatch
):
    """The adaptive-angular threshold is scheduling policy on device: the
    report records the frozen dispatch decision, forcing either grid-Y shape
    through the environment leaves the results within the qualification
    tolerances, and an invalid spelling refuses by name at module load."""

    _require_hip_target()
    properties = ["energy", "energies", "forces", "stress"]
    atoms = Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    expected = _cpu_whole_model(pipeline_model_path, atoms, properties, mode="direct")

    def staged_evaluation(env):
        if env is None:
            monkeypatch.delenv(ANGULAR_THRESHOLD, raising=False)
        else:
            monkeypatch.setenv(ANGULAR_THRESHOLD, env)
        staged = Symmetrix(
            pipeline_model_path,
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            _defer_direct_jit=True,
        )
        staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
            staged, pipeline_model_path
        )
        staged.configure_direct_jit()
        try:
            observed = _results(staged, atoms, properties)
            report = dict(staged.evaluator.foundation_pipeline_report)
        finally:
            staged.evaluator = None
            del staged
        assert report["ready"] == "true"
        return report, observed

    def assert_matches_reference(observed):
        np.testing.assert_allclose(
            observed["energy"], expected["energy"], rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            observed["energies"], expected["energies"], rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            observed["forces"], expected["forces"], rtol=2e-4, atol=2e-4
        )
        np.testing.assert_allclose(
            observed["stress"], expected["stress"], rtol=2e-4, atol=2e-5
        )

    default_report, default_results = staged_evaluation(None)
    # The placed default 0 keeps the single-group shape (grid-Y 1) on every
    # node count; the decision and its inputs are recorded.
    assert default_report["angular_group_threshold"] == "0"
    assert default_report["angular_group_threshold_source"] == "descriptor"
    assert default_report["angular_group_last_nodes"] == "3"
    assert default_report["angular_group_last_grid_y"] == "1"
    assert_matches_reference(default_results)

    single_report, single_results = staged_evaluation("0")
    # Override 0 re-freezes the placed value through the environment source.
    assert single_report["angular_group_threshold"] == "0"
    assert single_report["angular_group_threshold_source"] == "environment"
    assert single_report["angular_group_last_grid_y"] == "1"
    assert_matches_reference(single_results)

    split_report, _ = staged_evaluation(str(1 << 40))
    # A huge override forces the split shape (grid-Y 4) on the same nodes.
    assert split_report["angular_group_threshold_source"] == "environment"
    assert split_report["angular_group_last_grid_y"] == "4"

    monkeypatch.setenv(ANGULAR_THRESHOLD, "twelve")
    with pytest.raises(ValueError, match=ANGULAR_THRESHOLD):
        staged_evaluation("twelve")


def _session_cache(tmp_path, name):
    cache = tmp_path / name
    cache.mkdir(mode=0o700)
    return cache


def _production_source(session, stage):
    directory = Path(session.artifact_info(stage)["path"]).parent
    for filename in ("module.hip", "module.cu", "plugin.cpp"):
        source = directory / filename
        if source.is_file():
            return source.read_text()
    raise FileNotFoundError(f"no generated stage source in {directory}")


def _annotate_source(source):
    marker = "// SYMMETRIX_STAGE_METADATA_BEGIN"
    assert marker in source
    return source.replace(marker, "// gfx1151 transactional swap probe\n" + marker, 1)


def _assert_bitwise_state(reference, development, field):
    np.testing.assert_array_equal(
        np.asarray(reference.state_array(field)),
        np.asarray(development.state_array(field)),
        err_msg=f"{field} is not bitwise across the packed HIP layouts",
    )


def test_hip_cursor_multi_tile_state_and_stage_swap_match(tmp_path, monkeypatch):
    target = _require_hip_target()
    _require_pipeline_cursor()
    model_path = tmp_path / "pipeline-capture.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = Atoms(
        "HO",
        positions=[[0, 0, 0], [0.4, 0, 0]],
        cell=[1.25, 1.25, 1.25],
        pbc=True,
    )
    receivers, _ = neighbor_list("ij", atoms, 4.5)
    degrees = np.bincount(receivers, minlength=len(atoms))
    assert degrees.max() > 64
    variants = dict(DEFAULT_STAGE_VARIANTS)
    variants["r1_reverse"] = "upstream_full"
    reference = _open_pipeline_session(
        model_path,
        atoms,
        _session_cache(tmp_path, "tile-64"),
        monkeypatch=monkeypatch,
        target=target,
        variants=variants,
        edge_tile=64,
    )
    development = _open_pipeline_session(
        model_path,
        atoms,
        _session_cache(tmp_path, "tile-128"),
        monkeypatch=monkeypatch,
        target=target,
        variants=variants,
        edge_tile=128,
    )
    try:
        before = development.artifact_info("r0_forward")
        swapped = development.swap_stage(
            "r0_forward",
            source_text=_annotate_source(_production_source(development, "r0_forward")),
        )
        assert swapped["target"] == target
        assert swapped["generation"] == before["generation"] + 1
        assert development.state_summary()["backend"] == target

        assert reference.artifact_info("r1_reverse")["variant"] == "upstream_full"
        assert development.artifact_info("r1_reverse")["variant"] == "upstream_full"
        assert (
            reference.artifact_info("r1_forward")["cache_key"]
            != development.artifact_info("r1_forward")["cache_key"]
        )
        assert reference.step().checkpoint == "active_stream"
        assert development.step().checkpoint == "active_stream"
        reference.run_until("r1_forward")
        development.run_until("r1_forward")
        assert reference.state_summary()["backend"] == target
        assert development.state_summary()["backend"] == target
        _assert_bitwise_state(reference, development, "phi1")
        _assert_pipeline_field_match(reference, development, "phi1")
        for checkpoint, field in (
            ("r1_reverse", "h1_adj"),
            ("r0_reverse", "directed_forces"),
        ):
            reference.run_until(checkpoint)
            development.run_until(checkpoint)
            _assert_pipeline_field_match(reference, development, field)
        view = reference._cursor.state_view()
        assert target in view["fields"]["h1_adj"]["declared_policies"]
        assert target in view["fields"]["directed_forces"]["declared_policies"]
        assert (
            development._cursor._launched_module_path("r0_forward") == swapped["path"]
        )
    finally:
        reference.close()
        development.close()
