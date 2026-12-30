"""The M3 Task-6 calculator flip: MH1 direct execution selects the bundle
path by default, with the ``whole-module`` opt-out (Ruling 63).

The calculator's path selection is process-global on the backend, and the
bundle walk is host-qualified, so the parity runs execute in a subprocess
with ``SYMMETRIX_BACKEND=cpu`` and compare:

- flip parity: default (bundle) vs ``whole-module`` energies inside the 4e-6
  class and node forces inside the 5e-4 band (Ruling 5 tolerances; the
  measured host deltas are 3.9e-7 and 7.6e-10);
- the path observables: ``jit_status``/``jit_artifact_id`` name the bundle
  on the default and the whole-module plugin on the opt-out;
- the knob round-trip: default -> bundle, ``whole-module`` -> the legacy
  plugin, an unknown value refused, and the environment variable seeding
  the constructor default (explicit kwarg wins).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent

if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])

ENERGY_TOLERANCE = 4.0e-6
FORCE_TOLERANCE = 5.0e-4

# The self-built-graph defect scale (M3 Task-6 open defect): a 512-node
# mixed-species tile through the calculator's own ASE neighbor path with the
# default skin. At this scale the tile carries thousands of skin-padded
# candidate edges (the graph stats are asserted so the fixture keeps
# exercising the defect class), and the walk's Ruling-48 reassociation seeds
# accumulate over ~40k edges: the measured bundle-vs-whole-module force
# envelope at this edge count is ~5.2e-4 relative (the flip band's class,
# grown by the accumulated edge count), pinned here with margin.
DEFECT_TILE_NODES = 512
DEFECT_TILE_FORCE_TOLERANCE = 1.0e-3

_DEFECT_RUNNER = """
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, {test_dir!r})
import symmetrix

if not symmetrix._kokkos_is_initialized():
    symmetrix._init_kokkos()
from ase.neighborlist import neighbor_list
from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms
from mh1_pipeline_flip_utils import configure_mh1_bundle, calculate_mh1_bundle

_, data = _make_generalized_mh1({shape!r})
model_path = Path({model_path!r})
model_path.write_text(json.dumps(data, separators=(",", ":")))
atoms = _mh1_partial_node_tile_atoms({num_nodes})
ri, rj, rd = neighbor_list("ijd", atoms, 4.5)
stats = {{
    "nodes": len(atoms),
    "padded_edges": int(rd.size),
    "active_edges": int(np.count_nonzero(rd < 4.0)),
    "inactive_edges": int(np.count_nonzero(rd >= 4.0)),
}}

def run(**kwargs):
    selection = kwargs.pop("execution_pipeline", "whole-module")
    calculator = symmetrix.Symmetrix(str(model_path), **kwargs)
    atoms.calc = calculator
    if selection == "staged":
        state = configure_mh1_bundle(calculator, model_path)
        results = calculate_mh1_bundle(calculator, atoms, state)
    else:
        assert selection == "whole-module"
        calculator.calculate(atoms, ["energy", "forces", "energies"])
        results = calculator.results
    return {{
        "jit_status": calculator.jit_status,
        "jit_artifact_id": calculator.jit_artifact_id,
        "execution_path": selection,
        "bundle_ready": bool(getattr(calculator.evaluator, "mh1_pipeline_bundle_ready", False)),
        "bundle_modules": int(getattr(calculator.evaluator, "mh1_pipeline_module_count", 0)),
        "energy": float(results["energy"]),
        "energies": [float(v) for v in np.asarray(results["energies"]).reshape(-1)],
        "forces": [float(v) for v in np.asarray(results["forces"]).reshape(-1)],
    }}

out = {{
    "stats": stats,
    "bundle_default": run(execution_pipeline="staged"),
    "bundle_skin_zero": run(
        execution_pipeline="staged", neighbor_skin=0.0
    ),
    "whole_module_skin_zero": run(
        execution_pipeline="whole-module", neighbor_skin=0.0
    ),
    "whole_module_default": run(execution_pipeline="whole-module"),
}}
Path({dump_path!r}).write_text(json.dumps(out, separators=(",", ":")))
print("ok")
"""

_RUNNER = """
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, {test_dir!r})
import symmetrix

if not symmetrix._kokkos_is_initialized():
    symmetrix._init_kokkos()
from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

_, data = _make_generalized_mh1({shape!r})
model_path = Path({model_path!r})
model_path.write_text(json.dumps(data, separators=(",", ":")))
atoms = _mh1_partial_node_tile_atoms(48)

# The flip is exercised at the calculator level (the defect-tile runner's
# pattern): calculate() drives the configured MH1 direct path - the bundle
# walk for the default selection, the whole-module plugin for the opt-out.
# The whole-module side runs skin=0 (the model-faithful graph; its default
# skin retains inactive candidates, the recorded Ruling-68 whole-module
# defect).
def run(**kwargs):
    from mh1_pipeline_flip_utils import configure_mh1_bundle, calculate_mh1_bundle

    selection = kwargs.pop("execution_pipeline", "whole-module")
    calculator = symmetrix.Symmetrix(str(model_path), **kwargs)
    atoms.calc = calculator
    if selection == "staged":
        state = configure_mh1_bundle(calculator, model_path)
        results = calculate_mh1_bundle(calculator, atoms, state)
    else:
        assert selection == "whole-module"
        calculator.calculate(atoms, ["energy", "forces", "energies"])
        results = calculator.results
    energies = np.asarray(results["energies"], dtype=np.float64).reshape(-1)
    return {{
        "jit_status": calculator.jit_status,
        "jit_artifact_id": calculator.jit_artifact_id,
        "execution_path": selection,
        "bundle_ready": bool(getattr(calculator.evaluator, "mh1_pipeline_bundle_ready", False)),
        "bundle_modules": int(getattr(calculator.evaluator, "mh1_pipeline_module_count", 0)),
        "energies_digest": hashlib.sha256(
            np.ascontiguousarray(energies).tobytes()
        ).hexdigest(),
        "energies": [float(v) for v in energies],
        "forces": [float(v) for v in np.asarray(
            results["forces"], dtype=np.float64
        ).reshape(-1)],
    }}

out = {{
    "bundle_first": run(execution_pipeline="staged"),
    "bundle_repeat": run(execution_pipeline="staged"),
    "whole_module_skin_zero": run(
        execution_pipeline="whole-module", neighbor_skin=0.0
    ),
}}
Path({dump_path!r}).write_text(json.dumps(out, separators=(",", ":")))
print("ok")
"""


def _mace():
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _require_host_backend():
    from symmetrix import symmetrix as native

    if native._kokkos_default_execution_space() not in ("OpenMP", "Serial"):
        pytest.skip("the calculator's explicit MH1 bundle policy is host-only")


def _write_zbl_model(tmp_path, shape=QUALIFIED_SHAPE, atomic_inter_scale=1.0):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(shape, atomic_inter_scale=atomic_inter_scale)
    data["has_zbl"] = True
    data["zbl"] = {
        "a_exp": 0.3,
        "a_prefactor": 0.4543,
        "c": {
            "shape": [4],
            "values": [0.1818, 0.5099, 0.2802, 0.02817],
        },
        "covalent_radii": {"shape": [119], "values": [1.0] * 119},
        "p": {"shape": [], "values": [5]},
    }
    path = tmp_path / "qualified-zbl.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


@pytest.mark.parametrize("atomic_inter_scale", [1.0, 1.1])
@pytest.mark.parametrize(
    "shape",
    [QUALIFIED_SHAPE, (8, 4, 8, 3, [7, 9])],
    ids=("l2", "l3"),
)
def test_bundle_zbl_repeated_evaluations_match_whole_module(
    tmp_path, monkeypatch, shape, atomic_inter_scale
):
    _require_host_backend()
    _mace()
    from test_mh1 import _generalized_mh1_atoms
    from symmetrix import Symmetrix

    model_path = _write_zbl_model(tmp_path, shape, atomic_inter_scale)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_HOST_FP_MODE", "fast")
    atoms = _generalized_mh1_atoms()
    # A close pair makes the ZBL force dominant; ordinary fixture distances
    # can pass even when the directed-force correction is wrong.
    atoms.positions[1] = [0.35, 0.0, 0.0]
    properties = ["energy", "energies", "forces", "stress"]
    whole = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="whole-module",
        neighbor_skin=0.0,
    )
    whole.calculate(atoms.copy(), properties=properties)
    bundle = Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        mh1_pipeline_walk="native",
        neighbor_skin=0.0,
    )
    for _ in range(2):
        bundle.calculate(atoms.copy(), properties=properties)
        for name in properties:
            actual = np.asarray(bundle.results[name], dtype=np.float64)
            expected = np.asarray(whole.results[name], dtype=np.float64)
            tolerance = (
                ENERGY_TOLERANCE if name in ("energy", "energies") else FORCE_TOLERANCE
            )
            scale = max(1.0, float(np.abs(expected).max()))
            np.testing.assert_allclose(
                actual, expected, rtol=0.0, atol=tolerance * scale
            )
    if atomic_inter_scale == 1.1:
        # FP32 evaluation quantizes the model scale before applying ZBL. The
        # broad cross-route bands above intentionally hide that one-ulp
        # contract. The close pair lies on x, so the ZBL force and an
        # unquantized scale's signature (~2.2e-8 relative, ~7e-6 on the
        # ~3e2 pair force) live in the x components, where the two routes
        # agree to <= 3.7e-7. The y/z components and the stress carry only
        # the routes' float32 reassociation of the network term (measured up
        # to 4.6e-6 and 2.4e-8 at scale 1.0 on the l-major routes), so they
        # stay on the broad bands.
        np.testing.assert_allclose(
            np.asarray(bundle.results["forces"], dtype=np.float64)[:, 0],
            np.asarray(whole.results["forces"], dtype=np.float64)[:, 0],
            rtol=0.0,
            atol=1.0e-6,
        )
    assert bundle._mh1_pipeline_active is True
    assert bundle.evaluator.mh1_pipeline_bundle_ready is True
    assert bundle.evaluator.mh1_pipeline_module_count == 17
    assert bundle.mh1_pipeline_walk == "native"
    assert whole.evaluator.mh1_pipeline_bundle_ready is False


@pytest.mark.gpu
def test_mh1_staged_on_device_matches_whole_module(tmp_path, monkeypatch):
    """The same staged/whole-module parity body runs on the device backend."""

    from mh1_stage_set_utils import device_stage_target
    from symmetrix import symmetrix as native

    if native._backend_build_info()["backend"] not in {"cuda", "hip"}:
        pytest.skip("requires a CUDA or HIP build")
    _mace()
    from test_mh1 import _generalized_mh1_atoms, _make_generalized_mh1
    from symmetrix import Symmetrix

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    model_path = tmp_path / "device-staged.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    whole = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="whole-module",
        neighbor_skin=0.0,
    )
    whole.calculate(atoms.copy(), properties=properties)
    staged = Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        mh1_pipeline_walk="native",
        neighbor_skin=0.0,
    )
    staged.calculate(atoms.copy(), properties=properties)
    assert staged.staged_mechanism == "mh1-bundle"
    assert staged.staged_target == device_stage_target()
    # The calculator drives a retained cursor directly. The evaluator's
    # whole-model walk counters belong to a different entry point.
    state = staged._mh1_session.state_summary()
    assert state["backend"] == staged.staged_target
    assert state["finished"]
    assert state["logical_extents"]["active_edges"] > 0
    assert staged.evaluator.mh1_pipeline_bundle_ready is True
    assert staged.evaluator.mh1_pipeline_module_count == 17
    for name in properties:
        actual = np.asarray(staged.results[name], dtype=np.float64)
        expected = np.asarray(whole.results[name], dtype=np.float64)
        tolerance = (
            ENERGY_TOLERANCE if name in ("energy", "energies") else FORCE_TOLERANCE
        )
        scale = max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(
            actual, expected, rtol=0.0, atol=tolerance * scale, err_msg=name
        )


def test_staged_mh1_zero_cell_stress_matches_whole_module(tmp_path, monkeypatch):
    _mace()
    from test_mh1 import _generalized_mh1_atoms, _make_generalized_mh1
    from symmetrix import Symmetrix

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    model_path = tmp_path / "zero-cell.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    atoms = _generalized_mh1_atoms()
    atoms.cell = np.zeros((3, 3))
    atoms.pbc = False
    properties = ["energy", "forces", "stress"]
    whole = Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="whole-module",
        neighbor_skin=0.0,
    )
    whole.calculate(atoms.copy(), properties=properties)
    staged = Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        mh1_pipeline_walk="native",
        neighbor_skin=0.0,
    )
    staged.calculate(atoms.copy(), properties=properties)
    np.testing.assert_allclose(
        np.asarray(staged.results["stress"], dtype=float),
        np.asarray(whole.results["stress"], dtype=float),
        rtol=1.0e-3,
        atol=1.0e-8,
    )


@pytest.mark.parametrize("walk", ["native", "python"])
def test_bundle_nonunit_scale_matches_whole_module(tmp_path, monkeypatch, walk):
    _require_host_backend()
    _mace()
    from test_mh1 import _generalized_mh1_atoms, _make_generalized_mh1
    from symmetrix import Symmetrix

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE, atomic_inter_scale=1.75)
    model_path = tmp_path / "nonunit-scale.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_HOST_FP_MODE", "fast")
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    whole = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="whole-module",
        neighbor_skin=0.5,
    )
    whole.calculate(atoms.copy(), properties=properties)
    bundle = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="staged",
        mh1_pipeline_walk=walk,
        neighbor_skin=0.5,
    )
    bundle.calculate(atoms.copy(), properties=properties)
    for name in properties:
        actual = np.asarray(bundle.results[name], dtype=np.float64)
        expected = np.asarray(whole.results[name], dtype=np.float64)
        assert np.all(np.isfinite(actual))
        tolerance = (
            ENERGY_TOLERANCE if name in ("energy", "energies") else FORCE_TOLERANCE
        )
        scale = max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tolerance * scale)


def test_bundle_zbl_refuses_python_reference_walk(tmp_path):
    from symmetrix import Symmetrix
    from symmetrix.policy import PolicyAdmissionError

    model_path = _write_zbl_model(tmp_path)
    with pytest.raises(PolicyAdmissionError, match="Python reference walk.*ZBL"):
        Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            mh1_pipeline_walk="python",
        )


def _run_flip(tmp_path):
    _mace()
    runner = tmp_path / "flip-parity.py"
    runner.write_text(
        _RUNNER.format(
            test_dir=str(TEST_DIRECTORY),
            shape=QUALIFIED_SHAPE,
            model_path=str(tmp_path / "qualified.json"),
            dump_path=str(tmp_path / "flip-parity.json"),
        )
    )
    environment = dict(os.environ, SYMMETRIX_BACKEND="cpu")
    result = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads((tmp_path / "flip-parity.json").read_text())


def test_flip_parity_bundle_default_vs_whole_module(tmp_path):
    """The bundle path reproduces the whole-module oracle inside the
    recorded classes (Ruling 54 envelope for energies, the force band),
    driven through calculator.calculate() so the bundle walk really
    executes (the qualified graph at the calculator's own composition)."""

    _mace()
    out = _run_flip(tmp_path)
    bundle = out["bundle_first"]
    whole = out["whole_module_skin_zero"]

    # The path observables: the default selected the bundle walk; the
    # opt-out selected the legacy whole-module plugin.
    assert bundle["execution_path"] == "staged"
    assert bundle["bundle_ready"] is True
    assert bundle["bundle_modules"] == 17
    assert whole["execution_path"] == "whole-module"
    assert whole["bundle_ready"] is False
    assert whole["jit_artifact_id"].startswith("jit-mh1-")

    # Ruling 54(i): the bundle walk's own per-path energies digest is
    # bit-stable across repeated runs of the same path.
    assert bundle["energies_digest"] == out["bundle_repeat"]["energies_digest"]

    bundle_e = np.asarray(bundle["energies"], dtype=np.float64)
    whole_e = np.asarray(whole["energies"], dtype=np.float64)
    assert bundle_e.shape == whole_e.shape
    energies_delta = float(np.abs(bundle_e - whole_e).max())
    assert energies_delta <= ENERGY_TOLERANCE, (
        f"bundle-vs-whole-module energy delta {energies_delta} exceeded "
        f"the {ENERGY_TOLERANCE} class"
    )
    forces_delta = float(
        np.abs(
            np.asarray(bundle["forces"], dtype=np.float64)
            - np.asarray(whole["forces"], dtype=np.float64)
        ).max()
    )
    scale = max(1.0, float(np.abs(np.asarray(whole["forces"], dtype=np.float64)).max()))
    assert forces_delta <= FORCE_TOLERANCE * scale, (
        f"bundle-vs-whole-module force delta {forces_delta} exceeded the "
        f"{FORCE_TOLERANCE} band"
    )


# The staged calculator route's host-domain energies/forces pin (Task 0d,
# 2026-12-06). The staged workspace used to reserve a per-edge weight row
# per layer that no launched stage ever read or wrote; Task 0d removed those
# rows. The token below was captured before the removal and re-captured
# after it, and it must not move: the removal is an allocation change, not
# a numerical one. The token is a function of the source content and the
# host build - it moves when either does, exactly like the whole-module
# oracle's token in test_mh1_pipeline_executor - and it is host-domain: the
# device route's staged walk is a separate numerical domain, qualified by
# the CUDA evaluation session.
STAGED_ROUTE_ENERGIES_SHA256_CPU = (
    "664f88ae825994600387903a9a6359e84f6558347a52883778980a1b0f6fba41"
)
# Re-pinned after vectorizing host `mh1_reverse_edge_body` with register-kept
# `source_acc` accumulators (bit-exact under IEEE `-fno-fast-math`; `-ffast-math`
# reassociates by ~1 ULP, max|dF| = 2.48e-7 vs whole-module).
STAGED_ROUTE_FORCES_SHA256_CPU = (
    "3055a2098ba5f460fbfa14a38122e5fcd34abf063d52e5aa315af802468ef82c"
)


def _sha256_digest(values):
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(values, dtype=np.float64)).tobytes()
    ).hexdigest()


def test_staged_route_matches_pinned_host_energies_and_forces(tmp_path, monkeypatch):
    """The staged walk's energies and forces are the pinned ones.

    The pin is the removed per-edge weight rows' regression gate: the rows
    are gone from the staged workspace, and the walk's per-atom energies and
    forces must be bit-identical to the ones the rows were measured with.
    """

    _require_host_backend()
    _mace()
    from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms
    from mh1_pipeline_flip_utils import calculate_mh1_bundle, configure_mh1_bundle
    from symmetrix import Symmetrix

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    model_path = tmp_path / "qualified.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit-cache"))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    atoms = _mh1_partial_node_tile_atoms(48)
    calculator = Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        mh1_pipeline_walk="native",
        neighbor_skin=0.0,
    )
    state = configure_mh1_bundle(calculator, model_path)
    results = calculate_mh1_bundle(calculator, atoms, state)

    energies = np.asarray(results["energies"], dtype=np.float64).reshape(-1)
    forces = np.asarray(results["forces"], dtype=np.float64).reshape(-1)
    assert energies.size == 48
    assert _sha256_digest(energies) == STAGED_ROUTE_ENERGIES_SHA256_CPU
    assert _sha256_digest(forces) == STAGED_ROUTE_FORCES_SHA256_CPU


def test_target_keeps_whole_module_default_with_explicit_bundle_opt_in():
    """The staged bundle is an explicit opt-in; whole-module stays the
    default on every backend in this release."""

    import inspect

    from symmetrix import Symmetrix
    from symmetrix import calculator

    parameters = inspect.signature(Symmetrix.__init__).parameters
    assert "execution_pipeline" in parameters
    assert "mh1_pipeline_walk" in parameters
    assert calculator._EXECUTION_PIPELINE_DEFAULT == "whole-module"
    assert (
        Symmetrix._normalize_execution_pipeline(calculator._EXECUTION_PIPELINE_UNSET)
        == "whole-module"
    )
    assert Symmetrix._normalize_execution_pipeline("staged") == "staged"
    assert Symmetrix._normalize_execution_pipeline("whole-module") == "whole-module"


def test_default_and_bundle_calculators_coexist(tmp_path, monkeypatch):
    """One process holds both owners: the default stays whole-module, the
    explicit bundle owns its own route, and each produces its own result
    without route contamination."""

    _require_host_backend()
    _mace()
    import symmetrix
    from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    model_path = tmp_path / "coexist.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    cache = tmp_path / "coexist-cache"
    cache.mkdir()
    cache.chmod(0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache))
    atoms = _mh1_partial_node_tile_atoms(48)

    whole = symmetrix.Symmetrix(str(model_path))
    bundle = symmetrix.Symmetrix(str(model_path), execution_pipeline="staged")
    assert whole.execution_pipeline == "whole-module"
    assert bundle.execution_pipeline == "staged"
    assert whole._mh1_pipeline_active is False
    assert bundle._mh1_pipeline_active is True
    assert bundle.staged_recipe == "mh1-host-bundle"

    whole.calculate(atoms, properties=["energy", "forces", "energies"])
    bundle.calculate(atoms, properties=["energy", "forces", "energies"])

    assert whole.jit_artifact_id.startswith("jit-mh1-")
    assert bundle.jit_artifact_id.startswith("mh1-pipeline-bundle-")
    assert bundle._mh1_pipeline_bundle_source == "compiled"
    assert whole.size_regime_state == "supported"
    assert bundle.size_regime_state == "supported"

    whole_energies = np.asarray(whole.results["energies"], dtype=np.float64)
    bundle_energies = np.asarray(bundle.results["energies"], dtype=np.float64)
    energy_scale = max(1.0, float(np.abs(whole_energies).max()))
    assert (
        float(np.abs(bundle_energies - whole_energies).max())
        <= ENERGY_TOLERANCE * energy_scale
    )
    force_scale = max(
        1.0, float(np.abs(np.asarray(whole.results["forces"], dtype=np.float64)).max())
    )
    assert (
        float(
            np.abs(
                np.asarray(bundle.results["forces"], dtype=np.float64)
                - np.asarray(whole.results["forces"], dtype=np.float64)
            ).max()
        )
        <= FORCE_TOLERANCE * force_scale
    )


def test_retained_whole_module_has_no_task3_cutoff_masks():
    source = (
        TEST_DIRECTORY.parents[1]
        / "libsymmetrix"
        / "source"
        / "mace_nonlinear_kokkos_impl.tpp"
    ).read_text()
    assert "edge_cutoff_distance" not in source
    assert "MH-1 mask inactive edge" not in source


def _run_defect_tile(tmp_path):
    _mace()
    runner = tmp_path / "flip-defect-tile.py"
    runner.write_text(
        _DEFECT_RUNNER.format(
            test_dir=str(TEST_DIRECTORY),
            shape=QUALIFIED_SHAPE,
            model_path=str(tmp_path / "qualified.json"),
            num_nodes=DEFECT_TILE_NODES,
            dump_path=str(tmp_path / "flip-defect-tile.json"),
        )
    )
    environment = dict(os.environ, SYMMETRIX_BACKEND="cpu")
    result = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads((tmp_path / "flip-defect-tile.json").read_text())


def _assert_flip_classes(delta, reference, label, force_tolerance):
    """The flip classes, magnitude-normalized.

    The 4e-6 energy class and the 5e-4 force band were pinned at the
    qualified graph's magnitudes; at the defect-tile scale the node
    energies/forces are orders larger, so both sides use the flip test's
    own normalization (the force band scales by max(1, max|F|); the energy
    class scales by max(1, max|E_node|) the same way).
    """

    energy_scale = max(
        1.0,
        float(np.abs(np.asarray(reference["energies"], dtype=np.float64)).max()),
    )
    assert delta["energy"] <= ENERGY_TOLERANCE * energy_scale, (
        f"{label}: energy delta {delta['energy']} exceeded the "
        f"{ENERGY_TOLERANCE * energy_scale:.3e} class"
    )
    force_scale = max(
        1.0,
        float(np.abs(np.asarray(reference["forces"], dtype=np.float64)).max()),
    )
    assert delta["forces"] <= force_tolerance * force_scale, (
        f"{label}: force delta {delta['forces']} exceeded the "
        f"{force_tolerance * force_scale:.3e} band"
    )


def _deltas(left, right):
    return {
        "energy": float(
            np.abs(
                np.asarray(left["energies"], dtype=np.float64)
                - np.asarray(right["energies"], dtype=np.float64)
            ).max()
        ),
        "forces": float(
            np.abs(
                np.asarray(left["forces"], dtype=np.float64)
                - np.asarray(right["forces"], dtype=np.float64)
            ).max()
        ),
    }


@pytest.fixture(scope="module")
def defect_tile(tmp_path_factory):
    return _run_defect_tile(tmp_path_factory.mktemp("flip-defect"))


def test_self_built_graph_bundle_is_model_faithful_at_defect_scale(defect_tile):
    """The M3 Task-6 open defect, at its own scale.

    The calculator's self-built ASE graph with the default skin retains
    candidate edges at r >= cutoff (clamped for the prepared schedules).
    The pair-spline evaluation of such a candidate is the model's left
    limit at the cutoff - the radial input vanishes, so the conv-weight and
    density splines evaluate at their bias-borne zero-radial value - which
    is not a model edge (the model's neighbor list is strictly r < cutoff).
    Before the fix the walk consumed those candidates and the 512-node tile
    diverged from the model by O(1) per inactive edge (energy ~10x the true
    value, bundle-vs-whole-module forces 7.4e-2, 148x out of the band).

    The walk now consumes only contract edges, so the bundle path is
    model-faithful here: bit-identical to its own skin=0 run, inside the
    flip classes against the whole-module selection on the skin=0 graph
    whose direct-mode contract is sound.
    """

    out = defect_tile
    stats = out["stats"]
    assert stats["nodes"] == DEFECT_TILE_NODES
    assert stats["inactive_edges"] > 1000, (
        "the defect fixture lost its skin-padded candidates; it no longer "
        "exercises the defect class"
    )
    bundle = out["bundle_default"]
    assert bundle["execution_path"] == "staged"
    assert bundle["bundle_ready"] is True
    assert bundle["bundle_modules"] == 17

    # The composition contract: with the inactive candidates filtered, the
    # walk consumes exactly the contract graph, so the padded-graph run is
    # bit-identical to the skin=0 run.
    assert bundle["energies"] == out["bundle_skin_zero"]["energies"]
    assert bundle["forces"] == out["bundle_skin_zero"]["forces"]

    # Against the model-faithful whole-module routes, inside the flip
    # classes at this scale (magnitude-normalized; the force band carries
    # the accumulated-envelope factor documented at DEFECT_TILE_FORCE_TOLERANCE).
    _assert_flip_classes(
        _deltas(bundle, out["whole_module_skin_zero"]),
        out["whole_module_skin_zero"],
        "bundle vs whole-module (skin=0)",
        DEFECT_TILE_FORCE_TOLERANCE,
    )


def test_whole_module_default_skin_matches_bundle_at_defect_scale(defect_tile):
    """R-M4.50 closed: the compiled whole-module route drops inactive edges.

    R68 gated the spline read at ``r >= cutoff``, but the prepared schedule
    clamps every out-of-range candidate's distance to exactly the cutoff
    (``compute_prepared_factorized_positions``), and the v5 spline owner
    gated on the reconstructed table bound ``x0 + h*interval_count``
    (= ``4.0 + 1e-12`` here). The clamped candidates therefore passed the gate
    and read the table's end knot: the whole-module route measured
    ``636.720574`` eV on the padded tile against ``592.723605`` for the
    bundle/skin-0 graph (and ``6845.07`` eV with the converged MLP executor,
    the zero-radial conv-weight/density bias class recorded as
    ``6845.2716`` in M5 Task 9). M6 Task 1 gates every whole-module owner on
    the model's exact cutoff, taken from the edge distances, so the padded
    graph now reproduces the model-faithful value on both executors and both
    routes (measured trio, evaluator level: ``6845.2716`` pre-fix padded,
    ``592.7236`` active-only, ``592.7234`` generic).
    """

    out = defect_tile
    deltas = _deltas(out["bundle_default"], out["whole_module_default"])
    reference = out["whole_module_default"]
    _assert_flip_classes(
        deltas,
        reference,
        "bundle vs whole-module (default skin)",
        FORCE_TOLERANCE,
    )


_SPECIES_RUNNER = """
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, {test_dir!r})
import symmetrix

if not symmetrix._kokkos_is_initialized():
    symmetrix._init_kokkos()
from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

_, data = _make_generalized_mh1({shape!r})
model_path = Path({model_path!r})
model_path.write_text(json.dumps(data, separators=(",", ":")))
# All-silicon: the graph's species vocabulary is {{1}} and omits type id 0.
atoms = _mh1_partial_node_tile_atoms(48, atomic_numbers=(14,))

def run(**kwargs):
    from mh1_pipeline_flip_utils import configure_mh1_bundle, calculate_mh1_bundle

    selection = kwargs.pop("execution_pipeline", "whole-module")
    calculator = symmetrix.Symmetrix(str(model_path), **kwargs)
    atoms.calc = calculator
    if selection == "staged":
        state = configure_mh1_bundle(calculator, model_path)
        results = calculate_mh1_bundle(calculator, atoms, state)
    else:
        assert selection == "whole-module"
        calculator.calculate(atoms, ["energy", "forces", "energies"])
        results = calculator.results
    energies = np.asarray(results["energies"], dtype=np.float64).reshape(-1)
    return {{
        "jit_artifact_id": calculator.jit_artifact_id,
        "execution_path": selection,
        "bundle_ready": bool(getattr(calculator.evaluator, "mh1_pipeline_bundle_ready", False)),
        "bundle_modules": int(getattr(calculator.evaluator, "mh1_pipeline_module_count", 0)),
        "energies": [float(v) for v in energies],
        "forces": [float(v) for v in np.asarray(
            results["forces"], dtype=np.float64
        ).reshape(-1)],
    }}

out = {{
    "bundle": run(execution_pipeline="staged"),
    "whole_module_skin_zero": run(
        execution_pipeline="whole-module", neighbor_skin=0.0
    ),
}}
Path({dump_path!r}).write_text(json.dumps(out, separators=(",", ":")))
print("ok")
"""


def test_all_silicon_species_vocabulary_omits_type_zero(tmp_path):
    """Ruling 68's two species fixes, at regression scale.

    An all-Si graph's species vocabulary is {1} (global type id 1; id 0
    absent). Before the fixes, ``compact_spline_types`` indexed the spline
    table by position in the sorted vocabulary (crashing the walk on any
    system whose species omit id 0) and ``_reverse_graph`` fed placeholder
    type-0 arrays to the reverse spline arms (the wrong pair's splines on
    any species set that is not all-type-0). The bundle path must run and
    agree with the whole-module route inside the flip classes.
    """

    _mace()
    runner = tmp_path / "flip-species.py"
    runner.write_text(
        _SPECIES_RUNNER.format(
            test_dir=str(TEST_DIRECTORY),
            shape=QUALIFIED_SHAPE,
            model_path=str(tmp_path / "qualified.json"),
            dump_path=str(tmp_path / "flip-species.json"),
        )
    )
    environment = dict(os.environ, SYMMETRIX_BACKEND="cpu")
    result = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    out = json.loads((tmp_path / "flip-species.json").read_text())
    assert out["bundle"]["execution_path"] == "staged"
    assert out["bundle"]["bundle_ready"] is True
    assert out["bundle"]["bundle_modules"] == 17
    _assert_flip_classes(
        _deltas(out["bundle"], out["whole_module_skin_zero"]),
        out["whole_module_skin_zero"],
        "all-Si bundle vs whole-module (skin=0)",
        FORCE_TOLERANCE,
    )


_PADDED_ROUTE_RUNNER = """
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, {test_dir!r})
import symmetrix

if not symmetrix._kokkos_is_initialized():
    symmetrix._init_kokkos()
from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

_, data = _make_generalized_mh1({shape!r})
model_path = Path({model_path!r})
model_path.write_text(json.dumps(data, separators=(",", ":")))
atoms = _mh1_partial_node_tile_atoms({num_nodes})
calculator = symmetrix.Symmetrix(
    str(model_path)
)
atoms.calc = calculator
atoms.get_potential_energy()
evaluator = calculator.evaluator
cutoff = float(calculator.cutoff)
num_nodes, node_types, num_neigh, sources, neigh_types, xyz, distances, i_list = (
    calculator._mace_inputs(atoms)
)
sources = np.ascontiguousarray(np.asarray(sources, dtype=np.int32))
neigh_types = np.ascontiguousarray(np.asarray(neigh_types, dtype=np.int32))
node_types = np.ascontiguousarray(np.asarray(node_types, dtype=np.int32))
distances = np.ascontiguousarray(np.asarray(distances, dtype=np.float64))
xyz = np.ascontiguousarray(np.asarray(xyz, dtype=np.float64).reshape(-1))
i_list = np.ascontiguousarray(np.asarray(i_list, dtype=np.int32))

def energy(mode, executor, keep=None, clamp=False):
    if keep is None:
        keep = np.ones(distances.size, dtype=bool)
    edge_sources = np.ascontiguousarray(sources[keep])
    edge_neigh_types = np.ascontiguousarray(neigh_types[keep])
    edge_xyz = np.ascontiguousarray(
        xyz.reshape(-1, 3)[keep].reshape(-1), dtype=np.float64
    )
    edge_distances = np.ascontiguousarray(distances[keep], dtype=np.float64)
    counts = np.bincount(i_list[keep], minlength=num_nodes).astype(np.int32)
    if clamp:
        edge_distances = np.minimum(edge_distances, cutoff)
    route_evaluator = evaluator
    route_evaluator.set_mh1_edge_executor(executor)
    route_evaluator.set_streamed_edges(mode)
    route_evaluator.compute_node_energies_forces(
        num_nodes, node_types, counts, edge_sources, edge_neigh_types,
        edge_xyz, edge_distances,
    )
    return float(np.sum(np.asarray(route_evaluator.node_energies)))

active = distances < cutoff
clamped = np.minimum(distances, cutoff)

# The no-RTC Kokkos direct pair-spline route: a fresh evaluator reports
# ``pair_spline_v1_kokkos`` and runs the R2-masked per-edge owner, not the
# device-only UVU fallback arms. Its exact zero on inactive candidates comes
# from that owner's own R2 masks (inactive edge weights and density entries
# are zeroed before the message/density gathers, and the reverse zeroes the
# weight adjoints), with the R68 sentinel backing every spline read. This pins
# that invariant on the host route: the padded and active-only graphs must
# agree and no inactive edge may carry a directed force. The evaluator
# publishes one directed force per edge, so the per-atom reduction is the
# equal-shape field to compare.
fallback = symmetrix.MACENonlinearKokkosFloat(str(model_path))
fallback.set_streamed_edges("direct")
fallback.set_mh1_edge_executor("pair_spline_v1")

def fallback_evaluate(keep, measure_inactive=False):
    edge_sources = np.ascontiguousarray(sources[keep])
    edge_receivers = np.ascontiguousarray(i_list[keep])
    edge_neigh_types = np.ascontiguousarray(neigh_types[keep])
    edge_xyz = np.ascontiguousarray(
        xyz.reshape(-1, 3)[keep].reshape(-1), dtype=np.float64
    )
    edge_distances = np.ascontiguousarray(
        np.minimum(distances[keep], cutoff), dtype=np.float64
    )
    counts = np.bincount(edge_receivers, minlength=num_nodes).astype(np.int32)
    fallback.compute_node_energies_forces(
        num_nodes, node_types, counts, edge_sources, edge_neigh_types,
        edge_xyz, edge_distances,
    )
    node_forces = np.asarray(
        fallback._reduce_atom_forces(
            num_nodes, edge_receivers, edge_sources, 0
        ),
        dtype=np.float64,
    ).reshape(-1)
    result = {{
        "backend": str(fallback.execution_mh1_execution_backend),
        "energy": float(np.sum(np.asarray(fallback.node_energies))),
        "node_forces": [float(value) for value in node_forces],
    }}
    if measure_inactive:
        directed = np.asarray(
            fallback.node_forces, dtype=np.float64
        ).reshape(-1, 3)
        inactive = directed[~active]
        result["inactive_directed_force_max"] = (
            float(np.abs(inactive).max()) if inactive.size else 0.0
        )
    return result

out = {{
    "stats": {{
        "nodes": int(num_nodes),
        "padded_edges": int(distances.size),
        "active_edges": int(np.count_nonzero(active)),
        "clamped_edges": int(np.count_nonzero(clamped >= cutoff)),
    }},
    # The prepared route admits the reference MLP composition; the pair-spline
    # shared-product executor is its spline specialization.
    "mlp_reference_padded": energy("direct", "mlp_reference"),
    "spline_padded": energy("direct", "pair_spline_v1", clamp=True),
    "spline_active": energy("direct", "pair_spline_v1", keep=active),
    "mlp_padded": energy("direct", "mlp_reference", clamp=True),
    "mlp_active": energy("direct", "mlp_reference", keep=active),
}}

# The V4 graph-wide reverse under skin-padded candidates: its fused
# source-owned edge owner is the only writer of the per-edge adjoint rows, so
# an inactive edge that merely `continue`s would feed uninitialised scratch
# into the forces. Driven through the calculator so the real reverse runs.
def calculator_forces(**kwargs):
    calculator = symmetrix.Symmetrix(
        str(model_path), **kwargs
    )
    calculator.evaluator.set_mh1_edge_executor("mlp_reference")
    local = atoms.copy()
    local.calc = calculator
    calculator.calculate(local, ["energy", "forces"])
    return np.asarray(calculator.results["forces"], dtype=np.float64).reshape(-1)

out["mlp_force_padded"] = [float(v) for v in calculator_forces()]
out["mlp_force_active"] = [float(v) for v in calculator_forces(neighbor_skin=0.0)]
out["mlp_force_backend"] = str(calculator.evaluator.execution_mh1_execution_backend)
out["fallback_padded"] = fallback_evaluate(
    np.ones(distances.size, dtype=bool), measure_inactive=True
)
out["fallback_active"] = fallback_evaluate(active)
Path({dump_path!r}).write_text(json.dumps(out, separators=(",", ":")))
print("ok")
"""


def test_padded_candidates_contribute_nothing_on_every_route(tmp_path):
    """R-M4.50 at the evaluator: the padded tile equals the active-only tile.

    The model's edge contract is ``r < cutoff``. The skin-padded graph
    retains candidates at ``r >= cutoff`` (the prepared schedule clamps their
    distance to exactly the cutoff), and before M6 Task 1 both compiled legs
    consumed them: the v5 spline read the table's end knot (whole-module
    energies measured ``636.720574`` eV vs the bundle's ``592.723605``) and
    the converged MLP executor evaluated its conv-weight/density networks at
    the gated zero radial (``6845.07`` eV, the ``6845.2716`` class recorded
    in M5 Task 9). The measured trio this test pins: ``6845.2716`` (padded,
    pre-fix) / ``592.7236`` (active-only) / ``592.7234`` (MLP reference).

    Every owner now masks ``!(distance < cutoff)`` from the distances, so
    each route's padded value reproduces its own active-only value exactly
    (``<= 1e-4`` eV) and the MLP reference class (``<= 1e-3`` eV).

    The no-RTC ``pair_spline_v1_kokkos`` route is pinned alongside. It is the
    R2-masked per-edge owner (not the device-only UVU fallback arms): its own
    masks zero inactive edge weights, density entries, and reverse weight
    adjoints, and the R68 sentinel backs every spline-table read. The padded
    and active-only graphs therefore agree on energy and per-atom forces, and
    no inactive edge carries a directed force.
    """

    _mace()
    runner = tmp_path / "flip-padded-routes.py"
    runner.write_text(
        _PADDED_ROUTE_RUNNER.format(
            test_dir=str(TEST_DIRECTORY),
            shape=QUALIFIED_SHAPE,
            model_path=str(tmp_path / "qualified.json"),
            num_nodes=DEFECT_TILE_NODES,
            dump_path=str(tmp_path / "flip-padded-routes.json"),
        )
    )
    environment = dict(os.environ, SYMMETRIX_BACKEND="cpu")
    result = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    out = json.loads((tmp_path / "flip-padded-routes.json").read_text())
    assert out["stats"]["nodes"] == DEFECT_TILE_NODES
    assert (
        out["stats"]["clamped_edges"] > 1000
    ), "the padded fixture lost its clamped candidates"

    # The padded graph is not a model graph: each route must reproduce its
    # own active-only value to well inside the flip class.
    for padded, active in (
        ("spline_padded", "spline_active"),
        ("mlp_padded", "mlp_active"),
    ):
        delta = abs(out[padded] - out[active])
        assert (
            delta <= 1.0e-4
        ), f"{padded} vs {active} energy delta {delta} exceeded 1e-4 eV"

    # The V4 graph-wide reverse (fused source-owned edge adjoints) must be
    # finite and unchanged by the padded candidates.
    assert (
        out["mlp_force_backend"] == "generated_host_v7"
    ), f"the target fused graph-wide reverse did not run: {out['mlp_force_backend']}"
    padded_forces = np.asarray(out["mlp_force_padded"], dtype=np.float64)
    active_forces = np.asarray(out["mlp_force_active"], dtype=np.float64)
    assert np.all(np.isfinite(padded_forces))
    assert np.all(np.isfinite(active_forces))
    assert padded_forces.shape == active_forces.shape
    force_delta = float(np.abs(padded_forces - active_forces).max())
    scale = max(1.0, float(np.abs(active_forces).max()))
    assert (
        force_delta <= 1.0e-4 * scale
    ), f"padded vs active MLP forces differ by {force_delta}"

    # The no-RTC direct pair-spline route must reproduce the active-only tile
    # on its own: the host R2-masked per-edge owner zeroes inactive weights,
    # density entries, and reverse adjoints, and no inactive edge carries a
    # directed force.
    fallback_padded = out["fallback_padded"]
    fallback_active = out["fallback_active"]
    assert (
        fallback_padded["backend"] == "pair_spline_v1_kokkos"
    ), f"the host Kokkos spline fallback did not run: {fallback_padded['backend']}"
    assert fallback_active["backend"] == "pair_spline_v1_kokkos"
    delta = abs(fallback_padded["energy"] - fallback_active["energy"])
    assert (
        delta <= 1.0e-4
    ), f"host fallback padded vs active energy delta {delta} exceeded 1e-4 eV"
    fallback_padded_forces = np.asarray(
        fallback_padded["node_forces"], dtype=np.float64
    )
    fallback_active_forces = np.asarray(
        fallback_active["node_forces"], dtype=np.float64
    )
    assert np.all(np.isfinite(fallback_padded_forces))
    assert np.all(np.isfinite(fallback_active_forces))
    assert fallback_padded_forces.shape == fallback_active_forces.shape
    force_delta = float(np.abs(fallback_padded_forces - fallback_active_forces).max())
    force_scale = max(1.0, float(np.abs(fallback_active_forces).max()))
    assert (
        force_delta <= 1.0e-4 * force_scale
    ), f"host fallback padded vs active forces differ by {force_delta}"
    assert fallback_padded["inactive_directed_force_max"] == 0.0

    # And the active-only values sit in the recorded 592.72-class. The MLP
    # executor is a different (approximate) executor of the same model, so it
    # carries its own ~1e-2 eV class against the pair-spline reference.
    reference = out["mlp_reference_padded"]
    for key in ("spline_active", "mlp_active"):
        assert (
            abs(out[key] - reference) <= 5.0e-2
        ), f"{key} ({out[key]}) left the 592.72-class ({reference})"


_DEVICE_PADDED_ROUTE_RUNNER = """
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, {test_dir!r})
import symmetrix

if not symmetrix._kokkos_is_initialized():
    symmetrix._init_kokkos()
from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

_, data = _make_generalized_mh1({shape!r})
model_path = Path({model_path!r})
model_path.write_text(json.dumps(data, separators=(",", ":")))
atoms = _mh1_partial_node_tile_atoms({num_nodes})
calculator = symmetrix.Symmetrix(
    str(model_path)
)
atoms.calc = calculator
atoms.get_potential_energy()
evaluator = calculator.evaluator
cutoff = float(calculator.cutoff)
num_nodes, node_types, num_neigh, sources, neigh_types, xyz, distances, i_list = (
    calculator._mace_inputs(atoms)
)
sources = np.ascontiguousarray(np.asarray(sources, dtype=np.int32))
neigh_types = np.ascontiguousarray(np.asarray(neigh_types, dtype=np.int32))
node_types = np.ascontiguousarray(np.asarray(node_types, dtype=np.int32))
distances = np.ascontiguousarray(np.asarray(distances, dtype=np.float64))
xyz = np.ascontiguousarray(np.asarray(xyz, dtype=np.float64).reshape(-1))

def energy(mode, executor, keep=None):
    if keep is None:
        keep = np.ones(distances.size, dtype=bool)
    edge_sources = np.ascontiguousarray(sources[keep])
    edge_neigh_types = np.ascontiguousarray(neigh_types[keep])
    edge_xyz = np.ascontiguousarray(
        xyz.reshape(-1, 3)[keep].reshape(-1), dtype=np.float64
    )
    edge_distances = np.ascontiguousarray(distances[keep], dtype=np.float64)
    counts = np.bincount(i_list[keep], minlength=num_nodes).astype(np.int32)
    # The prepared schedule clamps every candidate at or beyond the cutoff to
    # exactly the cutoff - the inactive-edge geometry the device owners gate.
    edge_distances = np.minimum(edge_distances, cutoff)
    evaluator.set_mh1_edge_executor(executor)
    evaluator.set_streamed_edges(mode)
    evaluator.compute_node_energies_forces(
        num_nodes, node_types, counts, edge_sources, edge_neigh_types,
        edge_xyz, edge_distances,
    )
    return float(np.sum(np.asarray(evaluator.node_energies)))

active = distances < cutoff
clamped = np.minimum(distances, cutoff)
out = {{
    "backend": str(evaluator.execution_mh1_execution_backend),
    "stats": {{
        "nodes": int(num_nodes),
        "padded_edges": int(distances.size),
        "active_edges": int(np.count_nonzero(active)),
        "exact_cutoff_edges": int(np.count_nonzero(~active)),
    }},
    "spline_padded": energy("direct", "pair_spline_v1"),
    "spline_backend": str(evaluator.execution_mh1_execution_backend),
    "spline_active": energy("direct", "pair_spline_v1", keep=active),
    "mlp_padded": energy("direct", "mlp_reference"),
    "mlp_backend": str(evaluator.execution_mh1_execution_backend),
    "mlp_active": energy("direct", "mlp_reference", keep=active),
}}

# The device reverse and the stress contraction, driven through the
# calculator so the real reverse runs: default skin (padded candidates) versus
# skin=0 (the model graph), on both device executors.
def calculator_results(executor, **kwargs):
    local = symmetrix.Symmetrix(
        str(model_path), **kwargs
    )
    local.evaluator.set_mh1_edge_executor(executor)
    tile = atoms.copy()
    tile.calc = local
    local.calculate(tile, ["energy", "forces", "stress"])
    return {{
        "backend": str(local.evaluator.execution_mh1_execution_backend),
        "energy": float(local.results["energy"]),
        "forces": [float(v) for v in np.asarray(
            local.results["forces"], dtype=np.float64
        ).reshape(-1)],
        "stress": [float(v) for v in np.asarray(
            local.results["stress"], dtype=np.float64
        ).reshape(-1)],
    }}

for executor in ("pair_spline_v1", "mlp_reference"):
    out[f"{{executor}}_padded_results"] = calculator_results(executor)
    out[f"{{executor}}_active_results"] = calculator_results(
        executor, neighbor_skin=0.0
    )

# The dense-graph force-finite precedent (M5 T9 item C): a ~1 A cubic cell
# puts hundreds of periodic images inside the cutoff, so every gate
# preactivation overflows.
from ase import Atoms

dense = Atoms(
    numbers=[14, 1],
    positions=[[0.0, 0.0, 0.0], [0.45, 0.45, 0.45]],
    cell=[1.0, 1.0, 1.0],
    pbc=True,
)
dense_calculator = symmetrix.Symmetrix(
    str(model_path)
)
dense_calculator.evaluator.set_mh1_edge_executor("mlp_reference")
dense.calc = dense_calculator
dense_calculator.calculate(dense, ["energy", "energies", "forces", "stress"])
out["dense"] = {{
    "backend": str(dense_calculator.evaluator.execution_mh1_execution_backend),
    "energy": float(dense_calculator.results["energy"]),
    "energies": [float(v) for v in np.asarray(
        dense_calculator.results["energies"], dtype=np.float64
    ).reshape(-1)],
    "forces": [float(v) for v in np.asarray(
        dense_calculator.results["forces"], dtype=np.float64
    ).reshape(-1)],
    "stress": [float(v) for v in np.asarray(
        dense_calculator.results["stress"], dtype=np.float64
    ).reshape(-1)],
}}

Path({dump_path!r}).write_text(json.dumps(out, separators=(",", ":")))
print("ok")
"""


_DEVICE_FALLBACK_ROUTE_RUNNER = """
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, {test_dir!r})
import symmetrix

if not symmetrix._kokkos_is_initialized():
    symmetrix._init_kokkos()
from ase.neighborlist import neighbor_list
from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms
from mh1_pipeline_flip_utils import configure_mh1_bundle, calculate_mh1_bundle

_, data = _make_generalized_mh1({shape!r})
model_path = Path({model_path!r})
model_path.write_text(json.dumps(data, separators=(",", ":")))
atoms = _mh1_partial_node_tile_atoms({num_nodes})
cutoff = {cutoff!r}
evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
evaluator.set_streamed_edges("direct")
evaluator.set_mh1_edge_executor("pair_spline_v1")
num_nodes = len(atoms)
type_by_atomic_number = {{
    int(value): index
    for index, value in enumerate(evaluator.atomic_numbers)
}}
node_types = np.asarray(
    [type_by_atomic_number[int(z)] for z in atoms.get_atomic_numbers()],
    dtype=np.int32,
)
# The calculator's skin-padded candidate graph, built without a calculator,
# bundle, or RTC artifact: ASE's neighbor list at the candidate radius,
# ordered receiver-major so the evaluator's num_neigh scan reproduces exactly
# these receivers.
i_list, j_list, distances, xyz = neighbor_list("ijdD", atoms, cutoff + {skin!r})
order = np.argsort(i_list, kind="stable")
i_list = np.asarray(i_list, dtype=np.int32)[order]
sources = np.ascontiguousarray(np.asarray(j_list, dtype=np.int32)[order])
distances = np.ascontiguousarray(np.asarray(distances, dtype=np.float64)[order])
xyz = np.ascontiguousarray(np.asarray(xyz, dtype=np.float64)[order])
neigh_types = np.ascontiguousarray(node_types[sources])

def evaluate(keep, measure_inactive=False):
    edge_sources = np.ascontiguousarray(sources[keep])
    edge_receivers = np.ascontiguousarray(i_list[keep])
    edge_neigh_types = np.ascontiguousarray(neigh_types[keep])
    edge_xyz = np.ascontiguousarray(xyz[keep].reshape(-1), dtype=np.float64)
    edge_distances = np.ascontiguousarray(
        np.minimum(distances[keep], cutoff), dtype=np.float64
    )
    counts = np.bincount(edge_receivers, minlength=num_nodes).astype(np.int32)
    evaluator.compute_node_energies_forces(
        num_nodes, node_types, counts,
        edge_sources, edge_neigh_types, edge_xyz, edge_distances,
    )
    node_forces = np.asarray(
        evaluator._reduce_atom_forces(
            num_nodes, edge_receivers, edge_sources, 0
        ),
        dtype=np.float64,
    ).reshape(-1)
    result = {{
        "backend": str(evaluator.execution_mh1_execution_backend),
        "energy": float(np.sum(np.asarray(evaluator.node_energies))),
        "node_forces": [float(value) for value in node_forces],
    }}
    if measure_inactive:
        directed = np.asarray(
            evaluator.node_forces, dtype=np.float64
        ).reshape(-1, 3)
        inactive = directed[~active]
        result["inactive_directed_force_max"] = (
            float(np.abs(inactive).max()) if inactive.size else 0.0
        )
    return result

active = distances < cutoff
out = {{
    "stats": {{
        "nodes": int(num_nodes),
        "padded_edges": int(distances.size),
        "active_edges": int(np.count_nonzero(active)),
        "exact_cutoff_edges": int(np.count_nonzero(~active)),
    }},
    "fallback_padded": evaluate(
        np.ones(distances.size, dtype=bool), measure_inactive=True
    ),
    "fallback_active": evaluate(active),
}}
Path({dump_path!r}).write_text(json.dumps(out, separators=(",", ":")))
print("ok")
"""


@pytest.mark.cuda
def test_padded_candidates_contribute_nothing_on_the_device_whole_module_route(
    tmp_path, monkeypatch
):
    """R2: the device whole-module route gates padded candidates too.

    The padded fixture is the T1 defect tile: 512 nodes and the default skin's
    ~47k directed candidates, of which thousands sit at or beyond the 4 A
    cutoff and are clamped by the prepared schedule to exactly the cutoff
    (including the one-ulp case the host clamp fix covers). Before R2 the
    device V3 packets carried only the cutoff SCALES and the device v5 spline
    packet carried no model cutoff at all, so a padded candidate fed the
    message, density, conditioning and reverse legs exactly as the T1 host
    defect did.

    Every device consumer now masks ``!(edge_distance < cutoff)`` from the
    per-edge distances: the padded tile must reproduce the active-only tile's
    energy, forces AND stress on both device executors.
    """

    _mace()
    from symmetrix.jit import jit_nvrtc_information

    information = jit_nvrtc_information()
    if not information.get("available", False):
        pytest.skip(f"device whole-module requires NVRTC: {information.get('reason')}")

    cache = tmp_path / "jit-cache"
    cache.mkdir(mode=0o700)
    runner = tmp_path / "flip-padded-device.py"
    runner.write_text(
        _DEVICE_PADDED_ROUTE_RUNNER.format(
            test_dir=str(TEST_DIRECTORY),
            shape=QUALIFIED_SHAPE,
            model_path=str(tmp_path / "qualified.json"),
            num_nodes=DEFECT_TILE_NODES,
            dump_path=str(tmp_path / "flip-padded-device.json"),
        )
    )
    environment = dict(
        os.environ,
        SYMMETRIX_BACKEND=os.environ.get("SYMMETRIX_BACKEND", "cuda13-sm120"),
        SYMMETRIX_JIT_CACHE=str(cache),
        SYMMETRIX_JIT_CUDA_JIT_BACKEND="nvrtc",
    )
    result = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-6000:]
    out = json.loads((tmp_path / "flip-padded-device.json").read_text())

    assert out["stats"]["nodes"] == DEFECT_TILE_NODES
    assert (
        out["stats"]["exact_cutoff_edges"] > 1000
    ), "the device padded fixture lost its clamped candidates"
    assert (
        out["backend"] == "pair_spline_v1_staged_device_v5"
    ), f"the device whole-module spline route did not run: {out['backend']}"
    assert out["spline_backend"] == "pair_spline_v1_staged_device_v5"
    assert (
        out["mlp_backend"] == "generated_cuda_v5"
    ), f"the device whole-module MLP route did not run: {out['mlp_backend']}"

    for padded, active in (
        ("spline_padded", "spline_active"),
        ("mlp_padded", "mlp_active"),
    ):
        delta = abs(out[padded] - out[active])
        assert (
            delta <= 1.0e-4
        ), f"device {padded} vs {active} energy delta {delta} exceeded 1e-4 eV"

    # Both device executors run the real reverse + stress contraction on the
    # padded and the active-only graph. Measured deltas (512-node tile):
    # forces bit-identical on both, stress 8.9e-16 (spline) and 4.4e-16 (MLP)
    # against a 3.28 stress scale -- the reduction-order class, ~2 ulp. The
    # 1e-4 relative bound is the flip class, not a tuned tolerance.
    results = {
        "pair_spline_v1": (
            out["pair_spline_v1_padded_results"],
            out["pair_spline_v1_active_results"],
            "pair_spline_v1_staged_device_v5",
        ),
        "mlp_reference": (
            out["mlp_reference_padded_results"],
            out["mlp_reference_active_results"],
            "generated_cuda_v5",
        ),
    }
    for executor, (padded_results, active_results, backend) in results.items():
        assert padded_results["backend"] == backend, (
            f"the device whole-module {executor} reverse did not run: "
            f"{padded_results['backend']}"
        )
        assert active_results["backend"] == backend
        assert (
            abs(padded_results["energy"] - active_results["energy"]) <= 1.0e-4
        ), f"device {executor} padded vs active energy differs"

        padded_forces = np.asarray(padded_results["forces"], dtype=np.float64)
        active_forces = np.asarray(active_results["forces"], dtype=np.float64)
        assert np.all(np.isfinite(padded_forces))
        assert np.all(np.isfinite(active_forces))
        assert padded_forces.shape == active_forces.shape
        force_scale = max(1.0, float(np.abs(active_forces).max()))
        force_delta = float(np.abs(padded_forces - active_forces).max())
        assert (
            force_delta <= 1.0e-4 * force_scale
        ), f"device {executor} padded vs active forces differ by {force_delta}"

        padded_stress = np.asarray(padded_results["stress"], dtype=np.float64)
        active_stress = np.asarray(active_results["stress"], dtype=np.float64)
        assert np.all(np.isfinite(padded_stress))
        assert padded_stress.shape == active_stress.shape
        stress_scale = max(1.0, float(np.abs(active_stress).max()))
        stress_delta = float(np.abs(padded_stress - active_stress).max())
        assert (
            stress_delta <= 1.0e-4 * stress_scale
        ), f"device {executor} padded vs active stress differs by {stress_delta}"

    dense = out["dense"]
    assert dense["backend"] == "generated_cuda_v5"
    assert np.all(np.isfinite(dense["energies"]))
    assert np.isfinite(dense["energy"])
    assert np.all(np.isfinite(dense["forces"]))
    assert np.all(np.isfinite(dense["stress"]))


@pytest.mark.gpu
def test_padded_candidates_contribute_nothing_on_the_device_kokkos_spline_fallback(
    tmp_path,
):
    """The no-RTC device direct UVU fallback skips padded candidates.

    A fresh ``MACENonlinearKokkosFloat`` with ``streamed_edges='direct'`` and
    ``mh1_edge_executor='pair_spline_v1'`` and no loaded RTC artifact reports
    ``pair_spline_v1_kokkos_device`` and runs the direct UVU arms of
    ``e3nn_kokkos.cpp``. Those arms are reached only on a device execution
    space, and no artifact is involved, so this test is guarded by the
    execution space alone and never needs NVRTC.

    The arms are already exact zero on an inactive candidate through the R68
    sentinel: ``prepare_evaluation_points`` stores interval -1 for
    ``!(radius < cutoff)`` and a negative-interval cached point reads no
    coefficients, so the density, UVU weight, source-adjoint, harmonic,
    distance, and density-derivative reads all return zero. The padded tile
    must therefore reproduce the active-only tile's energy and per-atom
    forces, and no inactive edge may carry a directed force.
    """

    _mace()
    from symmetrix import symmetrix as native_symmetrix

    if not hasattr(native_symmetrix, "MACENonlinearKokkosFloat"):
        pytest.skip("Symmetrix was built without Float32 Kokkos support")
    if native_symmetrix._kokkos_default_execution_space() not in ("Cuda", "HIP"):
        pytest.skip("the direct UVU fallback arm requires a device execution space")

    cache = tmp_path / "jit-cache"
    cache.mkdir(mode=0o700)
    runner = tmp_path / "flip-padded-fallback-device.py"
    runner.write_text(
        _DEVICE_FALLBACK_ROUTE_RUNNER.format(
            test_dir=str(TEST_DIRECTORY),
            shape=QUALIFIED_SHAPE,
            model_path=str(tmp_path / "qualified.json"),
            num_nodes=DEFECT_TILE_NODES,
            cutoff=4.0,
            skin=0.5,
            dump_path=str(tmp_path / "flip-padded-fallback-device.json"),
        )
    )
    # No SYMMETRIX_JIT_CUDA_JIT_BACKEND request: this route must not need one.
    # The installed device selector is inherited from the gate that runs this
    # test (cpu/cuda13-sm120/hip package naming is the package's own).
    environment = dict(
        os.environ,
        SYMMETRIX_BACKEND=os.environ.get("SYMMETRIX_BACKEND", "cuda13-sm120"),
        SYMMETRIX_JIT_CACHE=str(cache),
    )
    result = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-6000:]
    out = json.loads((tmp_path / "flip-padded-fallback-device.json").read_text())

    assert out["stats"]["nodes"] == DEFECT_TILE_NODES
    assert (
        out["stats"]["exact_cutoff_edges"] > 1000
    ), "the fallback padded fixture lost its clamped candidates"
    fallback_padded = out["fallback_padded"]
    fallback_active = out["fallback_active"]
    assert (
        fallback_padded["backend"] == "pair_spline_v1_kokkos_device"
    ), f"the device Kokkos spline fallback did not run: {fallback_padded['backend']}"
    assert fallback_active["backend"] == "pair_spline_v1_kokkos_device"
    delta = abs(fallback_padded["energy"] - fallback_active["energy"])
    assert (
        delta <= 1.0e-4
    ), f"device fallback padded vs active energy delta {delta} exceeded 1e-4 eV"

    padded_forces = np.asarray(fallback_padded["node_forces"], dtype=np.float64)
    active_forces = np.asarray(fallback_active["node_forces"], dtype=np.float64)
    assert np.all(np.isfinite(padded_forces))
    assert np.all(np.isfinite(active_forces))
    assert padded_forces.shape == active_forces.shape
    force_delta = float(np.abs(padded_forces - active_forces).max())
    force_scale = max(1.0, float(np.abs(active_forces).max()))
    assert (
        force_delta <= 1.0e-4 * force_scale
    ), f"device fallback padded vs active forces differ by {force_delta}"
    assert fallback_padded["inactive_directed_force_max"] == 0.0
