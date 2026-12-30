"""Staged tiled execution through `pair_style symmetrix/mace/kk`.

`use_tiled_execution yes` under `execution_stage_pipeline staged` is the
staged tiled plan (`foundation-pipeline-v3-tiled`): the pair style runs its
explicit-edge kernel each step, drives the native tiled walk per evaluation
(the one-call walk on one rank and the three-phase protocol braced around the
H1 exchange on `mpi_message_passing`), and reads the walk's per-atom forces
and unit-volume stress tensor. These cases drive the real ``lmp`` binary: the
tiled/untiled parity on both staged fixture shapes, the multi-rank parity and
empty-rank arm, the plan line, the box-change cell, and the named refusals a
host build, a deterministic request, and an unservable model earn.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent
if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))
SYMMETRIX_TEST_DIRECTORY = TEST_DIRECTORY.parents[1] / "symmetrix" / "test"
if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))

from test_pair_symmetrix_stage_pipeline import (  # noqa: E402
    _dump_forces,
    _mh0_fragment,
    _pair_line,
    _pair_line_mpi,
    _private,
    _run_lmp,
    _single_layer_fixture,
    _thermo_energies,
    _thermo_rows,
    # Registered under its own name so the module fixture below can request
    # it; the tests never use that parameter name (ruff F811), and this tuple
    # keeps the import a use (ruff F401 keeps it).
    mh0_staged,
)

_SHARED_FIXTURES = (mh0_staged,)

# The tiled plan's line, printed once per run command on rank 0 after the
# first tiled evaluation.
_TILED_PLAN_LINE = re.compile(
    r"Symmetrix staged tiled plan: plan=(\S+) "
    r"workspace_nodes=(\d+) workspace_edges=(\d+) "
    r"tile_row_capacity=(\d+) tile_edge_capacity=(\d+) "
    r"workspace_estimate_bytes=(\d+) measured_workspace_bytes=(\d+)"
)

_STEPS = 5

# The legacy use_tiled_execution switch requires CUDA. The HIP tile-v4
# route has separate single- and multi-rank coverage in test_pair_symmetrix_tile_v4.
_HIP_BUILD = os.environ.get("SYMMETRIX_BACKEND", "").startswith(("hip", "rocm", "dtk"))
_requires_cuda_tiling = pytest.mark.skipif(
    _HIP_BUILD, reason="legacy staged use_tiled_execution requires CUDA"
)


_NVE_TRAILING = (
    "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
    "fix integrate all nve\n"
    "thermo 1\n"
    "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
    f"run {_STEPS}\n"
    "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
)


def _staged_options(fragment, *, tiled, extra="", mode="no_domain_decomposition"):
    options = (
        f"float32 {mode} streamed_edges direct "
        f"{fragment} execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    if tiled:
        options += " use_tiled_execution yes"
    if extra:
        options += " " + extra
    return options


def _device_operator_fragment(model, cache):
    """The M0/R0 keyword fragment of a one-interaction model on the device.

    The device prepare CLI formats its fragment beside an Execution R1
    artifact, and a one-interaction model has no R1 contract to compile
    against. This prepares the two state-free operators through the same
    operator-module seam the CLI uses, then formats the keywords that name
    them, so the staged `pair_coeff` loads exactly what it is given.
    """

    try:
        import symmetrix as native_symmetrix
        from symmetrix import mace_jit_artifact_common
        from symmetrix.jit import (
            JIT_GENERATION_VERSION,
            native_source_content_sha256,
        )
        from symmetrix.mace_jit_device_artifact import _device_environment
        from symmetrix.mace_jit_operator_artifact import (
            prepare_low_memory_operator_modules,
        )
    except Exception as error:  # the Symmetrix package is a fixture prerequisite
        pytest.skip(f"the Symmetrix Python package is unavailable: {error}")

    def fail(message):
        pytest.fail(f"the single-layer device operator preparation failed: {message}")

    initialized_before = native_symmetrix._kokkos_is_initialized()
    evaluator = None
    try:
        model_path, model_data = mace_jit_artifact_common.read_model_json(
            model, error_type=RuntimeError, label="compact"
        )
        evaluator = mace_jit_artifact_common.native_evaluator(
            model_path,
            "float32",
            model_type="MACE",
            error_type=RuntimeError,
            streamed_edges="factorized",
        )
        environment = _device_environment(evaluator)
        mace_jit_artifact_common.require_matching_generation_version(
            error_type=RuntimeError
        )
        try:
            modules, diagnostics = prepare_low_memory_operator_modules(
                evaluator,
                model_data=model_data,
                precision="float32",
                backend=environment["backend"],
                target=environment,
                jit_generation_version=JIT_GENERATION_VERSION,
                source_content_sha256=native_source_content_sha256(native_symmetrix),
                cache_root=cache,
            )
        except Exception as error:
            fail(str(error))
        finally:
            evaluator = None
            gc.collect()
    finally:
        evaluator = None
        gc.collect()
        if (
            not initialized_before
            and native_symmetrix._kokkos_is_initialized()
            and native_symmetrix._kokkos_live_object_count() == 0
        ):
            native_symmetrix._finalize_kokkos()

    m0 = modules.get("M0", {})
    if m0.get("implementation") != "device_module":
        fail(f"the prepared M0 module is not a device module: {m0!r}; {diagnostics}")
    if m0.get("schedule") not in ("chunk32", "table"):
        fail(f"the prepared M0 module has an invalid schedule: {m0!r}")
    arguments = [
        "jit_m0_device_artifact",
        str(m0["artifact_path"]),
        "jit_m0_device_schedule",
        m0["schedule"],
    ]
    m0_blocks = m0.get("persistent_blocks_per_compute_unit")
    if isinstance(m0_blocks, int):
        arguments.extend(("jit_m0_device_blocks_per_compute_unit", str(m0_blocks)))
    r0 = modules.get("R0", {})
    if r0.get("implementation") != "generated" or r0.get("backend") not in (
        "cuda",
        "hip",
    ):
        fail(f"the prepared R0 module is not a generated device module: {r0!r}")
    arguments.extend(("jit_r0_device_artifact", str(r0["artifact_path"])))
    r0_blocks = r0.get("persistent_blocks_per_compute_unit")
    if isinstance(r0_blocks, int):
        arguments.extend(("jit_r0_device_blocks_per_compute_unit", str(r0_blocks)))
    r0_schedule = r0.get("schedule")
    if r0_schedule is not None:
        if r0_schedule not in ("receiver-edge16", "receiver-edge32"):
            fail(f"the prepared R0 module has an invalid schedule: {r0!r}")
        arguments.extend(("jit_r0_device_schedule", r0_schedule))
    return " ".join(arguments)


@pytest.fixture(scope="module")
def single_layer_tiled(tmp_path_factory):
    """The one-interaction staged fixture, prepared for this build.

    On a host build the host prepare CLI emits the state-free M0/R0 plugin
    fragment. On a device build the same CLI needs an R1 contract the model
    does not have, so the operator pair is prepared through the operator-module
    seam instead; both arms warm the stage cache the cases load.
    """

    directory = tmp_path_factory.mktemp("single-layer-tiled")
    model = _single_layer_fixture(directory)
    cache = _private(directory / "jit-cache")
    if os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(
        ("cuda", "hip", "rocm", "dtk")
    ):
        fragment = _device_operator_fragment(model, cache)
    else:
        fragment = _mh0_fragment(directory, model, cache)
    assert "jit_m0_device_artifact" in fragment
    assert "jit_r0_device_artifact" in fragment
    options = _staged_options(fragment, tiled=False)
    body = _pair_line(directory, "single-layer.data", model, options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "Activated 5 foundation stages" in log
    energies = _thermo_energies(log)
    assert len(energies) == 1
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
        "energy": energies[-1],
    }


@pytest.fixture(scope="module")
def two_layer_staged(request):
    """The stage-pipeline module's two-layer staged fixture, by name.

    The tests request this name because the shared fixture's own name would
    collide with a test parameter (ruff F811); the fixture itself is the
    shared module's, unchanged.
    """

    return request.getfixturevalue("mh0_staged")


@pytest.mark.parametrize(
    "fixture, data",
    (
        ("single_layer_tiled", "single-layer.data"),
        ("two_layer_staged", "mh0.data"),
    ),
    ids=("single-layer", "two-layer"),
)
@_requires_cuda_tiling
def test_single_rank_tiled_matches_untiled_staged(fixture, data, request):
    """The one-rank tiled walk reproduces the untiled staged run step by step."""

    staged = request.getfixturevalue(fixture)
    directory = staged["directory"]
    model = staged["model"]
    tiled_body = _pair_line(
        directory, data, model, _staged_options(staged["fragment"], tiled=True)
    )
    tiled_body += _NVE_TRAILING.format(name="tiled")
    code, tiled_log = _run_lmp(
        directory, "tiled-steps", tiled_body, cache=staged["cache"]
    )
    assert code == 0, tiled_log[-4000:]
    assert _TILED_PLAN_LINE.search(tiled_log), tiled_log[-4000:]
    untiled_body = _pair_line(
        directory, data, model, _staged_options(staged["fragment"], tiled=False)
    )
    untiled_body += _NVE_TRAILING.format(name="untiled")
    code, untiled_log = _run_lmp(
        directory, "untiled-steps", untiled_body, cache=staged["cache"]
    )
    assert code == 0, untiled_log[-4000:]
    tiled = _thermo_rows(tiled_log, columns=9)
    untiled = _thermo_rows(untiled_log, columns=9)
    assert len(tiled) == len(untiled) == _STEPS + 1
    for index, (left, right) in enumerate(zip(tiled, untiled)):
        assert left[0] == right[0], index
        # Energy and fmax, then the six stress components in bar.
        np.testing.assert_allclose(
            np.array(left[1:]),
            np.array(right[1:]),
            rtol=2e-3,
            atol=1e-2,
            err_msg=str(index),
        )
    tiled_forces = _dump_forces(directory / "tiled.dump")
    untiled_forces = _dump_forces(directory / "untiled.dump")
    assert set(tiled_forces) == set(untiled_forces)
    for atom in sorted(untiled_forces):
        tiled_force = np.array(tiled_forces[atom])
        assert np.all(np.isfinite(tiled_force)), (atom, tiled_force)
        np.testing.assert_allclose(
            tiled_force,
            np.array(untiled_forces[atom]),
            rtol=1e-4,
            atol=1e-5,
            err_msg=str(atom),
        )


@_requires_cuda_tiling
def test_staged_tiled_log_names_the_plan_and_workspace(single_layer_tiled):
    """The plan line reports the tiled plan and its published workspace."""

    directory = single_layer_tiled["directory"]
    body = _pair_line(
        directory,
        "single-layer.data",
        single_layer_tiled["model"],
        _staged_options(single_layer_tiled["fragment"], tiled=True),
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory, "tiled-log", body, cache=single_layer_tiled["cache"]
    )
    assert code == 0, log[-4000:]
    matches = _TILED_PLAN_LINE.findall(log)
    assert len(matches) == 1, matches
    plan, nodes, edges, row_capacity, edge_capacity, estimate, measured = matches[0]
    assert plan == "foundation-pipeline-v3-tiled"
    for name, value in (
        ("workspace_nodes", nodes),
        ("workspace_edges", edges),
        ("tile_row_capacity", row_capacity),
        ("tile_edge_capacity", edge_capacity),
        ("workspace_estimate_bytes", estimate),
        ("measured_workspace_bytes", measured),
    ):
        assert int(value) > 0, (name, value)

    tiled_body = _pair_line(
        directory,
        "single-layer.data",
        single_layer_tiled["model"],
        _staged_options(
            single_layer_tiled["fragment"],
            tiled=True,
            extra="_debug_single_layer_workspace_receivers 4",
        ),
    )
    tiled_body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, tiled_log = _run_lmp(
        directory, "tiled-log-receivers", tiled_body, cache=single_layer_tiled["cache"]
    )
    assert code == 0, tiled_log[-4000:]
    matches = _TILED_PLAN_LINE.findall(tiled_log)
    assert len(matches) == 1, matches
    assert matches[0][0] == "foundation-pipeline-v3-tiled"
    assert matches[0][3] == "4", matches[0]


def _host_lmp_executable():
    candidate = os.environ.get("SYMMETRIX_LAMMPS_HOST_BINARY")
    if not candidate:
        pytest.skip("set SYMMETRIX_LAMMPS_HOST_BINARY to a host-built lmp")
    path = Path(candidate)
    if not path.is_file():
        pytest.fail(f"the host-built lmp binary is missing at {path}")
    return str(path)


@pytest.mark.skipif(not _HIP_BUILD, reason="requires a HIP LAMMPS build")
def test_hip_refuses_legacy_staged_tiling_by_name(two_layer_staged):
    staged = two_layer_staged
    body = _pair_line(
        staged["directory"],
        "mh0.data",
        staged["model"],
        _staged_options(staged["fragment"], tiled=True),
    )
    code, log = _run_lmp(
        staged["directory"], "hip-tiled", body + "run 0\n", cache=staged["cache"]
    )
    assert code != 0, log[-4000:]
    assert "use_tiled_execution" in log
    assert "requires a CUDA build" in log


def test_staged_tiled_refuses_a_host_built_lmp_by_name(two_layer_staged, monkeypatch):
    """A host build cannot run the tiled walk; `pair_coeff` says so by name."""

    monkeypatch.setenv("SYMMETRIX_LAMMPS_BINARY", _host_lmp_executable())
    # `_run_lmp` derives the Kokkos package arguments from the caller's
    # backend, and a host build must not be handed a GPU launch request.
    monkeypatch.setenv("SYMMETRIX_BACKEND", "cpu")
    directory = two_layer_staged["directory"]
    body = _pair_line(
        directory,
        "mh0.data",
        two_layer_staged["model"],
        _staged_options(two_layer_staged["fragment"], tiled=True),
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory,
        "host-tiled",
        body,
        cache=two_layer_staged["cache"],
        extra_env={"SYMMETRIX_BACKEND": "cpu"},
    )
    assert code != 0, log[-4000:]
    assert "use_tiled_execution" in log
    assert "CUDA build" in log
    assert _thermo_rows(log, columns=2) == []


def test_staged_tiled_refuses_execution_deterministic_by_name(two_layer_staged):
    """A deterministic staged request refuses the tiled plan by both names."""

    directory = two_layer_staged["directory"]
    body = _pair_line(
        directory,
        "mh0.data",
        two_layer_staged["model"],
        _staged_options(
            two_layer_staged["fragment"],
            tiled=True,
            extra="execution_deterministic yes",
        ),
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory, "deterministic-tiled", body, cache=two_layer_staged["cache"]
    )
    assert code != 0, log[-4000:]
    assert "execution_deterministic" in log
    assert "use_tiled_execution" in log
    assert _thermo_rows(log, columns=2) == []


def _rank2_macefield_json(directory):
    """The generated two-interaction MACEField model at 32 channels.

    The shared staged MACEField fixture's 4-channel model cannot resolve a
    foundation R1 stage: the rendered kernel issues whole-warp shuffles and
    refuses a channel count that is not a multiple of 32, so that model fails
    at `pair_coeff` and never reaches an evaluation. Thirty-two channels is the
    smallest shape the staged field route resolves; it is still a field-coupled
    family the tiled walk refuses, so the refusal is observed where it is
    raised, at the first evaluation.
    """

    if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))
    try:
        import torch
        from ase.build import bulk
        from symmetrix.extract_mace_data import extract_mace_data
        from e3nn import o3
        from mace.modules.blocks import (
            RealAgnosticInteractionBlock,
            RealAgnosticResidualInteractionBlock,
        )
        from mace.modules.extensions import MACEField
    except Exception as error:  # torch and mace-field are fixture prerequisites
        pytest.skip(f"the MACEField fixture builder is unavailable: {error}")
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(20260805)
        model = MACEField(
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
            r_max=4.0,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=3,
            interaction_cls=RealAgnosticResidualInteractionBlock,
            interaction_cls_first=RealAgnosticInteractionBlock,
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("32x0e+32x1o+32x2e"),
            MLP_irreps=o3.Irreps("32x0e"),
            atomic_energies=np.zeros((1, 2)),
            avg_num_neighbors=4.0,
            atomic_numbers=[7, 13],
            correlation=3,
            gate=torch.nn.functional.silu,
            heads=["test"],
        )
        checkpoint_path = directory / "macefield.model"
        torch.save(model, checkpoint_path)
        data = extract_mace_data(checkpoint_path, species=[7, 13], head="test")
    finally:
        torch.set_default_dtype(previous_dtype)
    assert data["execution_contracts"]["R1"]["channels"] == 32
    model_path = directory / "macefield.json"
    model_path.write_text(json.dumps(data))
    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.set_pbc(False)
    atoms.center(vacuum=6.0)
    atoms.write(directory / "aln.data", format="lammps-data", masses=True)
    return model_path


@pytest.fixture(scope="module")
def staged_macefield_tiled(tmp_path_factory):
    """A stage-resolvable MACEField model with the staged pair-style fragment."""

    directory = tmp_path_factory.mktemp("staged-macefield-tiled")
    model = _rank2_macefield_json(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
    }


@_requires_cuda_tiling
def test_staged_tiled_refuses_an_unservable_model_by_name(staged_macefield_tiled):
    """A model the walk does not serve fails at the first evaluation by name."""

    directory = staged_macefield_tiled["directory"]
    options = (
        "float32 no_domain_decomposition electric_field 0.01 0.0 0.0 "
        "streamed_edges direct "
        f"{staged_macefield_tiled['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes "
        "use_tiled_execution yes"
    )
    body = _pair_line(
        directory, "aln.data", staged_macefield_tiled["model"], options, species="Al N"
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory, "tiled-macefield", body, cache=staged_macefield_tiled["cache"]
    )
    assert code != 0, log[-4000:]
    assert (
        "the staged tiled walk serves one- and two-layer field-free standard MACE only"
    ) in log
    assert _thermo_rows(log, columns=2) == []


@_requires_cuda_tiling
def test_single_rank_staged_tiled_tracks_a_changing_box(two_layer_staged):
    """The tiled walk matches the untiled staged route while the box changes."""

    directory = two_layer_staged["directory"]
    model = two_layer_staged["model"]
    steps = 10
    trailing = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "neigh_modify every 5 delay 0 check no\n"
        "fix integrate all npt temp 300.0 300.0 0.1 iso 5000.0 5000.0 1.0\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax lx ly lz pxx pyy pzz pyz pxz pxy\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )
    tiled_body = _pair_line(
        directory,
        "mh0.data",
        model,
        _staged_options(two_layer_staged["fragment"], tiled=True),
    )
    tiled_body += trailing.format(name="tiled-box")
    code, tiled_log = _run_lmp(
        directory, "tiled-box-steps", tiled_body, cache=two_layer_staged["cache"]
    )
    assert code == 0, tiled_log[-4000:]
    untiled_body = _pair_line(
        directory,
        "mh0.data",
        model,
        _staged_options(two_layer_staged["fragment"], tiled=False),
    )
    untiled_body += trailing.format(name="untiled-box")
    code, untiled_log = _run_lmp(
        directory, "untiled-box-steps", untiled_body, cache=two_layer_staged["cache"]
    )
    assert code == 0, untiled_log[-4000:]
    # step, pe, fmax, the three box lengths, and the six stress components.
    tiled = _thermo_rows(tiled_log, columns=12)
    untiled = _thermo_rows(untiled_log, columns=12)
    assert len(tiled) == len(untiled) == steps + 1
    for index, (left, right) in enumerate(zip(tiled, untiled)):
        assert left[0] == right[0], index
        np.testing.assert_allclose(
            np.array(left[1:]),
            np.array(right[1:]),
            rtol=2e-3,
            atol=1e-2,
            err_msg=str(index),
        )
    assert tiled[0][3] != tiled[-1][3], "the barostat did not move the box"
    tiled_forces = _dump_forces(directory / "tiled-box.dump")
    untiled_forces = _dump_forces(directory / "untiled-box.dump")
    assert set(tiled_forces) == set(untiled_forces)
    for atom in sorted(untiled_forces):
        np.testing.assert_allclose(
            np.array(tiled_forces[atom]),
            np.array(untiled_forces[atom]),
            rtol=1e-4,
            atol=1e-5,
            err_msg=str(atom),
        )


# ---------------------------------------------------------------------------
# The staged tiled walk on more than one rank.
# ---------------------------------------------------------------------------


_FORCE_TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}
_THERMO_TOLERANCE = {"rtol": 2e-3, "atol": 1e-2}
_MPI_THERMO = "thermo 1\nthermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"


def _mpi_launcher():
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.fail("the MPI launcher is missing; the multi-rank cases require it")
    return launcher


def _straddling_data(directory, source, name, shift_x):
    """The fixture's cell with its cluster shifted across the `2 1 1` split.

    The staged fixtures put every atom in the left half of a 12 Å cell, so a
    two-rank run would leave one rank empty and exchange no ghost row across
    the split. Shifting the cluster by 4.8 Å straddles the x = 6 Å boundary:
    both ranks own atoms and every cutoff edge between them crosses the split,
    which is what the H1 forward and adjoint exchanges carry.
    """

    from ase.io import read

    atoms = read(directory / source, format="lammps-data", Z_of_type={1: 1, 2: 8})
    atoms.positions[:, 0] += shift_x
    atoms.write(directory / name, format="lammps-data", masses=True)
    return name


def _one_half_data(directory, source, name):
    """A cell whose cluster is wholly inside rank 0's half and has no ghost.

    The 40 Å cell keeps the cluster (shifted to x = 10..12.4 Å) and every
    periodic image out of the right half's ghost shell, which starts at
    x = 20 - 6.5 Å: `processors 2 1 1` leaves rank 1 with no owned atom, no
    ghost and no receiver row, the protocol's empty-arm shape.
    """

    from ase.io import read

    atoms = read(directory / source, format="lammps-data", Z_of_type={1: 1, 2: 8})
    atoms.set_cell([40.0, 40.0, 40.0], scale_atoms=False)
    atoms.positions[:, 0] += 10.0
    atoms.write(directory / name, format="lammps-data", masses=True)
    return name


def _merged_force_dump(directory, name):
    """One per-atom force map from a parallel `write_dump`'s per-rank files."""

    parts = sorted(directory.glob(f"{name}.*[0-9]"))
    base = directory / f"{name}.dump"
    if base.is_file():
        parts.insert(0, base)
    merged = {}
    for part in parts:
        lines = part.read_text().splitlines()
        headers = [
            index for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS")
        ]
        if not headers or headers[0] + 1 >= len(lines):
            # A rank that owns no atom writes the header and nothing else.
            continue
        merged.update(_dump_forces(part))
    assert merged, f"no per-atom forces in the {name} dump files"
    return merged


def _assert_thermo_rows_match(one_rank, two_rank, steps):
    rows_one = _thermo_rows(one_rank, columns=9)
    rows_two = _thermo_rows(two_rank, columns=9)
    assert len(rows_one) == len(rows_two) == steps + 1
    for index, (left, right) in enumerate(zip(rows_one, rows_two)):
        assert left[0] == right[0], index
        # Energy and fmax, then the six stress components in bar.
        np.testing.assert_allclose(
            np.array(left[1:]),
            np.array(right[1:]),
            err_msg=str(index),
            **_THERMO_TOLERANCE,
        )


def _assert_forces_match(directory, one_rank_name, two_rank_name, expected_atoms):
    one_rank = _merged_force_dump(directory, one_rank_name)
    two_rank = _merged_force_dump(directory, two_rank_name)
    assert set(two_rank) == set(one_rank), set(two_rank) ^ set(one_rank)
    assert len(one_rank) == expected_atoms
    for atom in sorted(one_rank):
        force = np.array(one_rank[atom])
        assert np.all(np.isfinite(force)), (atom, force)
        np.testing.assert_allclose(
            np.array(two_rank[atom]),
            force,
            err_msg=str(atom),
            **_FORCE_TOLERANCE,
        )


@_requires_cuda_tiling
def test_single_layer_staged_tiled_two_ranks_match_one_rank(single_layer_tiled):
    """Two tiled ranks reproduce the one-rank tiled single-layer walk.

    The one-call tiled walk folds every tile's directed forces itself, so a
    rank's ghost rows hold the source terms of the edges it feeds and
    LAMMPS's own force reverse communication returns them to their owners.
    The comparison is against the one-rank tiled run on the same cell, so a
    dropped or double-counted ghost row fails the per-atom forces, and a
    rank-local stress that is not the rank's own share fails the virial.
    """

    launcher = _mpi_launcher()
    staged = single_layer_tiled
    directory = staged["directory"]
    data = _straddling_data(
        directory, "single-layer.data", "single-layer-split.data", 4.8
    )
    steps = 2
    dynamics = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )

    def run(name, body, ranks):
        code, log = _run_lmp(
            directory,
            name,
            body + _MPI_THERMO + dynamics.format(name=name),
            cache=staged["cache"],
            launcher=[launcher, "-n", str(ranks)],
        )
        assert code == 0, log[-4000:]
        assert _TILED_PLAN_LINE.search(log), log[-4000:]
        return log

    one_rank_log = run(
        "single-layer-tiled-one-rank",
        _pair_line(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True),
        ),
        1,
    )
    two_rank_log = run(
        "single-layer-tiled-two-ranks",
        _pair_line_mpi(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True, mode="mpi_message_passing"),
        ),
        2,
    )
    _assert_thermo_rows_match(one_rank_log, two_rank_log, steps)
    _assert_forces_match(
        directory, "single-layer-tiled-one-rank", "single-layer-tiled-two-ranks", 5
    )


@_requires_cuda_tiling
def test_two_layer_staged_tiled_two_ranks_match_one_rank(two_layer_staged):
    """Two tiled ranks reproduce the one-rank tiled two-layer walk.

    The two-layer protocol braces its H1 forward and adjoint reverse exchange
    with `begin`/`continue`/`finish`, on every rank, so a rank that skipped a
    phase or exchanged a stale slab cannot match the one-rank tiled run.
    """

    launcher = _mpi_launcher()
    staged = two_layer_staged
    directory = staged["directory"]
    data = _straddling_data(directory, "mh0.data", "mh0-split.data", 4.8)
    steps = 2
    dynamics = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )

    def run(name, body, ranks):
        code, log = _run_lmp(
            directory,
            name,
            body + _MPI_THERMO + dynamics.format(name=name),
            cache=staged["cache"],
            launcher=[launcher, "-n", str(ranks)],
        )
        assert code == 0, log[-4000:]
        assert _TILED_PLAN_LINE.search(log), log[-4000:]
        return log

    one_rank_log = run(
        "two-layer-tiled-one-rank",
        _pair_line(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True),
        ),
        1,
    )
    two_rank_log = run(
        "two-layer-tiled-two-ranks",
        _pair_line_mpi(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True, mode="mpi_message_passing"),
        ),
        2,
    )
    _assert_thermo_rows_match(one_rank_log, two_rank_log, steps)
    _assert_forces_match(
        directory, "two-layer-tiled-one-rank", "two-layer-tiled-two-ranks", 5
    )


@_requires_cuda_tiling
def test_two_layer_staged_tiled_two_ranks_survive_reneighbor(two_layer_staged):
    """Re-neighboring between steps keeps the tiled protocol consistent.

    The tiny skin rebuilds the topology on every step, so the feature count
    and the graph token change while the protocol's H1 slabs stay live; every
    recorded step and the final forces must still equal the one-rank tiled
    run over the same rebuilds.
    """

    launcher = _mpi_launcher()
    staged = two_layer_staged
    directory = staged["directory"]
    data = _straddling_data(directory, "mh0.data", "mh0-split.data", 4.8)
    steps = 4
    # The tiny timestep keeps the atoms bounded while `delay 0 every 1
    # check no` forces the rebuild that changes the graph token; the rebuild
    # path under test is the one a skin-driven rebuild takes.
    setup = (
        "timestep 0.000001\nneighbor 0.01 bin\nneigh_modify delay 0 every 1 check no\n"
    )
    dynamics = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )

    def run(name, body, ranks):
        code, log = _run_lmp(
            directory,
            name,
            body + setup + _MPI_THERMO + dynamics.format(name=name),
            cache=staged["cache"],
            launcher=[launcher, "-n", str(ranks)],
        )
        assert code == 0, log[-4000:]
        matches = re.findall(r"Neighbor list builds = (\d+)", log)
        assert matches, "no neighbor build summary in the run log"
        assert int(matches[-1]) > 1, log[-4000:]
        return log

    one_rank_log = run(
        "two-layer-tiled-reneighbor-one-rank",
        _pair_line(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True),
        ),
        1,
    )
    two_rank_log = run(
        "two-layer-tiled-reneighbor-two-ranks",
        _pair_line_mpi(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True, mode="mpi_message_passing"),
        ),
        2,
    )
    _assert_thermo_rows_match(one_rank_log, two_rank_log, steps)
    _assert_forces_match(
        directory,
        "two-layer-tiled-reneighbor-one-rank",
        "two-layer-tiled-reneighbor-two-ranks",
        5,
    )


@_requires_cuda_tiling
def test_two_layer_staged_tiled_two_ranks_survive_an_empty_rank(two_layer_staged):
    """A rank that owns no atom has no row and still joins every exchange.

    A 40 Å cell holds the fixture's cluster entirely in rank 0's half, out of
    rank 1's ghost shell, so `processors 2 1 1` gives rank 1 no owned atom,
    no ghost and no receiver row. That rank must still call the protocol's
    three entries (its empty begin/finish arm) and must not publish a stale
    force or stress from an earlier evaluation; the owned rank's results must
    equal the one-rank tiled run.
    """

    launcher = _mpi_launcher()
    staged = two_layer_staged
    directory = staged["directory"]
    data = _one_half_data(directory, "mh0.data", "mh0-one-half.data")
    dynamics = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        "run 0\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )
    one_rank_body = (
        _pair_line(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True),
        )
        + _MPI_THERMO
        + dynamics.format(name="empty-rank-one-rank")
    )
    two_rank_body = (
        _pair_line_mpi(
            directory,
            data,
            staged["model"],
            _staged_options(staged["fragment"], tiled=True, mode="mpi_message_passing"),
        )
        + _MPI_THERMO
        + dynamics.format(name="empty-rank-two-ranks")
    )
    one_code, one_log = _run_lmp(
        directory,
        "empty-rank-one-rank",
        one_rank_body,
        cache=staged["cache"],
        launcher=[launcher, "-n", "1"],
    )
    assert one_code == 0, one_log[-4000:]
    two_code, two_log = _run_lmp(
        directory,
        "empty-rank-two-ranks",
        two_rank_body,
        cache=staged["cache"],
        launcher=[launcher, "-n", "2"],
    )
    assert two_code == 0, two_log[-4000:]
    assert _TILED_PLAN_LINE.search(two_log), two_log[-4000:]
    # The empty-rank path is only exercised if a rank really owns nothing.
    empty = re.search(
        r"Symmetrix rank 1 graph capacity: active receivers=0, "
        r"features=0, edges=0;",
        two_log,
    )
    assert empty, two_log[-4000:]
    rows_one = _thermo_rows(one_log, columns=9)
    rows_two = _thermo_rows(two_log, columns=9)
    assert len(rows_one) == len(rows_two) == 1
    np.testing.assert_allclose(
        np.array(rows_two[0][1:]),
        np.array(rows_one[0][1:]),
        **_THERMO_TOLERANCE,
    )
    _assert_forces_match(directory, "empty-rank-one-rank", "empty-rank-two-ranks", 5)
