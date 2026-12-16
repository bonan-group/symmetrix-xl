"""Distributed qualification of the MH0 staged LAMMPS routes.

The stage-pipeline file's two-rank harnesses are parametrised here over
rank count, cell shape and ``processors`` decomposition: two and four
ranks over the grids 2x1x1, 1x2x1 and 2x2x1, periodic orthogonal and
triclinic cells, an ownership-migration run that moves atoms across rank
boundaries over several re-neighbourizations, and the two-ranks-on-one-GPU
device case that seat M4b runs against a CUDA-built ``lmp``. The twelve
rank-grid cases are compared with the one-rank staged run and with
whole-module on the same rank grid, the migration case with the one-rank
staged run, and the device case with the host two-rank run, each at the
two-rank tolerance; a failure is reported with its rank grid and first
divergent quantity, never relaxed.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from test_pair_symmetrix_stage_pipeline import (
    _dump_forces,
    _dump_frames,
    _grid_ranks,
    _live_two_layer_fixture,
    _lmp_executable,
    _mh0_fragment,
    _pair_line,
    _pair_line_mpi,
    _private,
    _run_lmp,
    _single_layer_fixture,
    _single_layer_supercell,
    _thermo_rows,
    _two_layer_supercell,
)

_GRIDS = ("2 1 1", "1 2 1", "2 2 1")
_GRID_IDS = ("grid-2x1x1", "grid-1x2x1", "grid-2x2x1")
_STEPS = 5
_MIGRATION_STEPS = 50
_TOLERANCE = {"rtol": 2e-4, "atol": 1e-6}
_THERMO = "thermo 1\nthermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
_TIMING_COMPUTE = "compute symmetrix_timing all symmetrix/timing\n"
# `pair_symmetrix/AGENTS.md` names SxPair, SxNonComm and SxH1Comm as the
# timing categories a real MPI run records; the compute's first three
# vector entries are exactly those, in us/atom/pair-evaluation.
_TIMING_PRINT = (
    'print "SYMMETRIX_TIMING pair=$(c_symmetrix_timing[1]:%.17g) '
    'noncomm=$(c_symmetrix_timing[2]:%.17g) comm=$(c_symmetrix_timing[3]:%.17g)"\n'
)

# The single-layer route keeps physical forces, so its dynamic arms run at
# the default 1 fs metal timestep; the two-layer live fixture's scaled
# forces need the tiny timestep the stage-pipeline file uses. Both force a
# neighbour rebuild on every step, so the repeated evaluations the parity
# asserts carry re-neighboring.
_SINGLE_LAYER_SETUP = (
    "neighbor 0.5 bin\n"
    "neigh_modify delay 0 every 1 check no\n"
    "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
    "fix integrate all nve\n"
)
_TWO_LAYER_SETUP = (
    "timestep 0.000001\n"
    "neighbor 0.01 bin\n"
    "neigh_modify delay 0 every 1 check no\n"
    "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
    "fix integrate all nve\n"
)


def _mpi_launcher(ranks):
    """The MPI launch prefix; a missing launcher is the only other skip."""
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    return [launcher, "-n", str(ranks)]


def _triclinic_cell_data(directory, source, name, *, xy, xz, yz):
    """`source` re-cellated with LAMMPS tilt; positions keep their values.

    The periodic images become new geometry: the pair style must take its
    minimum image from LAMMPS's own triclinic domain, and any
    orthogonal-only assumption in the staged route diverges against the
    one-rank run on the same sheared cell.
    """
    from ase.io import read

    atoms = read(directory / source, format="lammps-data", Z_of_type={1: 1, 2: 8})
    cell = np.array(atoms.cell)
    cell[1, 0] += xy
    cell[2, 0] += xz
    cell[2, 1] += yz
    atoms.set_cell(cell)
    atoms.write(directory / name, format="lammps-data", masses=True)
    return name


def _qualification_run(
    directory,
    model,
    cache,
    name,
    data,
    options,
    *,
    grid,
    ranks,
    setup,
    steps=_STEPS,
    dump_fields=("id", "fx", "fy", "fz"),
    extra_env=None,
):
    """One `lmp` run: `run 0`, `run steps`, per-step thermo and two dumps.

    LAMMPS prints a thermo row on the first step of every run, so the log
    carries `steps + 2` rows: the `run 0` row, the first row of the
    dynamics run, and one row per dynamics step. The setup (velocities,
    fixes, forced re-neighbourization) precedes `run 0`, so both step-0
    rows describe the same state. The timing categories
    `pair_symmetrix/AGENTS.md` names ride along as the
    `SYMMETRIX_TIMING` print, so every qualification run records them.
    """
    prefix = "float32 " + options
    body = (
        _pair_line_mpi(directory, data, model, prefix, processors=grid)
        if grid is not None
        else _pair_line(directory, data, model, prefix)
    )
    fields = " ".join(dump_fields)
    body += (
        _TIMING_COMPUTE
        + _THERMO
        + setup
        + "run 0\n"
        + f"write_dump all custom {name}-run0.dump {fields} modify sort id\n"
        + f"run {steps}\n"
        + f"write_dump all custom {name}-final.dump {fields} modify sort id\n"
        + _TIMING_PRINT
    )
    code, log = _run_lmp(
        directory,
        name,
        body,
        cache=cache,
        launcher=_mpi_launcher(ranks),
        extra_env=extra_env,
    )
    assert code == 0, log[-4000:]
    return log


def _merged_dump_forces(directory, name):
    """A parallel `write_dump` writes one file per rank; merge them."""
    merged = {}
    for part in sorted(directory.glob(f"{name}.*[0-9]")) or [
        directory / f"{name}.dump"
    ]:
        merged.update(_dump_forces(part))
    return merged


def _merged_dump_frames(directory, name, columns):
    """Every frame of a (possibly per-rank) dump, merged across rank files."""
    frames = None
    parts = sorted(directory.glob(f"{name}.*[0-9]")) or [directory / f"{name}.dump"]
    for part in parts:
        part_frames = _dump_frames(part, columns)
        if frames is None:
            frames = part_frames
        else:
            assert len(frames) == len(part_frames), (name, part)
            for index, rows in enumerate(part_frames):
                frames[index].update(rows)
    assert frames, f"no frames for {name}"
    return frames


def _neighbor_builds(log):
    matches = re.findall(r"Neighbor list builds = (\d+)", log)
    assert matches, "no neighbor build summary in the run log"
    return int(matches[-1])


def _timing_record(log):
    for line in log.splitlines():
        if line.startswith("SYMMETRIX_TIMING "):
            return line.strip()
    return "SYMMETRIX_TIMING absent"


def _abs_rel(left, right):
    """Max absolute and relative deviation of two equal-shaped arrays."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    delta = np.abs(left - right)
    scale = np.maximum(np.abs(right), 1.0e-30)
    return delta.max(), (delta / scale).max()


def _row_deviations(left_rows, right_rows):
    return _abs_rel(
        np.asarray(left_rows, dtype=float)[:, 1:],
        np.asarray(right_rows, dtype=float)[:, 1:],
    )


def _force_deviations(left_forces, right_forces):
    return _abs_rel(
        [left_forces[atom] for atom in sorted(left_forces)],
        [right_forces[atom] for atom in sorted(left_forces)],
    )


@pytest.fixture(scope="module")
def single_layer_qualification(tmp_path_factory):
    """The single-layer staged route: supercells, warm cache, references.

    The cold run warms the stage cache on the base cell, so no rank of any
    parametrised case ever compiles concurrently.
    """
    if os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(("cuda", "hip", "rocm")):
        pytest.skip(
            "the device fragment preparation requires an Execution R1 "
            "contract, and a single-layer model has none; the single-layer "
            "staged route is preparable on host builds only"
        )
    directory = tmp_path_factory.mktemp("qual-single-layer")
    model = _single_layer_fixture(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    staged = (
        "streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    cold = _pair_line(
        directory,
        "single-layer.data",
        model,
        "float32 no_domain_decomposition " + staged,
    )
    cold += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "qual-single-cold", cold, cache=cache)
    assert code == 0, log[-4000:]
    assert "Activated 5 foundation stages" in log
    cells = {
        "orthogonal": _single_layer_supercell(directory, reps=(2, 2, 2)),
        "triclinic": _triclinic_cell_data(
            directory,
            "single-layer-supercell.data",
            "single-layer-triclinic.data",
            xy=5.0,
            xz=2.5,
            yz=1.5,
        ),
    }
    reference = {}
    for cell, data in cells.items():
        name = f"qual-single-{cell}-one-rank"
        log = _qualification_run(
            directory,
            model,
            cache,
            name,
            data,
            "no_domain_decomposition " + staged,
            grid=None,
            ranks=1,
            setup=_SINGLE_LAYER_SETUP,
        )
        rows = _thermo_rows(log, columns=9)
        assert len(rows) == _STEPS + 2
        assert _neighbor_builds(log) > 1
        reference[cell] = {
            "rows": rows,
            "forces": {
                phase: _merged_dump_forces(directory, f"{name}-{phase}")
                for phase in ("run0", "final")
            },
        }
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "staged": staged,
        "whole": "execution_stage_pipeline whole-module profile speed",
        "cells": cells,
        "reference": reference,
        "setup": _SINGLE_LAYER_SETUP,
        "atoms": 5 * 2 * 2 * 2,
    }


@pytest.fixture(scope="module")
def two_layer_qualification(tmp_path_factory):
    """The live two-layer staged route: supercells, warm cache, references."""
    directory = tmp_path_factory.mktemp("qual-two-layer")
    model = _live_two_layer_fixture(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    staged = (
        "streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    whole = (
        "streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline whole-module profile speed"
    )
    cold = _pair_line(
        directory,
        "live-two-layer.data",
        model,
        "float32 no_domain_decomposition " + staged,
    )
    cold += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "qual-two-cold", cold, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "9 compiled" in log
    cells = {
        "orthogonal": _two_layer_supercell(directory, reps=(2, 1, 1)),
        "triclinic": _triclinic_cell_data(
            directory,
            "live-two-layer-supercell.data",
            "live-two-layer-triclinic.data",
            xy=3.0,
            xz=1.5,
            yz=0.75,
        ),
    }
    reference = {}
    for cell, data in cells.items():
        name = f"qual-two-{cell}-one-rank"
        log = _qualification_run(
            directory,
            model,
            cache,
            name,
            data,
            "no_domain_decomposition " + staged,
            grid=None,
            ranks=1,
            setup=_TWO_LAYER_SETUP,
        )
        rows = _thermo_rows(log, columns=9)
        assert len(rows) == _STEPS + 2
        assert _neighbor_builds(log) > 1
        reference[cell] = {
            "rows": rows,
            "forces": {
                phase: _merged_dump_forces(directory, f"{name}-{phase}")
                for phase in ("run0", "final")
            },
        }
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "staged": staged,
        "whole": whole,
        "cells": cells,
        "reference": reference,
        "setup": _TWO_LAYER_SETUP,
        "atoms": 8 * 2,
    }


def _assert_forces(route, cell, grid, phase, atoms, staged_forces, *references):
    assert set(staged_forces) == set(references[0][1])
    assert len(staged_forces) == atoms
    for label, reference_forces in references:
        assert set(reference_forces) == set(references[0][1])
        for atom in sorted(reference_forces):
            np.testing.assert_allclose(
                np.array(staged_forces[atom]),
                np.array(reference_forces[atom]),
                err_msg=f"{route} {cell} grid {grid} {phase} vs {label} atom {atom}",
                **_TOLERANCE,
            )


@pytest.mark.parametrize(
    "cell", ("orthogonal", "triclinic"), ids=("cell-orthogonal", "cell-triclinic")
)
@pytest.mark.parametrize("grid", _GRIDS, ids=_GRID_IDS)
def test_single_layer_staged_two_ranks_match_one_rank_and_whole_module(
    single_layer_qualification, cell, grid
):
    """Two and four staged ranks match one staged rank and whole-module.

    The grids 2x1x1 and 1x2x1 are two ranks, 2x2x1 is four. Each case runs
    `run 0` and five forced-re-neighbourization steps and holds the
    per-step energies, force maxima and virials, and the run-0 and final
    per-atom forces, to the one-rank staged run and to whole-module on the
    same rank grid at the two-rank tolerance.
    """
    _assert_multi_rank_parity(
        single_layer_qualification, cell, grid, route="single-layer"
    )


@pytest.mark.parametrize(
    "cell", ("orthogonal", "triclinic"), ids=("cell-orthogonal", "cell-triclinic")
)
@pytest.mark.parametrize("grid", _GRIDS, ids=_GRID_IDS)
def test_two_layer_staged_two_ranks_match_one_rank_and_whole_module(
    two_layer_qualification, cell, grid
):
    """Two and four staged ranks match one staged rank and whole-module.

    The single-layer analogue on the live two-layer fixture: the second
    layer is scaled 3e6 above the capture model, so a rank that skips or
    stales the H1 or H1-adjoint exchange fails these comparisons far
    outside the two-rank tolerance, on the triclinic cell as on the
    orthogonal one.
    """
    _assert_multi_rank_parity(two_layer_qualification, cell, grid, route="two-layer")


def _assert_multi_rank_parity(qualification, cell, grid, *, route):
    backend, _ = _bound_lmp_backend()
    if backend == "cuda":
        pytest.skip(
            "the rank-grid matrix is qualified on the host lmp; on a "
            "CUDA-built lmp only the two-ranks-on-one-GPU case runs; four "
            "ranks on one GPU are not qualified"
        )
    ranks = _grid_ranks(grid)
    directory = qualification["directory"]
    data = qualification["cells"][cell]
    tag = f"qual-{route}-{cell}-{grid.replace(' ', 'x')}"
    staged_log = _qualification_run(
        directory,
        qualification["model"],
        qualification["cache"],
        f"{tag}-staged",
        data,
        "mpi_message_passing " + qualification["staged"],
        grid=grid,
        ranks=ranks,
        setup=qualification["setup"],
    )
    whole_log = _qualification_run(
        directory,
        qualification["model"],
        qualification["cache"],
        f"{tag}-whole",
        data,
        "mpi_message_passing " + qualification["whole"],
        grid=grid,
        ranks=ranks,
        setup=qualification["setup"],
    )
    reference = qualification["reference"][cell]
    staged_rows = _thermo_rows(staged_log, columns=9)
    whole_rows = _thermo_rows(whole_log, columns=9)
    assert len(staged_rows) == len(whole_rows) == len(reference["rows"]) == _STEPS + 2
    assert [row[0] for row in staged_rows] == [row[0] for row in reference["rows"]]
    # Per-step energies, force maxima and the six virial components:
    # against the one-rank staged run, then whole-module on the same grid.
    for label, rows in (
        ("one-rank staged", reference["rows"]),
        ("whole-module", whole_rows),
    ):
        np.testing.assert_allclose(
            np.array(staged_rows)[:, 1:],
            np.array(rows)[:, 1:],
            err_msg=f"{route} {cell} grid {grid} per-step vs {label}",
            **_TOLERANCE,
        )
    builds = _neighbor_builds(staged_log)
    assert builds > 1
    for phase in ("run0", "final"):
        staged_forces = _merged_dump_forces(directory, f"{tag}-staged-{phase}")
        whole_forces = _merged_dump_forces(directory, f"{tag}-whole-{phase}")
        _assert_forces(
            route,
            cell,
            grid,
            phase,
            qualification["atoms"],
            staged_forces,
            ("one-rank staged", reference["forces"][phase]),
            ("whole-module", whole_forces),
        )
    one_rows = _row_deviations(staged_rows, reference["rows"])
    whole_deviation = _row_deviations(staged_rows, whole_rows)
    one_final = _force_deviations(
        _merged_dump_forces(directory, f"{tag}-staged-final"),
        reference["forces"]["final"],
    )
    print(
        f"QUALDEV {route} {cell} grid={grid} ranks={ranks} steps={_STEPS} "
        f"rebuilds={builds} rows-vs-one-rank abs={one_rows[0]:.3e} "
        f"rel={one_rows[1]:.3e} rows-vs-whole abs={whole_deviation[0]:.3e} "
        f"rel={whole_deviation[1]:.3e} final-forces-vs-one-rank "
        f"abs={one_final[0]:.3e} rel={one_final[1]:.3e}"
    )
    print(
        f"QUALTIME {route} {cell} grid={grid} ranks={ranks} "
        f"{_timing_record(staged_log)}"
    )


def test_single_layer_staged_two_ranks_survive_ownership_migration(
    single_layer_qualification,
):
    """Atoms that change owner over re-neighbourizations keep parity.

    A directed mover group crosses the x rank boundary of the 2x1x1 grid
    (the 24 A cell splits at x = 12 A) over 50 forced rebuilds; every
    per-step energy, force maximum and virial, and the final per-atom
    forces, must equal the one-rank run within the two-rank tolerance, and
    the dumps must show at least one atom whose owning rank changed.
    """
    qualification = single_layer_qualification
    directory = qualification["directory"]
    data = qualification["cells"]["orthogonal"]
    grid = "2 1 1"
    setup = (
        "timestep 0.001\n"
        "neighbor 0.5 bin\n"
        "neigh_modify delay 0 every 1 check no\n"
        "region mover block 0 11.9 INF INF INF INF units box\n"
        "group movers region mover\n"
        "velocity all set 0.0 0.0 0.0 units box\n"
        "velocity movers set 250.0 0.0 0.0 units box\n"
        "fix integrate all nve\n"
    )
    fields = ("id", "x", "proc", "fx", "fy", "fz")
    reference_log = _qualification_run(
        directory,
        qualification["model"],
        qualification["cache"],
        "qual-single-migration-one-rank",
        data,
        "no_domain_decomposition " + qualification["staged"],
        grid=None,
        ranks=1,
        setup=setup,
        steps=_MIGRATION_STEPS,
        dump_fields=fields,
    )
    migration_log = _qualification_run(
        directory,
        qualification["model"],
        qualification["cache"],
        "qual-single-migration-two-ranks",
        data,
        "mpi_message_passing " + qualification["staged"],
        grid=grid,
        ranks=2,
        setup=setup,
        steps=_MIGRATION_STEPS,
        dump_fields=fields,
    )
    reference_rows = _thermo_rows(reference_log, columns=9)
    migration_rows = _thermo_rows(migration_log, columns=9)
    assert len(reference_rows) == len(migration_rows) == _MIGRATION_STEPS + 2
    np.testing.assert_allclose(
        np.array(migration_rows)[:, 1:],
        np.array(reference_rows)[:, 1:],
        err_msg="migration per-step vs one-rank staged",
        **_TOLERANCE,
    )
    builds = _neighbor_builds(migration_log)
    assert builds > 1
    initial = _merged_dump_frames(
        directory, "qual-single-migration-two-ranks-run0", ("x", "proc")
    )[0]
    final = _merged_dump_frames(
        directory, "qual-single-migration-two-ranks-final", ("x", "proc")
    )[0]
    migrated = sorted(atom for atom in initial if initial[atom][1] != final[atom][1])
    assert migrated, "no atom changed its owning rank across the run"
    displacement = max(abs(final[atom][0] - initial[atom][0]) for atom in initial)
    assert displacement > 1.0
    migration_forces = {
        phase: _merged_dump_frames(
            directory, f"qual-single-migration-two-ranks-{phase}", ("fx", "fy", "fz")
        )[0]
        for phase in ("run0", "final")
    }
    reference_forces = {
        phase: _merged_dump_frames(
            directory, f"qual-single-migration-one-rank-{phase}", ("fx", "fy", "fz")
        )[0]
        for phase in ("run0", "final")
    }
    for phase in ("run0", "final"):
        assert set(migration_forces[phase]) == set(reference_forces[phase])
        assert len(migration_forces[phase]) == qualification["atoms"]
        for atom in sorted(reference_forces[phase]):
            np.testing.assert_allclose(
                migration_forces[phase][atom],
                reference_forces[phase][atom],
                err_msg=f"migration {phase} atom {atom}",
                **_TOLERANCE,
            )
    rows_deviation = _row_deviations(migration_rows, reference_rows)
    final_deviation = _force_deviations(
        migration_forces["final"], reference_forces["final"]
    )
    print(
        f"QUALMIG single-layer grid={grid} ranks=2 steps={_MIGRATION_STEPS} "
        f"rebuilds={builds} atoms_migrated={len(migrated)} "
        f"rows-vs-one-rank abs={rows_deviation[0]:.3e} "
        f"rel={rows_deviation[1]:.3e} "
        f"final-forces-vs-one-rank abs={final_deviation[0]:.3e} "
        f"rel={final_deviation[1]:.3e}"
    )
    print(
        f"QUALTIME single-layer migration grid={grid} ranks=2 "
        f"{_timing_record(migration_log)}"
    )


def _lmp_target_record(executable):
    """The build target record the frontend installs beside an `lmp`."""
    if executable is None:
        return None
    manifest = Path(executable).with_name(
        f"{Path(executable).name}.symmetrix-target.json"
    )
    if not manifest.is_file():
        return None
    try:
        return json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return None


def _bound_lmp_backend():
    executable = _lmp_executable()
    if executable is None:
        return None, None
    record = _lmp_target_record(executable)
    backend = None if record is None else record.get("backend")
    return backend, executable


def _host_lmp_executable(device_executable):
    """The host-built `lmp` for the device case's host reference arm.

    The device case binds the CUDA-built `lmp` through
    SYMMETRIX_LAMMPS_BINARY. Its host reference runs the host-built `lmp`
    of the same task root: SYMMETRIX_LAMMPS_HOST_BINARY when set, else the
    `lammps-install` prefix beside the CUDA prefix (the task root holds
    `lammps-install-cuda` and `lammps-install` as siblings).
    """
    if device_executable is None:
        return None
    override = os.environ.get("SYMMETRIX_LAMMPS_HOST_BINARY")
    if override:
        if Path(override).is_file():
            record = _lmp_target_record(override)
            if record is not None and record.get("backend") == "cpu":
                return str(Path(override))
        pytest.fail(
            f"SYMMETRIX_LAMMPS_HOST_BINARY={override} does not name the "
            "host-built lmp"
        )
    # The task root is the third parent of the lmp: the CUDA prefix holds
    # <root>/lammps-install-cuda/bin/lmp, and lammps-install sits beside it.
    sibling = (
        Path(device_executable).resolve().parent.parent.parent
        / "lammps-install"
        / "bin"
        / "lmp"
    )
    if sibling.is_file():
        record = _lmp_target_record(sibling)
        if record is not None and record.get("backend") == "cpu":
            return str(sibling)
    return None


@contextlib.contextmanager
def _rebound_lmp(executable, *, backend):
    """Run `_run_lmp` against another `lmp` and backend.

    `_lmp_executable`, `_kokkos_cmdargs` and the child environment all
    read the process environment, so rebinding those two variables
    redirects one run without touching the harness.
    """
    previous = {
        key: os.environ.get(key)
        for key in ("SYMMETRIX_LAMMPS_BINARY", "SYMMETRIX_BACKEND")
    }
    os.environ["SYMMETRIX_LAMMPS_BINARY"] = str(executable)
    os.environ["SYMMETRIX_BACKEND"] = backend
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_two_layer_staged_two_ranks_on_one_gpu_match_the_host_two_ranks(
    two_layer_qualification,
):
    """Two ranks on one GPU with the device stage set match the host arm.

    The device case needs the CUDA-built `lmp`: the staged target is a
    compile-time property of the pair style (`KOKKOS_ENABLE_CUDA`), so a
    host-built `lmp` cannot serve the device stage set -- its `g 1` launch
    is refused with "GPUs are requested but Kokkos has not been compiled
    using a GPU-enabled backend", and its pair style resolves staged
    requests with target "host". Seat M4b builds it (`--backend cuda
    --arch sm120 --mpi on`, prefix `$TASK/lammps-install-cuda`) and binds
    it through SYMMETRIX_LAMMPS_BINARY with SYMMETRIX_BACKEND=cuda13-sm120;
    this case then runs the live two-layer model on two ranks over the
    2x1x1 grid with the device stage set, and holds every per-step
    quantity and both force dumps to the host two-rank result at the
    two-rank tolerance. A missing CUDA-built `lmp` is an unavailable
    toolchain and skips by naming it; once the CUDA `lmp` is bound, any
    launch, preparation or comparison failure fails, never skips.
    """
    backend, executable = _bound_lmp_backend()
    if executable is None:
        pytest.skip("no LAMMPS executable is available")
    if backend != "cuda":
        pytest.skip(
            f"two ranks on one GPU need a CUDA-built lmp; the bound lmp at "
            f"{executable} reports backend={backend!r} in "
            f"{Path(executable).name}.symmetrix-target.json"
        )
    if not os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith("cuda"):
        pytest.fail(
            "the CUDA-built lmp is bound but SYMMETRIX_BACKEND is not a cuda "
            "backend; the device launch needs the kokkos GPU arguments"
        )
    host_executable = _host_lmp_executable(executable)
    if host_executable is None:
        pytest.fail(
            "the device case needs the host two-rank reference: no "
            f"host-built lmp beside {executable} and "
            "SYMMETRIX_LAMMPS_HOST_BINARY is unset"
        )
    qualification = two_layer_qualification
    directory = qualification["directory"]
    data = qualification["cells"]["orthogonal"]
    grid = "2 1 1"
    device_log = _qualification_run(
        directory,
        qualification["model"],
        qualification["cache"],
        "qual-two-device-two-ranks",
        data,
        "mpi_message_passing " + qualification["staged"],
        grid=grid,
        ranks=2,
        setup=qualification["setup"],
    )
    with _rebound_lmp(host_executable, backend="cpu"):
        # The fixture's fragment and cache are device-target in this cuda
        # session; the host arm must not hand the CUDA cubins to the
        # host-built lmp ("Execution device plugins require a CUDA- or
        # HIP-enabled Kokkos build"). The rebound environment resolves the
        # host CLI here, and the fresh cache keeps the host arm's
        # compile-on-miss out of the device-warm fixture cache.
        host_cache = _private(directory / "host-jit-cache")
        host_fragment = _mh0_fragment(directory, qualification["model"], host_cache)
        host_staged = (
            "streamed_edges direct "
            f"{host_fragment} "
            "execution_stage_pipeline staged stage_compile_on_miss yes"
        )
        host_log = _qualification_run(
            directory,
            qualification["model"],
            host_cache,
            "qual-two-host-two-ranks",
            data,
            "mpi_message_passing " + host_staged,
            grid=grid,
            ranks=2,
            setup=qualification["setup"],
        )
    device_rows = _thermo_rows(device_log, columns=9)
    host_rows = _thermo_rows(host_log, columns=9)
    assert len(device_rows) == len(host_rows) == _STEPS + 2
    np.testing.assert_allclose(
        np.array(device_rows)[:, 1:],
        np.array(host_rows)[:, 1:],
        err_msg="device two ranks vs host two ranks per-step",
        **_TOLERANCE,
    )
    for phase in ("run0", "final"):
        device_forces = _merged_dump_forces(
            directory, f"qual-two-device-two-ranks-{phase}"
        )
        host_forces = _merged_dump_forces(directory, f"qual-two-host-two-ranks-{phase}")
        assert set(device_forces) == set(host_forces)
        assert len(host_forces) == qualification["atoms"]
        for atom in sorted(host_forces):
            np.testing.assert_allclose(
                np.array(device_forces[atom]),
                np.array(host_forces[atom]),
                err_msg=f"device vs host {phase} atom {atom}",
                **_TOLERANCE,
            )
    rows_deviation = _row_deviations(device_rows, host_rows)
    final_deviation = _force_deviations(
        _merged_dump_forces(directory, "qual-two-device-two-ranks-final"),
        _merged_dump_forces(directory, "qual-two-host-two-ranks-final"),
    )
    print(
        f"QUALDEV two-layer device grid={grid} ranks=2 steps={_STEPS} "
        f"rows-vs-host abs={rows_deviation[0]:.3e} "
        f"rel={rows_deviation[1]:.3e} "
        f"final-forces-vs-host abs={final_deviation[0]:.3e} "
        f"rel={final_deviation[1]:.3e}"
    )
    print(
        f"QUALTIME two-layer device grid={grid} ranks=2 "
        f"{_timing_record(device_log)}"
    )
