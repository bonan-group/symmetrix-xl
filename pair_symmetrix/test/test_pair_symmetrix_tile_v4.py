"""Real LAMMPS and multi-rank MPI qualification tests for ``tile_mode tile-v4``.

Drives the compiled ``lmp`` binary (CPU OpenMP and CUDA Kokkos) across:

* MH0 1-layer and 2-layer standard MACE (serial 1-rank, 2-rank ``2 1 1``,
  4-rank ``2 2 1``, triclinic cell, empty-rank MPI, ``tile_atoms``,
  ``memory_budget_bytes``, per-atom ``pe/atom``, and additive ``dispersion d3``).
* MH0 2-layer ``MACEField`` (serial 1-rank and 2-rank ``mpi_message_passing``
  with nonzero uniform ``electric_field``).
* MH1 ``MACE_Nonlinear`` 2-layer (FP32 and FP64; serial, 2-rank, 4-rank MPI,
  triclinic cell, empty-rank MPI, per-atom ``pe/atom``).
* ``MACE_Polar`` S (1L) and M (2L) with PME (FP32 and FP64; serial, 2-rank,
  and 4-rank distributed MPI PME with ``polar_dipole yes``).
* Multi-step NVE MD with real atom migration across MPI subdomain boundaries
  for MH0, MH1, and ``MACE_Polar``, verified step-by-step against serial
  untiled staged LAMMPS.
* Fail-closed admission checks (``newton pair off``, option conflicts,
  ``whole-module``, ``use_tiled_execution``, ``polar_tile_rows``,
  ``execution_deterministic``, ``vflag_atom`` / ``stress/atom``).
"""

from __future__ import annotations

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
    _lmp_executable,
    _mh0_fragment,
    _mh1_fixture,
    _pair_line,
    _pair_line_mpi,
    _private,
    _run_lmp,
    _single_layer_fixture,
    _thermo_rows,
)
from test_pair_symmetrix_staged_tiled import _device_operator_fragment  # noqa: E402

NKTV2P = 1.6021765e6


def _is_device_backend() -> bool:
    return os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(
        ("cuda", "hip", "rocm", "dtk")
    )


def _require_lmp() -> str:
    exe = _lmp_executable()
    if exe is None:
        pytest.skip("no LAMMPS executable is available")
    return exe


def _mpi_launcher(ranks: int) -> list[str]:
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    return [launcher, "--oversubscribe", "-n", str(ranks)]


def _mace_deck(
    data_dir: Path,
    data_name: str,
    model: Path,
    options: str,
    *,
    species: str = "H O",
    processors: str | None = None,
) -> str:
    pair_style = (
        "symmetrix/mace/float32/kk"
        if options.startswith("float32 ")
        else "symmetrix/mace/kk"
    )
    opts = options.removeprefix("float32 ")
    lines = [
        "atom_modify map yes",
        "units metal",
        "atom_style atomic",
    ]
    if processors is not None:
        lines.append(f"processors {processors}")
    lines += [
        f"read_data {data_dir / data_name}",
        f"pair_style {pair_style} {opts}",
        f"pair_coeff * * {model} {species}",
        "",
    ]
    return "\n".join(lines)


def _write_polar_hsi_box_data(
    path: Path,
    *,
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    spacing: float = 4.5,
) -> Path:
    """Create a periodic 24-atom H/Si box spanning all MPI subdomains."""
    from ase import Atoms

    symbols = []
    positions = []
    lx = nx * spacing
    ly = ny * spacing
    lz = nz * spacing
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                ox = (ix + 0.35) * spacing
                oy = (iy + 0.35) * spacing
                oz = (iz + 0.35) * spacing
                shift = 0.08 * ((ix + 2 * iy + 3 * iz) % 5)
                symbols.extend(["Si", "H", "H"])
                positions.extend(
                    [
                        [ox + shift, oy, oz],
                        [ox + shift + 1.45, oy + 0.15, oz],
                        [ox + shift - 0.35, oy + 1.40, oz + 0.12],
                    ]
                )
    atoms = Atoms(symbols=symbols, positions=positions, cell=[lx, ly, lz], pbc=True)
    atoms.write(path, format="lammps-data", masses=True)
    return path


@pytest.fixture(scope="module")
def polar_models(tmp_path_factory) -> dict[str, Path]:
    _require_lmp()
    from test_mh1_polar_tile_v4 import _resolve_polar_model

    return {size: _resolve_polar_model(size, tmp_path_factory) for size in ("S", "M")}


def _write_water_box_data(
    path: Path,
    *,
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    spacing: float = 5.0,
    triclinic: bool = False,
    half_x_only: bool = False,
) -> Path:
    """Create a periodic multi-molecule H/O box spanning all MPI subdomains."""
    from ase import Atoms

    symbols = []
    positions = []
    lx = nx * spacing
    ly = ny * spacing
    lz = nz * spacing
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                ox = (ix + 0.35) * spacing
                if half_x_only:
                    ox = 0.35 * spacing + ix * 0.15 * spacing
                oy = (iy + 0.35) * spacing
                oz = (iz + 0.35) * spacing
                shift = 0.08 * ((ix + 2 * iy + 3 * iz) % 5)
                symbols.extend(["O", "H", "H"])
                positions.extend(
                    [
                        [ox + shift, oy, oz],
                        [ox + shift + 0.96, oy + 0.12, oz],
                        [ox + shift - 0.24, oy + 0.93, oz + 0.10],
                    ]
                )
    cell = np.diag([lx, ly, lz]).astype(float)
    if triclinic:
        cell[1, 0] = 0.65
        cell[2, 0] = 0.40
        cell[2, 1] = -0.35
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.write(path, format="lammps-data", masses=True)
    return path


def _merged_dump_columns(
    directory: Path, stem: str, cols: tuple[str, ...]
) -> dict[int, tuple[float, ...]]:
    """Read a single or per-rank write_dump file into {atom_id: tuple(values)}."""
    parts = sorted(directory.glob(f"{stem}.*[0-9]"))
    if not parts:
        parts = [directory / f"{stem}.dump"]
    merged: dict[int, tuple[float, ...]] = {}
    for part in parts:
        lines = part.read_text().splitlines()
        header = next(
            i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS")
        )
        names = lines[header].split()[2:]
        id_col = names.index("id")
        indices = [names.index(col) for col in cols]
        for line in lines[header + 1 :]:
            if not line.strip() or line.startswith("ITEM:"):
                continue
            toks = line.split()
            merged[int(toks[id_col])] = tuple(float(toks[idx]) for idx in indices)
    assert merged, f"no atom records parsed for {stem}"
    return merged


def _extract_polar_dipole(log: str) -> np.ndarray:
    matches = re.findall(
        r"MACE Polar dipole\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)",
        log,
    )
    assert matches, f"no MACE Polar dipole line in log:\n{log[-2000:]}"
    return np.asarray([float(x) for x in matches[-1]], dtype=np.float64)


def _assert_thermo_and_dump_parity(
    ref_rows,
    cand_rows,
    ref_dump,
    cand_dump,
    *,
    rtol: float,
    atol: float,
    label: str,
):
    ref_arr = np.asarray(ref_rows, dtype=np.float64)
    cand_arr = np.asarray(cand_rows, dtype=np.float64)
    assert (
        ref_arr.shape == cand_arr.shape
    ), f"{label}: thermo shape {cand_arr.shape} != {ref_arr.shape}"
    np.testing.assert_allclose(
        cand_arr[:, 1:],
        ref_arr[:, 1:],
        rtol=rtol,
        atol=atol,
        err_msg=f"{label}: thermo mismatch",
    )
    ids = sorted(ref_dump.keys())
    assert ids == sorted(cand_dump.keys()), f"{label}: atom id set mismatch"
    ref_vals = np.asarray([ref_dump[i] for i in ids], dtype=np.float64)
    cand_vals = np.asarray([cand_dump[i] for i in ids], dtype=np.float64)
    np.testing.assert_allclose(
        cand_vals,
        ref_vals,
        rtol=rtol,
        atol=atol,
        err_msg=f"{label}: per-atom dump mismatch",
    )


@pytest.fixture(scope="module")
def tile_v4_cache(tmp_path_factory) -> Path:
    return _private(tmp_path_factory.mktemp("lammps-tile-v4-jit-cache"))


@pytest.fixture(scope="module")
def mh0_2l_fixture(tmp_path_factory, tile_v4_cache):
    _require_lmp()
    from compact_r1_model import add_standard_base_contracts
    from test_foundation_pipeline_stages import _compact_model

    directory = tmp_path_factory.mktemp("mh0-2l-tile-v4")
    model = add_standard_base_contracts(_compact_model())
    model_path = directory / "mh0-2l.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    _write_water_box_data(directory / "box.data", nx=2, ny=2, nz=2, spacing=5.0)
    _write_water_box_data(
        directory / "triclinic.data", nx=2, ny=2, nz=2, spacing=5.0, triclinic=True
    )
    _write_water_box_data(
        directory / "empty_rank.data", nx=2, ny=2, nz=2, spacing=5.0, half_x_only=True
    )
    fragment = _mh0_fragment(directory, model_path, tile_v4_cache)
    return {"dir": directory, "model": model_path, "fragment": fragment}


@pytest.fixture(scope="module")
def mh0_1l_fixture(tmp_path_factory, tile_v4_cache):
    _require_lmp()
    directory = tmp_path_factory.mktemp("mh0-1l-tile-v4")
    model_path = _single_layer_fixture(directory)
    _write_water_box_data(directory / "box.data", nx=2, ny=2, nz=2, spacing=5.0)
    if _is_device_backend():
        fragment = _device_operator_fragment(model_path, tile_v4_cache)
    else:
        fragment = _mh0_fragment(directory, model_path, tile_v4_cache)
    return {"dir": directory, "model": model_path, "fragment": fragment}


@pytest.fixture(scope="module")
def macefield_fixture(tmp_path_factory, tile_v4_cache):
    _require_lmp()
    from compact_r1_model import add_standard_base_contracts
    from test_batch_parity import _synthetic_macefield_v4_model

    directory = tmp_path_factory.mktemp("macefield-tile-v4")
    model = add_standard_base_contracts(
        _synthetic_macefield_v4_model(atomic_numbers=(1, 8))
    )
    model_path = directory / "macefield-2l.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    _write_water_box_data(directory / "box.data", nx=2, ny=2, nz=2, spacing=5.0)
    fragment = _mh0_fragment(directory, model_path, tile_v4_cache)
    return {"dir": directory, "model": model_path, "fragment": fragment}


@pytest.fixture(scope="module")
def mh1_fixture(tmp_path_factory):
    _require_lmp()
    directory = tmp_path_factory.mktemp("mh1-tile-v4")
    configured = os.environ.get("SYMMETRIX_MH1_MODEL_2L")
    if configured:
        from ase import Atoms

        model_path = Path(configured)
        rng = np.random.default_rng(19)
        grid = np.stack(
            np.meshgrid(
                np.linspace(0.7, 9.3, 4),
                np.linspace(0.7, 9.3, 4),
                np.linspace(0.8, 9.2, 3),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        positions = grid + rng.uniform(-0.18, 0.18, size=grid.shape)
        numbers = [1 if i % 2 == 0 else 14 for i in range(len(positions))]
        atoms = Atoms(
            numbers=numbers, positions=positions, cell=[10.0, 10.0, 10.0], pbc=True
        )
        atoms.write(directory / "mh1.data", format="lammps-data", masses=True)
    else:
        model_path = _mh1_fixture(directory)
        from ase.io import read

        atoms = read(
            directory / "mh1.data", format="lammps-data", Z_of_type={1: 1, 2: 14}
        )
    tri = atoms.copy()
    cell = np.array(tri.cell)
    cell[1, 0] += 0.55
    cell[2, 0] += 0.35
    cell[2, 1] -= 0.25
    tri.set_cell(cell)
    tri.write(directory / "mh1_triclinic.data", format="lammps-data", masses=True)

    half = atoms.copy()
    pos = half.get_positions()
    pos[:, 0] = 0.5 + (pos[:, 0] - pos[:, 0].min()) * 0.35
    half.set_positions(pos)
    half.write(directory / "mh1_empty_rank.data", format="lammps-data", masses=True)
    return {"dir": directory, "model": model_path}


def _eval_block(name: str, *, include_pe_atom: bool = True) -> str:
    if include_pe_atom:
        return (
            "compute pea all pe/atom\n"
            "thermo 1\n"
            "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
            "run 0\n"
            f"write_dump all custom {name}.dump id fx fy fz c_pea modify sort id\n"
        )
    return (
        "thermo 1\n"
        "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
        "run 0\n"
        f"write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )


# ---------------------------------------------------------------------------
# 1. MH0 1L & 2L: serial, 2-rank MPI, 4-rank MPI, triclinic, empty-rank, D3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name, data_name, ranks, grid, extra_v4",
    [
        ("mh0_1l_fixture", "box.data", 1, None, "tile_atoms 4"),
        ("mh0_1l_fixture", "box.data", 2, "2 1 1", "tile_atoms 4"),
        ("mh0_1l_fixture", "box.data", 4, "2 2 1", "tile_atoms 4"),
        ("mh0_2l_fixture", "box.data", 1, None, "tile_atoms 4"),
        ("mh0_2l_fixture", "box.data", 1, None, "memory_budget_bytes 33554432"),
        ("mh0_2l_fixture", "box.data", 2, "2 1 1", "tile_atoms 4"),
        ("mh0_2l_fixture", "box.data", 4, "2 2 1", "tile_atoms 4"),
        ("mh0_2l_fixture", "triclinic.data", 1, None, "tile_atoms 4"),
        ("mh0_2l_fixture", "triclinic.data", 2, "2 1 1", "tile_atoms 4"),
        ("mh0_2l_fixture", "empty_rank.data", 2, "2 1 1", "tile_atoms 4"),
    ],
    ids=[
        "mh0-1l-1rank",
        "mh0-1l-2rank",
        "mh0-1l-4rank",
        "mh0-2l-1rank-B4",
        "mh0-2l-1rank-budget",
        "mh0-2l-2rank",
        "mh0-2l-4rank",
        "mh0-2l-triclinic-1rank",
        "mh0-2l-triclinic-2rank",
        "mh0-2l-empty-rank-2rank",
    ],
)
def test_mh0_tile_v4_parity(
    request, tmp_path, tile_v4_cache, fixture_name, data_name, ranks, grid, extra_v4
):
    fix = request.getfixturevalue(fixture_name)
    model = fix["model"]
    data_dir = fix["dir"]
    fragment = fix["fragment"]

    # Reference: 1-rank untiled staged MH0.
    ref_opts = (
        f"float32 no_domain_decomposition streamed_edges direct {fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    ref_body = _pair_line(data_dir, data_name, model, ref_opts) + _eval_block("ref")
    rc, ref_log = _run_lmp(tmp_path, "ref", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    # Candidate: tile-v4 WITHOUT requiring legacy R1/M0/R0 artifacts!
    mode = "mpi_message_passing" if ranks > 1 else "no_domain_decomposition"
    v4_opts = (
        f"float32 {mode} streamed_edges direct execution_stage_pipeline staged "
        f"stage_compile_on_miss yes tile_mode tile-v4 {extra_v4}"
    )
    if grid is not None:
        v4_body = _pair_line_mpi(data_dir, data_name, model, v4_opts, processors=grid)
    else:
        v4_body = _pair_line(data_dir, data_name, model, v4_opts)
    v4_body += _eval_block("cand")
    launcher = _mpi_launcher(ranks) if ranks > 1 else None
    rc, v4_log = _run_lmp(
        tmp_path, "cand", v4_body, cache=tile_v4_cache, launcher=launcher
    )
    assert rc == 0, v4_log[-3000:]

    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(tmp_path, "ref", ("fx", "fy", "fz", "c_pea")),
        _merged_dump_columns(tmp_path, "cand", ("fx", "fy", "fz", "c_pea")),
        rtol=2e-4,
        atol=1e-4,
        label=f"{fixture_name}-{data_name}-r{ranks}",
    )


@pytest.mark.parametrize(
    "ranks,grid", [(1, None), (2, "2 1 1")], ids=["1rank", "2rank"]
)
def test_mh0_tile_v4_dispersion_d3_parity(
    mh0_2l_fixture, tmp_path, tile_v4_cache, ranks, grid
):
    model = mh0_2l_fixture["model"]
    data_dir = mh0_2l_fixture["dir"]
    fragment = mh0_2l_fixture["fragment"]
    d3 = "dispersion d3 pbe bj 8.0 8.0"

    ref_opts = (
        f"float32 no_domain_decomposition streamed_edges direct {fragment} "
        f"execution_stage_pipeline staged stage_compile_on_miss yes {d3}"
    )
    ref_body = _pair_line(data_dir, "box.data", model, ref_opts) + _eval_block("ref_d3")
    rc, ref_log = _run_lmp(tmp_path, "ref_d3", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    mode = "mpi_message_passing" if ranks > 1 else "no_domain_decomposition"
    v4_opts = (
        f"float32 {mode} streamed_edges direct execution_stage_pipeline staged "
        f"stage_compile_on_miss yes tile_mode tile-v4 tile_atoms 4 {d3}"
    )
    v4_body = (
        _pair_line_mpi(data_dir, "box.data", model, v4_opts, processors=grid)
        if grid is not None
        else _pair_line(data_dir, "box.data", model, v4_opts)
    ) + _eval_block("cand_d3")
    launcher = _mpi_launcher(ranks) if ranks > 1 else None
    rc, v4_log = _run_lmp(
        tmp_path, "cand_d3", v4_body, cache=tile_v4_cache, launcher=launcher
    )
    assert rc == 0, v4_log[-3000:]

    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(tmp_path, "ref_d3", ("fx", "fy", "fz", "c_pea")),
        _merged_dump_columns(tmp_path, "cand_d3", ("fx", "fy", "fz", "c_pea")),
        rtol=2e-4,
        atol=1e-4,
        label=f"mh0-d3-r{ranks}",
    )


# ---------------------------------------------------------------------------
# 2. MH0 MACEField: serial 1-rank & 2-rank MPI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ranks,grid", [(1, None), (2, "2 1 1")], ids=["1rank", "2rank"]
)
def test_macefield_tile_v4_parity(
    macefield_fixture, tmp_path, tile_v4_cache, ranks, grid
):
    model = macefield_fixture["model"]
    data_dir = macefield_fixture["dir"]
    fragment = macefield_fixture["fragment"]
    efield = "electric_field 0.02 -0.01 0.015"

    ref_opts = (
        f"float32 no_domain_decomposition streamed_edges direct {fragment} "
        f"execution_stage_pipeline staged stage_compile_on_miss yes {efield}"
    )
    ref_body = _pair_line(data_dir, "box.data", model, ref_opts) + _eval_block("ref_f")
    rc, ref_log = _run_lmp(tmp_path, "ref_f", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    mode = "mpi_message_passing" if ranks > 1 else "no_domain_decomposition"
    v4_opts = (
        f"float32 {mode} streamed_edges direct execution_stage_pipeline staged "
        f"stage_compile_on_miss yes tile_mode tile-v4 tile_atoms 4 {efield}"
    )
    v4_body = (
        _pair_line_mpi(data_dir, "box.data", model, v4_opts, processors=grid)
        if grid is not None
        else _pair_line(data_dir, "box.data", model, v4_opts)
    ) + _eval_block("cand_f")
    launcher = _mpi_launcher(ranks) if ranks > 1 else None
    rc, v4_log = _run_lmp(
        tmp_path, "cand_f", v4_body, cache=tile_v4_cache, launcher=launcher
    )
    assert rc == 0, v4_log[-3000:]

    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(tmp_path, "ref_f", ("fx", "fy", "fz", "c_pea")),
        _merged_dump_columns(tmp_path, "cand_f", ("fx", "fy", "fz", "c_pea")),
        rtol=2e-4,
        atol=1e-4,
        label=f"macefield-r{ranks}",
    )


# ---------------------------------------------------------------------------
# 3. MH1 MACE_Nonlinear: FP32 & FP64, serial, 2-rank, 4-rank, triclinic, empty-rank
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "precision, data_name, ranks, grid, extra_v4",
    [
        ("float32", "mh1.data", 1, None, "tile_atoms 8"),
        ("float32", "mh1.data", 1, None, "memory_budget_bytes 33554432"),
        ("float32", "mh1.data", 2, "2 1 1", "tile_atoms 8"),
        ("float32", "mh1.data", 4, "2 2 1", "tile_atoms 8"),
        ("float32", "mh1_triclinic.data", 2, "2 1 1", "tile_atoms 8"),
        ("float32", "mh1_empty_rank.data", 2, "2 1 1", "tile_atoms 8"),
        ("float64", "mh1.data", 1, None, "tile_atoms 8"),
        ("float64", "mh1.data", 2, "2 1 1", "tile_atoms 8"),
    ],
    ids=[
        "mh1-fp32-1rank-B8",
        "mh1-fp32-1rank-budget",
        "mh1-fp32-2rank",
        "mh1-fp32-4rank",
        "mh1-fp32-triclinic-2rank",
        "mh1-fp32-empty-rank-2rank",
        "mh1-fp64-1rank",
        "mh1-fp64-2rank",
    ],
)
def test_mh1_tile_v4_parity(
    mh1_fixture, tmp_path, tile_v4_cache, precision, data_name, ranks, grid, extra_v4
):
    model = mh1_fixture["model"]
    data_dir = mh1_fixture["dir"]
    prefix = "float32 " if precision == "float32" else ""

    ref_opts = (
        f"{prefix}no_domain_decomposition execution_stage_pipeline staged "
        "stage_compile_on_miss yes"
    )
    ref_body = _pair_line(
        data_dir, data_name, model, ref_opts, species="H Si"
    ) + _eval_block("ref_mh1")
    rc, ref_log = _run_lmp(tmp_path, "ref_mh1", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    mode = "mpi_message_passing" if ranks > 1 else "no_domain_decomposition"
    v4_opts = (
        f"{prefix}{mode} execution_stage_pipeline staged stage_compile_on_miss yes "
        f"tile_mode tile-v4 {extra_v4}"
    )
    v4_body = _mace_deck(
        data_dir, data_name, model, v4_opts, species="H Si", processors=grid
    )
    v4_body += _eval_block("cand_mh1")
    launcher = _mpi_launcher(ranks) if ranks > 1 else None
    rc, v4_log = _run_lmp(
        tmp_path, "cand_mh1", v4_body, cache=tile_v4_cache, launcher=launcher
    )
    assert rc == 0, v4_log[-3000:]

    rtol = 1e-8 if precision == "float64" else 2e-4
    atol = 1e-8 if precision == "float64" else 1e-4
    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(tmp_path, "ref_mh1", ("fx", "fy", "fz", "c_pea")),
        _merged_dump_columns(tmp_path, "cand_mh1", ("fx", "fy", "fz", "c_pea")),
        rtol=rtol,
        atol=atol,
        label=f"mh1-{precision}-{data_name}-r{ranks}",
    )


# ---------------------------------------------------------------------------
# 4. MACE_Polar (S 1L & M 2L) with PME: serial, 2-rank, 4-rank distributed MPI
# ---------------------------------------------------------------------------


def _polar_deck(
    *,
    data_path: Path,
    model_path: Path,
    precision: str,
    options: str,
    species: str = "H Si",
    processors: str | None = None,
    steps: int = 0,
    dump_stem: str = "polar",
    extra_setup: str = "",
) -> str:
    style = (
        "symmetrix/mace/polar/float32/kk"
        if precision == "float32"
        else "symmetrix/mace/polar/kk"
    )
    lines = [
        "atom_modify map yes",
        "units metal",
        "atom_style atomic",
    ]
    if processors is not None:
        lines.append(f"processors {processors}")
    lines += [
        f"read_data {data_path}",
        "neighbor 0.5 bin",
        "neigh_modify every 1 delay 0 check no",
        f"pair_style {style} {options}",
        f"pair_coeff * * {model_path} {species}",
        "thermo 1",
        "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy",
    ]
    if extra_setup:
        lines.append(extra_setup)
    lines += [
        "run 0",
        f"write_dump all custom {dump_stem}_run0.dump id x y z fx fy fz modify sort id",
    ]
    if steps > 0:
        lines += [
            f"run {steps}",
            f"write_dump all custom {dump_stem}_final.dump id x y z fx fy fz modify sort id",
        ]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "size, precision, ranks, grid",
    [
        ("S", "float32", 1, None),
        ("S", "float32", 2, "2 1 1"),
        ("S", "float32", 4, "2 2 1"),
        ("S", "float64", 1, None),
        ("M", "float32", 1, None),
        ("M", "float32", 2, "2 1 1"),
        ("M", "float32", 4, "2 2 1"),
        ("M", "float64", 2, "2 1 1"),
    ],
    ids=[
        "polar-S-fp32-1rank",
        "polar-S-fp32-2rank",
        "polar-S-fp32-4rank",
        "polar-S-fp64-1rank",
        "polar-M-fp32-1rank",
        "polar-M-fp32-2rank",
        "polar-M-fp32-4rank",
        "polar-M-fp64-2rank",
    ],
)
def test_polar_tile_v4_pme_parity(
    polar_models, tmp_path, tile_v4_cache, size, precision, ranks, grid
):
    model_path = polar_models[size]
    data_path = _write_polar_hsi_box_data(
        tmp_path / "polar_box.data", nx=2, ny=2, nz=2, spacing=4.5
    )

    pme_common = (
        "polar_electrostatics pme polar_pme_mesh 32 32 32 polar_pme_order 6 "
        "polar_dipole yes execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    ref_body = _polar_deck(
        data_path=data_path,
        model_path=model_path,
        precision=precision,
        options=pme_common,
        dump_stem="ref_p",
    )
    rc, ref_log = _run_lmp(tmp_path, "ref_p", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    mpi_flag = "mpi_message_passing " if ranks > 1 else ""
    v4_body = _polar_deck(
        data_path=data_path,
        model_path=model_path,
        precision=precision,
        options=f"{mpi_flag}{pme_common} tile_mode tile-v4 tile_atoms 4",
        processors=grid,
        dump_stem="cand_p",
    )
    launcher = _mpi_launcher(ranks) if ranks > 1 else None
    rc, v4_log = _run_lmp(
        tmp_path, "cand_p", v4_body, cache=tile_v4_cache, launcher=launcher
    )
    assert rc == 0, v4_log[-3000:]

    rtol = 1e-8 if precision == "float64" else 3e-4
    atol = 1e-8 if precision == "float64" else 2e-4
    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(tmp_path, "ref_p_run0", ("fx", "fy", "fz")),
        _merged_dump_columns(tmp_path, "cand_p_run0", ("fx", "fy", "fz")),
        rtol=rtol,
        atol=atol,
        label=f"polar-{size}-{precision}-r{ranks}",
    )
    np.testing.assert_allclose(
        _extract_polar_dipole(v4_log),
        _extract_polar_dipole(ref_log),
        rtol=rtol,
        atol=atol,
        err_msg=f"polar-{size}-{precision}-r{ranks}: dipole mismatch",
    )


# ---------------------------------------------------------------------------
# 5. Multi-step NVE MD with real atom migration across MPI rank boundaries
# ---------------------------------------------------------------------------


def _count_x_boundary_crossings(run0_pos, final_pos, x_mid: float) -> int:
    crossed = 0
    for atom_id in run0_pos:
        x0 = run0_pos[atom_id][0]
        x1 = final_pos[atom_id][0]
        if (x0 < x_mid) != (x1 < x_mid):
            crossed += 1
    return crossed


def test_mh0_tile_v4_mpi_md_atom_migration(mh0_2l_fixture, tmp_path, tile_v4_cache):
    """Multi-step 2-rank MPI NVE MD with real atom migration across x = Lx/2."""
    model = mh0_2l_fixture["model"]
    data_dir = mh0_2l_fixture["dir"]
    fragment = mh0_2l_fixture["fragment"]
    steps = 12
    # Shift atoms so a plane of atoms sits ~0.14 A below x_mid = 5.0 A, then
    # apply deterministic loop-geom thermal velocities + +40 A/ps x-drift
    # (0.48 A over 12 steps at dt=0.001 ps) to drive real MPI rank migration.
    md_block = (
        "displace_atoms all move 2.15 0.0 0.0\n"
        "timestep 0.001\n"
        "neighbor 0.5 bin\n"
        "neigh_modify delay 0 every 1 check no\n"
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes loop geom\n"
        "velocity all set 40.0 NULL NULL sum yes\n"
        "fix integrate all nve\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
        "run 0\n"
        "write_dump all custom {stem}_run0.dump id x y z fx fy fz modify sort id\n"
        f"run {steps}\n"
        "write_dump all custom {stem}_final.dump id x y z fx fy fz modify sort id\n"
    )

    ref_opts = (
        f"float32 no_domain_decomposition streamed_edges direct {fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    ref_body = _pair_line(data_dir, "box.data", model, ref_opts) + md_block.format(
        stem="ref"
    )
    rc, ref_log = _run_lmp(tmp_path, "ref_md", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    v4_opts = (
        "float32 mpi_message_passing streamed_edges direct execution_stage_pipeline staged "
        "stage_compile_on_miss yes tile_mode tile-v4 tile_atoms 4"
    )
    v4_body = _pair_line_mpi(
        data_dir, "box.data", model, v4_opts, processors="2 1 1"
    ) + md_block.format(stem="cand")
    rc, v4_log = _run_lmp(
        tmp_path, "cand_md", v4_body, cache=tile_v4_cache, launcher=_mpi_launcher(2)
    )
    assert rc == 0, v4_log[-3000:]

    run0 = _merged_dump_columns(
        tmp_path, "cand_run0", ("x", "y", "z", "fx", "fy", "fz")
    )
    final = _merged_dump_columns(
        tmp_path, "cand_final", ("x", "y", "z", "fx", "fy", "fz")
    )
    crossings = _count_x_boundary_crossings(run0, final, x_mid=5.0)
    assert (
        crossings >= 1
    ), f"expected real MPI atom migration across x=5.0 A, got {crossings}"

    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(tmp_path, "ref_final", ("x", "y", "z", "fx", "fy", "fz")),
        final,
        rtol=5e-4,
        atol=5e-4,
        label="mh0-2rank-md-migration",
    )


def test_mh1_tile_v4_mpi_md_atom_migration(mh1_fixture, tmp_path, tile_v4_cache):
    """Multi-step 2-rank MPI NVE MD with atom migration for MH1 tile-v4."""
    from ase.io import read

    model = mh1_fixture["model"]
    data_dir = mh1_fixture["dir"]
    atoms = read(data_dir / "mh1.data", format="lammps-data", Z_of_type={1: 1, 2: 14})
    x_mid = 0.5 * float(atoms.cell[0, 0])
    xs = atoms.get_positions()[:, 0]
    below = xs[xs < x_mid]
    shift = float(x_mid - below.max() - 0.12) if len(below) else 0.0
    steps = 10
    md_block = (
        f"displace_atoms all move {shift:.6f} 0.0 0.0\n"
        "timestep 0.0005\n"
        "neighbor 0.5 bin\n"
        "neigh_modify delay 0 every 1 check no\n"
        "velocity all create 300.0 771122 dist gaussian mom yes rot yes loop geom\n"
        "velocity all set 80.0 NULL NULL sum yes\n"
        "fix integrate all nve\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
        "run 0\n"
        "write_dump all custom {stem}_run0.dump id x y z fx fy fz modify sort id\n"
        f"run {steps}\n"
        "write_dump all custom {stem}_final.dump id x y z fx fy fz modify sort id\n"
    )

    ref_opts = (
        "float32 no_domain_decomposition execution_stage_pipeline staged "
        "stage_compile_on_miss yes"
    )
    ref_body = _pair_line(
        data_dir, "mh1.data", model, ref_opts, species="H Si"
    ) + md_block.format(stem="ref_mh1")
    rc, ref_log = _run_lmp(tmp_path, "ref_mh1_md", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    v4_opts = (
        "float32 mpi_message_passing execution_stage_pipeline staged "
        "stage_compile_on_miss yes tile_mode tile-v4 tile_atoms 8"
    )
    v4_body = _mace_deck(
        data_dir, "mh1.data", model, v4_opts, species="H Si", processors="2 1 1"
    ) + md_block.format(stem="cand_mh1")
    rc, v4_log = _run_lmp(
        tmp_path, "cand_mh1_md", v4_body, cache=tile_v4_cache, launcher=_mpi_launcher(2)
    )
    assert rc == 0, v4_log[-3000:]

    run0 = _merged_dump_columns(
        tmp_path, "cand_mh1_run0", ("x", "y", "z", "fx", "fy", "fz")
    )
    final = _merged_dump_columns(
        tmp_path, "cand_mh1_final", ("x", "y", "z", "fx", "fy", "fz")
    )
    crossings = _count_x_boundary_crossings(run0, final, x_mid=x_mid)
    assert (
        crossings >= 1
    ), f"expected real MPI atom migration across x={x_mid}, got {crossings}"

    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(
            tmp_path, "ref_mh1_final", ("x", "y", "z", "fx", "fy", "fz")
        ),
        final,
        rtol=5e-4,
        atol=5e-4,
        label="mh1-2rank-md-migration",
    )


def test_polar_tile_v4_mpi_md_atom_migration(polar_models, tmp_path, tile_v4_cache):
    """Multi-step 2-rank MPI distributed PME NVE MD with atom migration for Polar-S."""
    model_path = polar_models["S"]
    data_path = _write_polar_hsi_box_data(
        tmp_path / "polar_md.data", nx=2, ny=2, nz=2, spacing=4.5
    )
    steps = 8
    extra_setup = (
        "displace_atoms all move 1.44 0.0 0.0\n"
        "timestep 0.00005\n"
        "velocity all create 300.0 998877 dist gaussian mom yes rot yes loop geom\n"
        "velocity all set 120.0 NULL NULL sum yes\n"
        "fix integrate all nve"
    )
    pme_common = (
        "polar_electrostatics pme polar_pme_mesh 32 32 32 polar_pme_order 6 "
        "polar_dipole yes execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    ref_body = _polar_deck(
        data_path=data_path,
        model_path=model_path,
        precision="float32",
        options=pme_common,
        steps=steps,
        dump_stem="ref_pmd",
        extra_setup=extra_setup,
    )
    rc, ref_log = _run_lmp(tmp_path, "ref_pmd", ref_body, cache=tile_v4_cache)
    assert rc == 0, ref_log[-3000:]

    v4_body = _polar_deck(
        data_path=data_path,
        model_path=model_path,
        precision="float32",
        options=f"mpi_message_passing {pme_common} tile_mode tile-v4 tile_atoms 4",
        processors="2 1 1",
        steps=steps,
        dump_stem="cand_pmd",
        extra_setup=extra_setup,
    )
    rc, v4_log = _run_lmp(
        tmp_path, "cand_pmd", v4_body, cache=tile_v4_cache, launcher=_mpi_launcher(2)
    )
    assert rc == 0, v4_log[-3000:]

    run0 = _merged_dump_columns(
        tmp_path, "cand_pmd_run0", ("x", "y", "z", "fx", "fy", "fz")
    )
    final = _merged_dump_columns(
        tmp_path, "cand_pmd_final", ("x", "y", "z", "fx", "fy", "fz")
    )
    crossings = _count_x_boundary_crossings(run0, final, x_mid=4.5)
    assert (
        crossings >= 1
    ), f"expected real Polar MPI atom migration across x=4.5 A, got {crossings}"

    _assert_thermo_and_dump_parity(
        _thermo_rows(ref_log, columns=9),
        _thermo_rows(v4_log, columns=9),
        _merged_dump_columns(
            tmp_path, "ref_pmd_final", ("x", "y", "z", "fx", "fy", "fz")
        ),
        final,
        rtol=1e-3,
        atol=1e-3,
        label="polar-S-2rank-md-migration",
    )
    np.testing.assert_allclose(
        _extract_polar_dipole(v4_log),
        _extract_polar_dipole(ref_log),
        rtol=1e-3,
        atol=1e-3,
        err_msg="polar-S-2rank-md-migration: final dipole mismatch",
    )


# ---------------------------------------------------------------------------
# 6. Fail-closed admission tests (symmetrix/mace and symmetrix/mace/polar)
# ---------------------------------------------------------------------------


def test_mace_tile_v4_fail_closed_admissions(
    mh0_2l_fixture, mh1_fixture, tmp_path, tile_v4_cache
):
    mh0_model = mh0_2l_fixture["model"]
    mh0_dir = mh0_2l_fixture["dir"]
    mh1_model = mh1_fixture["model"]
    mh1_dir = mh1_fixture["dir"]

    cases = [
        (
            "whole-module-v4",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 no_domain_decomposition streamed_edges direct execution_stage_pipeline whole-module tile_mode tile-v4",
            1,
            None,
            "run 0\n",
            "tile_mode tile-v4 requires execution_stage_pipeline staged",
        ),
        (
            "use-tiled-conflict",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 no_domain_decomposition streamed_edges direct execution_stage_pipeline staged use_tiled_execution yes tile_mode tile-v4",
            1,
            None,
            "run 0\n",
            "conflicts with use_tiled_execution yes",
        ),
        (
            "deterministic-conflict",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 no_domain_decomposition streamed_edges direct execution_stage_pipeline staged execution_deterministic yes tile_mode tile-v4",
            1,
            None,
            "run 0\n",
            "execution_deterministic yes",
        ),
        (
            "tile-atoms-without-v4",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 no_domain_decomposition streamed_edges direct execution_stage_pipeline staged tile_atoms 8",
            1,
            None,
            "run 0\n",
            "tile_atoms and memory_budget_bytes require tile_mode tile-v4",
        ),
        (
            "memory-budget-without-v4",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 no_domain_decomposition streamed_edges direct execution_stage_pipeline staged memory_budget_bytes 1048576",
            1,
            None,
            "run 0\n",
            "tile_atoms and memory_budget_bytes require tile_mode tile-v4",
        ),
        (
            "mh0-tiled-refused",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 no_domain_decomposition streamed_edges direct execution_stage_pipeline staged tile_mode tiled",
            1,
            None,
            "run 0\n",
            "tile_mode tiled",
        ),
        (
            "mh1-tile-v3-refused",
            mh1_dir,
            "mh1.data",
            mh1_model,
            "H Si",
            "float32 no_domain_decomposition execution_stage_pipeline staged tile_mode tile-v3",
            1,
            None,
            "run 0\n",
            "tile_mode tile-v3",
        ),
        (
            "newton-off-mpi",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 mpi_message_passing streamed_edges direct execution_stage_pipeline staged tile_mode tile-v4",
            2,
            "2 1 1",
            "newton off\nrun 0\n",
            "newton",
        ),
        (
            "vflag-atom-refused",
            mh0_dir,
            "box.data",
            mh0_model,
            "H O",
            "float32 no_domain_decomposition streamed_edges direct execution_stage_pipeline staged tile_mode tile-v4",
            1,
            None,
            "compute sa all stress/atom NULL\nthermo 1\nthermo_style custom step pe\nrun 0\nwrite_dump all custom sa.dump id c_sa[1] modify sort id\n",
            "virial",
        ),
    ]

    for (
        name,
        data_dir,
        data_name,
        model,
        species,
        opts,
        ranks,
        grid,
        tail,
        expected,
    ) in cases:
        body = _mace_deck(
            data_dir, data_name, model, opts, species=species, processors=grid
        )
        if name == "newton-off-mpi":
            # Place newton off before read_data / pair_style so LAMMPS applies it cleanly.
            body = "newton off\n" + body.replace("newton off\n", "")
            tail = "run 0\n"
        body += tail
        launcher = _mpi_launcher(ranks) if ranks > 1 else None
        rc, log = _run_lmp(
            tmp_path, f"refuse_{name}", body, cache=tile_v4_cache, launcher=launcher
        )
        assert rc != 0, f"{name} unexpectedly succeeded:\n{log[-2000:]}"
        assert (
            expected.lower() in log.lower()
        ), f"{name} missing '{expected}':\n{log[-2000:]}"

    # Plain pair_style hybrid/kk must refuse tile_mode tile-v4 even on 1 rank.
    hybrid_body = (
        "atom_modify map yes\n"
        "units metal\n"
        "atom_style atomic\n"
        f"read_data {mh0_dir / 'box.data'}\n"
        "pair_style hybrid/kk symmetrix/mace/float32/kk no_domain_decomposition "
        "streamed_edges direct execution_stage_pipeline staged tile_mode tile-v4\n"
        f"pair_coeff * * symmetrix/mace/float32/kk {mh0_model} H O\n"
        "run 0\n"
    )
    rc, log = _run_lmp(
        tmp_path, "refuse_plain_hybrid", hybrid_body, cache=tile_v4_cache
    )
    assert rc != 0, f"plain hybrid/kk unexpectedly succeeded:\n{log[-2000:]}"
    assert (
        "hybrid/overlay/kk" in log.lower()
    ), f"plain hybrid/kk missing refusal:\n{log[-2000:]}"


def test_polar_tile_v4_fail_closed_admissions(polar_models, tmp_path, tile_v4_cache):
    model_path = polar_models["S"]
    data_path = _write_polar_hsi_box_data(
        tmp_path / "polar_refuse.data", nx=2, ny=2, nz=2, spacing=4.5
    )

    cases = [
        (
            "whole-module-v4",
            "polar_electrostatics pme execution_stage_pipeline whole-module tile_mode tile-v4",
            1,
            None,
            "",
            "tile_mode tile-v4 requires execution_stage_pipeline staged",
        ),
        (
            "tile-v3-refused",
            "polar_electrostatics pme execution_stage_pipeline staged tile_mode tile-v3",
            1,
            None,
            "",
            "tile_mode",
        ),
        (
            "polar-tile-rows-conflict",
            "polar_electrostatics pme execution_stage_pipeline staged polar_tile_rows 4 tile_mode tile-v4",
            1,
            None,
            "",
            "polar_tile_rows",
        ),
        (
            "use-tiled-conflict",
            "polar_electrostatics pme execution_stage_pipeline staged use_tiled_execution yes tile_mode tile-v4",
            1,
            None,
            "",
            "use_tiled_execution",
        ),
        (
            "tile-atoms-without-v4",
            "polar_electrostatics pme execution_stage_pipeline staged tile_atoms 4",
            1,
            None,
            "",
            "tile_atoms and memory_budget_bytes require tile_mode tile-v4",
        ),
        (
            "mpi-without-pme",
            "mpi_message_passing polar_electrostatics direct_reciprocal execution_stage_pipeline staged tile_mode tile-v4",
            2,
            "2 1 1",
            "",
            "pme",
        ),
        (
            "newton-off-mpi",
            "mpi_message_passing polar_electrostatics pme polar_pme_mesh 32 32 32 execution_stage_pipeline staged tile_mode tile-v4",
            2,
            "2 1 1",
            "newton off",
            "newton",
        ),
    ]

    for name, opts, ranks, grid, prepend, expected in cases:
        body = _polar_deck(
            data_path=data_path,
            model_path=model_path,
            precision="float32",
            options=opts,
            processors=grid,
            dump_stem=f"refuse_{name}",
        )
        if prepend:
            body = f"{prepend}\n" + body
        launcher = _mpi_launcher(ranks) if ranks > 1 else None
        rc, log = _run_lmp(
            tmp_path,
            f"polar_refuse_{name}",
            body,
            cache=tile_v4_cache,
            launcher=launcher,
        )
        assert rc != 0, f"polar {name} unexpectedly succeeded:\n{log[-2000:]}"
        assert (
            expected.lower() in log.lower()
        ), f"polar {name} missing '{expected}':\n{log[-2000:]}"
