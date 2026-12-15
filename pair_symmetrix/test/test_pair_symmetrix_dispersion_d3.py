"""Pair-style D3 dispersion: LAMMPS must reproduce the native evaluator.

Every case is a sparse gas whose separations all exceed the model's own
neighbour cutoff, so the model contributes the identical per-atom total with and
without the correction and a plain-versus-corrected difference is exactly D3.
The model is the generated compact R1 MACE (``symmetrix/test/compact_r1_model.py``),
so no checkpoint is downloaded. Each LAMMPS run happens in a fresh process from
``SYMMETRIX_LAMMPS_EXECUTABLE``; the native reference is computed in this process
by the Python extension.
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

try:
    from ase import Atoms
except ImportError as exc:  # pragma: no cover - ase is a package dependency
    pytest.skip(f"ASE is unavailable: {exc}", allow_module_level=True)

import symmetrix

_REPOSITORY = Path(__file__).resolve().parents[2]
_SYMMETRIX_TESTS = _REPOSITORY / "symmetrix" / "test"
_R1_CONTRACT = (
    _SYMMETRIX_TESTS
    / "data"
    / "execution_contracts"
    / "jit_r1_mace_off23_small_contract.json"
)

_FUNCTIONAL = "pbe"
_DAMPING = "bj"
_PAIR_CUTOFF = 10.0
_COORDINATION_CUTOFF = 10.0
_SKIN = 2.0
_BAR = 6.241509074460763e-7  # eV/A^3 per bar


@pytest.fixture(scope="module")
def executable() -> str:
    path = os.environ.get("SYMMETRIX_LAMMPS_EXECUTABLE")
    if not path:
        pytest.skip("Set SYMMETRIX_LAMMPS_EXECUTABLE for a Kokkos LAMMPS executable.")
    if not Path(path).is_file():
        pytest.fail(f"SYMMETRIX_LAMMPS_EXECUTABLE is not a file: {path}")
    return path


def _compact_model(*atomic_numbers) -> dict:
    helper = _SYMMETRIX_TESTS / "compact_r1_model.py"
    if not helper.is_file() or not _R1_CONTRACT.is_file():
        pytest.skip(f"the compact R1 test model helper is missing: {helper}")
    spec = importlib.util.spec_from_file_location("compact_r1_model", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    contract = json.loads(_R1_CONTRACT.read_text())
    return module.foundation_r1_test_model(contract, atomic_numbers=atomic_numbers)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("dispersion-d3") / "compact-mace.json"
    path.write_text(json.dumps(_compact_model(1, 8), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def native():
    backend = symmetrix.load_backend("cpu")
    if not backend._kokkos_is_initialized():
        backend._init_kokkos()
    return backend


def _sparse_gas(*, cell=None, symbols="HOHOHOHO", seed=7, shift=None) -> Atoms:
    """Eight atoms, all pairwise images further apart than the model cutoff."""

    if cell is None:
        atoms = Atoms(
            symbols=symbols,
            positions=[
                (x, y, z) for x in (0.0, 8.0) for y in (0.0, 8.0) for z in (0.0, 8.0)
            ],
            cell=(16.0, 16.0, 16.0),
            pbc=True,
        )
    else:
        atoms = Atoms(
            symbols=symbols,
            scaled_positions=[
                (x, y, z) for x in (0.0, 0.5) for y in (0.0, 0.5) for z in (0.0, 0.5)
            ],
            cell=cell,
            pbc=True,
        )
    atoms.rattle(0.08, seed=seed)
    if shift is not None:
        # ASE leaves non-periodic coordinates unwrapped, so a fixed LAMMPS
        # boundary would reject atoms below the box origin.
        atoms.positions = atoms.positions + np.asarray(shift, dtype=float)
    return atoms


def _grid_gas(cells: int, spacing: float, *, seed: int = 5) -> Atoms:
    """A ``cells**3`` gas: neighbors exist, but only beyond the model cutoff."""

    positions = [
        (spacing * x, spacing * y, spacing * z)
        for x in range(cells)
        for y in range(cells)
        for z in range(cells)
    ]
    symbols = "".join(
        "HO"[(x + y + z) % 2]
        for x in range(cells)
        for y in range(cells)
        for z in range(cells)
    )
    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=(spacing * cells,) * 3,
        pbc=True,
    )
    atoms.rattle(0.08, seed=seed)
    return atoms


def _setup(
    data: Path,
    model: Path,
    *,
    dispersion: bool,
    symbols: str = "H O",
    pair_style: str | None = None,
    coefficients: str | None = None,
    boundary: str = "p p p",
    base_style: str = "pair_style symmetrix/mace/kk",
) -> str:
    style = pair_style or base_style
    if dispersion and pair_style is None:
        style += (
            f" dispersion d3 {_FUNCTIONAL} {_DAMPING}"
            f" {_PAIR_CUTOFF} {_COORDINATION_CUTOFF}"
        )
    return "\n".join(
        [
            "units metal",
            "atom_style atomic/kk",
            "atom_modify map yes",
            f"boundary {boundary}",
            f"read_data {data}",
            style,
            f"pair_coeff * * {model} {coefficients or symbols}",
            "neighbor 2.0 bin",
            "run_style verlet/kk",
            "thermo 1",
            "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
            "thermo_modify format float %.17g",
        ]
    )


def _execute(
    executable: str, input_path: Path, *, processes: int = 1, mpiexec: str | None = None
) -> tuple[int, str]:
    # `-screen none` sends LAMMPS print output to the log, which is where the
    # RESULT line is read from; a run is otherwise silent.
    if processes > 1 and not mpiexec:
        raise RuntimeError(f"a {processes}-process run needs an mpiexec path")
    launcher = (
        [executable] if processes == 1 else [mpiexec, "-n", str(processes), executable]
    )
    log_path = input_path.with_suffix(".log")
    completed = subprocess.run(
        [
            *launcher,
            "-screen",
            "none",
            "-log",
            str(log_path),
            "-k",
            "on",
            "t",
            "1",
            "-in",
            str(input_path),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OMP_PROC_BIND": "false"},
    )
    log = log_path.read_text() if log_path.is_file() else ""
    return completed.returncode, log + completed.stdout + completed.stderr


def _read_dump(path: Path, columns: int) -> list[list[str]]:
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if len(row) == columns and row[0].isdigit()]
    return sorted(rows, key=lambda row: int(row[0]))


def run_case(
    tmp_path: Path,
    executable: str,
    model: Path,
    data: Path,
    *,
    tag: str,
    dispersion: bool,
    per_atom: bool = False,
    expect_failure: bool = False,
    processes: int = 1,
    mpiexec: str | None = None,
    **kwargs,
):
    """One LAMMPS run; returns energy, pressures, forces, optionally per atom."""

    dump = tmp_path / f"{tag}.dump"
    input_path = tmp_path / f"{tag}.in"
    dump_command = (
        f"write_dump all custom {dump} id type x y z fx fy fz"
        + (" c_atom_energy" if per_atom else "")
        + " modify sort id format float %.16g"
    )
    lines = [_setup(data, model, dispersion=dispersion, **kwargs)]
    if per_atom:
        lines.append("compute atom_energy all pe/atom")
    lines.append("run 0")
    lines.append(dump_command)
    lines.append(
        'print "RESULT pe=$(pe:%.17g) pxx=$(pxx:%.17g) pyy=$(pyy:%.17g)'
        ' pzz=$(pzz:%.17g) pxy=$(pxy:%.17g) pxz=$(pxz:%.17g) pyz=$(pyz:%.17g)"'
    )
    input_path.write_text("\n".join(lines) + "\n")
    code, output = _execute(
        executable, input_path, processes=processes, mpiexec=mpiexec
    )
    if expect_failure:
        return code, output
    assert code == 0, output[-4000:]
    marker = [line for line in output.splitlines() if line.startswith("RESULT ")]
    assert marker, output[-4000:]
    fields = dict(item.split("=", 1) for item in marker[-1][len("RESULT ") :].split())
    # id type x y z fx fy fz [c_atom_energy]
    rows = _read_dump(dump, 8 + (1 if per_atom else 0))
    record = {
        "energy": float(fields["pe"]),
        "pressures": np.array(
            [float(fields[key]) for key in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz")]
        ),
        "forces": np.array([[float(value) for value in row[5:8]] for row in rows]),
    }
    if per_atom:
        record["per_atom"] = np.array([float(row[8]) for row in rows])
    return record


def correction(
    tmp_path: Path, executable: str, model: Path, atoms: Atoms, tag: str, **kwargs
):
    """LAMMPS(corrected) - LAMMPS(plain): the correction alone."""

    data = tmp_path / f"{tag}.data"
    atoms.write(data, format="lammps-data", masses=True)
    plain = run_case(
        tmp_path,
        executable,
        model,
        data,
        tag=f"{tag}-plain",
        dispersion=False,
        **kwargs,
    )
    corrected = run_case(
        tmp_path, executable, model, data, tag=f"{tag}-d3", dispersion=True, **kwargs
    )
    return {
        "energy": corrected["energy"] - plain["energy"],
        "forces": corrected["forces"] - plain["forces"],
        "pressures": corrected["pressures"] - plain["pressures"],
    }


def native_reference(native, atoms: Atoms, numbers=None) -> dict:
    if numbers is None:
        numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int32)
    cell = np.asarray(atoms.get_cell(), dtype=np.float64)
    evaluator = native.D3Kokkos(
        _DAMPING, _FUNCTIONAL, _PAIR_CUTOFF, _COORDINATION_CUTOFF
    )
    evaluator.prepare_periodic_graph(
        np.ascontiguousarray(numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.get_positions(), dtype=np.float64).reshape(-1),
        cell.reshape(-1),
        np.ascontiguousarray(np.linalg.inv(cell).reshape(-1), dtype=np.float64),
        max(_PAIR_CUTOFF, _COORDINATION_CUTOFF) + _SKIN,
    )
    evaluator.compute(True, True)
    result = evaluator.result(None)
    return {
        "energy": float(result["energy"]),
        "forces": np.asarray(result["forces"], dtype=np.float64),
        "stress": np.asarray(result["stress"], dtype=np.float64),
    }


def assert_matches(
    measured: dict, expected: dict, *, stress: bool = True, rel: float = 1e-12
) -> None:
    assert expected["energy"] != 0.0
    assert measured["energy"] == pytest.approx(expected["energy"], rel=rel)
    force_scale = float(np.max(np.abs(expected["forces"])))
    assert force_scale > 0.0
    assert np.max(np.abs(measured["forces"] - expected["forces"])) < max(
        1e-10 * force_scale, rel * force_scale
    )
    if stress:
        # LAMMPS reports the virial pressure, i.e. minus the evaluator's stress.
        lammps_stress = -np.asarray(measured["pressures"]) * _BAR
        stress_scale = float(np.max(np.abs(expected["stress"])))
        assert stress_scale > 0.0
        assert np.max(np.abs(lammps_stress - expected["stress"])) < 1e-6 * stress_scale


def test_dispersion_matches_native_evaluator(tmp_path, executable, model_path, native):
    atoms = _sparse_gas()
    measured = correction(tmp_path, executable, model_path, atoms, "parity")
    assert_matches(measured, native_reference(native, atoms))


def test_dispersion_forces_match_finite_differences(
    tmp_path, executable, model_path, native
):
    atoms = _sparse_gas()

    def shifted(index: int, component: int, offset: float, tag: str) -> float:
        displaced = atoms.copy()
        positions = displaced.get_positions()
        positions[index, component] += offset
        displaced.set_positions(positions)
        return correction(tmp_path, executable, model_path, displaced, tag)["energy"]

    measured = correction(tmp_path, executable, model_path, atoms, "fd-reference")
    assert_matches(measured, native_reference(native, atoms), stress=False)

    step = 1e-3
    for index, component in ((1, 0), (3, 2), (6, 1)):
        derivative = -(
            shifted(index, component, step, "fd-plus")
            - shifted(index, component, -step, "fd-minus")
        ) / (2.0 * step)
        reference = measured["forces"][index, component]
        assert reference != 0.0
        assert abs(derivative - reference) / abs(reference) < 1e-3


def test_dispersion_element_symbols_set_atomic_numbers(
    tmp_path, executable, model_path, native
):
    atoms = _sparse_gas()
    hydrogen = correction(tmp_path, executable, model_path, atoms, "symbols")
    swapped = correction(
        tmp_path, executable, model_path, atoms, "symbols-swapped", symbols="O H"
    )
    swap_numbers = np.where(np.asarray(atoms.get_atomic_numbers()) == 1, 8, 1).astype(
        np.int32
    )
    assert_matches(swapped, native_reference(native, atoms, swap_numbers), stress=False)
    # The mapping is applied rather than ignored: H/O pairs disperse more than
    # H/H and O/O pairs, so the two element assignments cannot agree.
    assert abs(swapped["energy"] - hydrogen["energy"]) > 1e-11 * abs(hydrogen["energy"])


def test_dispersion_triclinic_cell_matches_native_evaluator(
    tmp_path, executable, model_path, native
):
    atoms = _sparse_gas(
        cell=[[16.0, 0.0, 0.0], [5.0, 15.0, 0.0], [4.0, 3.0, 14.0]], seed=11
    )
    measured = correction(tmp_path, executable, model_path, atoms, "triclinic")
    assert_matches(measured, native_reference(native, atoms))


def test_dispersion_nonperiodic_axis_matches_native_evaluator(
    tmp_path, executable, model_path, native
):
    # The fixed axis must be longer than the widest D3 separation plus its
    # cutoff, otherwise the periodic reference would count image pairs that a
    # non-periodic LAMMPS box cannot have.
    atoms = _sparse_gas(seed=13, shift=(0.5, 0.5, 0.5))
    atoms.cell[2, 2] = 24.0
    atoms.pbc = (True, True, False)
    measured = correction(
        tmp_path, executable, model_path, atoms, "slab", boundary="p p f"
    )
    assert_matches(measured, native_reference(native, atoms), stress=False, rel=1e-6)


def test_dispersion_float32_style_matches_native_evaluator(
    tmp_path, executable, model_path, native
):
    # The float32 pair style runs the same native D3 kernel at single precision;
    # the correction still has to land on the reference within float32 noise.
    atoms = _sparse_gas(seed=11)
    measured = correction(
        tmp_path,
        executable,
        model_path,
        atoms,
        "float32",
        base_style="pair_style symmetrix/mace/float32/kk",
    )
    # Measured: energy inside 1e-7 relative, forces at 1.7e-6 relative of the
    # force scale, so 1e-5 is the float32 noise floor of this comparison.
    assert_matches(measured, native_reference(native, atoms), stress=False, rel=1e-5)


def test_dispersion_energy_is_accounted_per_atom(tmp_path, executable, model_path):
    atoms = _sparse_gas()
    data = tmp_path / "per-atom.data"
    atoms.write(data, format="lammps-data", masses=True)
    record = run_case(
        tmp_path,
        executable,
        model_path,
        data,
        tag="per-atom",
        dispersion=True,
        per_atom=True,
    )
    assert len(record["per_atom"]) == len(atoms)
    assert sum(record["per_atom"]) == pytest.approx(record["energy"], rel=1e-12)


@pytest.mark.parametrize(
    "pair_style, coefficients, expected",
    [
        (
            "pair_style symmetrix/mace/kk dispersion d3 notafunctional bj 10.0 10.0",
            None,
            "unsupported dispersion parameter combination",
        ),
        (
            "pair_style symmetrix/mace/kk dispersion d3 pbe buggy 10.0 10.0",
            None,
            "damping must be zero, bj, zerom, or bjm",
        ),
        (
            "pair_style symmetrix/mace/kk dispersion d3 pbe bj -1.0 10.0",
            None,
            "pair cutoff must be finite and positive",
        ),
        (
            "pair_style symmetrix/mace/kk dispersion d3 pbe bj 5.0 10.0",
            None,
            "coordination cutoff must not exceed the pair cutoff",
        ),
        (
            "pair_style symmetrix/mace/kk dispersion d3 pbe",
            None,
            "requires <functional> <damping> <pair_cutoff> <coordination_cutoff>",
        ),
        (
            "pair_style symmetrix/mace/kk dispersion fourierd3 pbe bj 10.0 10.0",
            None,
            "supports only d3",
        ),
        (
            "pair_style hybrid/overlay/kk symmetrix/mace/kk dispersion d3 pbe bj 10.0 10.0",
            None,
            "do not use it as a hybrid sub-style",
        ),
        (None, "H", "Incorrect args for pair coefficients"),
    ],
)
def test_dispersion_rejects_malformed_requests(
    tmp_path, executable, model_path, pair_style, coefficients, expected
):
    atoms = _sparse_gas()
    data = tmp_path / "refused.data"
    atoms.write(data, format="lammps-data", masses=True)
    code, output = run_case(
        tmp_path,
        executable,
        model_path,
        data,
        tag="refused",
        dispersion=True,
        pair_style=pair_style,
        coefficients=coefficients,
        expect_failure=True,
    )
    assert code != 0, output[-4000:]
    assert "RESULT " not in output, output[-4000:]
    assert expected in output, output[-4000:]


@pytest.mark.parametrize(
    "base_style, rel",
    [
        ("pair_style symmetrix/mace/kk", 1e-6),
        ("pair_style symmetrix/mace/float32/kk", 1e-5),
    ],
    ids=["float64", "float32"],
)
@pytest.mark.parametrize("ranks", [2, 4], ids=["two-ranks", "four-ranks"])
@pytest.mark.parametrize(
    "builder", [_sparse_gas, lambda: _grid_gas(3, 7.0)], ids=["eight", "twenty-seven"]
)
def test_dispersion_matches_native_evaluator_on_distributed_ranks(
    tmp_path, executable, model_path, native, builder, ranks, base_style, rel
):
    mpiexec = os.environ.get("MPIEXEC_EXECUTABLE") or shutil.which("mpiexec")
    if not mpiexec:
        pytest.skip("mpiexec is unavailable.")

    atoms = builder()
    expected = native_reference(native, atoms)
    data = tmp_path / "ranks2.data"
    atoms.write(data, format="lammps-data", masses=True)
    energies = {}
    for dispersion in (False, True):
        input_path = tmp_path / f"ranks{ranks}-{dispersion}.in"
        input_path.write_text(
            "\n".join(
                [
                    _setup(
                        data, model_path, dispersion=dispersion, base_style=base_style
                    ),
                    "run 0",
                    'print "RESULT pe=$(pe:%.17g)"',
                    "",
                ]
            )
        )
        log_path = input_path.with_suffix(".log")
        completed = subprocess.run(
            [
                mpiexec,
                "-n",
                str(ranks),
                executable,
                "-screen",
                "none",
                "-log",
                str(log_path),
                "-k",
                "on",
                "t",
                "1",
                "-in",
                str(input_path),
            ],
            capture_output=True,
            text=True,
            timeout=600,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_PROC_BIND": "false",
            },
        )
        output = log_path.read_text() if log_path.is_file() else ""
        output += completed.stdout + completed.stderr
        assert completed.returncode == 0, output[-4000:]
        marker = [line for line in output.splitlines() if line.startswith("RESULT ")]
        assert marker, output[-4000:]
        energies[dispersion] = float(marker[-1].split("pe=")[1])

    correction_energy = energies[True] - energies[False]
    assert correction_energy == pytest.approx(expected["energy"], rel=rel)


def _energies(executable: str, input_path: Path) -> tuple[list[float], int]:
    code, output = _execute(executable, input_path)
    assert code == 0, output[-4000:]
    values = [
        float(line.split("pe=")[1].split()[0])
        for line in output.splitlines()
        if line.startswith("RESULT ")
    ]
    assert values, output[-4000:]
    builds = re.search(r"Neighbor list builds = (\d+)", output)
    assert builds, output[-4000:]
    return values, int(builds.group(1))


@pytest.mark.parametrize(
    "ranks", [1, 2, 4], ids=["one-rank", "two-ranks", "four-ranks"]
)
def test_dispersion_reused_graph_matches_a_rebuild(
    tmp_path, executable, model_path, ranks
):
    # Between reneighbour rebuilds only the coordinates are refreshed. An
    # evaluation that reuses the topology must therefore land on the same
    # energy a rebuilt graph gives at those same coordinates; a stale refresh
    # would report the earlier positions.
    atoms = _grid_gas(3, 7.0)
    data = tmp_path / "moving.data"
    atoms.write(data, format="lammps-data", masses=True)
    moving = tmp_path / "moving.in"
    moving.write_text(
        "\n".join(
            [
                _setup(data, model_path, dispersion=True),
                "velocity all set 0.0 0.05 0.0 units box",
                "fix integrate all nve",
                "run 2",
                "unfix integrate",
                'print "RESULT pe=$(pe:%.17g)"',
                # `run 0` re-enters setup, so this evaluation rebuilds the graph
                # at exactly the coordinates the previous step used.
                "run 0",
                'print "RESULT pe=$(pe:%.17g)"',
                "",
            ]
        )
    )
    executed = [executable]
    if ranks > 1:
        executed = ["mpiexec", "-n", str(ranks)] + executed
    log_path = moving.with_suffix(".log")
    completed = subprocess.run(
        [
            *executed,
            "-screen",
            "none",
            "-log",
            str(log_path),
            "-k",
            "on",
            "t",
            "1",
            "-in",
            str(moving),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_PROC_BIND": "false",
        },
    )
    output = (log_path.read_text() if log_path.is_file() else "") + completed.stdout
    assert completed.returncode == 0, output[-4000:]
    values = [
        float(line.split("pe=")[1].split()[0])
        for line in output.splitlines()
        if line.startswith("RESULT ")
    ]
    assert len(values) == 2, output[-4000:]
    assert values[0] != 0.0
    assert values[0] == pytest.approx(values[1], rel=1e-12), values


def test_dispersion_reissued_style_rebuilds_the_evaluator(
    tmp_path, executable, model_path
):
    # A re-issued same-style pair_style line rewrites the parameters on the
    # surviving instance, so the correction has to follow the new damping form
    # rather than the one the evaluator was first built with.
    atoms = _sparse_gas(seed=23)
    data = tmp_path / "reissued.data"
    atoms.write(data, format="lammps-data", masses=True)

    def run(tag: str, styles: list[str]) -> float:
        lines = [_setup(data, model_path, dispersion=False)]
        lines[5:6] = styles
        lines += ["pair_coeff * * " + str(model_path) + " H O", "run 0"]
        lines.append('print "RESULT pe=$(pe:%.17g)"')
        input_path = tmp_path / f"{tag}.in"
        input_path.write_text("\n".join(lines) + "\n")
        values, _ = _energies(executable, input_path)
        return values[-1]

    dispersion = f" dispersion d3 {_FUNCTIONAL}"
    reuse = run(
        "reissued",
        [
            f"pair_style symmetrix/mace/kk{dispersion} {_DAMPING}"
            f" {_PAIR_CUTOFF} {_COORDINATION_CUTOFF}",
            f"pair_style symmetrix/mace/kk{dispersion} zero"
            f" {_PAIR_CUTOFF} {_COORDINATION_CUTOFF}",
        ],
    )
    zero_only = run(
        "zero",
        [
            f"pair_style symmetrix/mace/kk{dispersion} zero"
            f" {_PAIR_CUTOFF} {_COORDINATION_CUTOFF}",
        ],
    )
    bj_only = run(
        "bj",
        [
            f"pair_style symmetrix/mace/kk{dispersion} {_DAMPING}"
            f" {_PAIR_CUTOFF} {_COORDINATION_CUTOFF}",
        ],
    )
    assert zero_only != pytest.approx(bj_only, rel=1e-6), (zero_only, bj_only)
    assert reuse == pytest.approx(zero_only, rel=1e-12), (reuse, zero_only)


@pytest.mark.parametrize(
    "boundary", ["p p p", "p p f"], ids=["fully-periodic", "partly-periodic"]
)
@pytest.mark.parametrize("ranks", [2, 4], ids=["two-ranks", "four-ranks"])
def test_dispersion_distributed_correction_matches_one_rank(
    tmp_path, executable, model_path, boundary, ranks
):
    # Only a single fully periodic rank can use the native periodic graph; every
    # other configuration draws its edges from the pair's own list, whose ghost
    # rows are load-bearing rather than spare. An owned-ghost pair is weighted by
    # the ghost's own coordination number, so a ghost left with an empty row is
    # evaluated as if it were uncoordinated, which corrupts the correction
    # silently instead of dropping it. A 2.5 A grid saturates every shell; the
    # sparse gases elsewhere in this file cannot see the defect because nearly
    # all of their coordination numbers are zero.
    atoms = _grid_gas(3, 2.5)
    # A cubic grid cancels almost all of its own force, so the force comparison
    # needs the symmetry broken before it can discriminate.
    atoms.rattle(0.35, seed=11)
    if boundary.endswith("f"):
        # A fixed axis rejects atoms lying on its planes, so lift the slab clear.
        atoms.cell[2, 2] = 10.5
        atoms.positions[:, 2] += 1.0
        atoms.pbc = (True, True, False)
    mpiexec = os.environ.get("MPIEXEC_EXECUTABLE") or shutil.which("mpiexec")
    if not mpiexec:
        pytest.skip("mpiexec is unavailable.")

    def measured(tag: str, processes: int) -> dict:
        return correction(
            tmp_path,
            executable,
            model_path,
            atoms,
            tag=f"shell-{tag}",
            boundary=boundary,
            processes=processes,
            mpiexec=mpiexec,
        )

    single = measured("one", 1)
    distributed = measured(str(ranks), ranks)
    force_scale = float(np.max(np.abs(single["forces"])))
    stress_scale = float(np.max(np.abs(single["pressures"])))
    assert abs(single["energy"]) > 0.5, "a saturated shell must give a large energy"
    assert force_scale > 1e-2, "the correction must carry a resolvable force"
    assert stress_scale > 1e2, "the correction must carry a resolvable virial"
    assert distributed["energy"] == pytest.approx(single["energy"], rel=1e-12), (
        single["energy"],
        distributed["energy"],
    )
    # Measured spread on this build is 1e-16 for the energy, 5e-14 for forces and
    # 6e-15 for the virial; the empty-ghost defect moved forces by 9e-4 to 2.5e-2.
    assert (
        np.max(np.abs(distributed["forces"] - single["forces"])) < 1e-11 * force_scale
    )
    assert (
        np.max(np.abs(distributed["pressures"] - single["pressures"]))
        < 1e-11 * stress_scale
    )


def test_dispersion_energy_is_stable_across_repeated_evaluations(
    tmp_path, executable, model_path
):
    # The correction's own forces would move the atoms over the run, so the
    # geometry is held fixed with `setforce`; every evaluation then sees the
    # same coordinates. A correction that is applied twice, or that rebuilds
    # state on the reuse path instead of recomputing it, would drift here.
    atoms = _grid_gas(3, 7.0)
    data = tmp_path / "static.data"
    atoms.write(data, format="lammps-data", masses=True)
    input_path = tmp_path / "static.in"
    input_path.write_text(
        "\n".join(
            [
                _setup(data, model_path, dispersion=True),
                "fix hold all setforce 0.0 0.0 0.0",
                "fix integrate all nve",
                "run 4",
                "",
            ]
        )
    )
    code, output = _execute(executable, input_path)
    assert code == 0, output[-4000:]
    # thermo_style is `step pe pxx pyy pzz pxy pxz pyz`.
    energies = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) != 8 or not fields[0].isdigit():
            continue
        try:
            energies.append(float(fields[1]))
        except ValueError:
            continue
    assert len(energies) == 5, output[-4000:]
    assert energies[0] != 0.0, "the correction must contribute to the energy"
    # Setup evaluates once and the run then reuses the graph; the four reused
    # evaluations must reproduce it rather than accumulate.
    assert energies[1:] == [energies[0]] * 4, energies
    # Zero builds means the perpetual list from setup served every step, so
    # the reused evaluations are the ones being compared.
    assert "Neighbor list builds = 0" in output, output[-4000:]
    assert "Nghost:             0 " not in output, output[-4000:]
