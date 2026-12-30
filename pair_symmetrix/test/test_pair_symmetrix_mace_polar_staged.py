"""Real LAMMPS staged execution tests for MACE Polar pair styles.

Covers ``pair_style symmetrix/mace/polar/kk`` (FP64) and
``pair_style symmetrix/mace/polar/float32/kk`` (FP32) with
``execution_stage_pipeline staged`` mounting the MH-1 backbone stage
set (``polar-mh1-backbone-bundle``):

* Periodic and non-periodic staged vs whole-module parity across repeated
  re-neighbored MD steps (energy, forces, and global virial/stress).
* Parity against ASE ``Symmetrix(..., execution_pipeline="staged")`` on the
  same structure, model, precision, and graph inputs.
* Warm user-cache reuse, ``stage_prepare_request``, and source-free
  ``stage_package_root`` resolution under ``stage_compile_on_miss package-only``.
* Explicit named fail-closed refusals for implicit multi-rank MPI,
  cache-only misses, invalid keywords, illegal option combinations, and
  re-issued ``pair_style`` changes without ``pair_coeff``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from polar_jit_artifacts import skip_or_fail

#: Pressure in bar per eV/A^3 in LAMMPS metal units (``force->nktv2p``).
NKTV2P = 1.6021765e6

#: Two water molecules inside a 9 A periodic box with intermolecular distances
#: spanning both inside-cutoff and skin-shell candidates.
PERIODIC_WATER_SPECIES = ("O", "H", "H", "O", "H", "H")
PERIODIC_WATER_POSITIONS = [
    [1.50, 1.50, 1.50],
    [2.46, 1.50, 1.50],
    [1.26, 2.43, 1.50],
    [4.45, 3.85, 2.20],
    [5.35, 3.60, 2.45],
    [4.20, 4.75, 2.05],
]
PERIODIC_BOX = (9.0, 9.0, 9.0)

#: Single distorted water molecule for non-periodic (isolated) tests.
ISOLATED_WATER_SPECIES = ("O", "H", "H")
ISOLATED_WATER_POSITIONS = [
    [4.00, 4.00, 4.00],
    [4.96, 4.08, 4.02],
    [3.74, 4.92, 4.15],
]
ISOLATED_BOX = (12.0, 12.0, 12.0)

_ASE_STAGED_DRIVER = r"""
import json
import sys

model, dtype, species_json, positions_json, box_json, pbc_flag, field_json, charge, spin = sys.argv[1:10]
from ase import Atoms
from symmetrix.calculator import Symmetrix

solver = sys.argv[10]
pbc = bool(int(pbc_flag))
box = json.loads(box_json)
atoms = Atoms(
    "".join(json.loads(species_json)),
    positions=json.loads(positions_json),
    cell=box,
    pbc=pbc,
)
calc = Symmetrix(
    model,
    dtype=dtype,
    streamed_edges="direct",
    execution_pipeline="staged",
    polar_electrostatics=solver,
    polar_pme_mesh=(56, 60, 64),
    polar_pme_order=5,
    total_charge=float(charge),
    total_spin=float(spin),
    electric_field=json.loads(field_json),
)
atoms.calc = calc
properties = ["energy", "forces", "stress", "dipole"]
calc.calculate(atoms, properties=properties)
diagnostics = calc.polar_electrostatics_diagnostics
assert calc._polar_pipeline_active is True
assert calc.evaluator.mh1_pipeline_bundle_ready is True
assert calc.evaluator.mh1_pipeline_walk == "native"
assert diagnostics["backbone_fallback_count"] == 0
assert diagnostics["resolved_solver"] == ("direct_reciprocal" if solver == "auto" else solver)
payload = {
    "energy": float(calc.results["energy"]),
    "forces": calc.results["forces"].tolist(),
    "stress": calc.results["stress"].tolist(),
    "dipole": calc.results["dipole"].tolist(),
}
if solver == "pme":
    calc.polar_electrostatics = "direct_reciprocal"
    calc.calculate(atoms, properties=properties)
    assert calc.polar_electrostatics_diagnostics["resolved_solver"] == "direct_reciprocal"
    payload["direct"] = {
        "energy": float(calc.results["energy"]),
        **{key: calc.results[key].tolist() for key in ("forces", "stress", "dipole")},
    }
print("ASE_POLAR_STAGED_RESULT " + json.dumps(payload))
"""


def _lmp_executable() -> str | None:
    for variable in (
        "SYMMETRIX_LAMMPS_POLAR_EXECUTABLE",
        "SYMMETRIX_LAMMPS_EXECUTABLE",
        "SYMMETRIX_LAMMPS_BINARY",
    ):
        value = os.environ.get(variable)
        if value and Path(value).is_file():
            return value
    return None


def _is_hip_backend() -> bool:
    return os.environ.get("SYMMETRIX_BACKEND", "").startswith(("hip", "rocm", "dtk"))


def _is_device_backend() -> bool:
    return os.environ.get("SYMMETRIX_BACKEND", "").startswith(
        ("cuda", "hip", "rocm", "dtk")
    )


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _require_polar_lammps_fixture() -> tuple[str, str]:
    executable = _lmp_executable()
    model = os.environ.get("SYMMETRIX_LAMMPS_POLAR_MODEL")
    missing = [
        name
        for name, value in (
            ("SYMMETRIX_LAMMPS_EXECUTABLE", executable),
            ("SYMMETRIX_LAMMPS_POLAR_MODEL", model),
        )
        if not value
    ]
    if missing:
        skip_or_fail("Missing Polar LAMMPS staged test fixture: " + ", ".join(missing))
    assert executable is not None and model is not None
    return executable, model


@pytest.fixture(scope="module")
def polar_staged_cache(tmp_path_factory):
    """Module-scoped private JIT cache so cold stages compile once per precision."""

    return _private_dir(tmp_path_factory.mktemp("polar-staged-jit"))


def _quote_lammps(token: str) -> str:
    if not token or any(ch.isspace() or ch in "\"'" for ch in token):
        escaped = token.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return token


def _build_deck(
    *,
    model: str,
    dtype: str,
    species: tuple[str, ...],
    positions: list[list[float]],
    box: tuple[float, float, float],
    periodic: bool,
    style_options: list[str],
    steps: int = 0,
    timestep: float = 0.0005,
    neigh_every: int = 1,
    neigh_check: str = "yes",
    extra_commands: str = "",
    solver: str | None = None,
) -> str:
    elements = list(dict.fromkeys(species))
    style = (
        "symmetrix/mace/polar/kk"
        if dtype == "float64"
        else "symmetrix/mace/polar/float32/kk"
    )
    atoms_lines = "\n".join(
        f"create_atoms {elements.index(element) + 1} single {x} {y} {z} units box"
        for element, (x, y, z) in zip(species, positions)
    )
    mass_map = {"H": 1.008, "O": 15.999, "Si": 28.085, "C": 12.011}
    mass_lines = "\n".join(
        f"mass {index} {mass_map.get(element, 10.0)}"
        for index, element in enumerate(elements, start=1)
    )
    forces_expr = " ".join(
        f"$(f{axis}[{atom}]:%.17g)"
        for atom in range(1, len(species) + 1)
        for axis in "xyz"
    )
    pressure_expr = " ".join(f"$(c_pv[{index}]:%.17g)" for index in range(1, 7))
    options_text = " ".join(_quote_lammps(tok) for tok in style_options)
    coeff_text = " ".join(_quote_lammps(tok) for tok in ("*", "*", model, *elements))
    boundary = "p p p" if periodic else "f f f"
    electrostatics = solver or ("direct_reciprocal" if periodic else "realspace")
    integrator = "fix 1 all nve/kk\n" if steps > 0 else ""
    step_block = ""
    if steps > 0:
        step_block = (
            f"run {steps}\n"
            'print "POLAR_STAGED_FINAL_ENERGY $(pe:%.17g)"\n'
            f'print "POLAR_STAGED_FINAL_FORCES {forces_expr}"\n'
            f'print "POLAR_STAGED_FINAL_PRESSURE {pressure_expr}"\n'
        )
    return f"""
units metal
atom_style atomic/kk
atom_modify map yes
boundary {boundary}
region box block 0 {box[0]} 0 {box[1]} 0 {box[2]} units box
create_box {len(elements)} box
{atoms_lines}
{mass_lines}
neighbor 0.5 bin
neigh_modify every {neigh_every} delay 0 check {neigh_check}
pair_style {style} polar_electrostatics {electrostatics} {options_text}
pair_coeff {coeff_text}
run_style verlet/kk
timestep {timestep}
{integrator}compute pv all pressure NULL virial
thermo 1
thermo_style custom step pe c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
run 0
print "POLAR_STAGED_INIT_ENERGY $(pe:%.17g)"
print "POLAR_STAGED_INIT_FORCES {forces_expr}"
print "POLAR_STAGED_INIT_PRESSURE {pressure_expr}"
{step_block}
{extra_commands}
"""


def _run_lmp(
    executable: str,
    deck_text: str,
    work_dir: Path,
    *,
    cache: Path,
    device: bool,
    extra_env: dict[str, str] | None = None,
    launcher: list[str] | None = None,
    gpus: int = 1,
) -> tuple[int, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    deck = work_dir / "in.polar"
    deck.write_text(deck_text)
    env = dict(os.environ)
    for var in (
        "SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS",
        "SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS",
        "SYMMETRIX_STAGE_PACKAGE_ROOTS",
    ):
        env.pop(var, None)
    env["SYMMETRIX_JIT_CACHE"] = str(_private_dir(cache))
    if extra_env:
        env.update(extra_env)
    cmd = [
        *(launcher or []),
        executable,
        "-k",
        "on",
        *(("g", str(gpus)) if device else ("t", "1")),
        # Device full-list defaults prohibit Newton forces. The pair still
        # requests its own full receiver list under the half-list package.
        *(
            ("-pk", "kokkos", "neigh", "half", "newton", "on")
            if device and launcher
            else ()
        ),
        "-log",
        "none",
        "-in",
        str(deck),
    ]
    completed = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=False,
        timeout=600,
        env=env,
        cwd=work_dir,
    )
    return completed.returncode, completed.stdout + completed.stderr


def _parse_snapshot(output: str, prefix: str) -> tuple[float, np.ndarray, np.ndarray]:
    values: dict[str, list[float]] = {}
    for line in output.splitlines():
        if line.startswith(prefix):
            parts = line.split()
            values[parts[0]] = [float(item) for item in parts[1:]]
    energy = values[f"{prefix}ENERGY"][0]
    forces = np.asarray(values[f"{prefix}FORCES"], dtype=np.float64).reshape(-1, 3)
    xx, yy, zz, xy, xz, yz = values[f"{prefix}PRESSURE"]
    stress = -np.asarray([xx, yy, zz, yz, xz, xy], dtype=np.float64) / NKTV2P
    return energy, forces, stress


def _assert_parity(
    actual: tuple[float, np.ndarray, np.ndarray],
    expected: tuple[float, np.ndarray, np.ndarray],
    *,
    dtype: str,
    periodic: bool,
    label: str,
    md_step: bool = False,
) -> None:
    e_act, f_act, s_act = actual
    e_exp, f_exp, s_exp = expected
    if dtype == "float64":
        e_tol = 1.0e-8
        f_tol = 1.0e-7
        s_tol = 1.0e-7
    else:
        e_tol = 1024.0 * float(np.finfo(np.float32).eps) * (4.0 if md_step else 1.0)
        f_tol = 32768.0 * float(np.finfo(np.float32).eps) * (2.0 if md_step else 1.0)
        s_tol = 5.0e-4 * (4.0 if md_step else 1.0)
    np.testing.assert_allclose(
        e_act,
        e_exp,
        rtol=0.0,
        atol=e_tol * max(1.0, abs(e_exp)),
        err_msg=f"{label} energy ({dtype})",
    )
    np.testing.assert_allclose(
        f_act,
        f_exp,
        rtol=0.0,
        atol=f_tol * max(1.0, float(np.abs(f_exp).max())),
        err_msg=f"{label} forces ({dtype})",
    )
    if periodic:
        np.testing.assert_allclose(
            s_act,
            s_exp,
            rtol=0.0,
            atol=s_tol * max(1.0, float(np.abs(s_exp).max())),
            err_msg=f"{label} stress ({dtype})",
        )
    else:
        np.testing.assert_array_equal(s_act, np.zeros(6, dtype=np.float64))
        np.testing.assert_array_equal(s_exp, np.zeros(6, dtype=np.float64))


@pytest.mark.parametrize("dtype", ("float32", "float64"), ids=("fp32", "fp64"))
@pytest.mark.parametrize("periodic", (True, False), ids=("periodic", "isolated"))
def test_polar_lammps_staged_matches_whole_module_over_md(
    tmp_path, polar_staged_cache, dtype, periodic
):
    """Staged Polar matches whole-module over repeated re-neighbored MD steps."""

    executable, model = _require_polar_lammps_fixture()
    device = _is_device_backend()
    species = PERIODIC_WATER_SPECIES if periodic else ISOLATED_WATER_SPECIES
    positions = PERIODIC_WATER_POSITIONS if periodic else ISOLATED_WATER_POSITIONS
    box = PERIODIC_BOX if periodic else ISOLATED_BOX
    # neigh_every=2 with check=no exercises both topology reuse (step 1) and
    # forced neighbor-list rebuild (step 2, 4) across 4 NVE steps.
    deck_whole = _build_deck(
        model=model,
        dtype=dtype,
        species=species,
        positions=positions,
        box=box,
        periodic=periodic,
        style_options=[],
        steps=4,
        neigh_every=2,
        neigh_check="no",
    )
    deck_staged = _build_deck(
        model=model,
        dtype=dtype,
        species=species,
        positions=positions,
        box=box,
        periodic=periodic,
        style_options=["execution_stage_pipeline", "staged"],
        steps=4,
        neigh_every=2,
        neigh_check="no",
    )

    rc_whole, out_whole = _run_lmp(
        executable,
        deck_whole,
        tmp_path / "whole",
        cache=polar_staged_cache,
        device=device,
    )
    assert rc_whole == 0, out_whole[-2000:]
    assert "Activated MACE Polar staged MH1 backbone" not in out_whole

    rc_staged, out_staged = _run_lmp(
        executable,
        deck_staged,
        tmp_path / "staged",
        cache=polar_staged_cache,
        device=device,
    )
    assert rc_staged == 0, out_staged[-2000:]
    assert "Activated MACE Polar staged MH1 backbone" in out_staged, out_staged[-2000:]
    assert "backbone fallbacks 0" in out_staged, out_staged[-2000:]
    assert "MACE Polar staged walk executed" in out_staged, out_staged[-2000:]

    if device and dtype == "float32" and periodic:
        # On CUDA FP32 with Polar-M, periodic neighbor graphs must prepare the
        # factored MH-1 L0 tables rather than falling back to legacy L0; HIP
        # intentionally uses legacy L0.
        match = re.search(
            r"l0_route=(\w+), factored_r0_launches=(\d+), "
            r"factored_r0_reverse_launches=(\d+)",
            out_staged,
        )
        assert match is not None, out_staged[-2000:]
        if _is_hip_backend():
            assert match.group(1) == "legacy", out_staged[-2000:]
        else:
            assert match.group(1) == "factored", out_staged[-2000:]
            assert int(match.group(2)) > 0, out_staged[-2000:]
            assert int(match.group(3)) > 0, out_staged[-2000:]

    init_whole = _parse_snapshot(out_whole, "POLAR_STAGED_INIT_")
    init_staged = _parse_snapshot(out_staged, "POLAR_STAGED_INIT_")
    _assert_parity(
        init_staged,
        init_whole,
        dtype=dtype,
        periodic=periodic,
        label="step 0",
        md_step=False,
    )
    assert float(np.abs(init_staged[1]).max()) > 1.0e-3

    final_whole = _parse_snapshot(out_whole, "POLAR_STAGED_FINAL_")
    final_staged = _parse_snapshot(out_staged, "POLAR_STAGED_FINAL_")
    _assert_parity(
        final_staged,
        final_whole,
        dtype=dtype,
        periodic=periodic,
        label="step 4",
        md_step=True,
    )


@pytest.mark.parametrize("dtype", ("float32", "float64"), ids=("fp32", "fp64"))
@pytest.mark.parametrize(
    "solver,tiled",
    [("direct_reciprocal", False), ("auto", False), ("pme", False), ("pme", True)],
)
def test_polar_lammps_staged_matches_ase_staged(
    tmp_path, polar_staged_cache, dtype, solver, tiled
):
    """LAMMPS staged Polar agrees with ASE Symmetrix(..., execution_pipeline='staged')."""

    executable, model = _require_polar_lammps_fixture()
    device = _is_device_backend()
    if solver == "pme" and os.getenv("SYMMETRIX_LAMMPS_POLAR_PME") != "1":
        skip_or_fail("set SYMMETRIX_LAMMPS_POLAR_PME=1 for a particle-mesh build")
    electric_field = [0.05, -0.02, 0.03]
    total_charge = 0.0
    total_spin = 1.0

    env = os.environ.copy()
    env["SYMMETRIX_JIT_CACHE"] = str(polar_staged_cache)
    ase_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _ASE_STAGED_DRIVER,
            model,
            dtype,
            json.dumps(list(PERIODIC_WATER_SPECIES)),
            json.dumps(PERIODIC_WATER_POSITIONS),
            json.dumps(list(PERIODIC_BOX)),
            "1",
            json.dumps(electric_field),
            str(total_charge),
            str(total_spin),
            solver,
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=600,
        env=env,
    )
    assert ase_proc.returncode == 0, ase_proc.stdout + ase_proc.stderr
    marker = next(
        line
        for line in ase_proc.stdout.splitlines()
        if line.startswith("ASE_POLAR_STAGED_RESULT ")
    )
    ase_ref = json.loads(marker.removeprefix("ASE_POLAR_STAGED_RESULT "))

    deck = _build_deck(
        model=model,
        dtype=dtype,
        species=PERIODIC_WATER_SPECIES,
        positions=PERIODIC_WATER_POSITIONS,
        box=PERIODIC_BOX,
        periodic=True,
        solver=solver,
        style_options=[
            "polar_dipole",
            "yes",
            *(["use_tiled_execution", "yes", "polar_tile_rows", "2"] if tiled else []),
            *(
                ["polar_pme_mesh", "56", "60", "64", "polar_pme_order", "5"]
                if solver == "pme"
                else []
            ),
            "total_charge",
            str(total_charge),
            "total_spin",
            str(total_spin),
            "electric_field",
            *(str(v) for v in electric_field),
            "execution_stage_pipeline",
            "staged",
            "stage_compile_on_miss",
            "yes",
        ],
        steps=0,
    )
    rc, output = _run_lmp(
        executable, deck, tmp_path / "lmp-ase", cache=polar_staged_cache, device=device
    )
    assert rc == 0, output[-2000:]
    assert "Activated MACE Polar staged MH1 backbone" in output
    assert "backbone fallbacks 0" in output
    if tiled:
        assert "l0_route=legacy" in output

    if solver == "pme":
        assert "MACE Polar solver pme (explicit_pme) mesh 56 60 64 order 5" in output
    else:
        assert "MACE Polar solver direct_reciprocal" in output
    dipole = next(
        line for line in output.splitlines() if line.startswith("MACE Polar dipole ")
    )
    lmp_energy, lmp_forces, lmp_stress = _parse_snapshot(output, "POLAR_STAGED_INIT_")
    tol = 1.0e-10 if dtype == "float64" else 1.0e-4
    for actual, expected, name in (
        (np.array(dipole.split()[3:], dtype=float), ase_ref["dipole"], "dipole"),
        (lmp_energy, ase_ref["energy"], "energy"),
        (lmp_forces, np.asarray(ase_ref["forces"]), "forces"),
        (lmp_stress, np.asarray(ase_ref["stress"]), "stress"),
    ):
        expected_arr = np.asarray(expected, dtype=np.float64)
        np.testing.assert_allclose(
            actual,
            expected_arr,
            rtol=0.0,
            atol=tol * max(1.0, float(np.abs(expected_arr).max())),
            err_msg=f"ASE vs LAMMPS staged {name} ({dtype})",
        )
        if solver == "pme":
            # The direct sum has a finite reciprocal cutoff. Refining this
            # water mesh through 96^3 leaves a 4.36e-5 eV/Å force difference.
            # Keep these absolute solver budgets separate from rank parity.
            mesh_tol = {
                "energy": 2e-4,
                "forces": 5e-5,
                "stress": 2e-6,
                "dipole": 1e-5,
            }[name]
            np.testing.assert_allclose(
                actual,
                ase_ref["direct"][name],
                rtol=0.0,
                atol=mesh_tol if dtype == "float64" else 3e-3,
                err_msg=f"LAMMPS PME vs direct reciprocal {name} ({dtype})",
            )


def test_polar_lammps_staged_warm_cache_prepare_request_and_package_root(
    tmp_path, polar_staged_cache
):
    """Warm cache reuse, stage_prepare_request, and source-free stage_package_root work."""

    executable, model = _require_polar_lammps_fixture()
    device = _is_device_backend()

    # 1. Ensure FP32 stages are warm in polar_staged_cache.
    warm_deck = _build_deck(
        model=model,
        dtype="float32",
        species=ISOLATED_WATER_SPECIES,
        positions=ISOLATED_WATER_POSITIONS,
        box=ISOLATED_BOX,
        periodic=False,
        style_options=["execution_stage_pipeline", "staged"],
    )
    rc, out = _run_lmp(
        executable,
        warm_deck,
        tmp_path / "warm",
        cache=polar_staged_cache,
        device=device,
    )
    assert rc == 0, out[-2000:]
    ref = _parse_snapshot(out, "POLAR_STAGED_INIT_")

    # 2. Reuse warm cache with stage_compile_on_miss no + valid stage_prepare_request.
    policy_path = tmp_path / "stage_policy.json"
    policy_path.write_text(json.dumps({"precision": "float32", "stage_jobs": 2}))
    reuse_deck = _build_deck(
        model=model,
        dtype="float32",
        species=ISOLATED_WATER_SPECIES,
        positions=ISOLATED_WATER_POSITIONS,
        box=ISOLATED_BOX,
        periodic=False,
        style_options=[
            "execution_stage_pipeline",
            "staged",
            "stage_compile_on_miss",
            "no",
            "stage_prepare_request",
            str(policy_path),
        ],
    )
    rc, out = _run_lmp(
        executable,
        reuse_deck,
        tmp_path / "reuse",
        cache=polar_staged_cache,
        device=device,
    )
    assert rc == 0, out[-2000:]
    assert "0 compiled, 17 user-cache" in out, out[-2000:]
    np.testing.assert_allclose(_parse_snapshot(out, "POLAR_STAGED_INIT_")[0], ref[0])

    # 3. Export a source-free package root from the warmed cache entries and
    # consume it with an empty cache under stage_compile_on_miss package-only.
    package_root = _private_dir(tmp_path / "stage-pkg")
    targets_root = polar_staged_cache / "targets"
    copied_entries = 0
    for manifest_path in sorted(targets_root.glob("*/artifacts/*/manifest.json")):
        entry_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        artifact_record = manifest.get("artifact")
        if not isinstance(artifact_record, dict) or "name" not in artifact_record:
            continue
        artifact_file = entry_dir / artifact_record["name"]
        if not artifact_file.is_file():
            continue
        dest = _private_dir(package_root / entry_dir.name)
        shutil.copy2(manifest_path, dest / "manifest.json")
        shutil.copy2(artifact_file, dest / artifact_file.name)
        copied_entries += 1
    assert copied_entries >= 17

    empty_cache = _private_dir(tmp_path / "empty-cache")
    pkg_deck = _build_deck(
        model=model,
        dtype="float32",
        species=ISOLATED_WATER_SPECIES,
        positions=ISOLATED_WATER_POSITIONS,
        box=ISOLATED_BOX,
        periodic=False,
        style_options=[
            "execution_stage_pipeline",
            "staged",
            "stage_package_root",
            str(package_root),
            "stage_compile_on_miss",
            "package-only",
        ],
    )
    rc, out = _run_lmp(
        executable, pkg_deck, tmp_path / "pkg", cache=empty_cache, device=device
    )
    assert rc == 0, out[-2000:]
    assert "0 compiled, 0 user-cache, 17 package" in out, out[-2000:]
    assert "17 source-free package entries" in out, out[-2000:]
    np.testing.assert_allclose(_parse_snapshot(out, "POLAR_STAGED_INIT_")[0], ref[0])


def test_polar_lammps_staged_named_refusals(tmp_path):
    """Verify fail-closed named refusals for unsupported options, misses, and ranks."""

    executable, model = _require_polar_lammps_fixture()
    device = _is_device_backend()

    # 1. Cache-only miss on an empty cache (both `no` and `package-only`).
    for policy in ("no", "package-only"):
        empty_cache = _private_dir(tmp_path / f"miss-{policy}")
        deck = _build_deck(
            model=model,
            dtype="float32",
            species=ISOLATED_WATER_SPECIES,
            positions=ISOLATED_WATER_POSITIONS,
            box=ISOLATED_BOX,
            periodic=False,
            style_options=[
                "execution_stage_pipeline",
                "staged",
                "stage_compile_on_miss",
                policy,
            ],
        )
        rc, out = _run_lmp(
            executable,
            deck,
            tmp_path / f"run-miss-{policy}",
            cache=empty_cache,
            device=device,
        )
        assert rc != 0, out[-2000:]
        assert "never fall back to whole-module execution" in out, out[-2000:]
        assert list(empty_cache.rglob("*.so")) == []
        assert list(empty_cache.rglob("*.cubin")) == []

    # 2. Invalid keywords and illegal combinations.
    bad_cases = [
        (
            "tiles-without-staged",
            ["use_tiled_execution", "yes"],
            "use_tiled_execution yes requires execution_stage_pipeline staged",
        ),
        (
            "rows-without-tiles",
            ["polar_tile_rows", "2"],
            "polar_tile_rows requires use_tiled_execution yes",
        ),
        (
            "mesh-without-pme",
            ["polar_pme_mesh", "8", "8", "8"],
            "polar_pme_mesh requires",
        ),
        (
            "bad-order",
            ["polar_electrostatics", "pme", "polar_pme_order", "7"],
            "polar_pme_order must",
        ),
        (
            "short-axis",
            ["polar_electrostatics", "pme", "polar_pme_mesh", "8", "5", "8"],
            "each polar_pme_mesh extent",
        ),
        (
            "bad-pipeline",
            ["execution_stage_pipeline", "bogus"],
            "execution_stage_pipeline requires staged or whole-module",
        ),
        (
            "compile-without-staged",
            ["stage_compile_on_miss", "no"],
            "require execution_stage_pipeline staged",
        ),
        (
            "pkg-without-staged",
            ["stage_package_root", str(tmp_path)],
            "require execution_stage_pipeline staged",
        ),
        (
            "staged-plus-jit-artifact",
            [
                "execution_stage_pipeline",
                "staged",
                "jit_host_artifact",
                "/tmp/nonexistent.so",
            ],
            "cannot be combined with jit_host_artifact",
        ),
        (
            "unknown-option",
            ["execution_stage_pipeline", "staged", "mh1_walk", "native"],
            "Invalid pair_style symmetrix/mace/polar/kk setting: mh1_walk",
        ),
    ]
    scratch_cache = _private_dir(tmp_path / "refusal-cache")
    for name, options, expected_msg in bad_cases:
        deck = _build_deck(
            model=model,
            dtype="float32",
            species=ISOLATED_WATER_SPECIES,
            positions=ISOLATED_WATER_POSITIONS,
            box=ISOLATED_BOX,
            periodic=False,
            style_options=options,
        )
        rc, out = _run_lmp(
            executable, deck, tmp_path / name, cache=scratch_cache, device=device
        )
        assert rc != 0, out[-2000:]
        assert expected_msg in out, f"{name}: {out[-2000:]}"

    # 3. Precision-mismatched and forbidden-field stage_prepare_request.
    bad_prec = tmp_path / "wrong_precision.json"
    bad_prec.write_text(json.dumps({"precision": "float64"}))
    deck = _build_deck(
        model=model,
        dtype="float32",
        species=ISOLATED_WATER_SPECIES,
        positions=ISOLATED_WATER_POSITIONS,
        box=ISOLATED_BOX,
        periodic=False,
        style_options=[
            "execution_stage_pipeline",
            "staged",
            "stage_prepare_request",
            str(bad_prec),
        ],
    )
    rc, out = _run_lmp(
        executable, deck, tmp_path / "bad-prec", cache=scratch_cache, device=device
    )
    assert rc != 0, out[-2000:]
    assert "disagrees with this pair style's 'float32' evaluator" in out, out[-2000:]

    bad_manifest = tmp_path / "forbidden_manifest.json"
    bad_manifest.write_text(json.dumps({"manifest": "nope"}))
    deck = _build_deck(
        model=model,
        dtype="float32",
        species=ISOLATED_WATER_SPECIES,
        positions=ISOLATED_WATER_POSITIONS,
        box=ISOLATED_BOX,
        periodic=False,
        style_options=[
            "execution_stage_pipeline",
            "staged",
            "stage_prepare_request",
            str(bad_manifest),
        ],
    )
    rc, out = _run_lmp(
        executable, deck, tmp_path / "bad-manifest", cache=scratch_cache, device=device
    )
    assert rc != 0, out[-2000:]
    assert "unsupported field 'manifest'" in out, out[-2000:]

    # 4. Re-issuing pair_style changing whole-module -> staged without pair_coeff.
    reissue_deck = _build_deck(
        model=model,
        dtype="float32",
        species=ISOLATED_WATER_SPECIES,
        positions=ISOLATED_WATER_POSITIONS,
        box=ISOLATED_BOX,
        periodic=False,
        style_options=["execution_stage_pipeline", "whole-module"],
        extra_commands=(
            "pair_style symmetrix/mace/polar/float32/kk polar_electrostatics "
            "realspace execution_stage_pipeline staged\n"
            "run 0\n"
        ),
    )
    rc, out = _run_lmp(
        executable,
        reissue_deck,
        tmp_path / "reissue",
        cache=scratch_cache,
        device=device,
    )
    assert rc != 0, out[-2000:]
    assert "options changed after pair_coeff; issue pair_coeff again" in out, out[
        -2000:
    ]

    # 5. Multi-rank MPI refusal (when mpirun is available).
    mpirun = shutil.which("mpirun")
    if mpirun and not device:
        mpi_deck = _build_deck(
            model=model,
            dtype="float32",
            species=ISOLATED_WATER_SPECIES,
            positions=ISOLATED_WATER_POSITIONS,
            box=ISOLATED_BOX,
            periodic=False,
            style_options=["execution_stage_pipeline", "staged"],
        )
        rc, out = _run_lmp(
            executable,
            mpi_deck,
            tmp_path / "mpi-2rank",
            cache=scratch_cache,
            device=False,
            launcher=[mpirun, "--oversubscribe", "-np", "2"],
        )
        assert rc != 0, out[-2000:]
        assert "requires exactly one MPI rank" in out, out[-2000:]


@pytest.mark.parametrize("size,depth", [("S", 1), ("L", 3)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_polar_lammps_staged_variable_depth(tmp_path, size, depth, dtype):
    executable = _lmp_executable()
    key = f"SYMMETRIX_LAMMPS_POLAR_{size}_MODEL"
    model = os.environ.get(key)
    if not executable or not model or not Path(model).is_file():
        pytest.skip(f"Set SYMMETRIX_LAMMPS_EXECUTABLE and {key} to test Polar-{size}")
    snapshots = []
    for pipeline in ("whole-module", "staged"):
        deck = _build_deck(
            model=model,
            dtype=dtype,
            species=PERIODIC_WATER_SPECIES,
            positions=PERIODIC_WATER_POSITIONS,
            box=PERIODIC_BOX,
            periodic=True,
            style_options=["execution_stage_pipeline", pipeline, "polar_dipole", "yes"],
        )
        rc, out = _run_lmp(
            executable,
            deck,
            tmp_path / pipeline,
            cache=tmp_path / "cache",
            device=_is_device_backend(),
        )
        assert rc == 0, out[-3000:]
        if pipeline == "staged":
            assert f"{8 * depth + 1} stages" in out
            assert "backbone fallbacks 0" in out
        dipole = next(
            line for line in out.splitlines() if line.startswith("MACE Polar dipole ")
        )
        snapshots.append(
            (
                _parse_snapshot(out, "POLAR_STAGED_INIT_"),
                np.asarray(dipole.split()[3:], dtype=float),
            )
        )
    _assert_parity(
        snapshots[1][0], snapshots[0][0], dtype=dtype, periodic=True, label=size
    )
    # The dipole is a field derivative. Use the same FP64 cross-route
    # reassociation budget as the force derivative in _assert_parity.
    np.testing.assert_allclose(
        snapshots[1][1],
        snapshots[0][1],
        rtol=0,
        atol=1e-4 if dtype == "float32" else 1e-7,
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
@pytest.mark.parametrize("size", ["M", "S", "L"])
def test_polar_pme_mpi_ownership_migration(
    tmp_path, polar_staged_cache, dtype, pipeline, size
):
    """A crossing changes both rank sizes and the hidden-feature halo."""
    if size == "M":
        executable, model = _require_polar_lammps_fixture()
    else:
        executable = _lmp_executable()
        key = f"SYMMETRIX_LAMMPS_POLAR_{size}_MODEL"
        model = os.getenv(key)
        if not executable or not model or not Path(model).is_file():
            skip_or_fail(
                f"Set SYMMETRIX_LAMMPS_EXECUTABLE and {key} to test Polar-{size}"
            )
    _compare_pme_migration(
        tmp_path, polar_staged_cache, executable, model, dtype, pipeline, (2, 1, 1)
    )


@pytest.fixture(scope="module")
def compact_polar_mpi_model(tmp_path_factory):
    if not _lmp_executable() or os.getenv("SYMMETRIX_LAMMPS_POLAR_PME") != "1":
        skip_or_fail("requires a mesh-enabled Polar LAMMPS executable")
    tests = Path(__file__).resolve().parents[2] / "symmetrix" / "test"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(tests))
        from test_mace_polar_backbone import _build_polar_shaped_model

    torch = pytest.importorskip("torch")
    blocks = pytest.importorskip("mace.modules.blocks")
    from symmetrix.extract_mace_polar import extract_mace_polar_data

    model = _build_polar_shaped_model(
        num_interactions=2,
        hidden_irreps="4x0e+4x1o",
        readout_cls=blocks.NonLinearBiasReadoutBlock,
    )
    model.atomic_numbers[1] = 8
    # Limit the random model's force scale over the forced crossing.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(0.45)
    path = tmp_path_factory.mktemp("polar-mpi-model") / "compact-m.json"
    path.write_text(json.dumps(extract_mace_polar_data(model)))
    return str(path)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "grid",
    [(2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 1)],
    ids=["2x1x1", "1x2x1", "1x1x2", "2x2x1"],
)
def test_polar_pme_mpi_processor_grid_migration(
    tmp_path, polar_staged_cache, compact_polar_mpi_model, dtype, grid
):
    """The atom and spectral decompositions may split different axes."""
    _compare_pme_migration(
        tmp_path,
        polar_staged_cache,
        _lmp_executable(),
        compact_polar_mpi_model,
        dtype,
        "staged",
        grid,
        partial_halo=grid == (2, 1, 1),
    )


def _compare_pme_migration(
    tmp_path, cache, executable, model, dtype, pipeline, grid, *, partial_halo=False
):
    launcher = shutil.which("mpiexec")
    if not launcher or os.getenv("SYMMETRIX_LAMMPS_POLAR_PME") != "1":
        skip_or_fail("requires MPI and SYMMETRIX_LAMMPS_POLAR_PME=1")
    device = _is_device_backend()
    positions = np.roll(PERIODIC_WATER_POSITIONS, grid.index(2), axis=1)
    species = PERIODIC_WATER_SPECIES
    box = (36.0, 9.0, 9.0) if partial_halo else PERIODIC_BOX
    velocity = " ".join("20.0" if extent == 2 else "0" for extent in grid)
    for axis, extent in enumerate(grid):
        if extent == 2:
            positions[3:, axis] += box[axis] / 2 - 0.005 - positions[3, axis]
    if partial_halo:
        # Two interior molecules stay outside the opposite rank's halo.
        # Another interacts across the periodic seam while atom 4 migrates.
        water = positions[:3]
        positions = np.vstack(
            [positions, *(water + [dx, 0, 0] for dx in (7.5, 25.5, 33.0))]
        )
        species += 3 * PERIODIC_WATER_SPECIES[:3]
    if grid == (2, 2, 1):
        # The fourth rank must own atoms before oxygen 4 crosses both cuts.
        positions = np.vstack((positions, positions[:3] + [4.6, 4.6, 4.5]))
        species += PERIODIC_WATER_SPECIES[:3]

    def evaluate(processors):
        ranks = int(np.prod(processors))
        work = tmp_path / str(ranks)
        deck = _build_deck(
            model=model,
            dtype=dtype,
            species=species,
            positions=positions.tolist(),
            box=box,
            periodic=True,
            solver="pme",
            style_options=[
                *(["mpi_message_passing"] if ranks > 1 else []),
                "execution_stage_pipeline",
                pipeline,
                "polar_pme_mesh",
                "32",
                "36",
                "40",
                "polar_pme_order",
                "5",
                "total_spin",
                "1",
                "total_charge",
                "0.2",
                "electric_field",
                "0.01",
                "-0.02",
                "0.03",
                "polar_dipole",
                "yes",
            ],
            steps=4,
            neigh_every=2,
            neigh_check="no",
        )
        split = " ".join(map(str, processors))
        deck = deck.replace("region box", f"newton on\nprocessors {split}\nregion box")
        deck = deck.replace(
            "run 0",
            f"""group crossing id 4
velocity crossing set {velocity} units box
dump frames all custom 1 frame-*.dump id proc fx fy fz
dump_modify frames sort id format float %.17g
thermo_modify format float %.17g
run 0""",
        )
        code, log = _run_lmp(
            executable,
            deck,
            work,
            cache=cache,
            device=device,
            launcher=[launcher, "-n", str(ranks)],
            gpus=int(os.getenv("SYMMETRIX_LAMMPS_KOKKOS_GPUS", "1"))
            if ranks > 1
            else 1,
        )
        assert code == 0, log[-4000:]
        assert "solver pme (explicit_pme) mesh 32 36 40 order 5" in log
        assert ("MACE Polar staged walk executed" in log) == (pipeline == "staged")
        forces = np.stack(
            [np.loadtxt(work / f"frame-{step}.dump", skiprows=9) for step in range(5)]
        )
        if ranks > 1:
            transport = re.search(r"MACE Polar PME transport (\S+) \(", log)
            assert transport, log[-4000:]
            selected = transport.group(1)
            assert selected in {"nccl", "gpu-aware-mpi", "host-staged-mpi"}
            request = os.getenv("SYMMETRIX_MPI_TRANSPORT", "auto")
            if request != "auto":
                assert selected == request
            if not device:
                assert selected == "host-staged-mpi"
            assert " by ".join(map(str, processors)) + " MPI processor grid" in log
            for frame in forces:
                assert set(frame[:, 1]) == set(range(ranks))
            assert forces[0, 3, 1] != forces[-1, 3, 1]
            graph = re.search(
                r"MH-1 graph receivers (\d+) features (\d+) ghosts (\d+)", log
            )
            assert graph, log[-4000:]
            receivers, features, ghosts = map(int, graph.groups())
            assert receivers == np.count_nonzero(forces[0, :, 1] == 0)
            assert receivers < features <= len(species)
            assert features < receivers + ghosts
            if partial_halo:
                assert features < len(species)
        dipoles = np.array(
            [
                line.split()[3:]
                for line in log.splitlines()
                if line.startswith("MACE Polar dipole ")
            ],
            dtype=float,
        )
        assert dipoles.shape == (6, 3)
        thermo = np.array(
            [
                line.split()
                for line in log.splitlines()
                if re.fullmatch(r"\s*[0-4](?:\s+[-+0-9.eE]+){7}\s*", line)
            ],
            dtype=float,
        )
        assert thermo.shape == (6, 8)
        thermo[:, 2:] *= np.prod(box) / NKTV2P
        return thermo[:, 1:], forces[:, :, 2:], dipoles

    reference = evaluate((1, 1, 1))
    actual = evaluate(grid)
    tol = 4e-4 if dtype == "float32" else 1e-9
    for name, got, expected in zip(
        ("energy and virial", "forces", "dipole"), actual, reference
    ):
        np.testing.assert_allclose(got, expected, rtol=tol, atol=tol, err_msg=name)
