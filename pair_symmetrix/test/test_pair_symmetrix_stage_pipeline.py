"""Pipeline-neutral LAMMPS staged execution for MH0 and MH1.

The pair style derives the stage set natively from the model plus the
high-level target policy and resolves it stage by stage (requested roots ->
installed package roots -> user cache -> compile-on-miss). No bundle manifest,
prepare request, or request key participates. These cases drive the real ``lmp``
binary so keyword parsing, both family routes, cold/warm/package arms,
source-free package admission, multi-step reuse, and the loud failures are all
pinned end to end.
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

TEST_DIRECTORY = Path(__file__).resolve().parent
SYMMETRIX_TEST_DIRECTORY = TEST_DIRECTORY.parents[1] / "symmetrix" / "test"


def _kokkos_cmdargs(gpus="1"):
    args = ["-k", "on", "t", "1"]
    if os.environ.get("SYMMETRIX_BACKEND", "").startswith(
        ("cuda", "hip", "rocm", "dtk")
    ):
        # A Kokkos GPU launch defaults to a full neighbor list with Newton
        # disabled; the staged pair contract requires `newton pair on`
        # (README), and the qualified CUDA launch overrides the package
        # policy with half neighbor lists.
        args += [
            "g",
            gpus,
            "-pk",
            "kokkos",
            "neigh",
            "half",
            "newton",
            "on",
        ]
    return args + ["-sf", "kk"]


def _lmp_executable():
    candidates = [
        os.environ.get("SYMMETRIX_LAMMPS_BINARY"),
        shutil.which("lmp"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _private(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _run_lmp(tmp_path, name, body, *, cache, extra_env=None, launcher=None, gpus="1"):
    executable = _lmp_executable()
    if executable is None:
        pytest.skip("no LAMMPS executable is available")
    script = tmp_path / f"{name}.in"
    script.write_text(body)
    environment = dict(os.environ)
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    for variable in (
        "SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS",
        "SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS",
        "SYMMETRIX_LAMMPS_MH1_COMPILE_ON_MISS",
        "SYMMETRIX_LAMMPS_MH1_PREPARE_REQUEST",
        "SYMMETRIX_STAGE_PACKAGE_ROOTS",
    ):
        environment.pop(variable, None)
    environment["SYMMETRIX_JIT_CACHE"] = str(_private(cache))
    environment["SYMMETRIX_BACKEND"] = os.environ.get("SYMMETRIX_BACKEND", "cpu")
    if extra_env:
        environment.update(extra_env)
    command = [
        *(launcher or []),
        executable,
        *_kokkos_cmdargs(gpus),
        "-in",
        str(script),
        "-log",
        "none",
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=3600,
        env=environment,
        cwd=tmp_path,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


def _thermo_energies(log):
    energies = []
    for line in log.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        try:
            energies.append(float(parts[1]))
        except ValueError:
            continue
    return energies


def _thermo_rows(log, columns=3):
    """Parse `thermo_style custom` rows with `columns` numeric fields."""

    rows = []
    for line in log.splitlines():
        parts = line.split()
        if len(parts) != columns or not parts[0].isdigit():
            continue
        try:
            rows.append(tuple(float(value) for value in parts))
        except ValueError:
            continue
    return rows


def _thermo_last_values(log):
    """Numbers of the last all-numeric `thermo_style custom` row."""

    for line in reversed(log.splitlines()):
        parts = line.split()
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        try:
            return tuple(float(value) for value in parts)
        except ValueError:
            continue
    raise AssertionError("no thermo row in the log")


def _route_counters(log):
    """The pair style's run-end route counters, from its ``finish()`` line.

    The counters accumulate across the run commands of one ``lmp`` process,
    so the last line of the log describes the whole session.
    """

    pattern = (
        r"Symmetrix route counters: evaluations (\d+) rebuilds (\d+) "
        r"geometry_refreshes (\d+) geometry_only_updates (\d+)"
    )
    matches = re.findall(pattern, log)
    assert matches, "no Symmetrix route counters line in the log"
    names = (
        "evaluations",
        "rebuilds",
        "geometry_refreshes",
        "geometry_only_updates",
    )
    return dict(zip(names, map(int, matches[-1])))


def _assert_fp32_net_force(forces):
    # The amplified fixture has opposing forces of order 4e4 eV/A. Different
    # decompositions round them differently. Allow one FP32 epsilon of the
    # force magnitude on each axis, summing the dumped values in FP64.
    components = np.asarray(list(forces.values()), dtype=np.float64)
    limit = 1e-6 + np.finfo(np.float32).eps * np.abs(components).sum(axis=0)
    np.testing.assert_array_less(np.abs(components.sum(axis=0)), limit)


def test_net_force_check_rejects_imbalance_on_a_small_axis():
    forces = {1: (4e4, 1.0, 0), 2: (-4e4 + 0.003, -1.0, 0)}
    _assert_fp32_net_force(forces)
    forces[2] = (-4e4, -1.001, 0)
    with pytest.raises(AssertionError):
        _assert_fp32_net_force(forces)


def _dump_forces(path):
    """Read a `write_dump ... id fx fy fz` file into {atom id: (fx, fy, fz)}."""

    lines = path.read_text().splitlines()
    header = next(
        index for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS")
    )
    columns = lines[header].split()[2:]
    identifier = columns.index("id")
    components = [columns.index(name) for name in ("fx", "fy", "fz")]
    forces = {}
    for line in lines[header + 1 :]:
        if not line.strip() or line.startswith("ITEM:"):
            continue
        parts = line.split()
        identifier_value = int(parts[identifier])
        forces[identifier_value] = tuple(
            float(parts[component]) for component in components
        )
    assert forces, f"no atoms in {path}"
    return forces


def _policy_directives(*, staged=True, extra=()):
    options = ["no_domain_decomposition"]
    if staged:
        options.append("execution_stage_pipeline staged")
    options.extend(extra)
    return " ".join(options)


def _mh1_fixture(tmp_path):
    if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))
    try:
        from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms
    except Exception as error:  # mace-torch is a fixture prerequisite
        pytest.skip(f"the MH1 fixture builder is unavailable: {error}")
    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    atoms = _mh1_partial_node_tile_atoms(48)
    atoms.write(tmp_path / "mh1.data", format="lammps-data", masses=True)
    return model_path


def _mh0_fixture(tmp_path):
    if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))
    try:
        from ase import Atoms
        from compact_r1_model import add_standard_base_contracts
        from test_foundation_pipeline_stages import _compact_model
    except Exception as error:  # mace-torch/ase are fixture prerequisites
        pytest.skip(f"the MH0 fixture builder is unavailable: {error}")
    # The compact stage fixture derives its M0 payload from the coupled
    # interaction and must re-declare the M0 contract from that payload: the
    # state-free M0 host/device module verifies the contract's monomial groups
    # against the payload it will execute.
    model = add_standard_base_contracts(_compact_model())
    model_path = tmp_path / "compact-model.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    positions = [
        (0.0, 0.0, 0.0),
        (0.96, 0.0, 0.0),
        (0.0, 0.96, 0.0),
        (1.44, 1.44, 0.0),
        (2.4, 1.44, 0.0),
    ]
    atoms = Atoms(
        symbols="HOHOH",
        positions=positions,
        cell=(12.0, 12.0, 12.0),
        pbc=True,
    )
    atoms.write(tmp_path / "mh0.data", format="lammps-data", masses=True)
    return model_path


def _single_layer_fixture(tmp_path):
    if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))
    try:
        from ase import Atoms
        from compact_r1_model import add_standard_base_contracts
        from test_single_layer_foundation_pipeline import (
            _executable_single_layer_model,
        )
    except Exception as error:  # mace-torch/ase are fixture prerequisites
        pytest.skip(f"the single-layer fixture builder is unavailable: {error}")
    # A one-interaction model has no R1 execution contract, so no whole-model
    # artifact can admit it and no generated M0/R0 module is required: the
    # readout-M1 payload and the built-in standard M0 module carry admission,
    # and the five stage modules are the whole replacement for stage execution.
    model = add_standard_base_contracts(_executable_single_layer_model())
    model_path = tmp_path / "single-layer-model.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    positions = [
        (0.0, 0.0, 0.0),
        (0.96, 0.0, 0.0),
        (-0.24, 0.93, 0.0),
        (1.44, 1.44, 0.0),
        (2.4, 1.44, 0.0),
    ]
    atoms = Atoms(
        symbols="HOHOH",
        positions=positions,
        cell=(12.0, 12.0, 12.0),
        pbc=True,
    )
    atoms.write(tmp_path / "single-layer.data", format="lammps-data", masses=True)
    return model_path


def _input(tmp_path, data, model, options, *, steps=0, thermo=True, species="H Si"):
    lines = [
        "atom_modify map yes",
        "units metal",
        "atom_style atomic",
        f"read_data {tmp_path / data}",
        f"pair_style symmetrix/mace/float32/kk {options}"
        if "float32" in options
        else f"pair_style symmetrix/mace/kk {options}",
        f"pair_coeff * * {model} {species}",
    ]
    if thermo:
        lines += ["thermo 1", "thermo_style custom step pe"]
    if steps:
        lines += [
            "velocity all create 300.0 4928459 dist gaussian mom yes rot yes",
            "fix integrate all nve",
            f"run {steps}",
        ]
    else:
        lines += ["run 0"]
    return "\n".join(lines) + "\n"


def _pair_line(tmp_path, data, model, options, *, species="H O"):
    pair_style = (
        "symmetrix/mace/float32/kk"
        if options.startswith("float32 ")
        else "symmetrix/mace/kk"
    )
    options = options.removeprefix("float32 ")
    return "\n".join(
        [
            "atom_modify map yes",
            "units metal",
            "atom_style atomic",
            f"read_data {tmp_path / data}",
            f"pair_style {pair_style} {options}",
            f"pair_coeff * * {model} {species}",
            "",
        ]
    )


def _stage_cache_artifacts_dir(cache):
    """The directory a warm user cache publishes stage entries under.

    Every non-empty target — host included — publishes under
    `<cache>/targets/<target>/artifacts`; the legacy `<cache>/artifacts`
    root stays readable as a cold-start fallback, but a binary built from
    the current source never publishes there. The host special case below
    matched the legacy layout only and left the package-root cases reading
    a directory the staged run never wrote.
    """

    target = _backend_staged_target()
    return Path(cache) / "targets" / target / "artifacts"


def _copy_package_root(cache, package_root):
    """Publish source-free installed entries from a warm user cache.

    A package entry is `<stage-key>/manifest.json` plus the recorded artifact;
    the generated source is deliberately not copied so a package hit can only
    succeed through the source-free admission arm.
    """

    artifacts = _stage_cache_artifacts_dir(cache)
    assert artifacts.is_dir(), f"no stage artifacts under {artifacts}"
    _private(package_root)
    entries = 0
    for entry in sorted(artifacts.iterdir()):
        if not entry.is_dir():
            continue
        manifest = json.loads((entry / "manifest.json").read_text())
        # The operator/R1 artifacts share the cache root but use a different
        # manifest schema; a stage package entry names its artifact record.
        artifact_record = manifest.get("artifact")
        if not isinstance(artifact_record, dict) or "name" not in artifact_record:
            continue
        artifact = artifact_record["name"]
        destination = _private(Path(package_root) / entry.name)
        (destination / "manifest.json").write_text(
            (entry / "manifest.json").read_text()
        )
        shutil.copyfile(entry / artifact, destination / artifact)
        for leftover in destination.iterdir():
            if leftover.name not in ("manifest.json", artifact):
                leftover.unlink()
        entries += 1
    assert entries, "the warm cache published no stage entries"
    return entries


def test_stage_keywords_require_the_staged_pipeline(tmp_path):
    for keyword in (
        "stage_package_root /tmp/somewhere",
        "stage_compile_on_miss yes",
        "stage_prepare_request /tmp/policy.json",
        "mh1_walk native",
    ):
        body = "\n".join(
            [
                "units metal",
                "atom_style atomic",
                "region box block 0 4 0 4 0 4",
                "create_box 1 box",
                "mass 1 1.0",
                f"pair_style symmetrix/mace/kk no_domain_decomposition {keyword}",
                "",
            ]
        )
        code, log = _run_lmp(tmp_path, "gate", body, cache=tmp_path / "gate-cache")
        assert code != 0
        assert "require execution_stage_pipeline staged" in log


def test_old_mh1_keywords_are_gone(tmp_path):
    for keyword in (
        "execution_mh1_pipeline bundle",
        "mh1_bundle /tmp/manifest.json",
        "mh1_prepare_request /tmp/request.json",
        "mh1_package_bundles /tmp/package",
        "mh1_compile_on_miss yes",
    ):
        body = "\n".join(
            [
                "units metal",
                "atom_style atomic",
                "region box block 0 4 0 4 0 4",
                "create_box 1 box",
                "mass 1 1.0",
                f"pair_style symmetrix/mace/kk no_domain_decomposition {keyword}",
                "",
            ]
        )
        code, log = _run_lmp(tmp_path, "old", body, cache=tmp_path / "old-cache")
        assert code != 0, keyword
        assert "is invalid" in log, (keyword, log[-2000:])


def test_rejects_unknown_pipeline_values(tmp_path):
    body = "\n".join(
        [
            "units metal",
            "atom_style atomic",
            "region box block 0 4 0 4 0 4",
            "create_box 1 box",
            "mass 1 1.0",
            "pair_style symmetrix/mace/kk no_domain_decomposition "
            "execution_stage_pipeline bundle",
            "",
        ]
    )
    code, log = _run_lmp(tmp_path, "value", body, cache=tmp_path / "value-cache")
    assert code != 0
    assert "requires staged or whole-module" in log


@pytest.fixture(scope="module")
def mh1_staged(tmp_path_factory):
    """Cold MH1 staged run: the compile-on-miss arm and its numerical result."""

    directory = tmp_path_factory.mktemp("mh1-staged")
    model = _mh1_fixture(directory)
    cache = _private(directory / "jit-cache")
    options = _policy_directives(
        extra=("stage_compile_on_miss yes", "streamed_edges auto")
    )
    body = _input(
        directory,
        "mh1.data",
        model,
        options.replace("streamed_edges auto", "").replace("  ", " "),
    )
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh1 set" in log
    assert "17 compiled" in log
    assert "Activated MH1 stage set" in log
    energies = _thermo_energies(log)
    assert len(energies) == 1
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "options": options,
        "energy": energies[-1],
    }


def test_mh1_staged_warm_run_uses_the_user_cache(mh1_staged):
    directory = mh1_staged["directory"]
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(extra=("stage_compile_on_miss yes",)),
    )
    code, log = _run_lmp(directory, "warm", body, cache=mh1_staged["cache"])
    assert code == 0, log[-4000:]
    assert "0 compiled" in log
    assert "17 user-cache" in log
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(mh1_staged["energy"])


def test_mh1_staged_matches_whole_module_over_steps(mh1_staged):
    directory = mh1_staged["directory"]
    _skip_when_the_whole_module_reference_is_unavailable()
    steps = 4
    staged_body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(extra=("stage_compile_on_miss yes",)),
        steps=steps,
    )
    code, staged_log = _run_lmp(
        directory, "staged-steps", staged_body, cache=mh1_staged["cache"]
    )
    assert code == 0, staged_log[-4000:]
    # The whole-module evaluator prefilters at `r_cut` on neighbor rebuilds, so
    # its exact reference rebuilds every step; the staged walk keeps every skin
    # candidate and compacts natively, so it needs no extra rebuild.
    whole_body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        "no_domain_decomposition execution_stage_pipeline whole-module",
        steps=steps,
    ).replace("velocity all", "neigh_modify every 1 delay 0 check no\nvelocity all")
    code, whole_log = _run_lmp(
        directory, "whole-steps", whole_body, cache=directory / "whole-cache"
    )
    assert code == 0, whole_log[-4000:]
    assert "execution pipeline='whole-module'" in whole_log
    staged = _thermo_energies(staged_log)
    whole = _thermo_energies(whole_log)
    assert len(staged) == len(whole) == steps + 1
    for index, (left, right) in enumerate(zip(staged, whole)):
        assert left == pytest.approx(right, rel=2e-5, abs=1e-6), index
    # Repeated steps reuse the loaded stage set: one activation for the run.
    assert staged_log.count("Activated MH1 stage set") == 1


def test_mh1_staged_forces_match_whole_module_over_steps(mh1_staged):
    """Staged MH1 forces, not only energies, track the whole-module evaluator."""
    _skip_when_the_whole_module_reference_is_unavailable()

    directory = mh1_staged["directory"]
    steps = 4
    trailing = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )
    staged_body = _pair_line(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(extra=("stage_compile_on_miss yes",)),
        species="H Si",
    )
    staged_body += trailing.format(name="staged-mh1-forces")
    code, staged_log = _run_lmp(
        directory, "staged-mh1-forces", staged_body, cache=mh1_staged["cache"]
    )
    assert code == 0, staged_log[-4000:]
    whole_body = _pair_line(
        directory,
        "mh1.data",
        mh1_staged["model"],
        "no_domain_decomposition execution_stage_pipeline whole-module",
        species="H Si",
    )
    whole_body += "neigh_modify every 1 delay 0 check no\n" + trailing.format(
        name="whole-mh1-forces"
    )
    code, whole_log = _run_lmp(
        directory, "whole-mh1-forces", whole_body, cache=directory / "whole-cache"
    )
    assert code == 0, whole_log[-4000:]
    staged = _thermo_rows(staged_log)
    whole = _thermo_rows(whole_log)
    assert len(staged) == len(whole) == steps + 1
    for index, (left, right) in enumerate(zip(staged, whole)):
        assert left[0] == right[0], index
        assert left[1] == pytest.approx(right[1], rel=2e-5, abs=1e-6), index
        assert left[2] == pytest.approx(right[2], rel=2e-5, abs=1e-6), index
    staged_forces = _dump_forces(directory / "staged-mh1-forces.dump")
    whole_forces = _dump_forces(directory / "whole-mh1-forces.dump")
    assert set(staged_forces) == set(whole_forces)
    for atom in sorted(whole_forces):
        staged_force = np.array(staged_forces[atom])
        assert np.all(np.isfinite(staged_force)), (atom, staged_force)
        np.testing.assert_allclose(
            staged_force,
            np.array(whole_forces[atom]),
            rtol=2e-4,
            atol=1e-6,
            err_msg=str(atom),
        )


def test_mh1_staged_package_root_is_source_free(mh1_staged):
    directory = mh1_staged["directory"]
    package_root = directory / "package"
    _copy_package_root(mh1_staged["cache"], package_root)
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(
            extra=(f"stage_package_root {package_root}", "stage_compile_on_miss no")
        ),
    )
    code, log = _run_lmp(directory, "package", body, cache=directory / "empty-cache")
    assert code == 0, log[-4000:]
    assert "17 package" in log
    assert "17 source-free package entries" in log
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(mh1_staged["energy"])


def test_mh1_staged_package_tamper_fails_loudly(mh1_staged):
    directory = mh1_staged["directory"]
    package_root = directory / "tampered-package"
    _copy_package_root(mh1_staged["cache"], package_root)
    victim = sorted(package_root.iterdir())[0]
    manifest = json.loads((victim / "manifest.json").read_text())
    artifact = victim / manifest["artifact"]["name"]
    artifact.write_bytes(artifact.read_bytes() + b"\0")
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(
            extra=(
                f"stage_package_root {package_root}",
                "stage_compile_on_miss no",
            )
        ),
    )
    code, log = _run_lmp(
        directory, "tampered", body, cache=directory / "tampered-cache"
    )
    assert code != 0
    assert "No staged mh1 set could be prepared" in log
    assert "whole-module" in log


def test_mh1_staged_miss_without_compilation_fails_loudly(mh1_staged):
    directory = mh1_staged["directory"]
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(extra=("stage_compile_on_miss no",)),
    )
    code, log = _run_lmp(directory, "miss", body, cache=directory / "cold-empty-cache")
    assert code != 0
    assert "No staged mh1 set could be prepared" in log
    assert "compile_on_miss=false" in log or "package-only" in log


def _same_route_energy(reference):
    """Compare a same-route energy against the fixture value.

    Deterministic backends (host, CUDA) reproduce the same route
    bitwise, so identity holds at ``rel=1e-9``. HIP reductions carry the
    declared reference/reference spread of the staged qualification (a few
    1e-6 between repeated runs of the same route), so identity comparisons
    on HIP use ``rel=1e-6`` -- still an order of magnitude tighter than the
    cross-route parity tolerance the suite uses everywhere else.
    """

    if os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(("hip", "rocm", "dtk")):
        return pytest.approx(reference, rel=1e-6, abs=1e-6)
    return pytest.approx(reference, rel=1e-9, abs=1e-12)


def _backend_staged_target():
    """The staged target this backend's pair style derives."""

    backend = os.environ.get("SYMMETRIX_BACKEND", "cpu")
    if backend.startswith(("hip", "rocm", "dtk")):
        _, _, arch = backend.partition("-")
        if arch.startswith("gfx"):
            return arch
        from symmetrix import symmetrix as native

        return str(native._backend_build_info()["architecture"])
    if backend.startswith("cuda"):
        _, _, arch = backend.partition("-")
        if arch.startswith("sm"):
            return arch if arch.startswith("sm_") else "sm_" + arch[2:]
        from symmetrix import symmetrix as native

        return str(native._execution_device_execution_environment()["architecture"])
    return "host"


def _skip_when_the_whole_module_reference_is_unavailable():
    """The whole-module MH1 evaluator aborts on HIP.

    The whole-module backbone functor raises an illegal device address on
    HIP (documented as a deferred, out-of-scope defect in the HIP staged
    qualification), so comparisons whose reference arm runs the whole-module
    evaluator are not evaluable on a HIP build.
    """

    if os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(("hip", "rocm", "dtk")):
        pytest.skip(
            "the whole-module MH1 reference route aborts on HIP (documented "
            "deferred defect); staged-vs-whole-module parity is not "
            "evaluable on this backend"
        )


def test_mh1_staged_policy_target_must_match_the_backend(mh1_staged):
    """A `stage_prepare_request` target disagreeing with this backend refuses.

    The refusal is by name at `pair_coeff`, before any stage is compiled:
    a host document never admits a device backend and a device spelling
    never admits another target.
    """

    directory = mh1_staged["directory"]
    requested = "host" if _backend_staged_target() != "host" else "gfx1151"
    document = directory / "policy-mismatch.json"
    document.write_text(json.dumps({"target": requested}))
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(
            extra=(
                f"stage_prepare_request {document}",
                "stage_compile_on_miss no",
            )
        ),
    )
    code, log = _run_lmp(
        directory, "policy-mismatch", body, cache=directory / "policy-cache"
    )
    assert code != 0
    assert f"target '{requested}'" in log
    assert "disagrees with this backend's" in log
    assert "Prepared staged mh1 set" not in log


def test_mh1_staged_policy_target_matching_the_backend_is_admitted(mh1_staged):
    """A matching policy document drives the same staged result."""

    directory = mh1_staged["directory"]
    requested = _backend_staged_target()
    document = directory / "policy-match.json"
    document.write_text(json.dumps({"target": requested, "stage_jobs": 2}))
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(extra=(f"stage_prepare_request {document}",)),
    )
    code, log = _run_lmp(directory, "policy-match", body, cache=mh1_staged["cache"])
    assert code == 0, log[-4000:]
    assert "Prepared staged mh1 set" in log
    assert f"target {requested}," in log
    assert "Activated MH1 stage set" in log
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(mh1_staged["energy"])


def test_mh1_staged_hip_admission_names_the_gfx_target(mh1_staged):
    """A HIP backend admits the loaded gfx target, not the host spelling.

    The prepared-stage log line carries the target the pair style derived
    from the loaded device, which is what the native resolver, the stage
    manifests, and the module loader must all agree on.
    """

    backend = os.environ.get("SYMMETRIX_BACKEND", "")
    if not backend.startswith(("hip", "rocm", "dtk")):
        pytest.skip("the gfx admission line is specific to HIP builds")
    directory = mh1_staged["directory"]
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(extra=("stage_compile_on_miss yes",)),
    )
    code, log = _run_lmp(directory, "hip-admission", body, cache=mh1_staged["cache"])
    assert code == 0, log[-4000:]
    assert "Prepared staged mh1 set" in log
    assert f"target {_backend_staged_target()}," in log
    assert "Activated MH1 stage set" in log


def _skin_candidate_data(directory, r_cut):
    """Three atoms; the Si at index 1 starts in the skin, outside `r_cut`."""

    from ase import Atoms

    edge = 4.0 * (r_cut + 2.0)
    center = np.full(3, 0.5 * edge)
    positions = [
        center,
        center + [r_cut + 0.3, 0.0, 0.0],
        center + [0.0, 0.6 * r_cut, 0.0],
    ]
    atoms = Atoms(numbers=[1, 14, 14], positions=positions, cell=[edge] * 3, pbc=True)
    atoms.write(directory / "skin.data", format="lammps-data", masses=True)


def _dump_frames(path, columns):
    """Every frame of a custom dump as [{atom id: values}] in file order."""

    frames = []
    lines = path.read_text().splitlines()
    for header, line in enumerate(lines):
        if not line.startswith("ITEM: ATOMS"):
            continue
        names = line.split()[2:]
        identifier = names.index("id")
        indices = [names.index(name) for name in columns]
        rows = {}
        for row in lines[header + 1 :]:
            if row.startswith("ITEM:"):
                break
            if row.strip():
                parts = row.split()
                rows[int(parts[identifier])] = np.array(
                    [float(parts[index]) for index in indices]
                )
        frames.append(rows)
    assert frames, f"no frames in {path}"
    return frames


def test_mh1_skin_candidate_activates_without_neighbor_rebuild(mh1_staged):
    """A skin candidate entering `r_cut` between rebuilds joins the graph.

    The staged pair keeps every LAMMPS candidate on rebuild and refreshes raw
    geometry each step; native compaction owns the strict cutoff. With neighbor
    rebuilds disabled, atom 2 moves from outside to inside the cutoff; the
    initial and final energies/forces must match fresh whole-module runs.
    """

    _skip_when_the_whole_module_reference_is_unavailable()

    directory = mh1_staged["directory"]
    model = mh1_staged["model"]
    r_cut = json.loads(Path(model).read_text())["r_cut"]
    _skin_candidate_data(directory, r_cut)
    steps = 10
    trailing = (
        "neighbor 1.0 bin\n"
        "neigh_modify every 1000 delay 1000 check no\n"
        "timestep 0.001\n"
        "group mover id 2\n"
        "velocity all set 0.0 0.0 0.0\n"
        "velocity mover set -60.0 0.0 0.0 units box\n"
        "fix integrate mover nve\n"
        "thermo 1\n"
        "thermo_style custom step pe\n"
        f"dump frames all custom {steps} skin-frames.dump id x y z fx fy fz\n"
        "dump_modify frames sort id\n"
        f"run {steps}\n"
        "write_data skin-final.data nocoeff\n"
    )
    staged_body = _pair_line(
        directory,
        "skin.data",
        model,
        _policy_directives(extra=("stage_compile_on_miss yes",)),
        species="H Si",
    )
    code, staged_log = _run_lmp(
        directory, "skin-staged", staged_body + trailing, cache=mh1_staged["cache"]
    )
    assert code == 0, staged_log[-4000:]
    assert "Neighbor list builds = 0" in staged_log, staged_log[-4000:]
    staged_energies = _thermo_energies(staged_log)
    assert len(staged_energies) == steps + 1

    initial, final = _dump_frames(
        directory / "skin-frames.dump", ("x", "y", "z", "fx", "fy", "fz")
    )
    assert np.linalg.norm(initial[2][:3] - initial[1][:3]) > r_cut
    assert np.linalg.norm(final[2][:3] - final[1][:3]) < r_cut

    def whole_reference(name, data):
        body = _pair_line(
            directory,
            data,
            model,
            "no_domain_decomposition execution_stage_pipeline whole-module",
            species="H Si",
        )
        body += (
            "thermo_style custom step pe\n"
            "run 0\n"
            f"write_dump all custom {name}.dump id fx fy fz modify sort id\n"
        )
        code, log = _run_lmp(directory, name, body, cache=directory / "whole-cache")
        assert code == 0, log[-4000:]
        assert "execution pipeline='whole-module'" in log
        return _thermo_energies(log)[-1], _dump_frames(
            directory / f"{name}.dump", ("fx", "fy", "fz")
        )[-1]

    for label, energy, rows, data in (
        ("initial", staged_energies[0], initial, "skin.data"),
        ("final", staged_energies[-1], final, "skin-final.data"),
    ):
        reference_energy, reference_forces = whole_reference(
            f"skin-{label}-whole", data
        )
        assert energy == pytest.approx(reference_energy, rel=2e-5, abs=1e-6), label
        assert set(rows) == set(reference_forces)
        for atom, reference in reference_forces.items():
            np.testing.assert_allclose(
                rows[atom][3:],
                reference,
                rtol=2e-4,
                atol=1e-5,
                err_msg=f"{label} atom {atom}",
            )


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_mh1_mpi_rebuild_and_migration(tmp_path, precision, pipeline, depth):
    """Exercise the owner-to-ghost map and its transpose across a rank crossing."""
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None or _lmp_executable() is None:
        pytest.skip("MH-1 MPI needs an MPI launcher and a LAMMPS executable")
    if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))
    from test_mh1 import _make_generalized_mh1, _mh1_partial_node_tile_atoms

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]), num_interactions=depth)
    model = tmp_path / "mh1.json"
    model.write_text(json.dumps(data))
    atoms = _mh1_partial_node_tile_atoms(48)
    atoms.positions += [4.2, 4.0, 3.0]
    atoms.positions[0] = [5.99, 2.8, 3.0]
    atoms.write(tmp_path / "atoms.data", format="lammps-data", masses=True)
    cache = tmp_path / "jit"

    def run(ranks, route):
        mode = "mpi_message_passing" if ranks == 2 else "no_domain_decomposition"
        options = f"{mode} execution_stage_pipeline {route}"
        if route == "staged":
            options += " stage_compile_on_miss yes"
        if precision == "float32":
            options = "float32 " + options
        body = _pair_line(tmp_path, "atoms.data", model, options, species="H Si")
        body = body.replace("read_data", f"processors {ranks} 1 1\nread_data")
        body += f"""
neighbor 0.6 bin
neigh_modify every 2 delay 0 check no
group crossing id 1
velocity crossing set 20.0 0 0 units box
fix integrate all nve
timestep 0.0005
compute vir all pressure NULL virial
thermo 1
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.17g
dump frames all custom 1 atoms-{ranks}-*.dump id proc fx fy fz
dump_modify frames sort id format float %.17g
run 4
"""
        code, log = _run_lmp(
            tmp_path,
            f"rank-{ranks}-{route}",
            body,
            cache=cache,
            launcher=[launcher, "-n", str(ranks)],
            gpus=os.environ.get("SYMMETRIX_LAMMPS_KOKKOS_GPUS", "1")
            if ranks > 1
            else "1",
        )
        assert code == 0, log[-4000:]
        assert ("Activated MH1 stage set" in log) == (route == "staged")
        transports = re.findall(r"MH-1 halo transport (\S+) \(", log)
        # Even depth one resolves source owners for force publication.
        if ranks > 1:
            assert len(transports) == 1
            assert transports[0] in {"host-staged-mpi", "gpu-aware-mpi", "nccl"}
            requested = os.environ.get("SYMMETRIX_MPI_TRANSPORT", "auto")
            if requested != "auto":
                assert transports[0] == requested
        else:
            assert not transports
        rows = np.asarray(_thermo_rows(log, columns=8))
        assert rows.shape == (5, 8)
        if route == "staged":
            counters = _route_counters(log)
            assert counters["rebuilds"] == 3
            assert counters["geometry_refreshes"] == 2
        frames = np.stack(
            [
                np.loadtxt(tmp_path / f"atoms-{ranks}-{step}.dump", skiprows=9)
                for step in range(5)
            ]
        )
        assert frames.shape == (5, len(atoms), 5)
        if ranks == 2:
            assert frames[0, 0, 1] != frames[-1, 0, 1]
            graph = re.search(
                r"MH-1 graph receivers (\d+) features (\d+) ghosts (\d+)", log
            )
            assert graph, log[-4000:]
            receivers, features, ghosts = map(int, graph.groups())
            assert receivers == np.count_nonzero(frames[0, :, 1] == 0)
            assert receivers < features <= len(atoms)
            assert features < receivers + ghosts
        # Convert the six configurational pressure entries in bar to eV.
        rows[:, 2:] *= atoms.get_volume() / 1.6021765e6
        return rows[:, 1:], frames[:, :, 2:]

    reference, reference_forces = run(1, "whole-module")
    tolerance = 2e-5 if precision == "float32" else 2e-10
    for ranks in [1, 2] if pipeline == "staged" else [2]:
        thermo, forces = run(ranks, pipeline)
        np.testing.assert_allclose(thermo, reference, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(
            forces, reference_forces, rtol=tolerance, atol=tolerance
        )


def test_mh1_staged_single_rank_mpi_smoke(mh1_staged):
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = mh1_staged["directory"]
    body = _input(
        directory,
        "mh1.data",
        mh1_staged["model"],
        _policy_directives(extra=("stage_compile_on_miss yes",)),
    )
    code, log = _run_lmp(
        directory,
        "mpi",
        body,
        cache=mh1_staged["cache"],
        launcher=[launcher, "-n", "1"],
    )
    assert code == 0, log[-4000:]
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(mh1_staged["energy"])


def _decode_stdout(stdout):
    # LAMMPS may write the CLI's paths in the console encoding; UTF-8 is the
    # only form the artifact names use.
    return stdout.encode("utf-8", errors="surrogateescape").decode(
        "utf-8", errors="replace"
    )


def _mh0_fragment(directory, model, cache):
    """Prepare the R1 + state-free M0/R0 pair-style fragment for this target."""

    backend = os.environ.get("SYMMETRIX_BACKEND", "cpu")
    environment = dict(os.environ)
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    environment["SYMMETRIX_JIT_CACHE"] = str(cache)
    if backend.startswith(("cuda", "hip", "rocm", "dtk")):
        module = "symmetrix.cli.prepare_jit_device_artifact"
        selector = ["--backend", "cuda" if backend.startswith("cuda") else "hip"]
    else:
        module = "symmetrix.cli.prepare_jit_host_artifact"
        selector = []
    prepared = subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            "--model",
            str(model),
            "--precision",
            "float32",
            *selector,
            "--lammps-arguments",
            "--cache-root",
            str(cache),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        env=environment,
        cwd=directory,
    )
    if prepared.returncode != 0:
        pytest.fail(
            "the R1/M0/R0 staged pair-style fragment preparation failed "
            f"({prepared.returncode}): " + (prepared.stdout + prepared.stderr)[-1500:]
        )
    fragment = _decode_stdout(prepared.stdout).strip().splitlines()[-1]
    assert "jit_m0_device_artifact" in fragment
    assert "jit_r0_device_artifact" in fragment
    return fragment


def test_mh0_fragment_prepare_failure_is_not_a_skip(tmp_path, monkeypatch):
    """A nonzero prepare CLI exit must fail the MH0 cases, not skip them."""

    completed = subprocess.CompletedProcess(
        args=["prepare"],
        returncode=1,
        stdout="prepare-stdout\n",
        stderr="prepare-stderr\n",
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)
    with pytest.raises(pytest.fail.Exception) as failure:
        _mh0_fragment(tmp_path, tmp_path / "model.json", tmp_path / "cache")
    message = str(failure.value)
    assert "fragment preparation failed (1)" in message
    assert "prepare-stdout" in message
    assert "prepare-stderr" in message
    assert not isinstance(failure.value, pytest.skip.Exception)


@pytest.fixture(scope="module")
def mh0_staged(tmp_path_factory):
    directory = tmp_path_factory.mktemp("mh0-staged")
    model = _mh0_fixture(directory)
    cache = _private(directory / "jit-cache")
    # The direct route admits its graph through the generated whole-model R1
    # artifact; the staged modules replace stage execution, not that
    # admission. The fragment names the R1 artifact and the state-free M0/R0
    # host or device modules the capacity direct plan admits.
    fragment = _mh0_fragment(directory, model, cache)
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    body = _pair_line(directory, "mh0.data", model, "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "9 compiled" in log
    assert "Activated 9 foundation stages" in log
    energies = _thermo_energies(log)
    assert len(energies) == 1
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
        "energy": energies[-1],
    }


def _live_two_layer_fixture(directory):
    """The live second-layer model seat M3c built, and its eight-atom cell.

    The capture model's second interaction carries about 1e-6 of the node
    energy, so on it a finite ghost-row perturbation is invisible. Scaling the
    R1 radial network and the scalar readout by 3e6 makes the second layer
    dominant: M3c measured max|E| 3373 eV and max|F| 4.216e4 eV/A on this
    cell, and zeroed ghost rows move one owned per-atom energy by 49.18 eV.
    """

    if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))
    try:
        from test_staged_distributed_native import (
            _lattice_atoms,
            _live_second_layer_model,
        )
    except Exception as error:  # mace-torch/ase are fixture prerequisites
        pytest.skip(f"the live two-layer fixture builder is unavailable: {error}")
    model = _live_second_layer_model()
    model_path = directory / "live-two-layer-model.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    _lattice_atoms().write(
        directory / "live-two-layer.data", format="lammps-data", masses=True
    )
    return model_path


@pytest.fixture(scope="module")
def live_two_layer_staged(tmp_path_factory):
    """A one-rank staged run on the live two-layer fixture.

    It prepares the pair-style artifact and warms the stage cache, so the
    two-rank cases load the same stages and never compile concurrently.
    """

    directory = tmp_path_factory.mktemp("live-two-layer-staged")
    model = _live_two_layer_fixture(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    body = _pair_line(directory, "live-two-layer.data", model, "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "9 compiled" in log
    energies = _thermo_energies(log)
    assert len(energies) == 1
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
        "energy": energies[-1],
    }


def test_mh0_staged_warm_run_uses_the_user_cache(mh0_staged):
    directory = mh0_staged["directory"]
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    body = _pair_line(directory, "mh0.data", mh0_staged["model"], "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "warm", body, cache=mh0_staged["cache"])
    assert code == 0, log[-4000:]
    assert "0 compiled" in log
    assert "9 user-cache" in log
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(mh0_staged["energy"])


def test_mh0_staged_matches_whole_module_across_evaluations(mh0_staged):
    directory = mh0_staged["directory"]
    evaluations = 3
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    evaluations_body = (
        "thermo 1\nthermo_style custom step pe\n" + "run 0\n" * evaluations
    )
    staged_body = _pair_line(
        directory, "mh0.data", mh0_staged["model"], "float32 " + options
    )
    staged_body += evaluations_body
    code, staged_log = _run_lmp(
        directory, "staged-evaluations", staged_body, cache=mh0_staged["cache"]
    )
    assert code == 0, staged_log[-4000:]
    whole_body = _pair_line(
        directory,
        "mh0.data",
        mh0_staged["model"],
        "float32 no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline whole-module",
    )
    whole_body += evaluations_body
    code, whole_log = _run_lmp(
        directory, "whole-evaluations", whole_body, cache=mh0_staged["cache"]
    )
    assert code == 0, whole_log[-4000:]
    staged = _thermo_energies(staged_log)
    whole = _thermo_energies(whole_log)
    assert len(staged) == len(whole) == evaluations
    for index, (left, right) in enumerate(zip(staged, whole)):
        assert left == pytest.approx(right, rel=2e-5, abs=1e-22), index
    # Repeated evaluations reuse the loaded stage set: one activation.
    assert staged_log.count("Activated 9 foundation stages") == 1


def test_mh0_staged_forces_match_whole_module(mh0_staged):
    """Staged MH0 forces must match the whole-module evaluator per atom.

    The compact fixture is a near-zero-output model, so the parity bound is
    absolute: a force path that reads the wrong buffer produces finite garbage
    at O(1) or worse here even when the total energy agrees.
    """

    directory = mh0_staged["directory"]
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    trailing = (
        "thermo 1\n"
        "thermo_style custom step pe fmax pxx pyy pzz pxy pxz pyz\n"
        "run 0\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )
    staged_body = _pair_line(
        directory, "mh0.data", mh0_staged["model"], "float32 " + options
    )
    staged_body += trailing.format(name="staged-forces")
    code, staged_log = _run_lmp(
        directory, "staged-forces", staged_body, cache=mh0_staged["cache"]
    )
    assert code == 0, staged_log[-4000:]
    whole_body = _pair_line(
        directory,
        "mh0.data",
        mh0_staged["model"],
        "float32 no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline whole-module",
    )
    whole_body += trailing.format(name="whole-forces")
    code, whole_log = _run_lmp(
        directory, "whole-forces", whole_body, cache=mh0_staged["cache"]
    )
    assert code == 0, whole_log[-4000:]
    staged_row = _thermo_last_values(staged_log)
    whole_row = _thermo_last_values(whole_log)
    assert staged_row[1] == pytest.approx(whole_row[1], rel=2e-5, abs=1e-22)
    assert staged_row[2] == pytest.approx(whole_row[2], rel=0.0, abs=1e-12)
    staged_virial = staged_row[3:]
    whole_virial = whole_row[3:]
    assert len(staged_virial) == len(whole_virial) == 6
    for index, (left, right) in enumerate(zip(staged_virial, whole_virial)):
        assert np.isfinite(left), (index, left)
        assert left == pytest.approx(right, rel=0.0, abs=1e-16), index
    staged_forces = _dump_forces(directory / "staged-forces.dump")
    whole_forces = _dump_forces(directory / "whole-forces.dump")
    assert set(staged_forces) == set(whole_forces)
    for atom in sorted(whole_forces):
        staged_force = np.array(staged_forces[atom])
        whole_force = np.array(whole_forces[atom])
        assert np.all(np.isfinite(staged_force)), (atom, staged_force)
        np.testing.assert_allclose(
            staged_force, whole_force, rtol=0.0, atol=1e-12, err_msg=str(atom)
        )


def test_mh0_staged_multi_step_forces_match_whole_module(mh0_staged):
    """A dynamic staged walk keeps per-step energies and force maxima in parity."""

    directory = mh0_staged["directory"]
    steps = 4
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    dynamics = (
        "\n".join(
            [
                "velocity all create 300.0 4928459 dist gaussian mom yes rot yes",
                "fix integrate all nve",
                "thermo 1",
                "thermo_style custom step pe fmax",
                f"run {steps}",
            ]
        )
        + "\n"
    )
    staged_body = _pair_line(
        directory, "mh0.data", mh0_staged["model"], "float32 " + options
    )
    staged_body += dynamics
    code, staged_log = _run_lmp(
        directory, "staged-steps", staged_body, cache=mh0_staged["cache"]
    )
    assert code == 0, staged_log[-4000:]
    whole_body = _pair_line(
        directory,
        "mh0.data",
        mh0_staged["model"],
        "float32 no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline whole-module",
    )
    whole_body += dynamics
    code, whole_log = _run_lmp(
        directory, "whole-steps", whole_body, cache=mh0_staged["cache"]
    )
    assert code == 0, whole_log[-4000:]
    staged = _thermo_rows(staged_log)
    whole = _thermo_rows(whole_log)
    assert len(staged) == len(whole) == steps + 1
    for index, (left, right) in enumerate(zip(staged, whole)):
        assert left[0] == right[0], index
        assert left[1] == pytest.approx(right[1], rel=2e-5, abs=1e-22), index
        assert np.isfinite(left[2]), index
        assert left[2] == pytest.approx(right[2], rel=0.0, abs=1e-12), index


@pytest.mark.parametrize(
    "run_command",
    (
        pytest.param("run 1 pre no post no", id="retained-graph-scan"),
        pytest.param("run 1", id="setup-synced"),
    ),
)
def test_mh0_staged_type_change_without_a_neighbor_rebuild_rebuilds_the_graph(
    mh0_staged, run_command
):
    """An in-place species change between runs must rebuild the prepared graph.

    Neither ``set`` nor a species-changing fix rebuilds LAMMPS's own neighbor
    list, so the per-step type scan is what invalidates the retained graph.
    The staged run must land on the fresh deck's energy and forces, and add
    exactly one graph rebuild for the changed species.

    ``set`` writes the host atom-type array; a Kokkos accelerator keeps its
    device mirror in sync only when a run command marks the host copy, which
    ``pre no post no`` skips, so that deck is the host backend's scan case.
    """
    accelerator = os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(
        ("cuda", "hip", "rocm", "dtk")
    )
    if accelerator and run_command.startswith("run 1 pre"):
        pytest.skip(
            "LAMMPS writes the host type array without marking the Kokkos "
            "device mirror; a pre/post-disabled run does not sync it, so the "
            "device-side type view keeps the old species"
        )

    directory = mh0_staged["directory"]
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    tail = (
        "neigh_modify every 1 delay 0 check yes\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax\n"
    )
    body = _pair_line(directory, "mh0.data", mh0_staged["model"], "float32 " + options)
    body += tail
    body += (
        "run 0\n"
        "run 1 pre no post no\n"
        "set atom 1 type 2\n"
        f"{run_command}\n"
        "write_dump all custom staged-type-change.dump id fx fy fz modify sort id\n"
    )
    code, log_text = _run_lmp(
        directory, "staged-type-change", body, cache=mh0_staged["cache"]
    )
    assert code == 0, log_text[-4000:]
    fresh_body = _pair_line(
        directory, "mh0.data", mh0_staged["model"], "float32 " + options
    )
    fresh_body += tail
    fresh_body += (
        "set atom 1 type 2\n"
        "run 0\n"
        "write_dump all custom fresh-type-change.dump id fx fy fz modify sort id\n"
    )
    code, fresh_log = _run_lmp(
        directory, "fresh-type-change", fresh_body, cache=mh0_staged["cache"]
    )
    assert code == 0, fresh_log[-4000:]

    staged_rows = _thermo_rows(log_text)
    fresh_row = _thermo_last_values(fresh_log)
    # The fixture's energies are ~1e-19, so the unchanged-run check is
    # absolute at the fixture's own scale rather than at pytest's 1e-12.
    assert staged_rows[2][0] == 1.0
    assert staged_rows[2][1] == pytest.approx(staged_rows[0][1], rel=0.0, abs=1e-24)
    assert staged_rows[-1][1] == pytest.approx(fresh_row[1], rel=2e-5, abs=1e-22)
    assert staged_rows[-1][2] == pytest.approx(fresh_row[2], rel=2e-5, abs=1e-24)
    counters = _route_counters(log_text)
    # A plain run re-evaluates at its start (one more evaluation), the
    # pre/post-disabled one does not; both rebuild exactly once for the change.
    expected_evaluations = 3 if run_command.startswith("run 1 pre") else 4
    assert counters["evaluations"] == expected_evaluations
    assert counters["rebuilds"] == 2

    staged_forces = _dump_forces(directory / "staged-type-change.dump")
    fresh_forces = _dump_forces(directory / "fresh-type-change.dump")
    assert set(staged_forces) == set(fresh_forces)
    for atom in sorted(fresh_forces):
        np.testing.assert_allclose(
            np.array(staged_forces[atom]),
            np.array(fresh_forces[atom]),
            rtol=0.0,
            atol=1e-12,
            err_msg=str(atom),
        )


def test_mh0_staged_package_root_is_source_free(mh0_staged):
    directory = mh0_staged["directory"]
    package_root = directory / "package"
    _copy_package_root(mh0_staged["cache"], package_root)
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        f"stage_package_root {package_root} "
        "execution_stage_pipeline staged stage_compile_on_miss no"
    )
    body = _pair_line(directory, "mh0.data", mh0_staged["model"], "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "package", body, cache=directory / "empty-cache")
    assert code == 0, log[-4000:]
    assert "9 package" in log
    assert "9 source-free package entries" in log
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(mh0_staged["energy"])


def test_mh0_staged_package_tamper_fails_loudly(mh0_staged):
    directory = mh0_staged["directory"]
    package_root = directory / "tampered-package"
    _copy_package_root(mh0_staged["cache"], package_root)
    victim = sorted(package_root.iterdir())[0]
    manifest = json.loads((victim / "manifest.json").read_text())
    artifact = victim / manifest["artifact"]["name"]
    artifact.write_bytes(artifact.read_bytes() + b"\0")
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        f"stage_package_root {package_root} "
        "execution_stage_pipeline staged stage_compile_on_miss no"
    )
    body = _pair_line(directory, "mh0.data", mh0_staged["model"], "float32 " + options)
    body += "run 0\n"
    code, log = _run_lmp(
        directory, "tampered", body, cache=directory / "tampered-cache"
    )
    assert code != 0
    assert "No staged mh0 set could be prepared" in log


def test_mh0_staged_miss_without_compilation_fails_loudly(mh0_staged):
    directory = mh0_staged["directory"]
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss no"
    )
    body = _pair_line(directory, "mh0.data", mh0_staged["model"], "float32 " + options)
    body += "run 0\n"
    code, log = _run_lmp(directory, "miss", body, cache=directory / "cold-empty-cache")
    assert code != 0
    assert "No staged mh0 set could be prepared" in log
    assert "compile_on_miss=false" in log or "package-only" in log


def test_mh0_staged_single_rank_mpi_smoke(mh0_staged):
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = mh0_staged["directory"]
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    body = _pair_line(directory, "mh0.data", mh0_staged["model"], "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory,
        "mpi",
        body,
        cache=mh0_staged["cache"],
        launcher=[launcher, "-n", "1"],
    )
    assert code == 0, log[-4000:]
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(mh0_staged["energy"])


def test_two_layer_staged_message_passing_on_one_rank_matches_no_domain_decomposition(
    mh0_staged,
):
    """One rank under `mpi_message_passing` takes the serial staged path."""

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = mh0_staged["directory"]
    body = _pair_line(
        directory,
        "mh0.data",
        mh0_staged["model"],
        "float32 mpi_message_passing streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes",
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory,
        "two-layer-one-rank",
        body,
        cache=mh0_staged["cache"],
        launcher=[launcher, "-n", "1"],
    )
    assert code == 0, log[-4000:]
    energies = _thermo_energies(log)
    assert len(energies) == 1
    assert energies[-1] == _same_route_energy(mh0_staged["energy"])


def test_staged_mpi_message_passing_policy(mh0_staged, staged_macefield):
    """The staged `pair_coeff` rank policy once the two-layer exchange exists.

    A field-free two-layer model runs under `mpi_message_passing` on one rank
    (the serial path) and on two (the distributed entries). A MACEField model
    is refused by name at every rank count, before any stage is resolved.
    """

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = mh0_staged["directory"]
    options = (
        "streamed_edges direct "
        f"{mh0_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    for ranks in (1, 2):
        prefix = "float32 mpi_message_passing " + options
        body = (
            _pair_line_mpi(directory, "mh0.data", mh0_staged["model"], prefix)
            if ranks > 1
            else _pair_line(directory, "mh0.data", mh0_staged["model"], prefix)
        )
        code, log = _run_lmp(
            directory,
            f"policy-two-layer-{ranks}-ranks",
            body,
            cache=mh0_staged["cache"],
            launcher=[launcher, "-n", str(ranks)],
        )
        assert code == 0, log[-4000:]
        assert "Prepared staged mh0 set" in log

    field_directory = staged_macefield["directory"]
    field_prefix = (
        "float32 electric_field 0.01 0.0 0.0 mpi_message_passing "
        "streamed_edges direct "
        f"{staged_macefield['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    for ranks in (1, 2):
        body = (
            _pair_line_mpi(
                field_directory, "aln.data", staged_macefield["model"], field_prefix
            )
            if ranks > 1
            else _pair_line(
                field_directory, "aln.data", staged_macefield["model"], field_prefix
            )
        )
        code, log = _run_lmp(
            field_directory,
            f"policy-macefield-{ranks}-ranks",
            body,
            cache=staged_macefield["cache"],
            launcher=[launcher, "-n", str(ranks)],
        )
        assert code != 0
        assert "MACEField models under mpi_message_passing" in log
        assert "Prepared staged mh0 set" not in log


def test_mh0_staged_requires_the_fp32_evaluator(tmp_path):
    model = _mh0_fixture(tmp_path)
    body = _pair_line(
        tmp_path,
        "mh0.data",
        model,
        "no_domain_decomposition streamed_edges direct execution_stage_pipeline staged",
    )
    code, log = _run_lmp(tmp_path, "double", body, cache=tmp_path / "double-cache")
    assert code != 0
    assert "requires the FP32 evaluator" in log


@pytest.fixture(scope="module")
def single_layer_staged(tmp_path_factory):
    directory = tmp_path_factory.mktemp("single-layer-staged")
    if os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(
        ("cuda", "hip", "rocm", "dtk")
    ):
        pytest.skip(
            "the device fragment preparation requires an Execution R1 "
            "contract, and a single-layer model has none; the single-layer "
            "staged route is preparable on host builds only"
        )
    model = _single_layer_fixture(directory)
    cache = _private(directory / "jit-cache")
    # A one-interaction model has no R1 contract, so its fragment names only
    # the state-free M0/R0 operators the capacity direct plan executes.
    fragment = _mh0_fragment(directory, model, cache)
    assert "jit_m0_device_artifact" in fragment
    assert "jit_r0_device_artifact" in fragment
    assert "jit_host_artifact" not in fragment
    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    body = _pair_line(directory, "single-layer.data", model, "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "5 stages" in log
    assert "5 compiled" in log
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


def test_single_layer_staged_admits_a_model_without_an_r1_contract(
    single_layer_staged,
):
    """The operator fragment is the whole admission for a one-interaction model."""

    options = (
        "no_domain_decomposition streamed_edges direct "
        f"{single_layer_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    body = _pair_line(
        single_layer_staged["directory"],
        "single-layer.data",
        single_layer_staged["model"],
        "float32 " + options,
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        single_layer_staged["directory"],
        "cold-repeat",
        body,
        cache=single_layer_staged["cache"],
    )
    assert code == 0, log[-4000:]
    assert "Activated 5 foundation stages" in log
    # A single-interaction dispatch has no R1/M1 stage to load.
    assert "r1_" not in log
    assert "l2_" not in log


def test_single_layer_staged_requires_its_operator_artifacts(tmp_path):
    """Declaring no R1 artifact never admits a one-interaction model alone."""

    model = _single_layer_fixture(tmp_path)
    body = _pair_line(
        tmp_path,
        "single-layer.data",
        model,
        "float32 no_domain_decomposition streamed_edges direct "
        "execution_stage_pipeline staged stage_compile_on_miss yes",
    )
    code, log = _run_lmp(tmp_path, "no-operators", body, cache=tmp_path / "cache")
    assert code != 0
    assert "requires the state-free M0 and R0 artifacts" in log
    assert "Prepared staged mh0 set" not in log


def test_operator_artifacts_without_staged_still_pair_with_their_execution_space(
    tmp_path,
):
    """Only a staged request defers the operator-versus-R1 pairing check."""

    model = _mh0_fixture(tmp_path)
    fragment = _mh0_fragment(tmp_path, model, _private(tmp_path / "fragment-cache"))
    tokens = fragment.split()
    operators = []
    for keyword in ("jit_m0_device_artifact", "jit_m0_device_schedule"):
        index = tokens.index(keyword)
        operators.extend(tokens[index : index + 2])
    body = _pair_line(
        tmp_path,
        "mh0.data",
        model,
        "float32 no_domain_decomposition streamed_edges direct " + " ".join(operators),
    )
    code, log = _run_lmp(tmp_path, "unstaged-operators", body, cache=tmp_path / "cache")
    assert code != 0
    assert "require the R1 artifact of their execution space" in log
    assert "Prepared staged mh0 set" not in log


def test_two_layer_staged_still_requires_its_whole_model_artifact(tmp_path):
    """Operator keywords alone never admit a two-layer staged run."""

    model = _mh0_fixture(tmp_path)
    fragment = _mh0_fragment(tmp_path, model, _private(tmp_path / "fragment-cache"))
    tokens = fragment.split()
    operators = []
    for keyword, arity in (
        ("jit_m0_device_artifact", 1),
        ("jit_m0_device_schedule", 1),
        ("jit_r0_device_artifact", 1),
    ):
        index = tokens.index(keyword)
        operators.extend(tokens[index : index + arity + 1])
    assert "jit_host_artifact" not in operators
    body = _pair_line(
        tmp_path,
        "mh0.data",
        model,
        "float32 no_domain_decomposition streamed_edges direct "
        + " ".join(operators)
        + " execution_stage_pipeline staged stage_compile_on_miss yes",
    )
    code, log = _run_lmp(
        tmp_path, "two-layer-operators", body, cache=tmp_path / "two-cache"
    )
    assert code != 0
    assert "generated whole-model direct artifact" in log
    assert "Prepared staged mh0 set" not in log


def _pair_line_mpi(tmp_path, data, model, options, *, processors="2 1 1"):
    """`_pair_line` on a decomposition grid; `processors` precedes `read_data`."""

    body = _pair_line(tmp_path, data, model, options)
    read_data = f"read_data {tmp_path / data}\n"
    before, after = body.split(read_data)
    return f"{before}processors {processors}\n{read_data}{after}"


def _grid_ranks(grid):
    """Rank count of a `processors` grid string such as `2 1 1`."""

    x, y, z = (int(value) for value in grid.split())
    return x * y * z


def _single_layer_supercell(directory, reps=(4, 4, 4)):
    """The single-layer fixture's cell repeated `reps` times, written beside it."""

    from ase.io import read

    atoms = read(
        directory / "single-layer.data", format="lammps-data", Z_of_type={1: 1, 2: 8}
    )
    name = "single-layer-supercell.data"
    atoms.repeat(reps).write(directory / name, format="lammps-data", masses=True)
    return name


def _two_layer_supercell(directory, reps=(2, 1, 1)):
    """The live two-layer fixture's cell repeated along x, beside it."""

    from ase.io import read

    atoms = read(
        directory / "live-two-layer.data",
        format="lammps-data",
        Z_of_type={1: 1, 2: 8},
    )
    name = "live-two-layer-supercell.data"
    atoms.repeat(reps).write(directory / name, format="lammps-data", masses=True)
    return name


def test_single_layer_staged_message_passing_one_rank_matches_no_domain_decomposition(
    single_layer_staged,
):
    """One rank still carries periodic ghosts; they publish without a decomposition."""

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = single_layer_staged["directory"]
    body = _pair_line(
        directory,
        "single-layer.data",
        single_layer_staged["model"],
        "float32 mpi_message_passing streamed_edges direct "
        f"{single_layer_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes",
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory,
        "message-passing-one-rank",
        body,
        cache=single_layer_staged["cache"],
        launcher=[launcher, "-n", "1"],
    )
    assert code == 0, log[-4000:]
    energies = _thermo_energies(log)
    assert len(energies) == 1
    np.testing.assert_allclose(
        energies[-1], single_layer_staged["energy"], rtol=2e-4, atol=1e-6
    )


def test_single_layer_staged_two_ranks_match_single_rank_and_whole_module(
    single_layer_staged,
):
    """Two ranks under `mpi_message_passing` equal one staged rank and whole-module.

    A rank receives only its owned atoms, so a ghost that sources their edges
    holds force rows this rank publishes for LAMMPS's own reverse
    communication.
    """

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = single_layer_staged["directory"]
    model = single_layer_staged["model"]
    data = _single_layer_supercell(directory)
    staged = (
        "streamed_edges direct "
        f"{single_layer_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    whole = "execution_stage_pipeline whole-module profile speed"
    thermo = "thermo 1\nthermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
    steps = 4
    dynamics = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        f"run {steps}\n"
    )
    dump = "write_dump all custom {name}.dump id fx fy fz modify sort id\n"

    def run(name, options, ranks, tail):
        prefix = "float32 " + options
        body = (
            _pair_line_mpi(directory, data, model, prefix)
            if ranks > 1
            else _pair_line(directory, data, model, prefix)
        )
        code, log = _run_lmp(
            directory,
            name,
            body + thermo + tail,
            cache=single_layer_staged["cache"],
            launcher=[launcher, "-n", str(ranks)],
        )
        assert code == 0, log[-4000:]
        return log

    def forces(name):
        # A parallel `write_dump` writes one file per rank.
        merged = {}
        for part in sorted(directory.glob(f"{name}.*[0-9]")) or [
            directory / f"{name}.dump"
        ]:
            merged.update(_dump_forces(part))
        return merged

    # The module fixture warmed the cache, so both ranks load it and never
    # compile concurrently.
    log_a = run(
        "staged-super-one-rank",
        "no_domain_decomposition " + staged,
        1,
        "run 0\n" + dump.format(name="staged-super-one-rank"),
    )
    log_b = run(
        "staged-super-two-ranks",
        "mpi_message_passing " + staged,
        2,
        "run 0\n" + dump.format(name="staged-super-two-ranks"),
    )
    log_c = run(
        "whole-super-two-ranks",
        "mpi_message_passing " + whole,
        2,
        "run 0\n" + dump.format(name="whole-super-two-ranks"),
    )
    log_d = run(
        "staged-super-steps",
        "mpi_message_passing " + staged,
        2,
        dynamics + dump.format(name="staged-super-steps"),
    )
    log_e = run(
        "whole-super-steps",
        "mpi_message_passing " + whole,
        2,
        dynamics + dump.format(name="whole-super-steps"),
    )

    rows_a, rows_b, rows_c = (
        _thermo_rows(log, columns=9) for log in (log_a, log_b, log_c)
    )
    assert len(rows_a) == len(rows_b) == len(rows_c) == 1
    pe_a, pe_b, pe_c = rows_a[0][1], rows_b[0][1], rows_c[0][1]
    np.testing.assert_allclose(pe_b, pe_a, rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(pe_b, pe_c, rtol=2e-4, atol=1e-6)
    stress_a, stress_b, stress_c = (
        np.array(rows[0][3:]) for rows in (rows_a, rows_b, rows_c)
    )
    np.testing.assert_allclose(stress_b, stress_a, rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(stress_b, stress_c, rtol=2e-4, atol=1e-6)
    forces_a = forces("staged-super-one-rank")
    forces_b = forces("staged-super-two-ranks")
    forces_c = forces("whole-super-two-ranks")
    assert set(forces_b) == set(forces_a) and len(forces_b) == 5 * 4 * 4 * 4
    assert set(forces_c) == set(forces_a)
    for atom, force in forces_a.items():
        np.testing.assert_allclose(
            forces_b[atom], force, rtol=2e-4, atol=1e-6, err_msg=str(atom)
        )
        np.testing.assert_allclose(
            forces_c[atom], force, rtol=2e-4, atol=1e-6, err_msg=str(atom)
        )
    # The FP32 forces of this periodic supercell do not sum to zero to 1e-6 on
    # any route (every repeated cell carries the same rounding), so the
    # two-rank net force is held to the one-rank staged net force.
    np.testing.assert_allclose(
        np.sum(list(forces_b.values()), axis=0),
        np.sum(list(forces_a.values()), axis=0),
        rtol=0,
        atol=1e-6,
    )
    rows_d = _thermo_rows(log_d, columns=9)
    rows_e = _thermo_rows(log_e, columns=9)
    assert len(rows_d) == len(rows_e) == steps + 1
    np.testing.assert_allclose(
        np.array(rows_d)[:, 1:], np.array(rows_e)[:, 1:], rtol=2e-4, atol=1e-6
    )
    forces_d = forces("staged-super-steps")
    forces_e = forces("whole-super-steps")
    assert set(forces_d) == set(forces_e) == set(forces_a)
    for atom, force in forces_d.items():
        np.testing.assert_allclose(
            forces_e[atom], force, rtol=2e-4, atol=1e-6, err_msg=str(atom)
        )


@pytest.mark.parametrize(
    "grid",
    ["2 1 1", "1 2 1", "2 2 1"],
    ids=["grid-2x1x1", "grid-1x2x1", "grid-2x2x1"],
)
def test_two_layer_staged_two_ranks_match_single_rank_and_whole_module(
    live_two_layer_staged,
    grid,
):
    """Two staged ranks reproduce one staged rank and whole-module two ranks.

    The fixture's second layer is scaled 3e6 above the capture model, which is
    the quantity that makes the exchange visible: M3c measured that zeroed
    ghost `h1` rows move one owned per-atom energy by 49.18 eV against a
    per-atom tolerance of 3.4e-3 eV, where the plain capture model moves it by
    about 1e-12 eV. A rank that skips or stales the `h1` forward or `h1_adj`
    reverse exchange therefore leaves this total-energy comparison far outside
    its 2e-4 relative tolerance.
    """

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = live_two_layer_staged["directory"]
    model = live_two_layer_staged["model"]
    data = _two_layer_supercell(directory)
    grid_ranks = _grid_ranks(grid)
    tag = grid.replace(" ", "x")
    staged = (
        "streamed_edges direct "
        f"{live_two_layer_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    whole = (
        "streamed_edges direct "
        f"{live_two_layer_staged['fragment']} "
        "execution_stage_pipeline whole-module profile speed"
    )
    thermo = "thermo 1\nthermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
    steps = 4
    # The fixture's scaled forces are far too large for a 1 fs NVE step; the
    # tiny timestep keeps the trajectory bounded without changing what the
    # repeated evaluations test.
    dynamics = (
        "timestep 0.000001\n"
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        f"run {steps}\n"
    )
    # Net force cancels large components. Preserve all digits before summing.
    dump = "write_dump all custom {name}.dump id fx fy fz modify sort id format float %.17g\n"

    def run(name, options, ranks, tail):
        prefix = "float32 " + options
        body = (
            _pair_line_mpi(directory, data, model, prefix, processors=grid)
            if ranks > 1
            else _pair_line(directory, data, model, prefix)
        )
        code, log = _run_lmp(
            directory,
            name,
            body + thermo + tail,
            cache=live_two_layer_staged["cache"],
            gpus=os.environ.get("SYMMETRIX_LAMMPS_KOKKOS_GPUS", "1"),
            launcher=[launcher, "-n", str(ranks)],
        )
        assert code == 0, log[-4000:]
        return log

    def forces(name):
        # A parallel `write_dump` writes one file per rank.
        merged = {}
        for part in sorted(directory.glob(f"{name}.*[0-9]")) or [
            directory / f"{name}.dump"
        ]:
            merged.update(_dump_forces(part))
        return merged

    log_a = run(
        "live-staged-one-rank",
        "no_domain_decomposition " + staged,
        1,
        "run 0\n" + dump.format(name="live-staged-one-rank"),
    )
    log_b = run(
        f"live-staged-two-ranks-{tag}",
        "mpi_message_passing " + staged,
        grid_ranks,
        "run 0\n" + dump.format(name=f"live-staged-two-ranks-{tag}"),
    )
    log_c = run(
        f"live-whole-two-ranks-{tag}",
        "mpi_message_passing " + whole,
        grid_ranks,
        "run 0\n" + dump.format(name=f"live-whole-two-ranks-{tag}"),
    )
    log_d = run(
        f"live-staged-steps-{tag}",
        "mpi_message_passing " + staged,
        grid_ranks,
        dynamics + dump.format(name=f"live-staged-steps-{tag}"),
    )
    log_e = run(
        f"live-whole-steps-{tag}",
        "mpi_message_passing " + whole,
        grid_ranks,
        dynamics + dump.format(name=f"live-whole-steps-{tag}"),
    )
    rows_a, rows_b, rows_c = (
        _thermo_rows(log, columns=9) for log in (log_a, log_b, log_c)
    )
    assert len(rows_a) == len(rows_b) == len(rows_c) == 1
    pe_a, pe_b, pe_c = rows_a[0][1], rows_b[0][1], rows_c[0][1]
    # The fixture carries the exchange signal: its per-atom energy scale is
    # far above the absolute tolerance, so the total-energy comparisons below
    # are the pin for the exchanged ghost rows.
    assert abs(pe_b) > 1.0e3
    np.testing.assert_allclose(pe_b, pe_a, rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(pe_b, pe_c, rtol=2e-4, atol=1e-6)
    stress_a, stress_b, stress_c = (
        np.array(rows[0][3:]) for rows in (rows_a, rows_b, rows_c)
    )
    np.testing.assert_allclose(stress_b, stress_a, rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(stress_b, stress_c, rtol=2e-4, atol=1e-6)
    forces_a = forces("live-staged-one-rank")
    forces_b = forces(f"live-staged-two-ranks-{tag}")
    forces_c = forces(f"live-whole-two-ranks-{tag}")
    assert set(forces_b) == set(forces_a) and len(forces_b) == 2 * 8
    assert set(forces_c) == set(forces_a)
    for atom, force in forces_a.items():
        np.testing.assert_allclose(
            forces_b[atom], force, rtol=2e-4, atol=1e-6, err_msg=str(atom)
        )
        np.testing.assert_allclose(
            forces_c[atom], force, rtol=2e-4, atol=1e-6, err_msg=str(atom)
        )
    for route in (forces_a, forces_b, forces_c):
        _assert_fp32_net_force(route)
    rows_d = _thermo_rows(log_d, columns=9)
    rows_e = _thermo_rows(log_e, columns=9)
    assert len(rows_d) == len(rows_e) == steps + 1
    np.testing.assert_allclose(
        np.array(rows_d)[:, 1:], np.array(rows_e)[:, 1:], rtol=2e-4, atol=1e-6
    )
    forces_d = forces(f"live-staged-steps-{tag}")
    forces_e = forces(f"live-whole-steps-{tag}")
    assert set(forces_d) == set(forces_e) == set(forces_a)
    for atom, force in forces_d.items():
        np.testing.assert_allclose(
            forces_e[atom], force, rtol=2e-4, atol=1e-6, err_msg=str(atom)
        )


@pytest.mark.parametrize(
    "grid",
    ["2 1 1", "1 2 1", "2 2 1"],
    ids=["grid-2x1x1", "grid-1x2x1", "grid-2x2x1"],
)
def test_two_layer_staged_two_ranks_survive_reneighbor(
    live_two_layer_staged,
    grid,
):
    """Re-neighboring between steps keeps the staged phase state consistent.

    The tiny skin rebuilds the topology on every step, so the feature count and
    the graph token change while the H1 slabs stay live; every recorded step
    must still equal whole-module two ranks.
    """

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = live_two_layer_staged["directory"]
    model = live_two_layer_staged["model"]
    data = _two_layer_supercell(directory)
    tag = grid.replace(" ", "x")
    staged = (
        "streamed_edges direct "
        f"{live_two_layer_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    whole = (
        "streamed_edges direct "
        f"{live_two_layer_staged['fragment']} "
        "execution_stage_pipeline whole-module profile speed"
    )
    steps = 6
    # The scaled live model's forces cannot carry a physical NVE step, so the
    # tiny timestep keeps the atoms bounded and the rebuild is forced every
    # step instead of waiting for a skin crossing. The stale-topology path
    # under test -- a new feature count and graph token while the H1 slabs stay
    # live -- is the same one a skin-driven rebuild takes.
    setup = (
        "timestep 0.000001\nneighbor 0.01 bin\nneigh_modify delay 0 every 1 check no\n"
    )
    thermo = "thermo 1\nthermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
    dynamics = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        f"run {steps}\n"
    )
    # Net force cancels large components. Preserve all digits before summing.
    dump = "write_dump all custom {name}.dump id fx fy fz modify sort id format float %.17g\n"

    def run(name, options):
        body = _pair_line_mpi(
            directory, data, model, "float32 " + options, processors=grid
        )
        code, log = _run_lmp(
            directory,
            name,
            body + setup + thermo + dynamics + dump.format(name=name),
            cache=live_two_layer_staged["cache"],
            gpus=os.environ.get("SYMMETRIX_LAMMPS_KOKKOS_GPUS", "1"),
            launcher=[launcher, "-n", str(_grid_ranks(grid))],
        )
        assert code == 0, log[-4000:]
        return log

    staged_log = run(f"live-staged-reneighbor-{tag}", staged)
    whole_log = run(f"live-whole-reneighbor-{tag}", whole)
    builds = []
    for log in (staged_log, whole_log):
        matches = re.findall(r"Neighbor list builds = (\d+)", log)
        assert matches, "no neighbor build summary in the run log"
        builds.append(int(matches[-1]))
    assert builds[0] > 1 and builds[1] > 1
    rows_d = _thermo_rows(staged_log, columns=9)
    rows_e = _thermo_rows(whole_log, columns=9)
    assert len(rows_d) == len(rows_e) == steps + 1
    np.testing.assert_allclose(
        np.array(rows_d)[:, 1:], np.array(rows_e)[:, 1:], rtol=2e-4, atol=1e-6
    )
    forces_d = _dump_forces(directory / f"live-staged-reneighbor-{tag}.dump")
    forces_e = _dump_forces(directory / f"live-whole-reneighbor-{tag}.dump")
    assert set(forces_d) == set(forces_e)
    for atom, force in forces_d.items():
        np.testing.assert_allclose(
            forces_e[atom], force, rtol=2e-4, atol=1e-6, err_msg=str(atom)
        )


def test_single_layer_staged_refuses_a_tiled_debug_plan(tmp_path):
    """The parse-time tiled-plan refusal still covers a staged single-layer run."""

    model = _single_layer_fixture(tmp_path)
    body = _pair_line(
        tmp_path,
        "single-layer.data",
        model,
        "float32 no_domain_decomposition streamed_edges direct "
        "execution_stage_pipeline staged stage_compile_on_miss yes "
        "_debug_execution_plan mh0-single-layer-tiled-v1",
    )
    code, log = _run_lmp(tmp_path, "tiled", body, cache=tmp_path / "tiled-cache")
    assert code != 0
    assert "fixed-workspace tiled plans" in log
    assert "Prepared staged mh0 set" not in log


def test_single_layer_staged_matches_whole_module_over_steps(single_layer_staged):
    """Energies, forces, and stress track the whole-model evaluator across steps."""

    directory = single_layer_staged["directory"]
    model = single_layer_staged["model"]
    steps = 5
    trailing = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )
    staged_body = _pair_line(
        directory,
        "single-layer.data",
        model,
        "float32 no_domain_decomposition streamed_edges direct "
        f"{single_layer_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes",
    )
    staged_body += trailing.format(name="staged-single-layer")
    code, staged_log = _run_lmp(
        directory, "staged-steps", staged_body, cache=single_layer_staged["cache"]
    )
    assert code == 0, staged_log[-4000:]
    whole_body = _pair_line(
        directory,
        "single-layer.data",
        model,
        "float32 no_domain_decomposition execution_stage_pipeline whole-module profile speed",
    )
    whole_body += trailing.format(name="whole-single-layer")
    code, whole_log = _run_lmp(
        directory, "whole-steps", whole_body, cache=directory / "whole-cache"
    )
    assert code == 0, whole_log[-4000:]
    staged = _thermo_rows(staged_log, columns=9)
    whole = _thermo_rows(whole_log, columns=9)
    assert len(staged) == len(whole) == steps + 1
    for index, (left, right) in enumerate(zip(staged, whole)):
        assert left[0] == right[0], index
        # Energy and fmax, then the six stress components.
        np.testing.assert_allclose(
            np.array(left[1:]),
            np.array(right[1:]),
            rtol=2e-4,
            atol=1e-6,
            err_msg=str(index),
        )
    staged_forces = _dump_forces(directory / "staged-single-layer.dump")
    whole_forces = _dump_forces(directory / "whole-single-layer.dump")
    assert set(staged_forces) == set(whole_forces)
    for atom in sorted(whole_forces):
        staged_force = np.array(staged_forces[atom])
        assert np.all(np.isfinite(staged_force)), (atom, staged_force)
        np.testing.assert_allclose(
            staged_force,
            np.array(whole_forces[atom]),
            rtol=2e-4,
            atol=1e-6,
            err_msg=str(atom),
        )
    # A single-interaction dispatch has no R1/M1 stage to load.
    assert "Activated 5 foundation stages" in staged_log
    assert "r1_" not in staged_log


def test_single_layer_staged_positions_geometry_matches_the_explicit_route(
    single_layer_staged,
):
    """The retained-geometry route reproduces the explicit-edge-geometry route.

    The pair style rebuilds every candidate edge vector each step unless the
    native prepared-positions geometry is current; the default route and the
    `_debug_explicit_edge_geometry yes` escape hatch must agree step by step.
    """

    directory = single_layer_staged["directory"]
    model = single_layer_staged["model"]
    fragment = single_layer_staged["fragment"]
    steps = 5
    trailing = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "fix integrate all nve\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax pxx pyy pzz pyz pxz pxy\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )
    base = (
        "float32 no_domain_decomposition streamed_edges direct "
        f"{fragment} execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    retained_body = _pair_line(directory, "single-layer.data", model, base)
    retained_body += trailing.format(name="retained-geometry")
    code, retained_log = _run_lmp(
        directory, "retained-steps", retained_body, cache=single_layer_staged["cache"]
    )
    assert code == 0, retained_log[-4000:]
    explicit_body = _pair_line(
        directory,
        "single-layer.data",
        model,
        base + " _debug_explicit_edge_geometry yes",
    )
    explicit_body += trailing.format(name="explicit-geometry")
    code, explicit_log = _run_lmp(
        directory, "explicit-steps", explicit_body, cache=single_layer_staged["cache"]
    )
    assert code == 0, explicit_log[-4000:]
    retained = _thermo_rows(retained_log, columns=9)
    explicit = _thermo_rows(explicit_log, columns=9)
    assert len(retained) == len(explicit) == steps + 1
    for index, (left, right) in enumerate(zip(retained, explicit)):
        assert left[0] == right[0], index
        # Energy and fmax, then the six stress components in bar: the two
        # routes build the compact geometry in different arithmetic, so the
        # gate is fp32 round-off on each column's own magnitude.
        np.testing.assert_allclose(
            np.array(left[1:]),
            np.array(right[1:]),
            rtol=2e-3,
            atol=1e-2,
            err_msg=str(index),
        )
    retained_forces = _dump_forces(directory / "retained-geometry.dump")
    explicit_forces = _dump_forces(directory / "explicit-geometry.dump")
    assert set(retained_forces) == set(explicit_forces)
    for atom in sorted(explicit_forces):
        np.testing.assert_allclose(
            np.array(retained_forces[atom]),
            np.array(explicit_forces[atom]),
            rtol=1e-4,
            atol=1e-5,
            err_msg=str(atom),
        )
    # The retained route must have engaged: every evaluated step is either
    # a topology rebuild or a positions-route step, so no step fell back
    # to the explicit edge kernel the geometry-only counter tracks. A
    # disabled route would run that kernel on every non-rebuild step and
    # count it here.
    counters = _route_counters(retained_log)
    assert counters["evaluations"] > counters["rebuilds"]
    assert counters["geometry_only_updates"] == 0


def test_single_layer_staged_positions_geometry_tracks_a_changing_box(
    single_layer_staged,
):
    """The staged route matches the explicit route while the box changes.

    A barostat changes the box every step while `neigh_modify every 5
    delay 0 check no` rebuilds the topology only every five steps, so the
    steps between rebuilds fall back to the explicit edge geometry. The
    default route and the `_debug_explicit_edge_geometry yes` escape hatch
    must agree step by step there, and the geometry-only update counter
    must show that those fallback steps actually ran, so the cell cannot
    pass by never leaving the positions route. The cell passes on the code
    before this wave: the positions-geometry token the route publishes is
    reset inside every native evaluation, so the fallback steps consume
    the fresh edge vectors this comparison pins.
    """

    directory = single_layer_staged["directory"]
    model = single_layer_staged["model"]
    fragment = single_layer_staged["fragment"]
    steps = 10
    trailing = (
        "velocity all create 300.0 4928459 dist gaussian mom yes rot yes\n"
        "neigh_modify every 5 delay 0 check no\n"
        "fix integrate all npt temp 300.0 300.0 0.1 iso 5000.0 5000.0 1.0\n"
        "thermo 1\n"
        "thermo_style custom step pe fmax vol\n"
        f"run {steps}\n"
        "write_dump all custom {name}.dump id fx fy fz modify sort id\n"
    )
    base = (
        "float32 no_domain_decomposition streamed_edges direct "
        f"{fragment} execution_stage_pipeline staged stage_compile_on_miss yes"
    )
    retained_body = _pair_line(directory, "single-layer.data", model, base)
    retained_body += trailing.format(name="retained-box")
    code, retained_log = _run_lmp(
        directory,
        "retained-box-steps",
        retained_body,
        cache=single_layer_staged["cache"],
    )
    assert code == 0, retained_log[-4000:]
    explicit_body = _pair_line(
        directory,
        "single-layer.data",
        model,
        base + " _debug_explicit_edge_geometry yes",
    )
    explicit_body += trailing.format(name="explicit-box")
    code, explicit_log = _run_lmp(
        directory,
        "explicit-box-steps",
        explicit_body,
        cache=single_layer_staged["cache"],
    )
    assert code == 0, explicit_log[-4000:]
    retained = _thermo_rows(retained_log, columns=4)
    explicit = _thermo_rows(explicit_log, columns=4)
    assert len(retained) == len(explicit) == steps + 1
    for index, (left, right) in enumerate(zip(retained, explicit)):
        assert left[0] == right[0], index
        # Energy, fmax, and the box volume: between the five-step rebuilds
        # both routes take the explicit edge geometry, so the gate is the
        # fp32 round-off band of the fixed-box parity cell.
        np.testing.assert_allclose(
            np.array(left[1:]),
            np.array(right[1:]),
            rtol=2e-3,
            atol=1e-2,
            err_msg=str(index),
        )
    volumes = [row[3] for row in retained]
    assert max(volumes) != min(volumes), "the barostat did not move the box"
    # The steps between the rebuilds took the explicit fallback, and at
    # least one evaluated step is a non-rebuild step.
    counters = _route_counters(retained_log)
    assert counters["geometry_only_updates"] > 0
    assert counters["rebuilds"] < counters["evaluations"]
    retained_forces = _dump_forces(directory / "retained-box.dump")
    explicit_forces = _dump_forces(directory / "explicit-box.dump")
    assert set(retained_forces) == set(explicit_forces)
    for atom in sorted(explicit_forces):
        np.testing.assert_allclose(
            np.array(retained_forces[atom]),
            np.array(explicit_forces[atom]),
            rtol=1e-4,
            atol=1e-5,
            err_msg=str(atom),
        )


def test_single_layer_staged_warm_run_uses_the_user_cache(single_layer_staged):
    directory = single_layer_staged["directory"]
    body = _pair_line(
        directory,
        "single-layer.data",
        single_layer_staged["model"],
        "float32 no_domain_decomposition streamed_edges direct "
        f"{single_layer_staged['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes",
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "warm", body, cache=single_layer_staged["cache"])
    assert code == 0, log[-4000:]
    assert "5 stages" in log
    assert "0 compiled" in log
    assert "5 user-cache" in log
    assert "Activated 5 foundation stages" in log
    energies = _thermo_energies(log)
    assert energies[-1] == _same_route_energy(single_layer_staged["energy"])


def _rank2_macefield_json(directory):
    """The generated rank-2 MACEField model of `test_pair_symmetrix_macefield.py`.

    That module skips without the LAMMPS Python module, so its builder is
    repeated here. The AlN cluster it is compared on is written beside the
    model as `aln.data`.
    """

    # `symmetrix` is imported before `e3nn`: `e3nn.o3` loads a torch checkpoint
    # at import, and that load fails under the weights-only default unless
    # `symmetrix` was imported first.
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
            hidden_irreps=o3.Irreps("4x0e+4x1o+4x2e"),
            MLP_irreps=o3.Irreps("16x0e"),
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
    model_path = directory / "macefield.json"
    model_path.write_text(json.dumps(data))
    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.set_pbc(False)
    atoms.center(vacuum=6.0)
    atoms.write(directory / "aln.data", format="lammps-data", masses=True)
    return model_path


@pytest.fixture(scope="module")
def staged_macefield(tmp_path_factory):
    """The generated MACEField model with the staged pair-style fragment."""

    directory = tmp_path_factory.mktemp("staged-macefield")
    model = _rank2_macefield_json(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
    }


def test_macefield_staged_refuses_mpi_message_passing_by_name(staged_macefield):
    """The rank policy refuses at `pair_coeff`, before any stage is resolved."""

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = staged_macefield["directory"]
    body = _pair_line_mpi(
        directory,
        "aln.data",
        staged_macefield["model"],
        "float32 electric_field 0.01 0.0 0.0 mpi_message_passing streamed_edges "
        "direct "
        f"{staged_macefield['fragment']} "
        "execution_stage_pipeline staged stage_compile_on_miss yes",
    )
    code, log = _run_lmp(
        directory,
        "macefield-two-ranks",
        body,
        cache=staged_macefield["cache"],
        launcher=[launcher, "-n", "2"],
    )
    assert code != 0
    assert "MACEField models under mpi_message_passing" in log
    assert "Prepared staged mh0 set" not in log
    assert "staged mh0 resolution failed" not in log
