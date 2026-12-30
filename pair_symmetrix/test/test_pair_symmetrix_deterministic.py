"""The LAMMPS spelling of the staged deterministic switch.

``pair_style symmetrix/mace/kk execution_stage_pipeline staged
execution_deterministic yes`` sets the native stage-set request's
``deterministic`` flag, and the resolver overlays the ``deterministic``
variant of every reverse radial stage the model's stage order declares
(``r0_reverse``, and ``r1_reverse`` for a two-layer model) on top of the
admitted stage recipe; the recipe's other variants stay. Ten ``run 0``
evaluations of one configuration are bitwise in energy, forces and virial.
The default ``no`` changes nothing: without the switch the recorded variants
are the defaults. Every arm the route does not serve refuses by name, each
message naming ``execution_deterministic``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent
SYMMETRIX_TEST_DIRECTORY = TEST_DIRECTORY.parents[1] / "symmetrix" / "test"

if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))

from test_pair_symmetrix_stage_pipeline import (  # noqa: E402
    _backend_staged_target,
    _dump_forces,
    _mh0_fixture,
    _mh0_fragment,
    _mh1_fixture,
    _pair_line,
    _pair_line_mpi,
    _private,
    _rank2_macefield_json,
    _run_lmp,
    _single_layer_fixture,
    _stage_cache_artifacts_dir,
    _thermo_rows,
)

EVALUATIONS = 10
THERMO_COLUMNS = 9
MH0_STAGE_ORDER = {
    "r0_forward",
    "m0_forward",
    "r1_forward",
    "m1_forward",
    "readout",
    "m1_reverse",
    "r1_reverse",
    "m0_reverse",
    "r0_reverse",
}
SINGLE_LAYER_STAGE_ORDER = {
    "r0_forward",
    "m0_forward",
    "readout",
    "m0_reverse",
    "r0_reverse",
}


def _deterministic_options(fragment):
    return (
        "no_domain_decomposition streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline staged execution_deterministic yes "
        "stage_compile_on_miss yes"
    )


def _default_options(fragment):
    return (
        "no_domain_decomposition streamed_edges direct "
        f"{fragment} "
        "execution_stage_pipeline staged stage_compile_on_miss yes"
    )


def _recorded_stage_variants(cache):
    """The variant each resolved stage recorded in the user cache."""

    artifacts = _stage_cache_artifacts_dir(cache)
    assert artifacts.is_dir(), f"no stage artifacts under {artifacts}"
    variants = {}
    for entry in sorted(artifacts.iterdir()):
        if not entry.is_dir():
            continue
        manifest = json.loads((entry / "manifest.json").read_text())
        if manifest.get("format") != "symmetrix-stage-source-manifest/1":
            continue
        record = manifest.get("provenance", {})
        stage = record.get("stage")
        variant = record.get("variant")
        if isinstance(stage, str) and isinstance(variant, str):
            variants[stage] = variant
    assert variants, f"no stage manifests under {artifacts}"
    return variants


def _maceles_model_path(directory):
    """The MACELES model of the calculator switch tests, for the pair style."""

    if str(SYMMETRIX_TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SYMMETRIX_TEST_DIRECTORY))
    try:
        from test_staged_les_d3 import _mace_les_model
    except Exception as error:  # torch and mace are fixture prerequisites
        pytest.skip(f"the MACELES fixture builder is unavailable: {error}")
    path = directory / "maceles.json"
    path.write_text(json.dumps(_mace_les_model(), separators=(",", ":")))
    return path


def _keyword_only_input(options):
    """A minimal script whose `pair_style` line is the whole input."""

    return "\n".join(
        [
            "units metal",
            "atom_style atomic",
            "region box block 0 4 0 4 0 4",
            "create_box 1 box",
            "mass 1 1.0",
            f"pair_style symmetrix/mace/kk {options}",
            "",
        ]
    )


@pytest.fixture(scope="module")
def deterministic_two_layer(tmp_path_factory):
    """A cold one-rank staged run with the switch on the two-layer model."""

    directory = tmp_path_factory.mktemp("deterministic-two-layer")
    model = _mh0_fixture(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    options = _deterministic_options(fragment)
    body = _pair_line(directory, "mh0.data", model, "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "9 stages" in log
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
        "options": options,
    }


@pytest.fixture(scope="module")
def default_two_layer(tmp_path_factory):
    """The same two-layer staged run without the switch (the default `no`)."""

    directory = tmp_path_factory.mktemp("default-two-layer")
    model = _mh0_fixture(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    options = _default_options(fragment)
    body = _pair_line(directory, "mh0.data", model, "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
        "options": options,
    }


@pytest.fixture(scope="module")
def deterministic_single_layer(tmp_path_factory):
    """A cold one-rank staged run with the switch on the single-layer model."""

    if os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(
        ("cuda", "hip", "rocm", "dtk")
    ):
        pytest.skip(
            "the device fragment preparation requires an Execution R1 "
            "contract, and a single-layer model has none; the single-layer "
            "staged route is preparable on host builds only"
        )
    directory = tmp_path_factory.mktemp("deterministic-single-layer")
    model = _single_layer_fixture(directory)
    cache = _private(directory / "jit-cache")
    fragment = _mh0_fragment(directory, model, cache)
    options = _deterministic_options(fragment)
    body = _pair_line(directory, "single-layer.data", model, "float32 " + options)
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(directory, "cold", body, cache=cache)
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "5 stages" in log
    return {
        "directory": directory,
        "model": model,
        "cache": cache,
        "fragment": fragment,
        "options": options,
    }


def test_lammps_deterministic_switch_is_bitwise(deterministic_two_layer):
    """Ten `run 0` evaluations are bitwise in energy, forces and virial."""

    directory = deterministic_two_layer["directory"]
    body = _pair_line(
        directory,
        "mh0.data",
        deterministic_two_layer["model"],
        "float32 " + deterministic_two_layer["options"],
    )
    body += "thermo 1\nthermo_style custom step pe fmax pxx pyy pzz pxy pxz pyz\n"
    for evaluation in range(EVALUATIONS):
        body += (
            "run 0\n"
            f"write_dump all custom det-eval-{evaluation}.dump id fx fy fz "
            "modify sort id\n"
        )
    code, log = _run_lmp(
        directory, "deterministic-bitwise", body, cache=deterministic_two_layer["cache"]
    )
    assert code == 0, log[-4000:]
    rows = _thermo_rows(log, columns=THERMO_COLUMNS)
    assert len(rows) == EVALUATIONS, log[-4000:]
    for row in rows:
        assert np.all(np.isfinite(row)), row
    reference_row = rows[0]
    for index, row in enumerate(rows):
        assert row == reference_row, (index, row, reference_row)
    frames = [
        _dump_forces(directory / f"det-eval-{evaluation}.dump")
        for evaluation in range(EVALUATIONS)
    ]
    reference = frames[0]
    for atom, force in reference.items():
        assert np.all(np.isfinite(force)), (atom, force)
    for index, frame in enumerate(frames):
        assert set(frame) == set(reference), index
        for atom in sorted(reference):
            np.testing.assert_array_equal(
                np.array(frame[atom]),
                np.array(reference[atom]),
                err_msg=f"evaluation {index}, atom {atom}",
            )
    # The switch selected the deterministic reverse variants end to end,
    # and nothing else moved: the overlay touches only the reverse radial
    # stages the model's stage order declares.
    variants = _recorded_stage_variants(deterministic_two_layer["cache"])
    assert set(variants) == MH0_STAGE_ORDER
    assert variants["r0_reverse"] == "deterministic"
    assert variants["r1_reverse"] == "deterministic"
    others = {
        variant
        for stage, variant in variants.items()
        if stage not in ("r0_reverse", "r1_reverse")
    }
    assert "deterministic" not in others
    if _backend_staged_target() == "host":
        # The recipe's other variants stay: the host R1 forward default.
        assert variants["r1_forward"] == "eb_tiled"


def test_lammps_deterministic_switch_serves_single_layer(deterministic_single_layer):
    """The overlay names no `r1_reverse` on a single-layer model."""

    directory = deterministic_single_layer["directory"]
    body = _pair_line(
        directory,
        "single-layer.data",
        deterministic_single_layer["model"],
        "float32 " + deterministic_single_layer["options"],
    )
    body += "thermo 1\nthermo_style custom step pe\nrun 0\n"
    code, log = _run_lmp(
        directory,
        "deterministic-single-layer",
        body,
        cache=deterministic_single_layer["cache"],
    )
    assert code == 0, log[-4000:]
    assert "Prepared staged mh0 set" in log
    assert "5 stages" in log
    assert "Activated 5 foundation stages" in log
    # A single-interaction dispatch has no R1 stage to load or to name.
    assert "r1_" not in log
    variants = _recorded_stage_variants(deterministic_single_layer["cache"])
    assert set(variants) == SINGLE_LAYER_STAGE_ORDER
    assert variants["r0_reverse"] == "deterministic"
    assert "r1_reverse" not in variants


def test_lammps_deterministic_switch_refuses_by_name(deterministic_two_layer, tmp_path):
    """Each refused arm names `execution_deterministic` and fails the run."""

    # `yes` without `execution_stage_pipeline staged`.
    body = _keyword_only_input("no_domain_decomposition execution_deterministic yes")
    code, log = _run_lmp(tmp_path, "det-without-staged", body, cache=tmp_path / "cache")
    assert code != 0
    assert "execution_deterministic" in log
    assert "requires execution_stage_pipeline staged" in log

    # A value other than `yes` or `no`.
    body = _keyword_only_input(
        "no_domain_decomposition execution_stage_pipeline staged "
        "execution_deterministic maybe"
    )
    code, log = _run_lmp(tmp_path, "det-bad-value", body, cache=tmp_path / "cache")
    assert code != 0
    assert "execution_deterministic requires yes or no" in log

    # Two ranks: refused at the keyword, before any stage is resolved.
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no MPI launcher is available")
    directory = deterministic_two_layer["directory"]
    body = _pair_line_mpi(
        directory,
        "mh0.data",
        deterministic_two_layer["model"],
        "float32 mpi_message_passing streamed_edges direct "
        f"{deterministic_two_layer['fragment']} "
        "execution_stage_pipeline staged execution_deterministic yes "
        "stage_compile_on_miss yes",
    )
    code, log = _run_lmp(
        directory,
        "det-two-ranks",
        body,
        cache=deterministic_two_layer["cache"],
        launcher=[launcher, "-n", "2"],
    )
    assert code != 0, log[-4000:]
    assert "execution_deterministic" in log
    assert "requires one rank" in log
    assert "Prepared staged mh0 set" not in log

    # An MH1 family model.
    mh1_model = _mh1_fixture(tmp_path)
    body = _pair_line(
        tmp_path,
        "mh1.data",
        mh1_model,
        "float32 no_domain_decomposition execution_stage_pipeline staged "
        "execution_deterministic yes",
    )
    code, log = _run_lmp(tmp_path, "det-mh1", body, cache=tmp_path / "det-mh1-cache")
    assert code != 0
    assert "execution_deterministic" in log
    assert "MACE_Nonlinear" in log
    assert "Prepared staged mh1 set" not in log

    # MACEField.
    field_model = _rank2_macefield_json(tmp_path)
    body = _pair_line(
        tmp_path,
        "aln.data",
        field_model,
        "float32 no_domain_decomposition electric_field 0.01 0.0 0.0 "
        "streamed_edges direct execution_stage_pipeline staged "
        "execution_deterministic yes",
    )
    code, log = _run_lmp(tmp_path, "det-macefield", body, cache=tmp_path / "det-field")
    assert code != 0, log[-2000:]
    assert "execution_deterministic" in log
    assert "MACEField" in log
    assert "Prepared staged mh0 set" not in log

    # MACELES.
    les_directory = tmp_path / "maceles"
    les_directory.mkdir()
    les_model = _maceles_model_path(les_directory)
    # The two-layer H/O cell of the MH0 fixture drives the pair_coeff; the
    # refusal fires at the staged admission, before any type mapping.
    _mh0_fixture(les_directory)
    body = _pair_line(
        les_directory,
        "mh0.data",
        les_model,
        "float32 no_domain_decomposition streamed_edges direct "
        "execution_stage_pipeline staged execution_deterministic yes",
    )
    code, log = _run_lmp(
        les_directory, "det-maceles", body, cache=les_directory / "det-les-cache"
    )
    assert code != 0, log[-2000:]
    assert "execution_deterministic" in log
    assert "MACELES" in log
    assert "Prepared staged mh0 set" not in log


def test_lammps_deterministic_switch_is_off_by_default(default_two_layer):
    """Without the switch the recorded variants are the defaults."""

    variants = _recorded_stage_variants(default_two_layer["cache"])
    assert set(variants) == MH0_STAGE_ORDER
    assert "deterministic" not in set(variants.values())
    if _backend_staged_target() == "host":
        assert variants["r0_reverse"] == "baseline"
        assert variants["r1_reverse"] == "eb_tiled"
    else:
        assert variants["r0_reverse"] == "baseline"
        assert variants["r1_reverse"] == "packed_edge"
