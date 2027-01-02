import hashlib
import json
import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from scipy.interpolate import CubicSpline

from symmetrix import mp0
from symmetrix.cli.main import main
from symmetrix.spline_check import check_splines


@pytest.fixture
def compact_model(tmp_path):
    network = {
        "shape": [1, 1],
        "weights": [[1.0]],
        "activation": "silu",
        "activation_scale": 1.0,
    }
    radial = {
        "spline_grid_min": 1e-12,
        "num_spline_points": 16,
        "num_spline_points_by_interaction": {"0": 16, "1": 32},
        "basis": {"type": "bessel", "weights": [2.0], "prefactor": 1.0},
        "cutoff": {"type": "polynomial", "r_max": 4.0, "p": 2},
        "distance_transform": {"type": "none"},
        "networks": {"R0": network, "R1": network},
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"atomic_numbers": [1, 8], "compact_radial": radial}))
    return path


def test_structure_set_checks_only_occupied_pairs_and_periodic_images(
    tmp_path, compact_model, capsys
):
    trajectory = tmp_path / "trajectory.extxyz"
    write(
        trajectory,
        [
            Atoms("HO", positions=[[0, 0, 0], [6, 0, 0]]),
            Atoms("OH", positions=[[0, 0, 0], [9, 0, 0]], cell=[10] * 3, pbc=True),
        ],
    )
    second = tmp_path / "second.xyz"
    write(second, Atoms("HH", positions=[[0, 0, 0], [1.25, 0, 0]]))
    args = ["check-splines", str(compact_model), str(trajectory), str(second), "--json"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 3
    assert report["directed_edges"] == 4
    assert [entry["species"] for entry in report["pairs"]] == [["H", "H"], ["H", "O"]]
    networks = report["pairs"][1]["networks"]
    assert networks["R1"]["points"] == 32
    actual = networks["R0"]["actual"]
    assert actual["distance"] == pytest.approx(1.0)
    assert actual["frame"] == 1
    assert actual["file"] == str(trajectory)
    assert sorted(actual["atoms"]) == [0, 1]

    def analytic(r):
        u = r / 4
        return np.sin(2 * r) / r * (1 - 6 * u**2 + 8 * u**3 - 3 * u**4)

    grid = np.linspace(1e-12, 4, 16)
    spline = CubicSpline(grid, analytic(grid), bc_type=("not-a-knot", "clamped"))
    exact_slope = (analytic(1 + 1e-6) - analytic(1 - 1e-6)) / 2e-6
    assert actual["max_derivative_error"] == pytest.approx(
        abs(spline(1, 1) - exact_slope)
    )
    assert (
        main(
            [
                *args,
                "--num-spline-points",
                "64",
                "--r1-spline-points",
                "128",
                "--max-derivative-error",
                "0",
            ]
        )
        == 1
    )
    refined = json.loads(capsys.readouterr().out)
    assert refined["exceeds_limit"]
    assert refined["pairs"][1]["networks"]["R1"]["points"] == 128
    assert refined["max_derivative_error"] < report["max_derivative_error"]


def test_unsupported_species_and_empty_graph(tmp_path, compact_model):
    path = tmp_path / "frame.xyz"
    write(path, Atoms("C"))
    with pytest.raises(ValueError, match="unsupported atomic numbers"):
        check_splines(compact_model, [path])
    write(path, Atoms("H"))
    report = check_splines(compact_model, [path])
    assert report["pairs"] == []
    assert report["directed_edges"] == 0


def test_warning_uses_radial_weights_and_excludes_agnesi(monkeypatch, compact_model):
    radial = json.loads(compact_model.read_text())["compact_radial"]

    digest = hashlib.sha256(np.array([1.0], dtype="<f4").tobytes()).hexdigest()
    monkeypatch.setitem(mp0._MP0_RADIAL_WEIGHTS, digest, "Medium")
    with pytest.warns(UserWarning, match="MACE-MP-0 Medium.*MP-0b3"):
        mp0.warn_if_mp0(radial)
    radial["distance_transform"]["type"] = "agnesi"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mp0.warn_if_mp0(radial)
