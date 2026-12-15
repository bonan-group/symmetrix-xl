from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from symmetrix.cli.main import main


CORPUS_ROOT = Path(__file__).parent / "data" / "oracle"


def test_oracle_list_json_returns_the_committed_case_index(capsys):
    code = main(["oracle", "list", "--corpus-root", str(CORPUS_ROOT), "--json"])

    streams = capsys.readouterr()
    assert code == 0
    assert streams.err == ""
    cases = json.loads(streams.out)
    assert len(cases) == 17
    by_name = {case["name"]: case for case in cases}
    assert by_name["water48_bulk_singlet_float64"] == {
        "name": "water48_bulk_singlet_float64",
        "family": "MACE_Polar",
        "dtype": "float64",
        "atoms": 48,
        "directed_edges": 624,
        "cutoff": 4.0,
    }


def test_oracle_show_json_returns_manifest_and_reference_arrays(capsys):
    code = main(
        [
            "oracle",
            "show",
            "--case",
            "water48_bulk_singlet_float64",
            "--corpus-root",
            str(CORPUS_ROOT),
            "--json",
        ]
    )

    streams = capsys.readouterr()
    assert code == 0
    assert streams.err == ""
    document = json.loads(streams.out)
    assert document["manifest"]["name"] == "water48_bulk_singlet_float64"
    arrays = document["arrays"]
    assert arrays["energy"] == -252.37507134778346
    assert arrays["forces"][0][0] == 0.014451877158973093
    assert np.asarray(arrays["forces"]).shape == (48, 3)
    assert np.asarray(arrays["positions"]).shape == (48, 3)
    assert arrays["model_sha256"] == document["manifest"]["model_sha256"]
    assert "stage__readout_output" in arrays


def test_oracle_show_json_rejects_an_unknown_case(capsys):
    code = main(
        [
            "oracle",
            "show",
            "--case",
            "absent",
            "--corpus-root",
            str(CORPUS_ROOT),
            "--json",
        ]
    )

    streams = capsys.readouterr()
    assert code == 2
    assert "absent" in streams.err
    assert streams.out == ""
