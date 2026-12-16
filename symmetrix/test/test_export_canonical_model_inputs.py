"""Contracts for the release canonical model-input exporter.

The exporter is the only supported producer of the canonical model JSON that
the foundation operator manifest pins.  It must apply each model's declared
compact-radial export configuration and keep models without one at the
extractor defaults.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "export_canonical_model_inputs.py"
SUPPORT_MANIFEST = ROOT / "benchmarks" / "foundation_model_support_manifest.json"


@pytest.fixture(scope="module")
def exporter():
    spec = importlib.util.spec_from_file_location(
        "export_canonical_model_inputs", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_canonical_mh0_release_row_selects_the_r1_grid():
    manifest = json.loads(SUPPORT_MANIFEST.read_text(encoding="utf-8"))
    configured = {
        row["id"]: row["canonical_export"]
        for row in manifest["models"]
        if "canonical_export" in row
    }

    assert configured == {
        "mace-mpa-0-medium": {
            "r1_num_spline_points": 1024,
            "spline_grid_min": 0.5,
        }
    }


def _fake_export_data():
    return {"atomic_numbers": [1, 6], "model_type": "MACE", "num_channels": 4}


def _fake_row(data):
    raw = (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    return {
        "model_json": "nested/model.json",
        "model_json_sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "expansion": "universal",
    }


def _run_export(exporter, monkeypatch, tmp_path, canonical_export):
    data = _fake_export_data()
    row = _fake_row(data)
    support = {
        "mace-test": {
            "filename": "model.model",
            **(
                {}
                if canonical_export is None
                else {"canonical_export": canonical_export}
            ),
        }
    }
    calls = []

    monkeypatch.setattr(exporter, "_prebuilt_models", lambda: {"mace-test": row})
    monkeypatch.setattr(exporter, "_support_models", lambda: support)
    monkeypatch.setattr(exporter, "_download", lambda model, destination: None)
    monkeypatch.setattr(
        exporter,
        "_export",
        lambda checkpoint, options: calls.append(options) or data,
    )

    output = tmp_path / "out"
    assert (
        exporter.main(
            [
                "--output",
                str(output),
                "--model",
                "mace-test",
                "--checkpoint-root",
                str(tmp_path),
            ]
        )
        == 0
    )

    release = json.loads((output / "release-inputs.json").read_text())
    assert calls == [canonical_export or {}]
    assert release["models"] == [
        {
            "id": "mace-test",
            "model_json": "nested/model.json",
            "model_json_sha256": row["model_json_sha256"],
            "atomic_numbers": [1, 6],
            "expansion": "universal",
        }
    ]
    assert (output / "nested/model.json").read_bytes() == (
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def test_exporter_threads_declared_canonical_export_controls(
    exporter, monkeypatch, tmp_path
):
    _run_export(
        exporter,
        monkeypatch,
        tmp_path,
        {"r1_num_spline_points": 1024, "spline_grid_min": 0.5},
    )


def test_exporter_keeps_extractor_defaults_without_configuration(
    exporter, monkeypatch, tmp_path
):
    _run_export(exporter, monkeypatch, tmp_path, None)
