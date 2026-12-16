from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


GENERATOR_PATH = (
    Path(__file__).resolve().parents[2] / "tools" / "generate_oracle_corpus.py"
)
SPEC = importlib.util.spec_from_file_location("generate_oracle_corpus", GENERATOR_PATH)
assert SPEC is not None and SPEC.loader is not None
generator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = generator
SPEC.loader.exec_module(generator)


def test_case_matrix_covers_48_atom_geometries_precisions_and_special_channels():
    cases = generator.case_specs()

    assert len(cases) == 10
    assert len({case.name for case in cases}) == 10
    neutral = [case for case in cases if case.channel == "singlet"]
    assert len(neutral) == 6
    assert {(case.atoms, case.geometry, case.dtype) for case in neutral} == {
        (48, geometry, dtype)
        for geometry in ("bulk", "slab", "molecule")
        for dtype in ("float32", "float64")
    }
    special = [case for case in cases if case.channel != "singlet"]
    assert {(case.channel, case.dtype) for case in special} == {
        (channel, dtype)
        for channel in ("charged_triplet", "field")
        for dtype in ("float32", "float64")
    }
    assert all(case.atoms == 48 and case.geometry == "molecule" for case in special)


@pytest.mark.parametrize("atoms", [48])
@pytest.mark.parametrize(
    ("geometry", "pbc"),
    [
        ("bulk", (True, True, True)),
        ("slab", (True, True, False)),
        ("molecule", (False, False, False)),
    ],
)
def test_water_geometry_builds_requested_cell_and_atom_count(atoms, geometry, pbc):
    structure = generator.water_geometry(atoms, geometry)

    assert structure["numbers"].shape == (atoms,)
    assert structure["positions"].shape == (atoms, 3)
    assert structure["cell"].shape == (3, 3)
    assert tuple(structure["pbc"]) == pbc
    assert np.count_nonzero(structure["numbers"] == 8) == atoms // 3
    assert np.count_nonzero(structure["numbers"] == 1) == 2 * atoms // 3
    assert np.isfinite(structure["positions"]).all()
    assert np.all(
        np.linalg.norm(structure["positions"][1:] - structure["positions"][:-1], axis=1)
        > 0.5
    )


def test_molecule_geometry_is_centered_for_bounded_evaluation_cell():
    structure = generator.water_geometry(48, "molecule")
    positions = structure["positions"]

    np.testing.assert_allclose(
        (positions.min(axis=0) + positions.max(axis=0)) / 2.0,
        np.zeros(3),
        rtol=0.0,
        atol=1.0e-12,
    )
    assert np.max(np.abs(positions)) < 10.0


def test_bounded_nonperiodic_neighborhood_preserves_graph_and_input_cell():
    edges = np.array([[0, 1], [1, 0]])
    shifts = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
    unit_shifts = np.zeros((2, 3), dtype=np.int32)
    original_cell = np.diag([24.8, 18.4, 18.4])

    def upstream(**kwargs):
        kwargs["cell"][:] = np.eye(3) * 140.0
        return edges, shifts, unit_shifts, kwargs["cell"]

    wrapped = generator.bounded_nonperiodic_neighborhood(upstream)
    actual = wrapped(cell=original_cell.copy())

    assert actual[0] is edges
    assert actual[1] is shifts
    assert actual[2] is unit_shifts
    np.testing.assert_array_equal(actual[3], original_cell)


def test_stage_record_stores_small_float64_arrays_with_digest_and_summary():
    values = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)

    record = generator.stage_record("density", values, atol=2.0e-5)

    assert record["storage"] == "array"
    assert record["array_key"] == "stage__density"
    assert record["dtype"] == "float64"
    assert record["shape"] == [2, 2]
    assert record["atol"] == 2.0e-5
    assert (
        record["sha256"]
        == hashlib.sha256(
            np.ascontiguousarray(values, dtype="<f8").tobytes()
        ).hexdigest()
    )
    assert record["summary"] == {
        "min": -2.0,
        "max": 4.0,
        "mean": 1.5,
        "l2_norm": pytest.approx(np.sqrt(30.0)),
    }


def test_stage_record_uses_digest_and_summary_above_50_kb():
    values = np.zeros(6_401, dtype=np.float64)

    record = generator.stage_record("readout_input", values, atol=1.0e-4)

    assert values.nbytes > 50_000
    assert record["storage"] == "sha256-summary"
    assert "array_key" not in record


def _load_foundation_generator():
    path = GENERATOR_PATH.with_name("foundation_oracle.py")
    spec = importlib.util.spec_from_file_location("foundation_oracle", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(GENERATOR_PATH.parent))
    spec.loader.exec_module(module)
    return module


def test_foundation_case_matrix_uses_real_omat0_mh1_and_mpa0_checkpoints():
    foundation = _load_foundation_generator()

    cases = foundation.case_specs()

    assert [(case.name, case.atoms, case.geometry, case.dtype) for case in cases] == [
        ("water48_bulk_omat0_mh1_float64", 48, "bulk", "float64"),
        ("water48_bulk_mpa0_float64", 48, "bulk", "float64"),
    ]
    assert [case.family for case in cases] == ["omat0_mh1", "mpa0"]
    assert cases[0].head == "omat_pbe"
    assert cases[1].head is None


def test_foundation_exports_use_qualified_high_resolution_grids():
    foundation = _load_foundation_generator()

    assert foundation.export_options("omat0_mh1") == {
        "head": "omat_pbe",
        "num_spline_points": 4096,
    }
    assert foundation.export_options("mpa0") == {
        "species": [1, 8],
        "num_spline_points": 4096,
        "r1_num_spline_points": 4096,
    }


def test_macefield_case_matrix_covers_zero_and_point_one_field():
    foundation = _load_foundation_generator()

    cases = foundation.macefield_case_specs()

    assert [
        (case.name, case.atoms, case.geometry, case.dtype, case.electric_field)
        for case in cases
    ] == [
        (
            "water48_bulk_macefield_zero_float64",
            48,
            "bulk",
            "float64",
            (0.0, 0.0, 0.0),
        ),
        (
            "water48_bulk_macefield_field0p1_float64",
            48,
            "bulk",
            "float64",
            (0.1, 0.0, 0.0),
        ),
    ]
    assert all(case.family == "macefield" for case in cases)
    assert all(case.head == "mp-dielectric" for case in cases)
    assert foundation.MACEFIELD_UPSTREAM_COMMIT == (
        "136e4ef040d7c51a5b051a7a609ffb1f29307478"
    )


def test_macefield_export_uses_universal_checkpoint_with_water_species():
    foundation = _load_foundation_generator()

    assert foundation.export_options("macefield") == {
        "species": [1, 8],
        "head": "mp-dielectric",
        "num_spline_points": 4096,
    }
    checkpoint = foundation._CHECKPOINTS["macefield"]
    assert checkpoint["model_type"] == "MACEField"
    assert checkpoint["sha256"] == (
        "f92e043aaf2cd8879919db8452503553fe7b608cb749d8d169dd96d4aa094aa2"
    )


def test_macefield_writer_creates_only_the_two_new_cases(tmp_path, monkeypatch):
    path = GENERATOR_PATH.with_name("generate_macefield_oracle.py")
    spec = importlib.util.spec_from_file_location("generate_macefield_oracle", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(GENERATOR_PATH.parent))
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "_upstream_metadata",
        lambda source: {
            "mace_field_commit": "136e4ef040d7c51a5b051a7a609ffb1f29307478"
        },
    )
    output = tmp_path / "corpus"
    model_output = tmp_path / "macefield.json"
    monkeypatch.setattr(
        module,
        "export_model",
        lambda family, checkpoint, destination: {
            "family": family,
            "model_sha256": "a" * 64,
            "compact_model_sha256": "b" * 64,
        },
    )

    def capture(case_spec, **kwargs):
        return (
            {"name": case_spec.name},
            {"energy": np.asarray(0.0)},
            {
                "model_sha256": "a" * 64,
                "compact_model_sha256": "b" * 64,
                "dtype": case_spec.dtype,
                "atoms": case_spec.atoms,
                "directed_edges": 1,
            },
        )

    monkeypatch.setattr(module, "capture_case", capture)

    assert (
        module.main(
            [
                "--oracle-mace-field",
                str(tmp_path),
                "--checkpoint",
                str(tmp_path / "checkpoint.model"),
                "--model-output",
                str(model_output),
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )

    regeneration = json.loads((output / "regeneration.json").read_text())
    assert set(regeneration["cases"]) == {
        "water48_bulk_macefield_zero_float64",
        "water48_bulk_macefield_field0p1_float64",
    }
    assert regeneration["upstream"]["mace_field_commit"] == (
        "136e4ef040d7c51a5b051a7a609ffb1f29307478"
    )
    assert not model_output.exists()
