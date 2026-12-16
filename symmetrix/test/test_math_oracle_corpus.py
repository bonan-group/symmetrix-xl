"""Tests for the math-oracle corpus schema and loader."""

from __future__ import annotations

import builtins
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from math_oracle_harness import PIN_TOLERANCE
from symmetrix.oracle import (
    MATH_REGENERATION_SCHEMA,
    MATH_SCHEMA,
    OracleValidationError,
    load_math_oracle_case,
    math_required_tap_names,
    validate_math_oracle_corpus,
)


PROPERTY_SHAPES = {
    "energy": (),
    "energies": (2,),
    "forces": (2, 3),
    "stress": (3, 3),
    "node_energies": (2,),
}

COMMON_TAP_SHAPES = {
    "node_attrs": (2, 2),
    "node_e0": (2,),
    "node_feats_embedding": (2, 2),
    "edge_vectors": (4, 3),
    "edge_lengths": (4, 1),
    "radial_cutoff": (4, 1),
    "edge_attrs": (4, 2),
    "edge_feats": (4, 3),
    "node_feats_out": (2, 2),
}

LAYER_TAP_SHAPES = {
    "readout_output_{i}": (2,),
    "linear_up_{i}": (2, 2),
    "tp_weights_{i}": (4, 2),
    "mji_{i}": (4, 2),
    "message_{i}": (2, 2),
    "linear_message_{i}": (2, 2),
    "normalized_message_{i}": (2, 2),
    # nonlinear blocks take `sc` without node attributes instead of `skip_tp`
    "skip_tp_{i}": (2, 2),
    "sc_{i}": (2, 2),
    "interaction_output_{i}": (2, 2, 1),
    "contraction_{i}": (2, 2),
    "product_output_{i}": (2, 2),
}

DENSITY_TAP_SHAPES = {
    "edge_lengths_radial": (4, 1),
    "zbl_edge_energy": (4, 1),
    "pair_node_energy": (2,),
    "edge_density_{i}": (4, 1),
    "density_{i}": (2, 1),
}

NONLINEAR_TAP_SHAPES = {
    "source_embedding_{i}": (2, 2),
    "target_embedding_{i}": (2, 2),
    "block_edge_feats_{i}": (4, 3),
    "node_feats_res_{i}": (2, 2),
    "linear_1_message_{i}": (2, 2),
    "gate_input_{i}": (2, 2),
    "gate_output_{i}": (2, 2),
    "linear_2_message_{i}": (2, 2),
    "alpha_{i}": (1,),
    "beta_{i}": (1,),
}

_EXPANDED_TAP_SHAPES = {
    pattern.format(i=layer): shape
    for shapes in (
        COMMON_TAP_SHAPES,
        LAYER_TAP_SHAPES,
        DENSITY_TAP_SHAPES,
        NONLINEAR_TAP_SHAPES,
    )
    for pattern, shape in shapes.items()
    for layer in (0, 1)
}


def _tap_record(array: np.ndarray) -> dict:
    contiguous = np.ascontiguousarray(array, dtype="<f8")
    return {
        "storage": "array",
        "array_key": "",
        "axes": [f"axis_{index}" for index in range(array.ndim)],
        "shape": list(array.shape),
        "dtype": "float64",
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        "summary": {
            "min": float(array.min()),
            "max": float(array.max()),
            "mean": float(array.mean()),
            "l2_norm": float(np.linalg.norm(array)),
        },
    }


def _write_case(root: Path, *, architecture: str, name: str = "fixture") -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    arrays = {
        "model_sha256": np.array("a" * 64),
        "dtype": np.array("float64"),
        "atoms": np.array(2, dtype=np.int64),
        "directed_edges": np.array(4, dtype=np.int64),
        "cutoff": np.array(4.0, dtype=np.float64),
        "numbers": np.array([11, 17], dtype=np.int64),
        "positions": np.array([[0.0, 0.0, 0.0], [2.82, 2.82, 2.82]]),
        "cell": np.eye(3) * 5.64,
        "input_cell": np.eye(3) * 5.64,
        "pbc": np.array([True, True, True]),
        "total_charge": np.array(0.0),
        "total_spin": np.array(1.0),
        "external_field": np.zeros(3),
        "fermi_level": np.array(0.0),
        "edge_index": np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=np.int64),
        "shifts": np.array(
            [
                [0.0, 0.0, 0.0],
                [5.64, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [-5.64, 0.0, 0.0],
            ]
        ),
        "unit_shifts": np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
            ]
        ),
    }
    for property_name, shape in PROPERTY_SHAPES.items():
        arrays[property_name] = np.linspace(0.1, 0.2, int(np.prod(shape))).reshape(
            shape
        )
    tap_names = math_required_tap_names(architecture)
    for tap_name in tap_names:
        shape = _EXPANDED_TAP_SHAPES[tap_name]
        arrays[f"tap__{tap_name}"] = np.linspace(0.3, 0.4, int(np.prod(shape))).reshape(
            shape
        )
    values_path = directory / "values.npz"
    np.savez_compressed(values_path, **arrays)
    manifest = {
        "schema": MATH_SCHEMA,
        "name": name,
        "architecture": architecture,
        "model_sha256": "a" * 64,
        "generation": {
            "command": "test command",
            "generation_date": "2026-12-06T00:00:00Z",
            "generator": "tools/generate_math_oracle.py",
            "generator_sha256": "c" * 64,
            "harness_sha256": "e" * 64,
            "upstream": {"mace_field_commit": "d" * 40},
        },
        "dtype": "float64",
        "atoms": 2,
        "directed_edges": 4,
        "cutoff": 4.0,
        "agreement": {
            "energy": 0.0,
            "forces": 0.0,
            "stress": 0.0,
            "node_energy": 0.0,
            "node_feats": 0.0,
        },
        "properties": {
            property_name: {
                "array_key": property_name,
                "shape": list(shape),
                "units": "test",
                "atol": 1.0e-4,
            }
            for property_name, shape in PROPERTY_SHAPES.items()
        },
        "taps": {
            tap_name: {
                **_tap_record(arrays[f"tap__{tap_name}"]),
                "array_key": f"tap__{tap_name}",
                "atol": 1.0e-4,
            }
            for tap_name in tap_names
        },
        "values_sha256": hashlib.sha256(values_path.read_bytes()).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def _doctored_case(tmp_path: Path, architecture: str, field: str, value) -> Path:
    directory = _write_case(tmp_path, architecture=architecture)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest))
    return directory


def _rewrite_payload(directory: Path, mutate) -> dict:
    values_path = directory / "values.npz"
    with np.load(values_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    mutate(arrays)
    np.savez_compressed(values_path, **arrays)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["values_sha256"] = hashlib.sha256(values_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    return manifest


@pytest.mark.parametrize("architecture", ["density", "plain", "nonlinear"])
def test_load_math_oracle_case_reads_a_valid_payload_without_torch(
    tmp_path, monkeypatch, architecture
):
    _write_case(tmp_path, architecture=architecture)
    original_import = builtins.__import__

    def reject_torch_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("math oracle loading must not import torch")
        if name == "mace" or name.startswith("mace."):
            raise AssertionError("math oracle loading must not import mace")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_torch_import)
    case = load_math_oracle_case("fixture", corpus_root=tmp_path)

    assert case.name == "fixture"
    assert case.dtype == "float64"
    assert case.atoms == 2
    assert case.directed_edges == 4
    assert case.arrays["forces"].shape == (2, 3)
    assert case.arrays["edge_index"].shape == (2, 4)
    assert set(case.manifest["taps"]) == set(math_required_tap_names(architecture))


def test_math_required_tap_names_cover_the_three_architectures():
    common = (
        "node_attrs",
        "node_e0",
        "node_feats_embedding",
        "edge_vectors",
        "edge_lengths",
        "radial_cutoff",
        "edge_attrs",
        "edge_feats",
        "node_feats_out",
    )
    layer_stems = (
        "readout_output",
        "linear_up",
        "tp_weights",
        "mji",
        "message",
        "linear_message",
        "normalized_message",
        "skip_tp",
        "interaction_output",
        "contraction",
        "product_output",
    )
    layer = tuple(f"{stem}_{index}" for index in (0, 1) for stem in layer_stems)
    density_layer_stems = ("edge_density", "density")
    density_layer = tuple(
        f"{stem}_{index}"
        for index in (0, 1)
        for stem in layer_stems + density_layer_stems
    )
    density_model_level = (
        "edge_lengths_radial",
        "zbl_edge_energy",
        "pair_node_energy",
    )
    nonlinear_layer_stems = tuple(
        "sc" if stem == "skip_tp" else stem for stem in layer_stems
    )
    nonlinear_family_stems = (
        "edge_density",
        "density",
        "source_embedding",
        "target_embedding",
        "block_edge_feats",
        "node_feats_res",
        "linear_1_message",
        "gate_input",
        "gate_output",
        "linear_2_message",
        "alpha",
        "beta",
    )
    nonlinear_layer = tuple(
        f"{stem}_{index}"
        for index in (0, 1)
        for stem in nonlinear_layer_stems + nonlinear_family_stems
    )

    assert math_required_tap_names("plain") == common + layer
    assert math_required_tap_names("density") == (
        common + density_layer + density_model_level
    )
    assert math_required_tap_names("nonlinear") == (
        common + nonlinear_layer + density_model_level
    )
    for architecture in ("off24", "normalization", ""):
        with pytest.raises(OracleValidationError, match="architecture"):
            math_required_tap_names(architecture)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_sha256", "b" * 64, "model_sha256"),
        ("dtype", "float32", "dtype"),
        ("atoms", 3, "atoms"),
        ("directed_edges", 5, "directed_edges"),
        ("cutoff", 5.0, "cutoff"),
    ],
)
def test_load_math_oracle_case_refuses_doctored_identity(
    tmp_path, field, value, message
):
    directory = _doctored_case(tmp_path, "density", field, value)

    with pytest.raises(OracleValidationError, match=message):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_a_replaced_payload(tmp_path):
    directory = _write_case(tmp_path, architecture="density")

    values_path = directory / "values.npz"
    with np.load(values_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    arrays["forces"][0, 0] += 1.0
    np.savez_compressed(values_path, **arrays)
    with pytest.raises(OracleValidationError, match="values_sha256"):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_a_tap_shape_mismatch(tmp_path):
    directory = _write_case(tmp_path, architecture="density")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["taps"]["message_0"]["shape"] = [2, 2, 2]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(OracleValidationError, match="message_0.*shape"):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_a_non_finite_tap(tmp_path):
    directory = _write_case(tmp_path, architecture="density")

    def add_nan(arrays):
        arrays["tap__message_0"][0, 0] = np.nan

    _rewrite_payload(directory, add_nan)

    with pytest.raises(OracleValidationError, match="message_0.*non-finite"):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_a_missing_tap(tmp_path):
    directory = _write_case(tmp_path, architecture="density")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["taps"]["edge_attrs"]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(OracleValidationError, match="tap set disagrees"):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_an_unknown_architecture(tmp_path):
    directory = _doctored_case(tmp_path, "density", "architecture", "off24")

    with pytest.raises(
        OracleValidationError, match="unsupported math oracle architecture"
    ):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_a_missing_agreement_block(tmp_path):
    directory = _write_case(tmp_path, architecture="density")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["agreement"]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(OracleValidationError, match="agreement"):
        load_math_oracle_case(directory)


@pytest.mark.parametrize(
    "field",
    [
        "command",
        "generation_date",
        "generator",
        "generator_sha256",
        "harness_sha256",
        "upstream",
    ],
)
def test_load_math_oracle_case_refuses_a_missing_generation_field(tmp_path, field):
    directory = _write_case(tmp_path, architecture="density")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["generation"][field]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(OracleValidationError, match="generation"):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_path_traversal(tmp_path):
    _write_case(tmp_path, architecture="density")

    with pytest.raises(OracleValidationError, match="case name"):
        load_math_oracle_case("../fixture", corpus_root=tmp_path)


def _write_regeneration(root: Path) -> None:
    directory = root / "fixture"
    manifest = json.loads((directory / "manifest.json").read_text())
    record = {
        key: manifest[key]
        for key in (
            "model_sha256",
            "dtype",
            "atoms",
            "directed_edges",
            "values_sha256",
        )
    }
    record["manifest_sha256"] = hashlib.sha256(
        (directory / "manifest.json").read_bytes()
    ).hexdigest()
    (root / "regeneration.json").write_text(
        json.dumps(
            {
                "schema": MATH_REGENERATION_SCHEMA,
                "generation": manifest["generation"],
                "cases": {"fixture": record},
            }
        )
    )


def test_active_math_regeneration_record_is_cross_checked(tmp_path):
    directory = _write_case(tmp_path, architecture="density")
    _write_regeneration(tmp_path)

    assert load_math_oracle_case(directory).name == "fixture"
    assert [case.name for case in validate_math_oracle_corpus(tmp_path)] == ["fixture"]
    regeneration_path = tmp_path / "regeneration.json"
    regeneration = json.loads(regeneration_path.read_text())
    regeneration["cases"]["fixture"]["model_sha256"] = "f" * 64
    regeneration_path.write_text(json.dumps(regeneration))

    with pytest.raises(OracleValidationError, match="regeneration.*model_sha256"):
        load_math_oracle_case(directory)


def test_validate_math_oracle_corpus_refuses_an_orphaned_record(tmp_path):
    _write_case(tmp_path, architecture="density")
    _write_regeneration(tmp_path)
    regeneration_path = tmp_path / "regeneration.json"
    regeneration = json.loads(regeneration_path.read_text())
    regeneration["cases"]["orphan"] = regeneration["cases"]["fixture"]
    regeneration_path.write_text(json.dumps(regeneration))

    with pytest.raises(OracleValidationError, match="orphan"):
        validate_math_oracle_corpus(tmp_path)


def test_validate_math_oracle_corpus_refuses_a_missing_record(tmp_path):
    _write_case(tmp_path, architecture="density")
    _write_regeneration(tmp_path)
    regeneration_path = tmp_path / "regeneration.json"
    regeneration = json.loads(regeneration_path.read_text())
    regeneration["cases"] = {}
    regeneration_path.write_text(json.dumps(regeneration))

    with pytest.raises(OracleValidationError, match="missing"):
        validate_math_oracle_corpus(tmp_path)


@pytest.mark.parametrize(
    "field", ["command", "generator_sha256", "harness_sha256", "upstream"]
)
def test_validate_math_oracle_corpus_refuses_an_incomplete_root_generation(
    tmp_path, field
):
    _write_case(tmp_path, architecture="density")
    _write_regeneration(tmp_path)
    regeneration_path = tmp_path / "regeneration.json"
    regeneration = json.loads(regeneration_path.read_text())
    del regeneration["generation"][field]
    regeneration_path.write_text(json.dumps(regeneration))

    with pytest.raises(OracleValidationError, match="root generation"):
        validate_math_oracle_corpus(tmp_path)


def test_validate_math_oracle_corpus_refuses_a_malformed_root_digest(tmp_path):
    _write_case(tmp_path, architecture="density")
    _write_regeneration(tmp_path)
    regeneration_path = tmp_path / "regeneration.json"
    regeneration = json.loads(regeneration_path.read_text())
    regeneration["generation"]["harness_sha256"] = "stale"
    regeneration_path.write_text(json.dumps(regeneration))

    with pytest.raises(OracleValidationError, match="root generation harness_sha256"):
        validate_math_oracle_corpus(tmp_path)


def test_digest_only_taps_are_reported_as_not_comparable(tmp_path):
    directory = _write_case(tmp_path, architecture="density")
    with np.load(directory / "values.npz", allow_pickle=False) as archive:
        original = np.array(archive["tap__edge_feats"], copy=True)
    record = _tap_record(original)
    del record["array_key"]
    record["storage"] = "sha256-summary"
    record["atol"] = 1.0e-4

    def remove_edge_feats(arrays):
        del arrays["tap__edge_feats"]

    manifest = _rewrite_payload(directory, remove_edge_feats)
    manifest["taps"]["edge_feats"] = record
    (directory / "manifest.json").write_text(json.dumps(manifest))

    case = load_math_oracle_case(directory)
    assert case.manifest["taps"]["edge_feats"]["storage"] == "sha256-summary"


def test_a_tap_declaring_fewer_axes_than_its_shape_is_refused(tmp_path):
    directory = _write_case(tmp_path, architecture="density")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["taps"]["edge_feats"]["axes"] = ["edge"]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(OracleValidationError, match="axes"):
        load_math_oracle_case(directory)


def _zero_dimensional_tap_case(tmp_path: Path, axes: list[str]) -> Path:
    """Rewrite ``node_e0`` into a 0-d tap carrying the given axes."""

    directory = _write_case(tmp_path, architecture="density")

    def scalarize(arrays):
        arrays["tap__node_e0"] = np.array(0.25, dtype=np.float64)

    manifest = _rewrite_payload(directory, scalarize)
    record = _tap_record(np.array(0.25, dtype=np.float64))
    record["axes"] = axes
    manifest["taps"]["node_e0"] = {
        **record,
        "array_key": "tap__node_e0",
        "atol": 1.0e-4,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def test_a_zero_dimensional_tap_declaring_scalar_axes_is_accepted(tmp_path):
    directory = _zero_dimensional_tap_case(tmp_path, ["scalar"])

    case = load_math_oracle_case(directory)

    assert case.arrays["tap__node_e0"].shape == ()
    assert case.manifest["taps"]["node_e0"]["axes"] == ["scalar"]


def test_a_zero_dimensional_tap_declaring_a_real_axis_is_refused(tmp_path):
    directory = _zero_dimensional_tap_case(tmp_path, ["index"])

    with pytest.raises(OracleValidationError, match="axes"):
        load_math_oracle_case(directory)


@pytest.mark.parametrize("index", [2, -1])
def test_load_math_oracle_case_refuses_an_out_of_range_edge_index(tmp_path, index):
    directory = _write_case(tmp_path, architecture="density")

    def reindex(arrays):
        arrays["edge_index"][0, 0] = index

    _rewrite_payload(directory, reindex)

    with pytest.raises(OracleValidationError, match="edge_index"):
        load_math_oracle_case(directory)


def test_load_math_oracle_case_refuses_non_integral_numbers(tmp_path):
    directory = _write_case(tmp_path, architecture="density")

    def fractionalize(arrays):
        arrays["numbers"] = np.array([11.5, 17.0], dtype=np.float64)

    _rewrite_payload(directory, fractionalize)

    with pytest.raises(OracleValidationError, match="numbers"):
        load_math_oracle_case(directory)


#: The committed math-oracle corpus, in the loader's sorted validation order.
COMMITTED_MATH_CASES = (
    "nacl2_mh1_float64",
    "nacl2_omat0_float64",
    "water_dimer_mh1_float64",
    "water_dimer_off24_float64",
)


def _committed_math_root(monkeypatch) -> Path:
    """The committed corpus root beside this file, independent of the cwd.

    ``default_math_oracle_root()`` falls back to a cwd-relative candidate in a
    non-editable install, which would make these tests fail when the suite is
    run from another directory; the data ships with the test package.
    """
    monkeypatch.delenv("SYMMETRIX_MATH_ORACLE_CORPUS", raising=False)
    return Path(__file__).parent / "data" / "math_oracle"


def test_committed_cases_declare_the_required_taps(monkeypatch):
    cases = validate_math_oracle_corpus(_committed_math_root(monkeypatch))
    assert [case.name for case in cases] == list(COMMITTED_MATH_CASES)
    for case in cases:
        assert set(case.manifest["taps"]) == set(
            math_required_tap_names(case.manifest["architecture"])
        )


def test_committed_cases_record_agreement_within_the_pin(monkeypatch):
    for case in validate_math_oracle_corpus(_committed_math_root(monkeypatch)):
        for field, value in case.manifest["agreement"].items():
            assert value <= PIN_TOLERANCE, f"{case.name} agreement {field}={value:.3e}"


def test_committed_cases_store_every_tap_as_an_array(monkeypatch):
    """The committed taps stay elementwise comparable.

    ``sha256-summary`` is legal for on-demand roots, but a committed case
    carrying one would silently drop its tap from elementwise comparison.
    """

    for case in validate_math_oracle_corpus(_committed_math_root(monkeypatch)):
        for tap_name, record in case.manifest["taps"].items():
            assert (
                record["storage"] == "array"
            ), f"{case.name} {tap_name} is digest-only"
            assert f"tap__{tap_name}" in case.arrays


def test_committed_energies_sum_to_the_total_energy(monkeypatch):
    """``agreement`` has no per-atom ``energies`` field, so pin it here."""

    for case in validate_math_oracle_corpus(_committed_math_root(monkeypatch)):
        residual = abs(
            float(case.arrays["energy"]) - float(np.sum(case.arrays["energies"]))
        )
        assert residual <= PIN_TOLERANCE, f"{case.name} energy residual {residual:.3e}"


def test_committed_corpus_payload_stays_under_20_MB(monkeypatch):
    root = _committed_math_root(monkeypatch)
    total = sum(
        (root / name / "values.npz").stat().st_size for name in COMMITTED_MATH_CASES
    )
    assert total < 20 * 1024 * 1024


def test_committed_manifests_pin_the_generator_and_harness_on_disk(monkeypatch):
    """Every committed manifest still records the sources it was generated from.

    Regenerating after editing either source is the only way to keep these
    digests true; a hand-edited manifest fails here.
    """
    root = _committed_math_root(monkeypatch)
    repository = Path(__file__).resolve().parents[2]
    expected = {
        "generator_sha256": hashlib.sha256(
            (repository / "tools" / "generate_math_oracle.py").read_bytes()
        ).hexdigest(),
        "harness_sha256": hashlib.sha256(
            (repository / "symmetrix" / "test" / "math_oracle_harness.py").read_bytes()
        ).hexdigest(),
    }
    for name in COMMITTED_MATH_CASES:
        manifest = json.loads(
            (root / name / "manifest.json").read_text(encoding="utf-8")
        )
        generation = manifest["generation"]
        for field, digest in expected.items():
            assert generation[field] == digest, f"{name} {field} is stale"
    root_generation = json.loads(
        (root / "regeneration.json").read_text(encoding="utf-8")
    )["generation"]
    for field, digest in expected.items():
        assert root_generation[field] == digest, f"regeneration.json {field} is stale"
