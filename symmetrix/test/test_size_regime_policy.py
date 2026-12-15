"""Size-regime bands, runtime-threshold citations, and the 40-atom admission.

The bands, their inclusive bounds, the runtime thresholds those bounds supply,
and every cell's admission are policy data. These tests pin the data's shape,
the boundary behaviour (at/below/above each edge), the native source citation
of the Y-only threshold, and every named rejection. Evaluation-time reporting
is Task 5's calculator cutover and is not exercised here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import symmetrix.policy as policy_module
from symmetrix.policy import (
    ADMISSION_STATES,
    POLICY_VERSION,
    SelectionPolicyError,
    UnknownExecutionProfileError,
    UnknownPolicyCellError,
    UnknownSizeRegimeError,
    load_policy_tables,
    load_selection_policy,
    resolve_policy,
    resolve_size_band,
    resolve_size_regime,
    runtime_threshold,
    size_bands,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NATIVE_RUNTIME_SOURCE = (
    REPOSITORY_ROOT / "libsymmetrix" / "source" / "mace_kokkos_runtime.cpp"
)

ADMITTED_CELL = "MACE/cuda/float32/energy_forces_stress/small-graph"
CUDA_WILDCARD_CELL = "MACE/cuda/float32/energy_forces_stress/any"
HOST_WILDCARD_CELL = "MACE/host/float32/energy_forces_stress/any"


def _policy_document():
    return json.loads(
        Path(policy_module.__file__)
        .with_name(policy_module.POLICY_FILENAME)
        .read_text()
    )


def _write_policy_copy(tmp_path, name, mutate):
    document = _policy_document()
    mutate(document)
    path = tmp_path / name
    path.write_text(json.dumps(document))
    return path


def _first_cell(document, predicate):
    return next(cell for cell in document["cells"] if predicate(cell))


# --- the declared data ------------------------------------------------------


def test_size_regimes_declare_ordered_inclusive_bands_as_data():
    tables = load_policy_tables()
    assert tables.wildcard == policy_module.SIZE_REGIME_WILDCARD == "any"
    assert [band.name for band in tables.bands] == [
        "small-graph",
        "compact",
        "throughput",
        "y-only-workspace",
    ]
    small = tables.bands[0]
    assert (small.min_atoms, small.max_atoms) == (None, 40)
    assert small.min_directed_edges is None and small.max_directed_edges is None
    assert small.description and small.evidence
    assert runtime_threshold("automatic_kokkos_neighbor_min_atoms").value == 512
    assert runtime_threshold("y_only_throughput_min_directed_edges").value == 40960


def test_every_cell_states_an_admission_with_evidence():
    cells = load_selection_policy()
    tables = load_policy_tables()
    for key, cell in cells.items():
        admission = cell["admission"]
        assert admission is tables.admissions[admission.id]
        assert admission.state in ADMISSION_STATES
        assert admission.evidence
        assert admission.execution and admission.provenance and admission.reason
    banded = {key: cell for key, cell in cells.items() if key[-1] != tables.wildcard}
    assert set(banded) == {
        ("MACE", "cuda", "float32", "energy_forces_stress", "small-graph"),
    }
    for cell in banded.values():
        assert cell["admission"].state == "regressed"
        assert cell["admission"].evidence


def test_the_documented_regression_is_an_admission_record_with_provenance():
    tables = load_policy_tables()
    record = tables.admissions["mace-direct-small-graph-regressed"]
    assert record.state == "regressed"
    assert "cuda SM120 float32" in record.execution
    assert any(
        "upstream_mace_foundation_specialization_report.md" in item
        for item in record.evidence
    )
    assert "28.64454" in record.provenance
    assert "16.52336" in record.provenance
    assert "not promoted" in record.reason


# --- band edges -------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_atoms", "num_directed_edges", "band"),
    (
        (40, 4104, "small-graph"),
        (40, 2960, "small-graph"),
        (40, 0, "small-graph"),
        (40, 40960, "small-graph"),
        (1, 8, "small-graph"),
        (41, 100, "compact"),
        (511, 40959, "compact"),
        (41, 0, "compact"),
        (512, 0, "throughput"),
        (512, 40959, "throughput"),
        (5000, 370000, "y-only-workspace"),
        (511, 40960, "y-only-workspace"),
        (512, 40960, "y-only-workspace"),
        (100000, 100000, "y-only-workspace"),
    ),
)
def test_band_edges_resolve_the_documented_regime(num_atoms, num_directed_edges, band):
    assert resolve_size_band(num_atoms, num_directed_edges).name == band


def test_band_edges_choose_the_cell_and_its_admission():
    below = resolve_size_regime("MACE", "cuda", "float32", 40, 4104)
    assert below.cell_id == ADMITTED_CELL
    assert below.cell.artifact_recipe == "mh0-whole-module"
    assert dict(below.cell.stage_variants) == {}
    assert below.band_specific is True
    assert below.state == "regressed"
    above = resolve_size_regime("MACE", "cuda", "float32", 41, 4104)
    assert above.cell_id == CUDA_WILDCARD_CELL
    assert above.band.name == "compact"
    assert above.band_specific is False
    assert above.state == "supported"
    host = resolve_size_regime("MACE", "host", "float32", 40, 4104)
    assert host.cell_id == HOST_WILDCARD_CELL
    assert host.band.name == "small-graph"
    assert host.band_specific is False
    assert host.state == "supported"
    assert "40 atoms" in below.report


def test_size_regime_resolution_propagates_the_execution_profile(tmp_path):
    def distinct_speed_recipe(document):
        document["artifact_recipes"]["mace-whole-module-speed"] = {
            "model_type": "MACE",
            "pipeline": "whole-module",
            "stage_variants": {},
        }
        for cell in document["cells"]:
            if (
                cell["model_type"] == "MACE"
                and cell["backend"] == "host"
                and cell["precision"] == "float32"
            ):
                cell["artifact_recipes"]["speed"] = "mace-whole-module-speed"

    path = _write_policy_copy(tmp_path, "band-profiles.json", distinct_speed_recipe)
    default = resolve_size_regime("MACE", "host", "float32", 60, 1000, path=path)
    speed = resolve_size_regime(
        "MACE", "host", "float32", 60, 1000, execution_profile="speed", path=path
    )
    assert default.cell.artifact_recipe == "mh0-whole-module"
    assert speed.cell.artifact_recipe == "mace-whole-module-speed"
    assert dict(default.cell.stage_variants) == dict(speed.cell.stage_variants) == {}
    assert default.cell_id == speed.cell_id
    with pytest.raises(UnknownExecutionProfileError, match="execution profile 'turbo'"):
        resolve_size_regime(
            "MACE",
            "host",
            "float32",
            60,
            1000,
            execution_profile="turbo",
            path=path,
        )


def test_a_count_that_matches_no_band_is_a_named_gap(tmp_path):
    def only_large(document):
        document["size_regimes"]["bands"] = [
            band
            for band in document["size_regimes"]["bands"]
            if band["name"] == "throughput"
        ]
        document["cells"] = [
            cell
            for cell in document["cells"]
            if cell["size_regime"] == document["size_regimes"]["wildcard"]
            or cell["size_regime"] == "throughput"
        ]
        for entry in document["runtime_thresholds"].values():
            if entry["band"] != "throughput":
                entry["band"] = "throughput"
                entry["bound"] = "min_atoms"

    path = _write_policy_copy(tmp_path, "narrow-bands.json", only_large)
    with pytest.raises(UnknownSizeRegimeError, match=r"40 atoms / 4104 directed"):
        resolve_size_band(40, 4104, path=path)
    assert resolve_size_band(512, 0, path=path).name == "throughput"


def test_the_band_counts_are_validated():
    with pytest.raises(ValueError, match="num_atoms must be a non-negative integer"):
        resolve_size_band(-1, 0)
    with pytest.raises(ValueError, match="num_directed_edges"):
        resolve_size_band(10, True)


# --- the runtime thresholds are the band implementation ---------------------


def test_the_native_y_only_threshold_is_cited_and_pinned_to_source():
    source = NATIVE_RUNTIME_SOURCE.read_text()
    marker = "y_only_throughput_threshold_edges = "
    assert source.count(marker) == 1
    literal = source[source.index(marker) + len(marker) :].split(";")[0].strip()
    declared = runtime_threshold("y_only_throughput_min_directed_edges")
    assert literal.startswith("std::size_t(") or literal.isdigit()
    assert int(literal.strip("std::size_t()")) == declared.value == 40960
    assert declared.band == "y-only-workspace"
    assert declared.bound == "min_directed_edges"


def test_a_threshold_must_cite_a_declared_band_bound(tmp_path):
    def unknown_band(document):
        document["runtime_thresholds"]["automatic_kokkos_neighbor_min_atoms"][
            "band"
        ] = "nonexistent"

    path = _write_policy_copy(tmp_path, "threshold-band.json", unknown_band)
    with pytest.raises(SelectionPolicyError, match="cites unknown band"):
        load_policy_tables(path)

    def unknown_bound(document):
        document["runtime_thresholds"]["automatic_kokkos_neighbor_min_atoms"][
            "bound"
        ] = "max_edges"

    path = _write_policy_copy(tmp_path, "threshold-bound.json", unknown_bound)
    with pytest.raises(SelectionPolicyError, match="names bound 'max_edges'"):
        load_policy_tables(path)

    def absent_bound(document):
        document["runtime_thresholds"]["automatic_kokkos_neighbor_min_atoms"] = {
            "band": "small-graph",
            "bound": "min_atoms",
            "cite": "a bound the band does not state",
        }

    path = _write_policy_copy(tmp_path, "threshold-absent.json", absent_bound)
    with pytest.raises(SelectionPolicyError, match="states no 'min_atoms' bound"):
        load_policy_tables(path)


# --- admission records are not silent variant switches ----------------------


def test_a_band_cell_cannot_become_a_silent_variant(tmp_path):
    def divert_the_walk(document):
        for cell in document["cells"]:
            if cell["size_regime"] == "small-graph" and cell["backend"] == "cuda":
                cell["walk"] = "non-compiled"

    path = _write_policy_copy(tmp_path, "diverted-walk.json", divert_the_walk)
    with pytest.raises(SelectionPolicyError, match="diverges.*'walk'"):
        load_policy_tables(path)

    def divert_the_recipe(document):
        document["artifact_recipes"]["mh0-whole-module-alternate"] = {
            "model_type": "MACE",
            "pipeline": "whole-module",
            "stage_variants": {},
        }
        for cell in document["cells"]:
            if cell["size_regime"] == "small-graph" and cell["backend"] == "cuda":
                cell["artifact_recipes"]["capacity"] = "mh0-whole-module-alternate"

    path = _write_policy_copy(tmp_path, "diverted-recipe.json", divert_the_recipe)
    with pytest.raises(SelectionPolicyError, match="diverges.*'artifact_recipes'"):
        load_policy_tables(path)

    def divert_the_promotion(document):
        document["promotions"]["mh0-whole-module-direct-alternate"] = dict(
            document["promotions"]["mh0-whole-module-direct"]
        )
        for cell in document["cells"]:
            if cell["size_regime"] == "small-graph" and cell["backend"] == "cuda":
                cell["promotion"] = "mh0-whole-module-direct-alternate"

    path = _write_policy_copy(tmp_path, "diverted-promotion.json", divert_the_promotion)
    with pytest.raises(SelectionPolicyError, match="only change its admission"):
        load_policy_tables(path)

    def orphan_band_cell(document):
        document["cells"].append(
            {
                "model_type": "MACE",
                "backend": "tpu",
                "precision": "float32",
                "property_set": "energy_forces_stress",
                "size_regime": "small-graph",
                "pipeline": "whole-module",
                "artifact_recipes": {
                    "capacity": "mh0-whole-module",
                    "speed": "mh0-whole-module",
                },
                "walk": "direct",
                "compile_policy": "prepare-on-miss",
                "reason": "an orphan band cell",
                "promotion": "mh0-whole-module-direct",
                "admission": "mace-direct-small-graph-regressed",
            }
        )

    path = _write_policy_copy(tmp_path, "orphan.json", orphan_band_cell)
    with pytest.raises(SelectionPolicyError, match="has no wildcard sibling"):
        load_policy_tables(path)


# --- schema validation: unknown shapes are rejected by name -----------------


@pytest.mark.parametrize(
    ("name", "mutate", "message"),
    (
        (
            "band-unknown-field",
            lambda document: document["size_regimes"]["bands"][0].update(max_edges=12),
            "unknown field\\(s\\) \\['max_edges'\\]",
        ),
        (
            "band-negative",
            lambda document: document["size_regimes"]["bands"][0].update(max_atoms=-1),
            "non-negative integer",
        ),
        (
            "band-boolean",
            lambda document: document["size_regimes"]["bands"][1].update(
                max_atoms=True
            ),
            "non-negative integer",
        ),
        (
            "band-inverted",
            lambda document: document["size_regimes"]["bands"][1].update(min_atoms=600),
            "greater than max_atoms",
        ),
        (
            "band-unbounded",
            lambda document: document["size_regimes"]["bands"][0].pop("max_atoms"),
            "states no bound",
        ),
        (
            "band-duplicate",
            lambda document: document["size_regimes"]["bands"].append(
                dict(document["size_regimes"]["bands"][0])
            ),
            "declared twice",
        ),
        (
            "band-wildcard-collision",
            lambda document: document["size_regimes"]["bands"][0].update(name="any"),
            "collides with the declared wildcard",
        ),
        (
            "band-unknown-top-level",
            lambda document: document["size_regimes"].update(extra=1),
            "unknown field\\(s\\) \\['extra'\\]",
        ),
        (
            "admission-state",
            lambda document: document["admissions"][
                "mace-direct-small-graph-regressed"
            ].update(state="slow"),
            "must declare state one of",
        ),
        (
            "admission-evidence",
            lambda document: document["admissions"][
                "mace-direct-small-graph-regressed"
            ].update(evidence=[]),
            "must list non-empty evidence",
        ),
        (
            "admission-unknown-field",
            lambda document: document["admissions"][
                "mace-direct-small-graph-regressed"
            ].update(severity="high"),
            "unknown field\\(s\\) \\['severity'\\]",
        ),
        (
            "cell-undeclared-regime",
            lambda document: _first_cell(
                document, lambda cell: cell["size_regime"] == "any"
            ).update(size_regime="small"),
            "neither the wildcard 'any' nor a declared band",
        ),
        (
            "cell-missing-admission",
            lambda document: _first_cell(
                document, lambda cell: cell["size_regime"] == "any"
            ).pop("admission"),
            "must name its admission entry",
        ),
        (
            "cell-unknown-admission",
            lambda document: _first_cell(
                document, lambda cell: cell["size_regime"] == "any"
            ).update(admission="missing-record"),
            "references unknown admission",
        ),
        (
            "wildcard-regressed",
            lambda document: _first_cell(
                document, lambda cell: cell["size_regime"] == "any"
            ).update(admission="mace-direct-small-graph-regressed"),
            "a defect is band-specific",
        ),
        (
            "version",
            lambda document: document.update(version=1),
            f"must declare schema .* version {POLICY_VERSION}",
        ),
        (
            "no-size-regimes",
            lambda document: document.pop("size_regimes"),
            "must define 'size_regimes'",
        ),
        (
            "no-thresholds",
            lambda document: document.pop("runtime_thresholds"),
            "non-empty 'runtime_thresholds'",
        ),
        (
            "no-admissions",
            lambda document: document.pop("admissions"),
            "defines no admissions table",
        ),
    ),
)
def test_unknown_band_and_admission_shapes_are_rejected_by_name(
    tmp_path, name, mutate, message
):
    path = _write_policy_copy(tmp_path, f"{name}.json", mutate)
    with pytest.raises(SelectionPolicyError, match=message):
        load_policy_tables(path)


def test_an_undeclared_band_name_cell_is_not_resolvable():
    with pytest.raises(UnknownPolicyCellError, match="small"):
        resolve_policy("MACE", "cuda", "float32", size_regime="small")
    assert (
        resolve_policy("MACE", "cuda", "float32", size_regime="small-graph").cell_id
        == ADMITTED_CELL
    )
    with pytest.raises(UnknownPolicyCellError, match="MACE/host/float32.*small-graph"):
        resolve_policy("MACE", "host", "float32", size_regime="small-graph")


def test_the_declared_bands_are_what_size_bands_returns():
    assert tuple(band.name for band in size_bands()) == (
        "small-graph",
        "compact",
        "throughput",
        "y-only-workspace",
    )
