"""Synthetic acceptance contracts for the real-checkpoint lockstep driver.

The driver itself is exercised only through its asset/report validators and
argument parsing here.  Real 320/5000-atom qualification against released
checkpoints belongs to the controller-owned qualification run.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DRIVER_PATH = Path(__file__).parents[1] / "pipeline_lockstep.py"


@pytest.fixture(scope="module")
def driver():
    assert DRIVER_PATH.is_file(), "the real-checkpoint lockstep driver is absent"
    spec = importlib.util.spec_from_file_location("pipeline_lockstep_unit", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _model_data(family: str) -> dict:
    if family == "mh0":
        return {
            "model_type": "MACE",
            "head": None,
            "num_interactions": 2,
            "has_zbl": True,
            "atomic_numbers": [8, 22, 38],
        }
    if family == "mh1":
        return {
            "model_type": "MACE_Nonlinear",
            "head": "omat_pbe",
            "num_interactions": 2,
            "has_zbl": True,
            "atomic_numbers": list(range(1, 84)) + list(range(89, 95)),
            "radial_embedding": {"num_spline_points": 1024},
        }
    return {
        "model_type": "MACEField",
        "head": None,
        "num_interactions": 2,
        "has_field_coupling": True,
        "h1_affine_mode": "pre_linear_up",
        "has_zbl": True,
    }


def _asset_files(driver, family, tmp_path, updates=None):
    official = driver.OFFICIAL_ASSETS[family]
    checkpoint = tmp_path / official.checkpoint_filename
    checkpoint.write_bytes(f"unit-test-{family}-checkpoint".encode())
    export = None
    data = _model_data(family)
    data.update(updates or {})
    if official.export_filename is not None:
        export = tmp_path / official.export_filename
        export.write_text(json.dumps(data))
    spec = driver.AssetSpec(
        family=official.family,
        checkpoint_filename=official.checkpoint_filename,
        checkpoint_sha256=_sha256(checkpoint.read_bytes()),
        export_filename=official.export_filename,
        export_sha256=_sha256(export.read_bytes()) if export is not None else None,
        model_type=official.model_type,
        head=official.head,
        atomic_numbers=official.atomic_numbers,
        has_zbl=official.has_zbl,
        radial_spline_points=official.radial_spline_points,
        num_interactions=official.num_interactions,
        field_contract=official.field_contract,
    )
    return spec, checkpoint, export, data


# -- released assets -------------------------------------------------------


@pytest.mark.parametrize("family", ["mh0", "mh1", "macefield"])
def test_exact_released_assets_are_accepted(driver, tmp_path, family):
    spec, checkpoint, export, data = _asset_files(driver, family, tmp_path)
    result = driver.validate_released_assets(
        spec,
        checkpoint,
        export,
        model_data=data if family == "macefield" else None,
    )
    assert result["family"] == family
    assert result["origin"] == "released"
    assert result["checkpoint_sha256"] == spec.checkpoint_sha256


def test_wrong_checkpoint_digest_is_refused(driver, tmp_path):
    spec, checkpoint, export, data = _asset_files(driver, "mh0", tmp_path)
    broken = driver.AssetSpec(**{**spec.__dict__, "checkpoint_sha256": "0" * 64})
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        driver.validate_released_assets(broken, checkpoint, export)


def test_wrong_export_digest_is_refused(driver, tmp_path):
    spec, checkpoint, export, data = _asset_files(driver, "mh0", tmp_path)
    broken = driver.AssetSpec(**{**spec.__dict__, "export_sha256": "0" * 64})
    with pytest.raises(ValueError, match="export SHA-256"):
        driver.validate_released_assets(broken, checkpoint, export)


def test_mh1_rejects_wrong_head_even_with_matching_export_hash(driver, tmp_path):
    spec, checkpoint, export, _ = _asset_files(
        driver, "mh1", tmp_path, {"head": "matpes_r2scan"}
    )
    with pytest.raises(ValueError, match="omat_pbe"):
        driver.validate_released_assets(spec, checkpoint, export)


def test_mh1_rejects_removed_zbl(driver, tmp_path):
    spec, checkpoint, export, _ = _asset_files(
        driver, "mh1", tmp_path, {"has_zbl": False}
    )
    with pytest.raises(ValueError, match="ZBL"):
        driver.validate_released_assets(spec, checkpoint, export)


def test_mh1_rejects_wrong_radial_spline_points(driver, tmp_path):
    spec, checkpoint, export, _ = _asset_files(
        driver, "mh1", tmp_path, {"radial_embedding": {"num_spline_points": 256}}
    )
    with pytest.raises(ValueError, match="1024"):
        driver.validate_released_assets(spec, checkpoint, export)


def test_macefield_rejects_family_and_field_contract_disagreement(driver, tmp_path):
    for updates, match in (
        ({"model_type": "MACE"}, "MACEField"),
        ({"has_field_coupling": False}, "field coupling"),
        ({"h1_affine_mode": "m0_composite"}, "pre_linear_up"),
        ({"num_interactions": 1}, "two interactions"),
    ):
        root = tmp_path / str(abs(hash(json.dumps(updates, sort_keys=True))))
        root.mkdir()
        spec, checkpoint, export, data = _asset_files(
            driver, "macefield", root, updates
        )
        with pytest.raises(ValueError, match=match):
            driver.validate_released_assets(spec, checkpoint, export, model_data=data)


def test_macefield_native_input_rejects_an_export(driver, tmp_path):
    spec, checkpoint, _, data = _asset_files(driver, "macefield", tmp_path)
    export = tmp_path / "export.json"
    export.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no export"):
        driver.validate_released_assets(spec, checkpoint, export, model_data=data)


def test_synthetic_assets_cannot_satisfy_the_official_identity(driver, tmp_path):
    checkpoint = tmp_path / "mace-omat-0-medium.model"
    checkpoint.write_bytes(b"synthetic acceptance checkpoint")
    export = tmp_path / "export.json"
    export.write_text(json.dumps(_model_data("mh0")))
    with pytest.raises(ValueError, match="SHA-256"):
        driver.validate_released_assets(
            driver.OFFICIAL_ASSETS["mh0"], checkpoint, export
        )


# -- electric field --------------------------------------------------------


def test_macefield_defaults_to_the_global_field(driver):
    assert driver.normalize_electric_field("macefield", None) == pytest.approx(
        (0.01, -0.02, 0.03)
    )
    assert driver.normalize_electric_field(
        "macefield", [0.04, 0.05, -0.06]
    ) == pytest.approx((0.04, 0.05, -0.06))


@pytest.mark.parametrize(
    "field",
    ([0.1, 0.2], [0.1, 0.2, 0.3, 0.4], [math.nan, 0.0, 0.0], "abc", [[0.1, 0.2, 0.3]]),
)
def test_malformed_electric_field_is_refused(driver, field):
    with pytest.raises((TypeError, ValueError), match="electric_field|shape|finite"):
        driver.normalize_electric_field("macefield", field)


def test_field_free_routes_reject_a_global_field(driver):
    with pytest.raises(ValueError, match="field-free"):
        driver.normalize_electric_field("mh0", [0.01, -0.02, 0.03])


def test_hip_production_stage_source_is_discovered(driver, tmp_path):
    artifact = tmp_path / "stage.hipaco"
    artifact.write_bytes(b"hip artifact")
    (tmp_path / "module.hip").write_text("// hip production stage\n")
    session = SimpleNamespace(artifact_info=lambda _stage: {"path": str(artifact)})
    assert (
        driver._production_source(session, "r0_forward") == "// hip production stage\n"
    )


# -- correctness report ----------------------------------------------------


def _field_entries(driver, family, target):
    entries = {
        "deterministic_field": {
            "determinism": "deterministic",
            "policy_source": "exact",
            "exact": True,
            "atol": 0.0,
            "rtol": 0.0,
            "bitwise": True,
            "max_abs_error": 0.0,
            "max_rel_error": 0.0,
            "max_abs_reference": 1.0,
            "bitwise_drift": False,
            "policy_failed": False,
        }
    }
    if target != "host":
        entries["density_dot0"] = {
            "determinism": "atomic_dependent",
            "policy_source": "declared",
            "exact": False,
            "atol": 1.0e-4,
            "rtol": 1.0e-3,
            "bitwise": False,
            "max_abs_error": 1.0e-6,
            "max_rel_error": 1.0e-6,
            "max_abs_reference": 1.0,
            "bitwise_drift": True,
            "policy_failed": False,
        }
    if family == "macefield":
        host = target == "host"
        entries.update(
            {
                "electric_field_adj": {
                    "determinism": "atomic_dependent",
                    "policy_source": "exact" if host else "declared",
                    "exact": False,
                    "atol": 0.0 if host else 1.0e-5,
                    "rtol": 0.0 if host else 1.0e-4,
                    "bitwise": host,
                    "max_abs_error": 0.0 if host else 1.0e-7,
                    "max_rel_error": 0.0 if host else 1.0e-7,
                    "max_abs_reference": 1.0,
                    "bitwise_drift": False,
                    "policy_failed": False,
                },
                "polarization": {
                    "determinism": "atomic_dependent",
                    "policy_source": "exact" if host else "declared",
                    "exact": False,
                    "atol": 0.0 if host else 2.0e-7,
                    "rtol": 0.0 if host else 1.0e-4,
                    "bitwise": host,
                    "max_abs_error": 0.0 if host else 1.0e-8,
                    "max_rel_error": 0.0 if host else 1.0e-8,
                    "max_abs_reference": 1.0,
                    "bitwise_drift": False,
                    "policy_failed": False,
                },
                "field_adjoint_partial": {
                    "determinism": "atomic_dependent",
                    "policy_source": "exact" if host else "declared",
                    "exact": False,
                    "atol": 0.0 if host else 1.0e-4,
                    "rtol": 0.0 if host else 1.0e-3,
                    "bitwise": host,
                    "max_abs_error": 0.0 if host else 1.0e-6,
                    "max_rel_error": 0.0 if host else 1.0e-6,
                    "max_abs_reference": 1.0,
                    "bitwise_drift": False,
                    "policy_failed": False,
                },
            }
        )
    return entries


def _assets_record(driver, family):
    official = driver.OFFICIAL_ASSETS[family]
    record = {
        "origin": "released",
        "checkpoint": {
            "filename": official.checkpoint_filename,
            "sha256": official.checkpoint_sha256,
        },
        "export": None,
        "model_type": official.model_type,
        "head": official.head,
        "num_interactions": official.num_interactions,
        "has_zbl": official.has_zbl,
        "has_field_coupling": family == "macefield",
        "h1_affine_mode": "pre_linear_up" if family == "macefield" else None,
        "atomic_numbers_count": (
            len(official.atomic_numbers) if official.atomic_numbers else None
        ),
        "radial_spline_points": official.radial_spline_points,
    }
    if official.export_filename is not None:
        record["export"] = {
            "filename": official.export_filename,
            "sha256": official.export_sha256,
        }
    else:
        record["derived_export"] = {
            "source": "native-checkpoint",
            "model_type": official.model_type,
        }
    return record


def _workload_record(driver, family, repeat):
    atoms = 5 * repeat**3
    return {
        "structure": "perturbed-cubic-SrTiO3",
        "repeat": repeat,
        "atoms": atoms,
        "seed": 17,
        "position_noise_sigma_A": 0.01,
        "cutoff_A": 6.0,
        "skin_A": 0.5,
        "effective_cutoff_A": 6.5,
        "active_edges": atoms * 3,
        "candidate_edges": atoms * 4,
        "precision": "float32",
        "properties": ["energy", "forces", "stress"],
        "electric_field_V_per_A": (
            [0.01, -0.02, 0.03] if family == "macefield" else None
        ),
    }


def _final_record(driver, family, checkpoints):
    return {
        "checkpoint": checkpoints[-1],
        "ok": True,
        "energy_eV": -123.0,
        "reference_energy_eV": -123.0,
        "energy_error_eV_per_atom": 1.0e-7,
        "max_force_component_error_eV_per_A": 1.0e-6,
        "max_stress_component_error_eV_per_A3": 1.0e-7,
        "energy_threshold_eV_per_atom": 1.0e-5,
        "force_threshold_eV_per_A": 1.0e-4,
        "stress_threshold_eV_per_A3": 1.0e-5,
    }


def _correctness_report(driver, family="mh0", target="host", repeat=4):
    checkpoints = list(driver.EXPECTED_CHECKPOINTS[family])
    steps = [
        {
            "checkpoint": name,
            "ok": True,
            "comparison_ok": True,
            "failing_fields": [],
            "structural_errors": [],
            "mutations": {"reference": [], "development": []},
            "fields": copy.deepcopy(_field_entries(driver, family, target)),
        }
        for name in checkpoints
    ]
    source_sha = "a" * 64
    override = {
        "stage": "r0_forward",
        "source_sha256": source_sha,
        "admitted_source_sha256": source_sha,
        "identical_to_admitted": True,
        "generation_before": 1,
        "generation_after": 1,
        "checkpoints": checkpoints,
        "ok": True,
    }
    live_swap = {
        "stage": "r0_forward",
        "source_sha256": source_sha,
        "admitted_source_sha256": source_sha,
        "identical_to_admitted": True,
        "generation_before": 1,
        "generation_after": 2,
        "position_before": "initial",
        "position_after": "initial",
        "position_preserved": True,
        "checkpoints": checkpoints,
        "ok": True,
    }
    spread = None
    if target != "host":
        spread = {
            "repeat": 2,
            "policy_source": "declared",
            "samples": [0.0, 1.0e-7],
            "max_abs_error": 1.0e-7,
            "max_rel_error": 1.0e-7,
            "within_policy": True,
        }
    report = {
        "schema": "symmetrix.pipeline-lockstep-correctness/1",
        "family": family,
        "target": target,
        "precision": "float32",
        "assets": _assets_record(driver, family),
        "workload": _workload_record(driver, family, repeat),
        "policy": {
            "source": "route-declared",
            "never_widened": True,
            "scalar_tolerance": 0.0,
            "scalar_rtol": 0.0,
            "fields": copy.deepcopy(_field_entries(driver, family, target)),
        },
        "checkpoints": checkpoints,
        "steps": steps,
        "override": override,
        "live_swap": live_swap,
        "final": _final_record(driver, family, checkpoints),
        "spread": spread,
        "fallback": {"count": 0, "reason": None},
        "macefield": None,
    }
    if family == "macefield":
        report["macefield"] = {
            "electric_field_adj": {
                "max_abs_error": 1.0e-7,
                "tolerance": 1.0e-5,
                "ok": True,
            },
            "polarization": {
                "max_abs_error": 1.0e-8,
                "tolerance": 1.0e-5,
                "ok": True,
            },
            "finite_difference": {
                "step_V_per_A": 0.01,
                "tolerance": 1.0e-5,
                "max_abs_error": 1.0e-7,
                "ok": True,
            },
            "reset": {"adjoint_cleared": True, "repeat_ok": True},
        }
    return report


@pytest.mark.parametrize(
    "family,target",
    [
        ("mh0", "host"),
        ("mh0", "sm_120"),
        ("mh0", "gfx1151"),
        ("mh1", "host"),
        ("mh1", "sm_120"),
        ("mh1", "gfx1151"),
        ("macefield", "host"),
        ("macefield", "sm_120"),
        ("macefield", "gfx1151"),
    ],
)
def test_complete_correctness_report_is_accepted(driver, family, target):
    assert (
        driver.validate_correctness_report(_correctness_report(driver, family, target))
        is None
    )


def test_incomplete_route_checkpoints_are_refused(driver):
    report = _correctness_report(driver)
    report["steps"].pop()
    with pytest.raises(ValueError, match="checkpoint coverage"):
        driver.validate_correctness_report(report)


def test_checkpoint_order_and_duplicates_are_refused(driver):
    report = _correctness_report(driver)
    report["checkpoints"] = [
        report["checkpoints"][1],
        report["checkpoints"][0],
        *report["checkpoints"][2:],
    ]
    with pytest.raises(ValueError, match="order"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver)
    report["checkpoints"][1] = report["checkpoints"][0]
    with pytest.raises(ValueError, match="duplicate"):
        driver.validate_correctness_report(report)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("precision", "float64", "precision"),
        ("atoms", 319, "atoms"),
        ("active_edges", 0, "active_edges"),
        ("candidate_edges", 1, "candidate_edges"),
        ("cutoff_A", 5.0, "cutoff"),
        ("skin_A", 0.0, "skin"),
        ("effective_cutoff_A", 6.0, "effective cutoff"),
    ],
)
def test_workload_mismatch_is_refused(driver, field, value, match):
    report = _correctness_report(driver)
    report["workload"][field] = value
    with pytest.raises(ValueError, match=match):
        driver.validate_correctness_report(report)


def test_only_the_mh1_initial_checkpoint_may_have_no_fields(driver):
    report = _correctness_report(driver, "mh1")
    report["steps"][0]["fields"] = {}
    assert driver.validate_correctness_report(report) is None

    report = _correctness_report(driver, "mh1")
    report["steps"][1]["fields"] = {}
    with pytest.raises(ValueError, match="no compared fields"):
        driver.validate_correctness_report(report)

    for family in ("mh0", "macefield"):
        report = _correctness_report(driver, family)
        report["steps"][0]["fields"] = {}
        with pytest.raises(ValueError, match="no compared fields"):
            driver.validate_correctness_report(report)


def test_macefield_default_field_must_be_recorded(driver):
    report = _correctness_report(driver, "macefield")
    report["workload"]["electric_field_V_per_A"] = None
    with pytest.raises(ValueError, match="electric_field"):
        driver.validate_correctness_report(report)


def test_nonfield_report_rejects_a_global_field(driver):
    report = _correctness_report(driver, "mh0")
    report["workload"]["electric_field_V_per_A"] = [0.01, -0.02, 0.03]
    with pytest.raises(ValueError, match="field-free"):
        driver.validate_correctness_report(report)


def test_wrong_asset_hashes_are_refused_at_report_level(driver):
    report = _correctness_report(driver)
    report["assets"]["checkpoint"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        driver.validate_correctness_report(report)


def test_policy_source_is_required_for_every_field(driver):
    report = _correctness_report(driver)
    del report["policy"]["fields"]["deterministic_field"]["policy_source"]
    with pytest.raises(ValueError, match="policy_source"):
        driver.validate_correctness_report(report)


def test_sm120_atomic_field_requires_a_declared_nonzero_policy(driver):
    report = _correctness_report(driver, target="sm_120")
    del report["policy"]["fields"]["density_dot0"]
    with pytest.raises(ValueError, match="atomic|density_dot0"):
        driver.validate_correctness_report(report)


def test_sm120_bitwise_only_atomic_verdict_is_refused(driver):
    report = _correctness_report(driver, target="sm_120")
    entry = report["policy"]["fields"]["density_dot0"]
    entry["atol"] = 0.0
    entry["rtol"] = 0.0
    entry["bitwise"] = True
    with pytest.raises(ValueError, match="atomic|bitwise"):
        driver.validate_correctness_report(report)


def test_mh1_uses_its_native_atomic_policy_caps(driver):
    report = _correctness_report(driver, "mh1", "sm_120")
    containers = [report["policy"], *report["steps"]]
    for container in containers:
        fields = container["fields"]
        fields["directed_forces"] = fields.pop("density_dot0")
    assert driver.validate_correctness_report(report) is None

    report = _correctness_report(driver, "mh1", "sm_120")
    containers = [report["policy"], *report["steps"]]
    for container in containers:
        fields = container["fields"]
        fields["stress"] = fields.pop("density_dot0")
        fields["stress"]["determinism"] = "atomic"
    assert driver.validate_correctness_report(report) is None

    report = _correctness_report(driver, "mh0", "sm_120")
    for container in [report["policy"], *report["steps"]]:
        fields = container["fields"]
        fields["directed_forces"] = fields.pop("density_dot0")
    with pytest.raises(ValueError, match="widens the route tolerance"):
        driver.validate_correctness_report(report)


def test_checkpoint_varying_native_policies_preserve_each_contract(driver):
    report = _correctness_report(driver, "macefield", "sm_120")
    for step in report["steps"]:
        fields = step["fields"]
        fields["field_z[0]"] = fields.pop("density_dot0")
    initial = report["steps"][0]["fields"]["field_z[0]"]
    initial.update(
        determinism="deterministic",
        policy_source="exact",
        exact=True,
        atol=0.0,
        rtol=0.0,
        bitwise=True,
        max_abs_error=0.0,
        max_rel_error=0.0,
        bitwise_drift=False,
    )
    report["policy"]["fields"] = driver._aggregate_policy_fields(
        [
            {
                "steps": [
                    {"comparison": {"fields": step["fields"]}}
                    for step in report["steps"]
                ]
            }
        ]
    )
    assert len(report["policy"]["fields"]["field_z[0]"]["variants"]) == 2
    assert driver.validate_correctness_report(report) is None

    report["policy"]["fields"]["field_z[0]"]["variants"][0]["atol"] = 1.0
    with pytest.raises(ValueError, match="widens|bitwise"):
        driver.validate_correctness_report(report)


def test_silent_tolerance_widening_is_refused(driver):
    report = _correctness_report(driver, target="sm_120")
    entry = report["policy"]["fields"]["density_dot0"]
    entry["atol"] = 1.0
    with pytest.raises(ValueError, match="widen|atol"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver)
    report["policy"]["never_widened"] = False
    with pytest.raises(ValueError, match="never_widened"):
        driver.validate_correctness_report(report)


@pytest.mark.parametrize("section", ["override", "live_swap"])
def test_override_and_swap_provenance_is_required(driver, section):
    report = _correctness_report(driver)
    del report[section]
    with pytest.raises(ValueError, match=section):
        driver.validate_correctness_report(report)


def test_override_must_be_identical_source(driver):
    report = _correctness_report(driver)
    report["override"]["admitted_source_sha256"] = "b" * 64
    report["override"]["identical_to_admitted"] = False
    with pytest.raises(ValueError, match="identical"):
        driver.validate_correctness_report(report)


def test_live_swap_must_increment_generation_and_preserve_position(driver):
    report = _correctness_report(driver)
    report["live_swap"]["generation_after"] = 1
    with pytest.raises(ValueError, match="generation"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver)
    report["live_swap"]["position_after"] = "begin"
    with pytest.raises(ValueError, match="position"):
        driver.validate_correctness_report(report)


def test_macefield_field_results_are_required(driver):
    for key in ("electric_field_adj", "polarization", "finite_difference"):
        report = _correctness_report(driver, "macefield")
        del report["macefield"][key]
        with pytest.raises(ValueError, match=key):
            driver.validate_correctness_report(report)


def test_polarization_finite_difference_contract_is_strict(driver):
    report = _correctness_report(driver, "macefield")
    report["macefield"]["finite_difference"]["step_V_per_A"] = 0.02
    with pytest.raises(ValueError, match="0.01"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver, "macefield")
    report["macefield"]["finite_difference"]["tolerance"] = 1.0e-4
    with pytest.raises(ValueError, match="tolerance"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver, "macefield")
    report["macefield"]["finite_difference"]["max_abs_error"] = 1.0e-4
    with pytest.raises(ValueError, match="finite_difference"):
        driver.validate_correctness_report(report)


@pytest.mark.parametrize(
    "field,value,error_key",
    [
        ("energy_error_eV_per_atom", 2.0e-5, "energy"),
        ("max_force_component_error_eV_per_A", 1.0e-4, "force"),
        ("max_stress_component_error_eV_per_A3", 2.0e-5, "stress"),
    ],
)
def test_whole_module_thresholds_are_enforced(driver, field, value, error_key):
    report = _correctness_report(driver)
    report["final"][field] = value
    with pytest.raises(ValueError, match=error_key):
        driver.validate_correctness_report(report)


def test_final_thresholds_cannot_be_widened(driver):
    report = _correctness_report(driver)
    report["final"]["energy_threshold_eV_per_atom"] = 1.0e-4
    with pytest.raises(ValueError, match="threshold"):
        driver.validate_correctness_report(report)


def test_missing_final_results_are_refused(driver):
    report = _correctness_report(driver)
    del report["final"]
    with pytest.raises(ValueError, match="final"):
        driver.validate_correctness_report(report)


def test_array_payloads_are_refused(driver):
    report = _correctness_report(driver)
    report["steps"][0]["force_payload"] = [0.0] * 320
    with pytest.raises(ValueError, match="array payload"):
        driver.validate_correctness_report(report)


def test_nonzero_fallback_is_refused(driver):
    report = _correctness_report(driver)
    report["fallback"]["count"] = 1
    with pytest.raises(ValueError, match="fallback"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver)
    report["fallback"]["reason"] = "direct-fallback"
    with pytest.raises(ValueError, match="fallback"):
        driver.validate_correctness_report(report)


def test_sm120_requires_reference_reference_spread(driver):
    report = _correctness_report(driver, target="sm_120")
    del report["spread"]
    with pytest.raises(ValueError, match="spread"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver, target="sm_120")
    report["spread"]["within_policy"] = False
    with pytest.raises(ValueError, match="spread"):
        driver.validate_correctness_report(report)


# -- memory report ---------------------------------------------------------


def _workspace_record(value=4096):
    return {
        "warm": value,
        "samples": [value] * 11,
        "after": value,
        "min": value,
        "max": value,
        "stable": True,
    }


def _memory_report(driver, family="mh0", target="host"):
    host = target == "host"
    report = {
        "schema": "symmetrix.pipeline-lockstep-memory/1",
        "family": family,
        "target": target,
        "precision": "float32",
        "assets": _assets_record(driver, family),
        "workload": _workload_record(driver, family, 10),
        "policy": {
            "source": "route-declared",
            "never_widened": True,
            "scalar_tolerance": 0.0,
            "scalar_rtol": 0.0,
            "fields": copy.deepcopy(_field_entries(driver, family, target)),
        },
        "checkpoints": list(driver.EXPECTED_CHECKPOINTS[family]),
        "repeat": 10,
        "runs": [
            {
                "repeat": index,
                "ok": True,
                "position": driver.EXPECTED_CHECKPOINTS[family][-1],
                "checkpoint_count": len(driver.EXPECTED_CHECKPOINTS[family]),
            }
            for index in range(1, 11)
        ],
        "spread": (
            None
            if host
            else {
                "repeat": 2,
                "policy_source": "declared",
                "samples": [0.0, 1.0e-7],
                "max_abs_error": 1.0e-7,
                "max_rel_error": 1.0e-7,
                "within_policy": True,
            }
        ),
        "memory": {
            "after_warm": {
                "process_rss_bytes": 1_000_000_000,
                "device_memory_bytes": None if host else 1_000_000_000,
            },
            "after_checkpoints": {
                "process_rss_bytes": 1_050_000_000,
                "device_memory_bytes": None if host else 1_020_000_000,
            },
            "growth_bytes": 50_000_000,
            "device_growth_bytes": None if host else 20_000_000,
            "max_growth_bytes": driver.MAX_MEMORY_GROWTH_BYTES,
            "bounded": True,
            "device_measurement": (
                None
                if host
                else {
                    "scope": "global-device",
                    "exclusive": True,
                    "process_count": 1,
                    "competing_processes": 0,
                    "query": "nvidia-smi --query-compute-apps=pid",
                    "limitation": "device usage is a global measurement",
                }
            ),
            "native_workspace": {
                "reference": _workspace_record(),
                "development": _workspace_record(),
            },
            "native_allocations": (
                {
                    "reference": {"warm": [1, 2], "after": [1, 2], "stable": True},
                    "development": {"warm": [1, 2], "after": [1, 2], "stable": True},
                }
                if family == "mh1"
                else None
            ),
            "live_states": 2,
            "per_stage_array_count": 0,
            "per_stage_arrays_retained": False,
            "retention_verdict": "bounded",
            "retention_basis": (
                "native workspace bytes, MH1 allocation generations, and a "
                "recursive report array scan"
            ),
            "evidence_limits": (
                "host RSS, global device memory, native workspace bytes, MH1 "
                "allocation generations, and report array scans"
            ),
        },
        "fallback": {"count": 0, "reason": None},
    }
    return report


@pytest.mark.parametrize(
    "family,target",
    [("mh0", "host"), ("mh0", "sm_120"), ("mh1", "host"), ("macefield", "sm_120")],
)
def test_complete_memory_report_is_accepted(driver, family, target):
    assert driver.validate_memory_report(_memory_report(driver, family, target)) is None


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("repeat", 9, "repeat"),
        ("atoms", 4999, "atoms"),
        ("precision", "float64", "precision"),
    ],
)
def test_memory_workload_mismatch_is_refused(driver, field, value, match):
    report = _memory_report(driver)
    report["workload"][field] = value
    with pytest.raises(ValueError, match=match):
        driver.validate_memory_report(report)


def test_memory_requires_all_ten_identity_runs(driver):
    report = _memory_report(driver)
    report["runs"].pop()
    with pytest.raises(ValueError, match="repeat-10"):
        driver.validate_memory_report(report)


def test_memory_growth_must_be_bounded(driver):
    report = _memory_report(driver)
    report["memory"]["after_checkpoints"]["process_rss_bytes"] = 2_000_000_000
    report["memory"]["growth_bytes"] = 1_000_000_000
    with pytest.raises(ValueError, match="bounded"):
        driver.validate_memory_report(report)
    report = _memory_report(driver)
    report["memory"]["bounded"] = False
    with pytest.raises(ValueError, match="bounded"):
        driver.validate_memory_report(report)


def test_per_stage_array_retention_is_refused(driver):
    report = _memory_report(driver)
    report["memory"]["per_stage_arrays_retained"] = True
    with pytest.raises(ValueError, match="per-stage"):
        driver.validate_memory_report(report)
    report = _memory_report(driver)
    report["memory"]["per_stage_array_count"] = 1
    with pytest.raises(ValueError, match="per-stage"):
        driver.validate_memory_report(report)


def test_memory_report_rejects_nonzero_fallback_and_arrays(driver):
    report = _memory_report(driver)
    report["fallback"]["count"] = 1
    with pytest.raises(ValueError, match="fallback"):
        driver.validate_memory_report(report)
    report = _memory_report(driver)
    report["runs"][0]["state_payload"] = [0.0] * 64
    with pytest.raises(ValueError, match="array payload"):
        driver.validate_memory_report(report)


# -- configuration, layout, and native evidence ----------------------------


def test_private_cache_root_stays_independent_of_production_jit(
    driver, tmp_path, monkeypatch
):
    from symmetrix import jit
    from symmetrix.pipeline_artifacts import validate_cache_root

    production = tmp_path / "production"
    private = tmp_path / "private"
    monkeypatch.setattr(jit, "default_jit_cache_root", lambda: production)
    monkeypatch.delenv("SYMMETRIX_JIT_CACHE", raising=False)
    driver._configure_process(SimpleNamespace(cache_root=str(private), target="host"))
    assert "SYMMETRIX_JIT_CACHE" not in os.environ
    assert private.resolve() != production.resolve()
    assert validate_cache_root(private, has_overrides=True) == private.resolve()

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(production))
    driver._configure_process(SimpleNamespace(cache_root=str(private), target="host"))
    assert os.environ["SYMMETRIX_JIT_CACHE"] == str(production)


def test_measured_extents_use_logical_extents_and_require_distinct(driver):
    summary = {"logical_extents": {"edges": 3, "active_edges": 3, "candidate_edges": 4}}
    assert driver._measured_edge_extents(summary) == (3, 4)
    with pytest.raises(ValueError, match="candidate"):
        driver._measured_edge_extents({"active_edges": 3, "candidate_edges": 3})


class _LayoutSession:
    def __init__(self, arrays, valid):
        self._arrays = arrays
        self._valid = valid

    def state_summary(self):
        return {"valid_fields": self._valid}

    def state_array(self, name):
        return self._arrays[name]


def test_final_numeric_normalizes_flattened_foundation_layout(driver):
    session = _LayoutSession(
        {
            "node_energies": [1.0, 2.0],
            "atom_forces": [0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
            "stress": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        },
        {"atom_forces"},
    )
    record = driver._final_numeric(session, "mh0", 10.0, 2)
    assert record["forces"].tolist() == [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]]
    assert record["stress"].shape == (3, 3)
    assert record["stress"][2, 0] == 6.0


def test_final_numeric_preserves_full_mh1_layout(driver):
    session = _LayoutSession(
        {
            "node_energies": [4.0],
            "node_forces": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            "stress": [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        },
        {"node_forces"},
    )
    record = driver._final_numeric(session, "mh1", 20.0, 2)
    assert record["forces"].tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert record["stress"].tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ]


def test_final_numeric_refuses_broadcastable_force_shape(driver):
    session = _LayoutSession(
        {
            "node_energies": [0.0],
            "atom_forces": [1.0, 2.0],
            "stress": [0.0] * 9,
        },
        {"atom_forces"},
    )
    with pytest.raises(ValueError, match="forces"):
        driver._final_numeric(session, "mh0", 1.0, 3)


class _TwoAtom:
    def __init__(self):
        self.info = {}

    def __len__(self):
        return 2

    def get_volume(self):
        return 1.0


class _ManyAtom(_TwoAtom):
    def __len__(self):
        return 5000


class _RecordedCalculator:
    calls = []

    def __init__(self, model, **kwargs):
        self.model = model
        self.kwargs = kwargs
        self.evaluator = object()
        self.properties = []
        self.results = {
            "energy": -1.0,
            "forces": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "stress": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
        type(self).calls.append(self)

    def calculate(self, atoms, properties=None):
        self.properties = list(properties or [])


def test_whole_model_control_uses_skin_and_voigt_conversion(driver, monkeypatch):
    import numpy as np
    from ase.stress import voigt_6_to_full_3x3_stress

    _RecordedCalculator.calls = []
    monkeypatch.setattr(driver, "_calculator_class", lambda: _RecordedCalculator)
    calculator, results = driver._whole_model_results(
        Path("model.json"), _TwoAtom(), "mh1", None
    )
    assert calculator.kwargs["neighbor_skin"] == pytest.approx(0.5)
    assert calculator.kwargs["execution_pipeline"] == "whole-module"
    assert results["forces"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert results["stress"] == pytest.approx(
        voigt_6_to_full_3x3_stress(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    )
    assert calculator.evaluator is not None
    calculator.evaluator = None


def _native_field(**updates):
    entry = {
        "determinism": "atomic_dependent",
        "policy_source": "declared",
        "exact": False,
        "atol": 1.0e-4,
        "rtol": 1.0e-3,
        "bitwise": False,
        "max_abs_error": 0.0,
        "max_rel_error": 0.0,
        "max_abs_reference": 2.0,
        "bitwise_drift": False,
        "policy_failed": False,
    }
    entry.update(updates)
    return entry


def _lockstep_document(*field_sets):
    return {
        "ok": True,
        "steps": [
            {
                "checkpoint": f"checkpoint-{index}",
                "comparison": {"fields": copy.deepcopy(fields)},
            }
            for index, fields in enumerate(field_sets)
        ],
    }


def test_native_aggregation_uses_later_worst_error(driver):
    document = _lockstep_document(
        {
            "density": _native_field(
                max_abs_error=1.0e-8,
                max_rel_error=1.0e-9,
                max_abs_reference=0.5,
            )
        },
        {
            "density": _native_field(
                max_abs_error=5.0e-5,
                max_rel_error=6.0e-6,
                max_abs_reference=0.75,
                bitwise_drift=True,
            )
        },
    )
    fields = driver._aggregate_policy_fields([document])
    entry = fields["density"]
    assert entry["determinism"] == "atomic_dependent"
    assert entry["max_abs_error"] == pytest.approx(5.0e-5)
    assert entry["max_rel_error"] == pytest.approx(6.0e-6)
    assert entry["max_abs_reference"] == pytest.approx(0.75)
    assert entry["bitwise_drift"] is True


def test_native_aggregation_requires_metrics_and_preserves_changed_policies(driver):
    entry = _native_field()
    del entry["max_abs_reference"]
    with pytest.raises(ValueError, match="max_abs_reference"):
        driver._aggregate_policy_fields([_lockstep_document({"density": entry})])
    broken = _native_field()
    del broken["determinism"]
    with pytest.raises(ValueError, match="determinism"):
        driver._aggregate_policy_fields([_lockstep_document({"density": broken})])
    document = _lockstep_document(
        {"density": _native_field()},
        {"density": _native_field(atol=2.0e-4)},
    )
    aggregated = driver._aggregate_policy_fields([document])
    variants = aggregated["density"]["variants"]
    assert [variant["atol"] for variant in variants] == [1.0e-4, 2.0e-4]


def test_spread_uses_actual_reference_magnitude(driver):
    document = _lockstep_document(
        {
            "density": _native_field(
                max_abs_error=5.0e-4,
                max_rel_error=1.0e-6,
                max_abs_reference=0.1,
            ),
            "exact": _native_field(
                determinism="deterministic",
                max_abs_error=1.0,
                max_abs_reference=1.0,
            ),
        }
    )
    spread = driver._spread_report(
        "sm_120", [document, _lockstep_document({"density": _native_field()})]
    )
    assert spread["repeat"] == 2
    assert spread["samples"] == pytest.approx([5.0e-4, 0.0])
    assert spread["max_abs_error"] == pytest.approx(5.0e-4)
    # The invented error-derived bound would have used 1.0 and accepted this.
    assert spread["within_policy"] is False


class _FakeLockstepReport:
    def __init__(self, document):
        self.ok = document["ok"]
        self.steps = tuple(document["steps"])
        self._document = document

    def to_dict(self):
        return copy.deepcopy(self._document)


class _FakeSession:
    def __init__(self, route, checkpoints, workspace, allocations=None):
        self._cursor = SimpleNamespace(workspace_bytes=workspace)
        if allocations is not None:
            self._cursor.allocation_generations = lambda: allocations
        self._summary = {
            "route": route,
            "active_edges": 11,
            "candidate_edges": 19,
        }
        self.checkpoints = tuple(checkpoints)
        self.position = checkpoints[-1]

    def state_summary(self):
        return dict(self._summary)

    def reset(self):
        pass

    def close(self):
        pass


class _FakePipeline:
    route = "mh1"
    checkpoints = ()
    workspace = 4096
    allocations = {"z_buffer": 4, "a_buffer": 3}
    created = []

    def __init__(self, model, *, target, precision, cache_root, neighbor_skin):
        self.model = model
        self.target = target
        self.precision = precision
        self.cache_root = cache_root
        self.neighbor_skin = neighbor_skin
        type(self).created.append(self)

    def prepare(self, graph, electric_field=None):
        return _FakeSession(
            self.route, self.checkpoints, self.workspace, self.allocations
        )

    def close(self):
        pass


class _FakeLockstep:
    documents = []

    def __init__(self, reference, development):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self):
        return _FakeLockstepReport(type(self).documents.pop(0))


def _fake_report_document(driver, family, error, target="sm_120"):
    field = _native_field(max_abs_error=error)
    if target == "host":
        field = _native_field(
            determinism="deterministic",
            policy_source="exact",
            exact=True,
            atol=0.0,
            rtol=0.0,
            bitwise=True,
            max_abs_error=0.0,
            max_rel_error=0.0,
            bitwise_drift=False,
        )
    return {
        "ok": True,
        "steps": [
            {
                "checkpoint": name,
                "comparison": {"fields": {"state": field}},
            }
            for name in driver.EXPECTED_CHECKPOINTS[family]
        ],
    }


@pytest.mark.parametrize("target", ["host", "sm_120"])
def test_memory_orchestration_records_native_evidence(
    driver, tmp_path, monkeypatch, target
):
    family = "mh1"
    _FakePipeline.route = family
    _FakePipeline.checkpoints = driver.EXPECTED_CHECKPOINTS[family]
    _FakePipeline.workspace = 4096
    _FakePipeline.allocations = {"z_buffer": 4, "a_buffer": 3}
    _FakePipeline.created = []
    _FakeLockstep.documents = [
        _fake_report_document(driver, family, 1.0e-3, target),
        *(
            _fake_report_document(driver, family, 1.0e-6 * index, target)
            for index in range(1, 11)
        ),
    ]
    monkeypatch.setattr(driver, "_ensure_target_backend", lambda target: None)
    monkeypatch.setattr(
        driver,
        "validate_released_assets",
        lambda *args, **kwargs: {
            "origin": "released",
            "checkpoint": {
                "filename": driver.OFFICIAL_ASSETS[family].checkpoint_filename,
                "sha256": driver.OFFICIAL_ASSETS[family].checkpoint_sha256,
            },
            "export": {
                "filename": driver.OFFICIAL_ASSETS[family].export_filename,
                "sha256": driver.OFFICIAL_ASSETS[family].export_sha256,
            },
            "model_type": "MACE_Nonlinear",
            "head": "omat_pbe",
            "num_interactions": 2,
            "has_zbl": True,
        },
    )
    monkeypatch.setattr(driver, "build_workload", lambda repeat: _ManyAtom())
    monkeypatch.setattr(driver, "normalize_electric_field", lambda family, values: None)
    monkeypatch.setattr(
        driver,
        "_exclusive_gpu_evidence",
        lambda: {
            "scope": "global-device",
            "exclusive": True,
            "process_count": 1,
            "competing_processes": 0,
            "query": "nvidia-smi --query-compute-apps=pid",
            "limitation": "device usage is a global measurement",
        },
    )
    rss = iter([1_000_000_000, 1_000_010_000])
    monkeypatch.setattr(driver, "_process_rss_bytes", lambda: next(rss))
    device = iter([2_000_000_000, 2_000_005_000])
    monkeypatch.setattr(driver, "_device_memory_bytes", lambda: next(device))
    monkeypatch.setattr(driver, "_pipeline_class", lambda: _FakePipeline)
    monkeypatch.setattr(driver, "_lockstep_class", lambda: _FakeLockstep)
    cache_root = tmp_path / "private-cache"
    args = SimpleNamespace(
        family=family,
        checkpoint="mh1.model",
        export="export.json",
        target=target,
        repeat=10,
        cache_root=str(cache_root),
        output=str(tmp_path / "report.json"),
        electric_field=None,
    )
    report = driver.run_memory(args)
    driver.validate_memory_report(report)
    assert _FakePipeline.created[0].neighbor_skin == pytest.approx(0.5)
    assert _FakePipeline.created[0].cache_root == cache_root
    assert report["workload"]["active_edges"] == 11
    assert report["workload"]["candidate_edges"] == 19
    policy = report["policy"]["fields"]["state"]
    expected_determinism = "atomic_dependent" if target == "sm_120" else "deterministic"
    assert policy["determinism"] == expected_determinism
    expected_policy_error = 0.0 if target == "host" else 1.0e-5
    assert policy["max_abs_error"] == pytest.approx(expected_policy_error)
    assert policy["max_abs_reference"] == pytest.approx(2.0)
    if target == "sm_120":
        assert report["spread"]["repeat"] == 10
        assert report["spread"]["samples"][-1] == pytest.approx(1.0e-5)
    else:
        assert report["spread"] is None
        assert report["memory"]["after_warm"]["device_memory_bytes"] is None
        assert report["memory"]["after_checkpoints"]["device_memory_bytes"] is None
    workspace = report["memory"]["native_workspace"]["reference"]
    assert workspace["samples"] == [4096] * 11
    assert workspace["stable"] is True
    allocations = report["memory"]["native_allocations"]["reference"]
    assert allocations["warm"] == [3, 4]
    assert allocations["after"] == [3, 4]
    assert allocations["stable"] is True
    expected_device_growth = 5000 if target == "sm_120" else None
    assert report["memory"]["device_growth_bytes"] == expected_device_growth
    assert report["memory"]["live_states"] == 2
    assert report["memory"]["per_stage_array_count"] == 0
    assert report["memory"]["retention_verdict"] == "bounded"


def test_competing_gpu_process_fails_rather_than_skipping(driver, monkeypatch):
    monkeypatch.setattr(driver, "_cuda_is_available", lambda: True)
    monkeypatch.setattr(driver, "_gpu_compute_pids", lambda: [os.getpid(), 999999])
    with pytest.raises(ValueError, match="competing"):
        driver._exclusive_gpu_evidence()
    monkeypatch.setattr(driver, "_cuda_is_available", lambda: False)
    with pytest.raises(ValueError, match="available"):
        driver._exclusive_gpu_evidence()


def test_nested_numeric_payload_is_refused(driver):
    report = _correctness_report(driver)
    report["steps"][0]["force_payload"] = [
        [0.0, 1.0, 2.0],
        [3.0, 4.0, 5.0],
    ]
    with pytest.raises(ValueError, match="array payload"):
        driver.validate_correctness_report(report)
    report = _correctness_report(driver)
    report["steps"][0]["vector_payload"] = [0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match="array payload"):
        driver.validate_correctness_report(report)


def test_schema_numeric_sequences_are_allowed(driver):
    report = _correctness_report(driver, target="sm_120")
    report["spread"]["repeat"] = 10
    report["spread"]["samples"] = [0.0] * 10
    report["spread"]["max_abs_error"] = 0.0
    assert driver.validate_correctness_report(report) is None
    report = _correctness_report(driver, "macefield", "host")
    assert driver.validate_correctness_report(report) is None


def test_device_only_growth_is_gated(driver):
    report = _memory_report(driver, "mh1", "sm_120")
    report["memory"]["after_checkpoints"]["device_memory_bytes"] += 1024**3
    report["memory"]["device_growth_bytes"] += 1024**3
    with pytest.raises(ValueError, match="bounded"):
        driver.validate_memory_report(report)


def test_per_repeat_workspace_growth_is_refused(driver):
    report = _memory_report(driver, "mh1", "sm_120")
    workspace = report["memory"]["native_workspace"]["reference"]
    workspace["samples"][4] += 8
    workspace["max"] = max(workspace["samples"])
    workspace["stable"] = False
    with pytest.raises(ValueError, match="workspace"):
        driver.validate_memory_report(report)


def test_allocation_generation_growth_is_refused(driver):
    report = _memory_report(driver, "mh1", "sm_120")
    allocations = report["memory"]["native_allocations"]["development"]
    allocations["after"] = [1, 3]
    allocations["stable"] = False
    with pytest.raises(ValueError, match="allocation"):
        driver.validate_memory_report(report)


def test_memory_budget_is_pinned_and_growth_must_be_consistent(driver):
    report = _memory_report(driver)
    report["memory"]["max_growth_bytes"] = driver.MAX_MEMORY_GROWTH_BYTES + 1
    with pytest.raises(ValueError, match="budget"):
        driver.validate_memory_report(report)
    report = _memory_report(driver)
    report["memory"]["growth_bytes"] += 1
    with pytest.raises(ValueError, match="disagrees"):
        driver.validate_memory_report(report)
    report = _memory_report(driver)
    report["memory"]["after_checkpoints"]["process_rss_bytes"] = (
        report["memory"]["after_warm"]["process_rss_bytes"] - 1000
    )
    report["memory"]["growth_bytes"] = -1000
    assert driver.validate_memory_report(report) is None
    report = _memory_report(driver, "mh1", "sm_120")
    report["memory"]["after_checkpoints"]["device_memory_bytes"] = (
        report["memory"]["after_warm"]["device_memory_bytes"] - 8 * 1024**2
    )
    report["memory"]["device_growth_bytes"] = -8 * 1024**2
    assert driver.validate_memory_report(report) is None


def test_device_measurement_requires_exclusivity(driver):
    report = _memory_report(driver, "mh1", "sm_120")
    report["memory"]["device_measurement"]["exclusive"] = False
    with pytest.raises(ValueError, match="exclusive"):
        driver.validate_memory_report(report)
    report = _memory_report(driver, "mh1", "sm_120")
    report["memory"]["device_measurement"]["competing_processes"] = 1
    with pytest.raises(ValueError, match="competing"):
        driver.validate_memory_report(report)


def test_memory_sm120_requires_spread_from_native_runs(driver):
    report = _memory_report(driver, "mh1", "sm_120")
    del report["spread"]
    with pytest.raises(ValueError, match="spread"):
        driver.validate_memory_report(report)


def test_memory_retention_verdict_must_match_observations(driver):
    report = _memory_report(driver)
    report["memory"]["per_stage_array_count"] = 1
    report["memory"]["per_stage_arrays_retained"] = True
    report["memory"]["retention_verdict"] = "bounded"
    with pytest.raises(ValueError, match="per-stage"):
        driver.validate_memory_report(report)
    report = _memory_report(driver)
    report["memory"]["retention_verdict"] = "unbounded"
    with pytest.raises(ValueError, match="retention"):
        driver.validate_memory_report(report)


# -- CLI -------------------------------------------------------------------


def _cli_args(tmp_path, command="qualify", **overrides):
    values = {
        "command": command,
        "family": "mh0",
        "checkpoint": str(tmp_path / "mace-omat-0-medium.model"),
        "export": str(tmp_path / "export.json"),
        "target": "host",
        "repeat": 4 if command == "qualify" else 10,
        "cache_root": str(tmp_path / "cache"),
        "output": str(tmp_path / "report.json"),
    }
    values.update(overrides)
    args = [values.pop("command")]
    for key, value in values.items():
        if value is None:
            continue
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    return args


def test_qualify_cli_parses_and_dispatches(driver, tmp_path, monkeypatch):
    observed = {}

    def fake_qualify(args):
        observed.update(vars(args))
        return _correctness_report(driver)

    monkeypatch.setattr(driver, "run_qualify", fake_qualify, raising=False)
    code = driver.main(_cli_args(tmp_path))
    assert code == 0
    assert observed["family"] == "mh0"
    assert observed["target"] == "host"
    assert observed["repeat"] == 4
    assert observed["electric_field"] is None


def test_memory_cli_defaults_to_repeat_ten(driver, tmp_path, monkeypatch):
    observed = {}

    def fake_memory(args):
        observed.update(vars(args))
        return _memory_report(driver)

    monkeypatch.setattr(driver, "run_memory", fake_memory, raising=False)
    code = driver.main(_cli_args(tmp_path, "memory"))
    assert code == 0
    assert observed["repeat"] == 10


def test_export_is_required_for_mh0_and_mh1(driver, tmp_path):
    assert driver.main(_cli_args(tmp_path, export=None)) == 2


def test_export_is_rejected_for_the_macefield_native_input(driver, tmp_path):
    args = _cli_args(tmp_path, family="macefield", export=str(tmp_path / "x.json"))
    assert driver.main(args) == 2


def test_qualify_rejects_a_reduced_workload(driver, tmp_path):
    assert driver.main(_cli_args(tmp_path, repeat=2)) == 2
    assert driver.main(_cli_args(tmp_path, command="memory", repeat=4)) == 2


def test_nonfield_cli_rejects_electric_field(driver, tmp_path):
    args = _cli_args(tmp_path) + ["--electric-field", "0.01", "-0.02", "0.03"]
    assert driver.main(args) == 2


def test_malformed_cli_electric_field_is_rejected(driver, tmp_path):
    args = _cli_args(tmp_path, family="macefield", export=None)
    args += ["--electric-field", "nan", "0.0", "0.0"]
    assert driver.main(args) == 2
