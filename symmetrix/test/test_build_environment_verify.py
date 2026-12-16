"""Environment binding checks for the build frontend's ``verify`` command.

An installed package is a copy of the source tree it was built from, and nothing
about a stale copy looks wrong at runtime. These tests pin the comparison that
turns a stale or foreign install into a non-zero exit instead of a plausible
number: which mismatch is named, which remedy is offered, and which findings are
warnings rather than failures.
"""

import importlib
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TOOLS_ROOT = REPOSITORY_ROOT / "tools"
sys.path.insert(0, str(TOOLS_ROOT))

environment_verify = importlib.import_module("_symmetrix_build.environment_verify")

WORKTREE = Path("/work/tree")
TREE_SOURCE = "be20fc6686d991626b7c978289e0992fc9e004b6c1b6612689ac1bd3b69694e3"
TREE_NATIVE = "8a0e565bab906d1ee07338f832de4bfeec651b1ff905af56efbf8deb947cbd0a"
STALE_SOURCE = "cc8bf90ee174fef5aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
STALE_NATIVE = "79e17175bf759015bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
DISTRIBUTION_URL = f"file://{WORKTREE}/symmetrix"


def _report(**overrides):
    arguments = {
        "worktree": WORKTREE,
        "backend": "cpu",
        "tree_source_sha": TREE_SOURCE,
        "tree_native_sha": TREE_NATIVE,
        "package_source_sha": TREE_SOURCE,
        "package_native_sha": TREE_NATIVE,
        "distribution_url": DISTRIBUTION_URL,
        "uninitialized_submodules": (),
        "package_error": None,
    }
    arguments.update(overrides)
    return environment_verify.compare_environment(**arguments)


def _codes(report):
    return [finding["code"] for finding in report["findings"]]


def test_a_matching_install_passes():
    report = _report()

    assert report["status"] == "ok"
    assert report["findings"] == []
    assert environment_verify.verify_exit_code(report) == 0


def test_a_source_mismatch_names_the_reinstall_not_a_rerun():
    report = _report(package_source_sha=STALE_SOURCE)

    assert report["status"] == "stale"
    assert _codes(report) == ["source-mismatch"]
    finding = report["findings"][0]
    assert STALE_SOURCE[:16] in finding["message"]
    assert TREE_SOURCE[:16] in finding["message"]
    assert "install" in finding["remedy"]
    assert environment_verify.verify_exit_code(report) == 1


def test_a_native_only_mismatch_points_at_develop():
    report = _report(package_native_sha=STALE_NATIVE)

    assert report["status"] == "stale"
    assert _codes(report) == ["native-mismatch"]
    assert "develop" in report["findings"][0]["remedy"]
    assert environment_verify.verify_exit_code(report) == 1


def test_both_mismatches_are_reported_together():
    report = _report(package_source_sha=STALE_SOURCE, package_native_sha=STALE_NATIVE)

    assert report["status"] == "stale"
    assert _codes(report) == ["source-mismatch", "native-mismatch"]


def test_a_copy_of_another_worktree_is_unbound():
    foreign = "/work/other/symmetrix"
    report = _report(distribution_url=f"file://{foreign}")

    assert report["status"] == "unbound"
    assert _codes(report) == ["foreign-worktree"]
    assert foreign in report["findings"][0]["message"]
    assert environment_verify.verify_exit_code(report) == 1


def test_an_unimportable_package_is_unbound_and_names_the_selector():
    report = _report(
        package_source_sha=None,
        package_native_sha=None,
        package_error="no symmetrix backend matches 'cuda13-sm120'",
    )

    assert report["status"] == "unbound"
    assert _codes(report) == ["package-not-importable", "missing-provenance"]
    assert "cuda13-sm120" in report["findings"][0]["message"]
    assert environment_verify.verify_exit_code(report) == 1


def test_a_missing_provenance_is_unbound_not_matching():
    report = _report(package_source_sha=None, package_native_sha=None)

    assert report["status"] == "unbound"
    assert "missing-provenance" in _codes(report)
    assert environment_verify.verify_exit_code(report) == 1


def test_uninitialized_submodules_warn_without_failing():
    report = _report(
        uninitialized_submodules=("libsymmetrix/external/kokkos-fft/tpls/kokkos",)
    )

    assert report["status"] == "ok"
    assert _codes(report) == ["uninitialized-submodules"]
    assert report["findings"][0]["severity"] == "warning"
    assert "submodule update --init --recursive" in report["findings"][0]["remedy"]
    assert environment_verify.verify_exit_code(report) == 0


def test_the_matching_worktree_compares_by_path_not_by_string_prefix():
    # A sibling directory whose name extends the worktree's must not bind.
    report = _report(distribution_url=f"file://{WORKTREE}-other/symmetrix")

    assert report["status"] == "unbound"
    assert _codes(report) == ["foreign-worktree"]


def test_the_human_report_leads_with_the_verdict_and_the_command_to_fix_it():
    stale = environment_verify.render_report(_report(package_source_sha=STALE_SOURCE))
    matching = environment_verify.render_report(_report())

    assert stale.splitlines()[0].startswith("stale")
    assert "symmetrix_build.py install" in stale
    assert matching.splitlines()[0].startswith("ok")


def test_the_json_report_is_serializable_and_carries_the_schema():
    report = _report(package_source_sha=STALE_SOURCE)
    payload = json.loads(environment_verify.render_report(report, as_json=True))

    assert payload["schema"] == "symmetrix.environment-verify"
    assert payload["status"] == "stale"
    assert payload["backend"] == "cpu"
    assert payload["findings"][0]["code"] == "source-mismatch"
