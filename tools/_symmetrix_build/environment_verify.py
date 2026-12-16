"""Bind an installed environment to the source tree it was built from.

A package install copies the frontend (``install``) or replaces only the
extension (``develop``), so a branch movement or a source edit leaves an
environment that imports, runs, and reports plausible numbers while it is no
longer the tree in front of it. ``compare_environment`` is the comparison that
turns that state into a non-zero exit; ``verify_environment`` gathers the two
sides of it from the running interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any, Sequence

from .source_provenance import (
    symmetrix_native_source_fingerprint,
    symmetrix_source_fingerprint,
)

SCHEMA = "symmetrix.environment-verify"
FRONTEND_DISTRIBUTION = "symmetrix-xl"

_INSTALL_REMEDY = (
    "Reinstall the distribution, not just the extension: "
    "`python tools/symmetrix_build.py install` (or the editable route in "
    "docs/developer/build_and_test.md), then re-run verify."
)
_DEVELOP_REMEDY = (
    "Refresh the extension against this tree: "
    "`python tools/symmetrix_build.py develop`, then re-run verify. `develop` "
    "never installs Python sources, so a source mismatch needs the install."
)
_FOREIGN_REMEDY = (
    "Run the check from the worktree whose environment you mean to use, or "
    "install this worktree's package into the interpreter that is importing it."
)
_MISSING_REMEDY = (
    "The install carries no recorded source provenance, so it cannot be bound "
    "to any tree: reinstall with `python tools/symmetrix_build.py install`."
)
_SUBMODULE_REMEDY = (
    "Run `git submodule update --init --recursive` in the worktree before "
    "comparing fingerprints: uninitialized nested submodules are hashed as "
    "unavailable and shift the source fingerprint without any source change."
)


def _finding(code: str, severity: str, message: str, remedy: str) -> dict[str, str]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "remedy": remedy,
    }


def _binds_to_worktree(worktree: Path, distribution_url: str | None) -> bool:
    """Whether the recorded install URL names this worktree's package."""

    if not distribution_url:
        return False
    if distribution_url.startswith("file://"):
        installed = Path(distribution_url[len("file://") :])
    else:
        return False
    installed = installed.resolve()
    worktree = worktree.resolve()
    return installed == worktree or worktree in installed.parents


def compare_environment(
    *,
    worktree: Path,
    backend: str,
    tree_source_sha: str,
    tree_native_sha: str,
    package_source_sha: str | None,
    package_native_sha: str | None,
    distribution_url: str | None,
    uninitialized_submodules: Sequence[str],
    package_error: str | None = None,
) -> dict[str, Any]:
    """Compare an installed package's recorded provenance with a worktree."""

    findings: list[dict[str, str]] = []
    if package_error is not None:
        findings.append(
            _finding(
                "package-not-importable",
                "error",
                f"the installed package does not import for backend "
                f"'{backend}': {package_error}",
                "Select a backend this environment has installed, or install "
                "it with `python tools/symmetrix_build.py install --backend "
                "<backend>`.",
            )
        )
    if package_source_sha is None or package_native_sha is None:
        findings.append(
            _finding(
                "missing-provenance",
                "error",
                "the installed package records no source provenance",
                _MISSING_REMEDY,
            )
        )
    if not _binds_to_worktree(worktree, distribution_url):
        findings.append(
            _finding(
                "foreign-worktree",
                "error",
                f"the installed package is a copy of {distribution_url}, "
                f"not of {worktree}",
                _FOREIGN_REMEDY,
            )
        )
    if package_source_sha is not None and package_source_sha != tree_source_sha:
        findings.append(
            _finding(
                "source-mismatch",
                "error",
                f"installed source content {package_source_sha[:16]} != tree "
                f"{tree_source_sha[:16]}: the environment was built from a "
                "different source state than this worktree",
                _INSTALL_REMEDY,
            )
        )
    if package_native_sha is not None and package_native_sha != tree_native_sha:
        findings.append(
            _finding(
                "native-mismatch",
                "error",
                f"installed native content {package_native_sha[:16]} != tree "
                f"{tree_native_sha[:16]}: the extension does not match this "
                "worktree's native sources",
                _DEVELOP_REMEDY,
            )
        )
    if uninitialized_submodules:
        findings.append(
            _finding(
                "uninitialized-submodules",
                "warning",
                "submodules are not initialized here, so this worktree's "
                "fingerprint is not comparable with another worktree's: "
                + ", ".join(uninitialized_submodules),
                _SUBMODULE_REMEDY,
            )
        )

    has_error = any(finding["severity"] == "error" for finding in findings)
    unbound = any(
        finding["code"] in {"missing-provenance", "foreign-worktree"}
        for finding in findings
    )
    return {
        "schema": SCHEMA,
        "status": "unbound" if unbound else "stale" if has_error else "ok",
        "backend": backend,
        "worktree": str(worktree),
        "source_content_sha256": {
            "installed": package_source_sha,
            "tree": tree_source_sha,
        },
        "native_source_content_sha256": {
            "installed": package_native_sha,
            "tree": tree_native_sha,
        },
        "distribution_url": distribution_url,
        "findings": findings,
    }


def verify_exit_code(report: dict[str, Any]) -> int:
    return 0 if report["status"] == "ok" else 1


def render_report(report: dict[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, indent=2, sort_keys=True) + "\n"
    lines = [f"{report['status']}  {report['worktree']} (backend {report['backend']})"]
    lines.append(
        "  source  installed {}  tree {}".format(
            (report["source_content_sha256"]["installed"] or "-")[:16],
            report["source_content_sha256"]["tree"][:16],
        )
    )
    lines.append(
        "  native  installed {}  tree {}".format(
            (report["native_source_content_sha256"]["installed"] or "-")[:16],
            report["native_source_content_sha256"]["tree"][:16],
        )
    )
    for finding in report["findings"]:
        lines.append(f"  {finding['severity']}: {finding['message']}")
        lines.append(f"    -> {finding['remedy']}")
    return "\n".join(lines) + "\n"


def _distribution_url(name: str = FRONTEND_DISTRIBUTION) -> str | None:
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    try:
        payload = json.loads(distribution.read_text("direct_url.json") or "{}")
    except (OSError, ValueError):
        return None
    url = payload.get("url")
    return url if isinstance(url, str) else None


def _uninitialized_submodules(worktree: Path) -> list[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(worktree), "submodule", "status", "--recursive"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if completed.returncode != 0:
        return []
    paths = []
    for line in completed.stdout.splitlines():
        if line.startswith("-"):
            parts = line[1:].split()
            if len(parts) >= 2:
                paths.append(parts[1])
    return paths


def verify_environment(
    worktree: Path,
    backend: str | None = None,
) -> dict[str, Any]:
    """Gather the live install's provenance and compare it with ``worktree``."""

    worktree = worktree.resolve()
    backend = backend or os.environ.get("SYMMETRIX_BACKEND") or "cpu"
    os.environ["SYMMETRIX_BACKEND"] = backend
    build_info: dict[str, Any] = {}
    package_error: str | None = None
    try:
        import symmetrix

        query = getattr(symmetrix, "_backend_build_info", None)
        info = query() if callable(query) else {}
        if isinstance(info, dict):
            build_info = info
    except Exception as error:  # noqa: BLE001 - any import failure is a verdict
        package_error = f"{type(error).__name__}: {error}"
    return compare_environment(
        worktree=worktree,
        backend=backend,
        tree_source_sha=symmetrix_source_fingerprint(worktree),
        tree_native_sha=symmetrix_native_source_fingerprint(worktree),
        package_source_sha=build_info.get("source_content_sha256"),
        package_native_sha=build_info.get("native_source_content_sha256"),
        distribution_url=_distribution_url(),
        uninitialized_submodules=_uninitialized_submodules(worktree),
        package_error=package_error,
    )
