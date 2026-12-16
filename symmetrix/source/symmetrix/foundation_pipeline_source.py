"""Load foundation stage generators from an explicit source tree.

The generator modules are imported under a dedicated package namespace so the
selected worktree is authoritative and ``sys.path`` is never mutated.
"""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

_PACKAGE_RELATIVE = ("symmetrix", "source", "symmetrix")


def _package_directory(source_root: str | Path | None) -> Path:
    if source_root is None:
        return Path(__file__).resolve().parent
    root = Path(source_root).expanduser()
    if not root.is_absolute():
        root = root.resolve()
    candidate = root.joinpath(*_PACKAGE_RELATIVE)
    if candidate.is_dir():
        return candidate
    if (root / "foundation_pipeline_stages.py").is_file():
        return root
    raise ValueError(
        "foundation stage source root does not contain symmetrix/source/symmetrix"
    )


def _worktree_root(package_directory: Path) -> Path:
    for candidate in (package_directory, *package_directory.parents):
        if (candidate / ".git").exists():
            return candidate
    return package_directory


def _git_output(directory: Path, *arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ("git", "-C", str(directory), *arguments),
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _git_provenance(worktree_root: Path) -> dict[str, Any]:
    if not (worktree_root / ".git").exists():
        return {"revision": "", "dirty": None, "submodules": ""}
    revision = (_git_output(worktree_root, "rev-parse", "HEAD") or "").strip()
    status = _git_output(
        worktree_root, "status", "--porcelain", "--ignore-submodules=all"
    )
    submodules = _git_output(worktree_root, "submodule", "status", "--recursive")
    return {
        "revision": revision,
        "dirty": None if status is None else bool(status.strip()),
        "submodules": "" if submodules is None else submodules.strip(),
    }


def _hash_declared_files(package_directory: Path, files: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(package_directory).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "little"))
        digest.update(content)
    return digest.hexdigest()


def _load_module(package: str, name: str, path: Path):
    module_name = f"{package}.{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load foundation generator {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class FoundationStageRegistry:
    """Stage generators and identities resolved from one explicit source tree."""

    package_directory: Path
    source_root: Path
    stages: Any = field(repr=False)
    declared_files: tuple[Path, ...] = field(repr=False)
    digest: str
    STAGE_ABI: MappingProxyType = field(repr=False)
    STAGE_BUILD: MappingProxyType = field(repr=False)

    @property
    def __file__(self) -> str:
        return self.stages.__file__

    @property
    def STAGE_ORDER(self) -> tuple[str, ...]:
        return self.stages.STAGE_ORDER

    @property
    def STAGES(self) -> dict[str, Any]:
        return self.stages.STAGES

    @property
    def DEFAULT_STAGE_VARIANTS(self) -> dict[str, str]:
        return self.stages.DEFAULT_STAGE_VARIANTS

    @property
    def HOST_STAGE_VARIANTS(self) -> dict[str, str]:
        return self.stages.HOST_STAGE_VARIANTS

    @property
    def HOST_STAGE_LAUNCH_ENTRY(self) -> str:
        return self.stages.HOST_STAGE_LAUNCH_ENTRY

    def get_stage_spec(self, name: str, model_data=None):
        return self.stages.get_stage_spec(name, model_data)

    def get_stage_comparison(self, name: str, **kwargs):
        return self.stages.get_stage_comparison(name, **kwargs)

    def effective_launch_topology(self, spec, **kwargs):
        return self.stages.effective_launch_topology(spec, **kwargs)

    def get_r1_model_identity(self, model_data):
        return self.stages.get_r1_model_identity(model_data)

    def foundation_stage_order(self, model_data):
        return self.stages.foundation_stage_order(model_data)

    def foundation_stage_sequence_version(self, model_data):
        return self.stages.foundation_stage_sequence_version(model_data)

    def render_foundation_pipeline_stage(self, model_data, stage, **kwargs) -> str:
        return self.stages.render_foundation_pipeline_stage(model_data, stage, **kwargs)

    def generator_closure_sha256(self) -> str:
        return self.digest

    def git_provenance(self) -> dict[str, Any]:
        return _git_provenance(self.source_root)


def load_foundation_stage_registry(
    source_root: str | Path | None = None,
) -> FoundationStageRegistry:
    """Load the stage registry from ``source_root`` without touching ``sys.path``."""

    package_directory = _package_directory(source_root)
    stages_path = package_directory / "foundation_pipeline_stages.py"
    if not stages_path.is_file():
        raise ValueError(f"foundation stage module is missing at {stages_path}")
    package_name = (
        "_symmetrix_foundation_stage_source_"
        + hashlib.sha256(str(package_directory).encode("utf-8")).hexdigest()[:16]
    )
    for name in tuple(sys.modules):
        if name == package_name or name.startswith(f"{package_name}."):
            del sys.modules[name]
    package = types.ModuleType(package_name)
    package.__path__ = [str(package_directory)]
    package.__package__ = package_name
    package.__file__ = str(package_directory / "__init__.py")
    sys.modules[package_name] = package
    stages = _load_module(package_name, "foundation_pipeline_stages", stages_path)

    declared: list[Path] = []
    for name in stages.STAGE_ORDER:
        spec = stages.STAGES[name]
        for relative in spec.generator_closure:
            path = package_directory / relative
            if not path.is_file():
                raise ValueError(
                    f"foundation stage {name} declares missing generator {relative}"
                )
            if path not in declared:
                declared.append(path)
    files = tuple(declared)
    return FoundationStageRegistry(
        package_directory=package_directory,
        source_root=_worktree_root(package_directory),
        stages=stages,
        declared_files=files,
        digest=_hash_declared_files(package_directory, files),
        STAGE_ABI=MappingProxyType(dict(stages.STAGE_ABI)),
        STAGE_BUILD=MappingProxyType(dict(stages.STAGE_BUILD)),
    )


def generator_closure_sha256(registry: FoundationStageRegistry | None = None) -> str:
    """Hash every declared generator file in registry order."""

    if registry is None:
        registry = load_foundation_stage_registry()
    return registry.generator_closure_sha256()


__all__ = [
    "FoundationStageRegistry",
    "generator_closure_sha256",
    "load_foundation_stage_registry",
]
