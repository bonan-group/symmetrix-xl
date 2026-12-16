#!/usr/bin/env python3
"""Bootstrap pinned upstream environments and generate additional oracle cases."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

import numpy as np

from foundation_oracle import (
    MACEFIELD_UPSTREAM_COMMIT,
    SRTIO3_GEOMETRY_PATH,
    _CHECKPOINTS,
    additional_case_specs,
    capture_case,
    export_model,
)
from generate_oracle_corpus import (
    _sha256_file,
    _write_active_case,
    _write_json,
)


MACE_UPSTREAM_COMMIT = "22f0809735bd4dd1deba80cf8e16f89913a35ff4"
REPOSITORY = Path(__file__).resolve().parents[1]
UPSTREAMS = {
    "mace": {
        "url": "https://github.com/ACEsuit/mace.git",
        "commit": MACE_UPSTREAM_COMMIT,
    },
    "mace-field": {
        "url": "https://github.com/mdi-group/mace-field.git",
        "commit": MACEFIELD_UPSTREAM_COMMIT,
    },
}


def worker_pythonpath() -> str:
    return os.pathsep.join((str(REPOSITORY), str(REPOSITORY / "symmetrix" / "source")))


def bootstrap_commands(name: str, work_root: Path) -> list[list[str]]:
    """Return the complete isolated-install command sequence for one upstream."""

    if name not in UPSTREAMS:
        raise ValueError(f"unknown upstream environment: {name}")
    upstream = UPSTREAMS[name]
    environment_root = work_root / name
    source = environment_root / "source"
    python = environment_root / "venv" / "bin" / "python"
    return [
        ["git", "clone", "--no-checkout", upstream["url"], str(source)],
        [
            "git",
            "-C",
            str(source),
            "checkout",
            "--detach",
            upstream["commit"],
        ],
        ["uv", "venv", "--python", "3.12", str(python.parent.parent)],
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "torch==2.8.0",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ],
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "numpy==2.5.5",
            "ase==3.30.0",
            str(source),
        ],
    ]


def _download_checkpoint(family: str, destination: Path) -> list[str]:
    checkpoint = _CHECKPOINTS[family]
    partial = destination.with_suffix(destination.suffix + ".part")
    command = [
        "curl",
        "--fail",
        "--location",
        "--retry",
        "5",
        "--retry-all-errors",
        "--continue-at",
        "-",
        "--connect-timeout",
        "30",
        "--max-time",
        "300",
        "--retry-max-time",
        "900",
        checkpoint["checkpoint_url"],
        "--output",
        str(partial),
    ]
    subprocess.run(command, check=True)
    actual = _sha256_file(partial)
    if actual != checkpoint["sha256"]:
        raise RuntimeError(
            f"{family} checkpoint SHA-256 mismatch: expected "
            f"{checkpoint['sha256']}, got {actual}"
        )
    partial.replace(destination)
    return [shlex.join(command)]


def _upstream_metadata(environment: str, source: Path) -> dict:
    import ase
    import mace
    import torch

    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    expected = UPSTREAMS[environment]["commit"]
    if commit != expected:
        raise RuntimeError(
            f"{environment} commit mismatch: expected {expected}, got {commit}"
        )
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError(f"{environment} source is not pristine: {source}")
    prefix = "mace_field" if environment == "mace-field" else "mace"
    return {
        f"{prefix}_commit": commit,
        f"{prefix}_version": mace.__version__,
        "mace_module": str(Path(mace.__file__).resolve()),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "ase_version": ase.__version__,
    }


def _generation_metadata(
    generation_id: str, command: str, environment: str, source: Path
) -> dict:
    return {
        "generation_id": generation_id,
        "generation_date": generation_id,
        "generator": "tools/generate_additional_oracles.py",
        "generator_sha256": _sha256_file(Path(__file__).resolve()),
        "support_sha256": {
            "tools/foundation_oracle.py": _sha256_file(
                Path(__file__).with_name("foundation_oracle.py").resolve()
            ),
            "tools/generate_oracle_corpus.py": _sha256_file(
                Path(__file__).with_name("generate_oracle_corpus.py").resolve()
            ),
            "symmetrix/test/data/oracle/srtio3_40_rattled.extxyz": _sha256_file(
                SRTIO3_GEOMETRY_PATH
            ),
        },
        "command": command,
        "isolated_environment": environment,
        "isolated_python": sys.executable,
        "upstream_source": str(source),
    }


def _run_worker(args: argparse.Namespace, generation_id: str, command: str) -> int:
    source = args.source.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    upstream = _upstream_metadata(args.environment, source)
    generation = _generation_metadata(generation_id, command, args.environment, source)
    families = (
        ("omat0_mh1", "mace_off") if args.environment == "mace" else ("macefield",)
    )
    models = {}
    active_cases = {}
    for family in families:
        model_name = "macefield_srtio3" if family == "macefield" else family
        model_output = model_dir / f"{model_name}.json"
        species = [8, 22, 38] if family == "macefield" else None
        metadata = export_model(
            family,
            checkpoint_dir / f"{family}.model",
            model_output,
            species=species,
        )
        models[model_name] = metadata
        for spec in additional_case_specs():
            if spec.family != family:
                continue
            manifest, arrays, record = capture_case(
                spec,
                checkpoint=checkpoint_dir / f"{family}.model",
                model_sha256=metadata["model_sha256"],
                compact_model_sha256=metadata["compact_model_sha256"],
                upstream=upstream,
                generation=generation,
            )
            _write_active_case(
                output_dir, spec.name, manifest, arrays, record, active_cases
            )
    _write_json(
        args.result,
        {"upstream": upstream, "models": models, "cases": active_cases},
    )
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--environment", choices=tuple(UPSTREAMS))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--generation-id")
    parser.add_argument("--generation-command")
    args = parser.parse_args(argv)
    if args.worker:
        required = ("environment", "source", "checkpoint_dir", "result", "model_dir")
        missing = [name for name in required if getattr(args, name) is None]
        if missing:
            parser.error(f"worker requires: {', '.join(missing)}")
    elif args.work_root is None:
        parser.error("--work-root is required for environment bootstrap")
    return args


def main(argv: list[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    args = _parse_args(arguments)
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), *arguments])
    generation_id = datetime.now(timezone.utc).isoformat()
    if args.worker:
        return _run_worker(
            args,
            args.generation_id or generation_id,
            args.generation_command or command,
        )

    work_root = args.work_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    model_dir = (
        args.model_dir.expanduser().resolve()
        if args.model_dir is not None
        else work_root / "models"
    )
    for path in (work_root, output_dir, model_dir):
        if path.exists():
            raise SystemExit(f"refusing to overwrite path: {path}")
    work_root.mkdir(parents=True, mode=0o700)
    work_root.chmod(0o700)
    output_dir.mkdir()
    model_dir.mkdir()
    checkpoint_dir = work_root / "checkpoints"
    checkpoint_dir.mkdir()

    setup_commands = []
    for family in ("omat0_mh1", "mace_off", "macefield"):
        setup_commands.extend(
            _download_checkpoint(family, checkpoint_dir / f"{family}.model")
        )

    upstream = {}
    models = {}
    active_cases = {}
    for environment in UPSTREAMS:
        commands = bootstrap_commands(environment, work_root)
        for install_command in commands:
            subprocess.run(install_command, check=True)
        setup_commands.extend(shlex.join(item) for item in commands)
        source = work_root / environment / "source"
        python = work_root / environment / "venv" / "bin" / "python"
        result = work_root / f"{environment}-result.json"
        worker_command = [
            str(python),
            str(Path(__file__).resolve()),
            "--worker",
            "--environment",
            environment,
            "--source",
            str(source),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--output-dir",
            str(output_dir),
            "--model-dir",
            str(model_dir),
            "--result",
            str(result),
            "--generation-id",
            generation_id,
            "--generation-command",
            command,
        ]
        worker_environment = os.environ.copy()
        worker_environment.update(
            PYTHONPATH=worker_pythonpath(),
            TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONHASHSEED="0",
        )
        subprocess.run(worker_command, check=True, env=worker_environment)
        setup_commands.append(shlex.join(worker_command))
        worker_result = json.loads(result.read_text(encoding="utf-8"))
        upstream.update(worker_result["upstream"])
        models.update(worker_result["models"])
        active_cases.update(worker_result["cases"])

    regeneration = {
        "schema": "symmetrix.external-oracle-regeneration-v1",
        "generation": _generation_metadata(
            generation_id, command, "isolated-upstream-workers", work_root
        ),
        "upstream": upstream,
        "models": models,
        "checkpoints": {
            family: dict(_CHECKPOINTS[family])
            for family in ("omat0_mh1", "mace_off", "macefield")
        },
        "mace_off_checkpoint_license": (
            "Academic Software Licence v1.0; academic non-commercial use only"
        ),
        "setup_commands": setup_commands,
        "cases": active_cases,
    }
    _write_json(output_dir / "regeneration.json", regeneration)
    total_bytes = sum(
        path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
    )
    print(f"generated {len(active_cases)} additional cases, {total_bytes} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
