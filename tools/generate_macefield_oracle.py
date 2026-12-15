#!/usr/bin/env python3
"""Generate the two released universal MACEField external-oracle cases."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import shlex
import subprocess
import sys

import numpy as np

from foundation_oracle import (
    MACEFIELD_UPSTREAM_COMMIT,
    _CHECKPOINTS,
    capture_case,
    export_model,
    macefield_case_specs,
)
from generate_oracle_corpus import _sha256_file, _write_active_case, _write_json


def _upstream_metadata(source: Path) -> dict:
    source = source.expanduser().resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != MACEFIELD_UPSTREAM_COMMIT:
        raise RuntimeError(
            f"MACEField commit mismatch: expected {MACEFIELD_UPSTREAM_COMMIT}, "
            f"got {commit}"
        )
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError(f"MACEField source is not pristine: {source}")

    import ase
    import mace
    import torch

    return {
        "mace_field_commit": commit,
        "mace_field_version": mace.__version__,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "ase_version": ase.__version__,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-mace-field", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    source = args.oracle_mace_field.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    model_output = args.model_output.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite output directory: {output_dir}")
    if model_output.exists():
        raise SystemExit(f"refusing to overwrite model output: {model_output}")

    upstream = _upstream_metadata(source)
    generation_id = datetime.now(timezone.utc).isoformat()
    arguments = list(argv) if argv is not None else sys.argv[1:]
    generation = {
        "generation_id": generation_id,
        "generation_date": generation_id,
        "generator": "tools/generate_macefield_oracle.py",
        "generator_sha256": _sha256_file(Path(__file__).resolve()),
        "support_sha256": {
            "tools/foundation_oracle.py": _sha256_file(
                Path(__file__).with_name("foundation_oracle.py").resolve()
            ),
            "tools/generate_oracle_corpus.py": _sha256_file(
                Path(__file__).with_name("generate_oracle_corpus.py").resolve()
            ),
        },
        "command": shlex.join(
            [sys.executable, str(Path(__file__).resolve()), *arguments]
        ),
    }
    metadata = export_model("macefield", checkpoint, model_output)

    output_dir.mkdir()
    active_cases = {}
    for spec in macefield_case_specs():
        manifest, arrays, record = capture_case(
            spec,
            checkpoint=checkpoint,
            model_sha256=metadata["model_sha256"],
            compact_model_sha256=metadata["compact_model_sha256"],
            upstream=upstream,
            generation=generation,
        )
        _write_active_case(
            output_dir, spec.name, manifest, arrays, record, active_cases
        )

    regeneration = {
        "schema": "symmetrix.external-oracle-regeneration-v1",
        "generation": generation,
        "upstream": upstream,
        "models": {"macefield": metadata},
        "setup_commands": [
            "git clone https://github.com/mdi-group/mace-field.git " f"{source}",
            f"git -C {source} checkout {MACEFIELD_UPSTREAM_COMMIT}",
            f"uv venv --python 3.12 {Path(sys.executable).parent.parent}",
            f"uv pip install --python {sys.executable} torch==2.8.0 "
            "--index-url https://download.pytorch.org/whl/cpu",
            f"uv pip install --python {sys.executable} "
            "numpy==2.4.3 ase==3.30.0 e3nn==0.4.4 matscipy torch-ema",
            f"export PYTHONPATH={source}",
            "export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1",
        ],
        "checkpoint": dict(_CHECKPOINTS["macefield"]),
        "cases": active_cases,
    }
    _write_json(output_dir / "regeneration.json", regeneration)
    total_bytes = sum(
        path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
    )
    print(f"generated {len(active_cases)} MACEField cases, {total_bytes} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
