#!/usr/bin/env python3
"""Export release canonical model JSON outside the build container.

This torch-equipped release job is deliberately separate from every CMake,
native-prepare, and wheel-build arm: it downloads pinned checkpoints, exports
the canonical Symmetrix JSON, and proves each produced file matches the
``model_json_sha256`` pin in the checked-in foundation operator manifest. No
model file or checkpoint is ever written into Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SUPPORT_MANIFEST = ROOT / "benchmarks/foundation_model_support_manifest.json"
FOUNDATION_MANIFEST = (
    ROOT / "symmetrix/source/symmetrix/foundation_operator_manifest.json"
)
SOURCE_ROOT = ROOT / "symmetrix/source"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prebuilt_models() -> dict[str, dict]:
    import sys

    sys.path.insert(0, str(SOURCE_ROOT))
    from symmetrix.foundation_operator_manifest import (
        load_foundation_operator_manifest,
    )

    manifest = load_foundation_operator_manifest(FOUNDATION_MANIFEST)
    return {
        model["id"]: model["prebuilt"]
        for model in manifest["models"]
        if "prebuilt" in model
    }


def _support_models() -> dict[str, dict]:
    value = json.loads(SUPPORT_MANIFEST.read_text(encoding="utf-8"))
    return {model["id"]: model for model in value["models"]}


def _download(model: dict, destination: Path) -> None:
    if destination.is_file():
        if _sha256_file(destination) == model["sha256"]:
            return
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(model["url"]) as response, temporary.open("wb") as sink:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            sink.write(chunk)
    digest = _sha256_file(temporary)
    if digest != model["sha256"]:
        temporary.unlink(missing_ok=True)
        raise SystemExit(
            f"checkpoint {model['id']!r} hashes to {digest}, expected {model['sha256']}"
        )
    temporary.replace(destination)


_CANONICAL_EXPORT_KEYS = ("r1_num_spline_points", "spline_grid_min")


def _canonical_export_options(model_id: str, row: dict) -> dict:
    """Return the extractor controls declared for one canonical model row."""

    block = row.get("canonical_export")
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise SystemExit(f"model {model_id!r} has an invalid canonical_export block")
    unknown = sorted(set(block) - set(_CANONICAL_EXPORT_KEYS))
    if unknown:
        raise SystemExit(
            f"model {model_id!r} canonical_export has unsupported keys: {unknown}"
        )
    return {key: block[key] for key in _CANONICAL_EXPORT_KEYS if key in block}


def _export(checkpoint: Path, options: dict) -> dict:
    import sys

    sys.path.insert(0, str(SOURCE_ROOT))
    from symmetrix.extract_mace_data import extract_mace_data

    return extract_mace_data(checkpoint, species=[], head=None, **options)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path(os.environ.get("SYMMETRIX_CANONICAL_CHECKPOINT_ROOT", ".")),
    )
    parser.add_argument("--model", action="append", default=[])
    args = parser.parse_args(argv)

    # The release binds the exact JSON bytes. Pin reduction order and BLAS
    # kernel selection before importing NumPy or the CPU Torch exporter.
    os.environ.update(
        ATEN_CPU_CAPABILITY="default",
        MKL_CBWR="COMPATIBLE",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_CORETYPE="NEHALEM",
        OPENBLAS_NUM_THREADS="1",
    )

    prebuilt = _prebuilt_models()
    support = _support_models()
    selected = tuple(args.model) or tuple(sorted(prebuilt))
    unknown = sorted(set(selected) - set(prebuilt))
    if unknown:
        raise SystemExit(f"models have no canonical prebuilt row: {unknown}")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_id in selected:
        row = prebuilt[model_id]
        checkpoint_model = support.get(model_id)
        if checkpoint_model is None:
            raise SystemExit(f"model {model_id!r} has no pinned checkpoint")
        checkpoint = (
            args.checkpoint_root.expanduser().resolve() / (checkpoint_model["filename"])
        )
        _download(checkpoint_model, checkpoint)
        data = _export(
            checkpoint, _canonical_export_options(model_id, checkpoint_model)
        )
        raw = (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        destination = output / row["model_json"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        digest = "sha256:" + hashlib.sha256(raw).hexdigest()
        if digest != row["model_json_sha256"]:
            raise SystemExit(
                f"canonical export {destination} hashes to {digest}, expected "
                f"{row['model_json_sha256']}"
            )
        rows.append(
            {
                "id": model_id,
                "model_json": row["model_json"],
                "model_json_sha256": digest,
                "atomic_numbers": list(data["atomic_numbers"]),
                "expansion": row["expansion"],
            }
        )
    (output / "release-inputs.json").write_text(
        json.dumps(
            {"schema": "symmetrix.canonical-model-inputs/1", "models": rows},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
