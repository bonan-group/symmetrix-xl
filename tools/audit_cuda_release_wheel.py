#!/usr/bin/env python3
"""Audit one architecture-qualified CUDA wheel before publication."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

if __package__:
    from ._symmetrix_build.command import BuildError
    from ._symmetrix_build.prebuilt_operator_artifacts import (
        plan_foundation_operator_artifacts,
    )
    from ._symmetrix_build.source_provenance import (
        symmetrix_native_source_fingerprint,
        symmetrix_source_fingerprint,
    )
    from ._symmetrix_build.wheel_audit import audit_wheel
else:
    from _symmetrix_build.command import BuildError
    from _symmetrix_build.prebuilt_operator_artifacts import (
        plan_foundation_operator_artifacts,
    )
    from _symmetrix_build.source_provenance import (
        symmetrix_native_source_fingerprint,
        symmetrix_source_fingerprint,
    )
    from _symmetrix_build.wheel_audit import audit_wheel


_MH0_VARIANTS = {
    "r0_forward": "baseline",
    "m0_forward": "baseline",
    "r1_forward": "baseline",
    "m1_forward": "baseline",
    "readout": "warp_float",
    "m1_reverse": "warp_reduce_fp32",
    "r1_reverse": "packed_edge",
    "m0_reverse": "warp_reduce_fp32",
    "r0_reverse": "baseline",
}


def _mh0_inventory(archive, package, descriptor, manifest, raw_wheel):
    """Check the release recipe after the common catalog and stage tree audits."""
    root = Path(__file__).resolve().parents[1]
    source = {
        "source_content_sha256": symmetrix_source_fingerprint(root),
        "native_source_content_sha256": symmetrix_native_source_fingerprint(root),
    }
    if any(descriptor.get(k) != v for k, v in source.items()):
        raise BuildError("CUDA MH0 wheel source differs from the checkout")
    models = json.loads(manifest.read_text())["models"]
    publisher = next(m for m in models if m["id"] == "mace-mpa-0-medium")
    digest = publisher["prebuilt"]["model_json_sha256"].removeprefix("sha256:")
    expected = dict(source, pipeline="mh0", target="sm_120", model_file_sha256=digest)
    stage_root = f"{package}/_stage_artifacts/"
    operator_root = f"{package}/_operator_artifacts/"
    stages = {}
    members = {}
    for info in archive.infolist():
        name = info.filename
        if info.is_dir():
            continue
        if not name.startswith((stage_root, operator_root)):
            if name.endswith(".cubin") or "libcuda.so" in name:
                raise BuildError(f"unexpected CUDA wheel member {name}")
            continue
        data = archive.read(info)
        members[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if name.endswith(".cubin"):
            # CUDA 13 ELF64 encodes the real SM in bits 8..15 of e_flags.
            if (
                data[:6] != b"\x7fELF\x02\x01"
                or data[18:20] != b"\xbe\0"
                or data[49:50] != bytes([120])
            ):
                raise BuildError(f"expected an sm_120 cubin at {name}")
        if not (name.startswith(stage_root) and name.endswith("/manifest.json")):
            continue
        entry = json.loads(data)
        provenance = entry["provenance"]
        stage = provenance.get("stage")
        if stage not in _MH0_VARIANTS or stage in stages:
            raise BuildError(f"unexpected or duplicate MH0 stage {stage}")
        if any(provenance.get(k) != v for k, v in expected.items()):
            raise BuildError(f"CUDA MH0 provenance mismatch for {stage}")
        compiler = entry["compiler_command"]
        if (
            len(compiler) != 1
            or not re.fullmatch(r"NVRTC-13\.\d+", compiler[0])
            or entry["compiler_options"] != ["--std=c++20", "--gpu-architecture=sm_120"]
        ):
            raise BuildError(f"unexpected CUDA MH0 compiler provenance for {stage}")
        variant = _MH0_VARIANTS[stage]
        binary = entry["artifact"]["name"]
        if provenance.get("variant") != variant or not binary.endswith(".cubin"):
            raise BuildError(f"wrong CUDA MH0 variant or binary for {stage}")
        cubin = archive.read(name.removesuffix("manifest.json") + binary)
        if (
            b'"precision":"float32"' not in cubin
            or f"{stage}:{variant}".encode() not in cubin
            or any(value.encode() not in cubin for value in source.values())
        ):
            raise BuildError(f"CUDA MH0 embedded identity mismatch for {stage}")
        stages[stage] = entry["source_identity"]["stage_key"]
    if stages.keys() != _MH0_VARIANTS.keys():
        raise BuildError("CUDA MH0 requires all nine stages")
    if raw_wheel is not None:
        with zipfile.ZipFile(raw_wheel) as raw:
            before = {
                n: raw.read(n)
                for n in raw.namelist()
                if n.startswith(operator_root) and not n.endswith("/")
            }
            after = {n: archive.read(n) for n in members if n.startswith(operator_root)}
            if before != after:
                raise BuildError("CUDA operator payload changed during packaging")
    return {**expected, "precision": "float32", "stages": stages, "members": members}


def audit_cuda_wheel(
    wheel: Path,
    *,
    cuda_major: str,
    target: str,
    foundation_manifest: Path | None = None,
    prebuilt_mode: str = "r0",
    require_mh0_aot: bool = False,
    raw_wheel: Path | None = None,
    floating_point_policy: str = "cuda-fast-math",
) -> dict[str, object]:
    """Apply common wheel policy plus the exact CUDA package contract.

    ``foundation_manifest`` binds the catalog to the deterministic build
    plan: every catalog artifact id must equal the planned artifact id set
    for the wheel's own recorded source content hash.  That is the
    independent provenance anchor; the descriptor-side summary below only
    cross-checks consistency.
    """
    if raw_wheel is not None and not require_mh0_aot:
        raise BuildError("--raw-wheel requires --require-mh0-aot")
    if require_mh0_aot and (
        (cuda_major, target, prebuilt_mode) != ("13", "sm120", "full")
        or foundation_manifest is None
    ):
        raise BuildError(
            "MH0 AOT requires CUDA 13 sm120, full operators and the foundation manifest"
        )
    audit_wheel(wheel)
    selector = f"cuda{cuda_major}-{target.lower()}"
    package = f"symmetrix_backend_{selector.replace('-', '_')}"
    distribution = f"symmetrix-xl-{selector}"
    native_prefix = f"{package}/_native_{selector.replace('-', '_')}"
    descriptor_name = f"{package}/backend.json"
    with zipfile.ZipFile(wheel) as archive:
        names = {info.filename for info in archive.infolist() if not info.is_dir()}
        if descriptor_name not in names:
            raise BuildError(
                f"CUDA wheel is missing backend descriptor {descriptor_name}"
            )
        descriptor = json.loads(archive.read(descriptor_name))
        expected = {
            "distribution": distribution,
            "backend": "cuda",
            "toolkit": f"cuda{cuda_major}",
            "selector": selector,
            "architecture": target.lower(),
        }
        for field, value in expected.items():
            if descriptor.get(field) != value:
                raise BuildError(
                    f"CUDA descriptor {field}={descriptor.get(field)!r}; expected {value!r}"
                )
        native = [
            name
            for name in names
            if name.startswith(native_prefix) and name.endswith(".so")
        ]
        if len(native) != 1:
            raise BuildError(
                f"CUDA wheel must contain one native extension, found {native}"
            )
        if any(
            name == "symmetrix/__init__.py" or name.startswith("symmetrix/")
            for name in names
        ):
            raise BuildError("CUDA add-on wheel must not contain the frontend package")
        catalog_name = f"{package}/_operator_artifacts/catalog.json"
        if catalog_name not in names:
            raise BuildError(
                f"CUDA wheel is missing prebuilt operator catalog {catalog_name}"
            )
        catalog = json.loads(archive.read(catalog_name))
        artifacts = catalog.get("artifacts")
        prebuilt = descriptor.get("prebuilt_operator_artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise BuildError("CUDA wheel operator catalog is empty")
        if not isinstance(prebuilt, dict):
            # Backend project descriptors do not copy the catalog summary into
            # backend.json yet; the derived summary below is deliberately only
            # a self-consistency check.  Independent verification comes from
            # the per-artifact descriptor hash comparison above and the
            # plan-binding check driven by --foundation-manifest.
            prebuilt = {
                "backend": "cuda",
                "target": target.lower(),
                "artifact_count": len(artifacts),
                "catalog_sha256": hashlib.sha256(
                    archive.read(catalog_name)
                ).hexdigest(),
            }
        if (
            prebuilt.get("backend") != "cuda"
            or prebuilt.get("target") != target.lower()
        ):
            raise BuildError("CUDA prebuilt operator provenance has the wrong target")
        if prebuilt.get("artifact_count") != len(artifacts):
            raise BuildError("CUDA prebuilt artifact count does not match catalog")
        for item in artifacts:
            provenance = item.get("build_provenance", {})
            field = "source_content_sha256"
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(provenance.get(field, ""))):
                raise BuildError(f"CUDA catalog artifact has invalid {field}")
            descriptor_hash = "sha256:" + str(descriptor.get(field, ""))
            if provenance[field] != descriptor_hash:
                raise BuildError(
                    f"CUDA catalog artifact {field} disagrees with descriptor"
                )
        if foundation_manifest is not None:
            catalog_hashes = {
                item["build_provenance"]["source_content_sha256"] for item in artifacts
            }
            if len(catalog_hashes) != 1:
                raise BuildError(
                    "CUDA catalog artifacts disagree on source_content_sha256"
                )
            plan = plan_foundation_operator_artifacts(
                manifest_path=foundation_manifest,
                mode=prebuilt_mode,
                backend="cuda",
                target=target.lower(),
                source_content_sha256=catalog_hashes.pop().split(":", 1)[1],
                floating_point_policy=floating_point_policy,
            )
            planned_ids = sorted(
                artifact["artifact_id"] for artifact in plan["artifacts"]
            )
            catalog_ids = sorted(item["identity"]["artifact_id"] for item in artifacts)
            if catalog_ids != planned_ids:
                raise BuildError(
                    "CUDA catalog artifact set does not match the planned "
                    f"prebuilt operator set for mode {prebuilt_mode!r}: "
                    f"catalog has {len(catalog_ids)} artifacts, plan has "
                    f"{len(planned_ids)}"
                )
        for field in ("source_content_sha256", "native_source_content_sha256"):
            summary_hash = prebuilt.get(field)
            if summary_hash is not None and summary_hash != descriptor.get(field):
                raise BuildError(
                    f"CUDA prebuilt artifact {field} disagrees with descriptor"
                )
        catalog_hash = hashlib.sha256(archive.read(catalog_name)).hexdigest()
        if prebuilt.get("catalog_sha256") != catalog_hash:
            raise BuildError("CUDA descriptor catalog_sha256 does not match catalog")
        result = {
            "wheel": wheel.name,
            "distribution": distribution,
            "selector": selector,
            "artifacts": len(artifacts),
        }
        if require_mh0_aot:
            result["mh0"] = _mh0_inventory(
                archive, package, descriptor, foundation_manifest, raw_wheel
            )
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--cuda-major", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--foundation-manifest",
        type=Path,
        help="Bind the catalog to the deterministic plan from this manifest.",
    )
    parser.add_argument(
        "--require-mh0-aot",
        action="store_true",
        help="Require the canonical nine FP32 CUDA 13 sm120 stages and emit their inventory.",
    )
    parser.add_argument(
        "--raw-wheel",
        type=Path,
        help="Compare operator bytes with the original wheel before stage injection and repair.",
    )
    parser.add_argument("--prebuilt-mode", default="r0")
    parser.add_argument("--floating-point-policy", default="cuda-fast-math")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            audit_cuda_wheel(
                args.wheel,
                cuda_major=args.cuda_major,
                target=args.target,
                require_mh0_aot=args.require_mh0_aot,
                raw_wheel=args.raw_wheel,
                foundation_manifest=args.foundation_manifest,
                prebuilt_mode=args.prebuilt_mode,
                floating_point_policy=args.floating_point_policy,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
