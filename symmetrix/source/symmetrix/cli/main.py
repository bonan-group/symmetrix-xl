import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from argparse import ArgumentParser


_BACKEND_SELECTOR = re.compile(
    r"(?:cpu(?:-[a-z0-9]+)?|cuda\d+-sm\d+|rocm\d+-gfx[0-9a-f]+)\Z"
)


class _NoAutomaticBackend(RuntimeError):
    """Automatic installation found no accelerator that needs a wheel."""


def openmp_runtime_diagnostics(*args, **kwargs):
    """Import native runtime diagnostics only for the doctor command."""

    from ..runtime_diagnostics import openmp_runtime_diagnostics as diagnose

    return diagnose(*args, **kwargs)


def accelerator_runtime_diagnostics(*args, **kwargs):
    """Import accelerator runtime diagnostics only for the doctor command."""

    from ..runtime_diagnostics import accelerator_runtime_diagnostics as diagnose

    return diagnose(*args, **kwargs)


def fourier_d3_capability(*args, **kwargs):
    """Import the FourierD3 capability accessor only where it is reported."""

    from ..fourier_d3_capability import fourier_d3_capability as capability

    return capability(*args, **kwargs)


def _validate_installed_operator_artifacts(native, build_info):
    compiled = build_info.get("prebuilt_operator_artifacts")
    if not compiled:
        return None
    from ..generated_operator_core import validate_installed_operator_artifacts

    return validate_installed_operator_artifacts(
        getattr(native, "__file__", ""), compiled
    )


def _fourier_d3_summary(value):
    """Render a reported capability dict without claiming more than it says."""

    if value.get("available"):
        provider = value.get("provider") or "unknown provider"
        variant = value.get("provider_variant")
        version = value.get("kokkosfft_version") or "unknown version"
        detail = f"KokkosFFT {version} via {provider}"
        if variant:
            detail = f"{detail} ({variant})"
        # The Kokkos release is part of what the build reports, and it is omitted
        # rather than guessed when the build does not name one.
        kokkos = value.get("kokkos_version")
        return f"{detail} (Kokkos {kokkos})" if kokkos else detail
    reason = value.get("reason") or "no reason reported"
    return f"unavailable ({reason})"


def _human_prebuilt_operator_summary(build, *, prefix=""):
    artifacts = build.get("prebuilt_operator_artifacts") or {}
    if not artifacts:
        return
    print(
        f"{prefix}Prebuilt operators: {artifacts.get('mode', 'unknown')}, "
        f"{artifacts.get('artifact_count', 'unknown')} artifacts, "
        f"{artifacts.get('installed_bytes', 'unknown')} bytes, target "
        f"{artifacts.get('target') or 'none'}"
    )
    catalog_hash = artifacts.get("catalog_sha256")
    if catalog_hash:
        print(f"{prefix}  catalog sha256: {catalog_hash}")


def _human_report(report):
    runtime = report.get("runtime") or {}
    backend = report.get("backend") or {}
    if backend:
        print(
            "Selected backend: "
            f"{backend.get('selector')} ({backend.get('backend')} "
            f"{backend.get('architecture')})"
        )
    accelerator = report.get("schema") == "symmetrix.accelerator-runtime-diagnostics"
    title = "accelerator" if accelerator else "OpenMP runtime"
    print(f"Symmetrix {title} diagnostic: {report['status']}")
    print(f"Python: {report['python_executable']}")
    native = report.get("native") or {}
    if native.get("extension"):
        print(f"Native extension: {native['extension']}")
    build = native.get("build_info") or {}
    if build:
        print(
            "Native build: "
            f"{build.get('compiler_id')} {build.get('compiler_version')}, "
            f"device compiler {build.get('device_compiler_id') or 'none'} "
            f"{build.get('device_compiler_version') or ''}".rstrip()
        )
        _human_prebuilt_operator_summary(build)
    capability = report.get("fourier_d3") or {}
    if capability:
        print(f"FourierD3: {_fourier_d3_summary(capability)}")
    if runtime:
        if accelerator:
            print(f"Kokkos execution space: {runtime.get('execution_space')}")
            environment = runtime.get("device_environment") or {}
            print(
                "Device: "
                f"{environment.get('backend', 'unknown')} "
                f"{environment.get('architecture', 'unknown')}"
            )
        else:
            print(
                "Build: "
                f"{runtime.get('compiler_id')} {runtime.get('compiler_version')}, "
                f"OpenMP {runtime.get('compiled_openmp')}, "
                f"Kokkos {runtime.get('kokkos_execution_space')}"
            )
            print(
                f"Expected runtime: {runtime.get('expected_runtime_path') or 'unavailable'}"
            )
            print(
                f"Loaded runtime: {runtime.get('loaded_runtime_path') or 'unavailable'}"
            )
            print(f"OMP max threads: {runtime.get('omp_max_threads')}")
    for check in report["checks"]:
        print(f"[{check['status'].upper()}] {check['name']}: {check['message']}")
    for message in report.get("remediation", ()):
        print(f"Remediation: {message}")


def _toolkit_resolution(kind):
    override = os.environ.get(
        "SYMMETRIX_CUDA_MAJOR" if kind == "cuda" else "SYMMETRIX_ROCM_MAJOR"
    )
    if override and override.isdigit():
        return override, "environment override"

    if kind == "cuda":
        try:
            result = subprocess.run(
                ["nvidia-smi"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            result = None
        if result is not None:
            match = re.search(r"CUDA Version:\s*(\d+)", result.stdout)
            if match:
                return match.group(1), "nvidia-smi CUDA Version"

    commands = (("nvcc", "--version"),) if kind == "cuda" else (("hipcc", "--version"),)
    if kind == "hip":
        commands += (("/opt/rocm/bin/hipcc", "--version"),)
    for command in commands:
        executable = (
            command[0] if os.path.isabs(command[0]) else shutil.which(command[0])
        )
        if executable is None:
            continue
        try:
            result = subprocess.run(
                [executable, *command[1:]],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        output = f"{result.stdout}\n{result.stderr}"
        match = re.search(
            r"(?:release|HIP version\s*:|ROCm\s*:?)\s*(\d+)",
            output,
            re.IGNORECASE,
        )
        if match:
            return match.group(1), f"{executable} --version"

    return None, "unavailable"


def _automatic_backend_resolution():
    from .. import backend_loader

    visible = backend_loader._visible_targets()
    cuda = sorted(visible["cuda"])
    hip = sorted(visible["hip"])
    if cuda and hip:
        raise RuntimeError(
            "both NVIDIA and AMD GPUs are visible; pass --arch explicitly"
        )
    if cuda:
        if len(cuda) != 1:
            raise RuntimeError(
                "multiple CUDA architectures are visible; pass --arch explicitly"
            )
        major, source = _toolkit_resolution("cuda")
        if major is None:
            raise RuntimeError(
                "cannot determine the CUDA major version; pass --arch "
                f"cuda12-{cuda[0]} or cuda13-{cuda[0]}"
            )
        selector = f"cuda{major}-{cuda[0]}"
        return selector, {
            "visible": f"CUDA architectures: {', '.join(cuda)}",
            "toolkit": f"CUDA major: {major} (source: {source})",
        }
    if hip:
        if len(hip) != 1:
            raise RuntimeError(
                "multiple HIP architectures are visible; pass --arch explicitly"
            )
        major, source = _toolkit_resolution("hip")
        if major is None:
            raise RuntimeError(
                "cannot determine the ROCm major version; pass --arch explicitly"
            )
        selector = f"rocm{major}-{hip[0]}"
        return selector, {
            "visible": f"HIP architectures: {', '.join(hip)}",
            "toolkit": f"ROCm major: {major} (source: {source})",
        }
    raise _NoAutomaticBackend(
        "no visible CUDA or HIP device; the bundled CPU backend is already "
        "available and needs no download"
    )


def _automatic_backend_selector():
    return _automatic_backend_resolution()[0]


def _package_manager():
    uv = shutil.which("uv")
    if uv is not None:
        return [uv, "pip", "install", "--python", sys.executable], "uv"
    return [sys.executable, "-m", "pip", "install"], f"{sys.executable} -m pip"


def _published_package(command, distribution):
    try:
        result = subprocess.run(
            [*command, "--dry-run", distribution],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise RuntimeError(f"cannot run the package manager: {error}") from error
    return result.returncode == 0


def _cuda_auto_candidates(selector):
    match = re.fullmatch(r"cuda(\d+)-(sm\d+)", selector)
    if match is None:
        return (selector,)
    detected_major = int(match.group(1))
    target = match.group(2)
    majors = range(min(detected_major, 13), 11, -1)
    candidates = tuple(f"cuda{major}-{target}" for major in majors)
    return candidates or (selector,)


def _source_build_hint(selector):
    if selector.startswith("cuda"):
        _, target = selector.split("-", 1)
        return (
            "python tools/symmetrix_build.py install --backend cuda "
            f"--arch {target} --cuda-root /path/to/cuda"
        )
    if selector.startswith("rocm"):
        _, target = selector.split("-", 1)
        return (
            "python tools/symmetrix_build.py install --backend hip "
            f"--arch {target} --rocm-root /opt/rocm"
        )
    return "python tools/symmetrix_build.py install --backend cpu --cpu-target native"


def _unavailable_package_message(candidates):
    tried = ", ".join(candidates)
    return (
        "no pre-compiled backend wheel was resolved from the configured package "
        f"index (tried: {tried}). The CPU backend remains available. Build the "
        f"backend from source, for example: {_source_build_hint(candidates[0])}"
    )


def _version_report(*, probe=False):
    """Describe the imported frontend and installed backend identities.

    This intentionally reads package metadata and backend descriptors only.  A
    version check must remain useful when the native extension cannot be loaded
    (for example, on a host with an incompatible CUDA runtime).
    """

    from .. import __version__
    from .. import backend_loader
    from ..r0_reporting import r0_reporting_schema

    try:
        distribution_version = importlib.metadata.version("symmetrix-xl")
    except importlib.metadata.PackageNotFoundError:
        distribution_version = None
    package = importlib.import_module("symmetrix")
    report = {
        "version": __version__,
        "distribution": "symmetrix-xl",
        "distribution_version": distribution_version,
        "package": getattr(package, "__file__", ""),
        "python_executable": sys.executable,
        "backends": backend_loader.available_backends(__version__),
        "r0_reporting": r0_reporting_schema(),
    }
    if probe:
        native = package.load_backend()
        selected = package.selected_backend()
        build_info_query = getattr(native, "_backend_build_info", None)
        runtime_query = getattr(native, "_openmp_runtime_info", None)
        device_query = getattr(native, "_execution_device_execution_environment", None)
        initialized_here = False
        is_initialized = getattr(native, "_kokkos_is_initialized", None)
        initialize = getattr(native, "_init_kokkos", None)
        finalize = getattr(native, "_finalize_kokkos", None)
        try:
            if (
                selected
                and selected.get("backend") in {"cuda", "hip"}
                and callable(initialize)
                and callable(is_initialized)
                and not is_initialized()
            ):
                initialize()
                initialized_here = True
            runtime = runtime_query() if callable(runtime_query) else None
            linked_libraries = []
            if isinstance(runtime, dict):
                linked_libraries.extend(runtime.get("loaded_openmp_libraries") or ())
                linked_libraries.append(runtime.get("loaded_runtime_path"))
                host_blas = runtime.get("host_blas") or {}
                linked_libraries.extend(
                    host_blas.get(key)
                    for key in ("library_path", "threading_library_path")
                )
            build_info = build_info_query() if callable(build_info_query) else {}
            report["probe"] = {
                "backend": selected,
                "extension": getattr(native, "__file__", ""),
                "build_info": build_info,
                "installed_operator_artifacts": (
                    _validate_installed_operator_artifacts(native, build_info)
                ),
                "runtime": runtime,
                "device_environment": (
                    device_query() if callable(device_query) else None
                ),
                "linked_libraries": sorted(
                    {str(path) for path in linked_libraries if path}
                ),
            }
        finally:
            if initialized_here and callable(finalize):
                finalize()
    return report


def _human_version_report(report):
    distribution_version = report.get("distribution_version") or "unavailable"
    print(f"Symmetrix frontend: {report['version']}")
    print(f"Distribution: {report['distribution']} {distribution_version}")
    print(f"Python: {report['python_executable']}")
    print(f"Package: {report['package'] or 'unavailable'}")
    if report.get("probe_error"):
        print(
            "Native probe unavailable; showing metadata-only inspection: "
            f"{report['probe_error']}"
        )
    print("Installed backends:")
    for backend in report["backends"]:
        print(
            f"  {backend['selector']}: {backend['backend']} "
            f"{backend['architecture']} ({backend['distribution']})"
        )
        print(f"    descriptor: {backend.get('descriptor_path') or 'bundled'}")
        print(f"    source commit: {backend.get('source_commit') or 'unknown'}")
        print(
            "    source content sha256: "
            f"{backend.get('source_content_sha256') or 'unknown'}"
        )
        print(
            "    native source content sha256: "
            f"{backend.get('native_source_content_sha256') or 'unknown'}"
        )
        dirty = backend.get("source_dirty")
        print(f"    source dirty: {'unknown' if dirty is None else dirty}")
    probe = report.get("probe") or {}
    if probe:
        backend = probe.get("backend") or {}
        print(
            "Probed backend: "
            f"{backend.get('selector', 'unknown')} "
            f"({backend.get('backend', 'unknown')} "
            f"{backend.get('architecture', 'unknown')})"
        )
        print(f"Native extension: {probe.get('extension') or 'unavailable'}")
        build = probe.get("build_info") or {}
        if build:
            print(
                "Native build: "
                f"{build.get('compiler_id', 'unknown')} "
                f"{build.get('compiler_version', 'unknown')}"
            )
            print(f"  source commit: {build.get('source_commit') or 'unknown'}")
            dirty = build.get("source_dirty")
            print(f"  source dirty: {'unknown' if dirty is None else dirty}")
            print(
                "  source content sha256: "
                f"{build.get('source_content_sha256') or 'unknown'}"
            )
            print(
                "  native source content sha256: "
                f"{build.get('native_source_content_sha256') or 'unknown'}"
            )
            capability = build.get("fourier_d3") or {}
            if capability:
                print(f"  FourierD3: {_fourier_d3_summary(capability)}")
            _human_prebuilt_operator_summary(build, prefix="  ")
        print("Linked libraries:")
        for library in probe.get("linked_libraries") or ("unavailable",):
            print(f"  {library}")
        runtime = probe.get("runtime") or {}
        if runtime:
            loaded_runtime = runtime.get("loaded_runtime_path")
            if loaded_runtime:
                print(f"Loaded OpenMP runtime: {loaded_runtime}")
            print(
                "Kokkos execution space: "
                f"{runtime.get('kokkos_execution_space') or 'unknown'}"
            )
        device = probe.get("device_environment") or {}
        if device:
            print(
                "Device: "
                f"{device.get('backend', 'unknown')} "
                f"{device.get('architecture', 'unknown')}"
            )
            for key in ("device_name", "runtime_version", "driver_version"):
                value = device.get(key)
                if value not in (None, "", "unknown"):
                    print(f"  {key.replace('_', ' ').title()}: {value}")


def _install_backend(request):
    requested = request.strip().lower()
    resolution = {}
    if requested == "auto":
        try:
            selector, resolution = _automatic_backend_resolution()
        except _NoAutomaticBackend as error:
            print(f"Backend resolution: {error}")
            print("No backend download is required for this host.")
            print("Use `symmetrix backend list` to inspect the bundled CPU backend.")
            print(
                "For a headless GPU host, rerun with `--arch`, for example "
                "`--arch cuda13-sm120`."
            )
            return 0
    else:
        selector = requested
    if not _BACKEND_SELECTOR.fullmatch(selector):
        raise RuntimeError(
            f"invalid backend selector {selector!r}; expected cuda13-sm120, "
            "rocm6-gfx1151, cpu, or auto"
        )
    command, manager = _package_manager()
    candidates = _cuda_auto_candidates(selector) if requested == "auto" else (selector,)
    selected_candidate = None
    for candidate in candidates:
        candidate_distribution = (
            "symmetrix-xl" if candidate == "cpu" else f"symmetrix-xl-{candidate}"
        )
        if _published_package(command, candidate_distribution):
            selected_candidate = candidate
            break
    if selected_candidate is None:
        raise RuntimeError(_unavailable_package_message(candidates))
    if selected_candidate != selector:
        resolution["fallback"] = (
            f"CUDA {selector.split('-', 1)[0][4:]} package unavailable; "
            f"using published fallback {selected_candidate}"
        )
    selector = selected_candidate
    distribution = "symmetrix-xl" if selector == "cpu" else f"symmetrix-xl-{selector}"
    command = [*command, distribution]
    resolution["published"] = f"published candidate: {distribution}"
    print("Backend resolution:")
    print(f"  requested: {requested}")
    for detail in resolution.values():
        print(f"  {detail}")
    print(f"  selected selector: {selector}")
    print(f"  distribution: {distribution}")
    print(f"  Python: {sys.executable}")
    print(f"  package manager: {manager}")
    print(f"Installing {distribution} with {manager}:")
    print("  " + " ".join(command))
    subprocess.run(command, check=True)
    print(
        f"Installed {distribution}; verify it with `symmetrix backend show "
        f"{selector} --probe`."
    )
    return 0


def _prepare_dry_run_report(args):
    """Validate a model and report what prepare would build, writing nothing."""

    from pathlib import Path as _Path

    from ..policy import model_type_has_cells
    from ..prepare import (
        _execution_policy,
        _mh1_pending_slots,
        _prepare_pipeline,
        _read_model_json,
        _stage_selection,
        _whole_module_artifact_recipe,
    )

    backend = args.backend or "host"
    _, model_data = _read_model_json(_Path(args.model))
    model_type = str(model_data.get("model_type", "MACE"))
    pipeline = _prepare_pipeline(model_type, stages=args.stages)
    # A family the policy describes has a runtime default to describe; a
    # retained-route family has no cell, so only an explicit stage request can
    # describe its bundle and it reports no execution profile. The retained
    # refusal comes from the dispatch seam itself.
    cell_admits = model_type_has_cells(model_type)
    if not cell_admits and args.execution_profile is not None:
        raise ValueError(
            f"execution_profile {args.execution_profile!r} selects a policy "
            f"cell's artifact recipe, and model_type {model_type!r} has no "
            "policy cell; omit the profile to describe its explicit stage "
            "bundle"
        )
    resolution, profile = (
        _execution_policy(
            model_type,
            backend=backend,
            precision=args.precision or "float64",
            execution_profile=args.execution_profile,
        )
        if cell_admits
        else (None, None)
    )
    stage_variants: dict[str, str] = {}
    pending_slots: list[dict] = []
    artifact_recipe = resolution.artifact_recipe if resolution is not None else None
    if args.stages:
        # An explicit stage request selects the separately named bundle recipe.
        artifact_recipe, stage_variants = _stage_selection(
            model_type, backend, precision=args.precision or "float64"
        )
        execution_path = "bundle"
        if pipeline == "mh0":
            from ..foundation_pipeline_source import load_foundation_stage_registry

            stages = list(load_foundation_stage_registry().STAGE_ORDER)
        else:
            from ..mh1_pipeline_stages import stage_order

            stages = list(stage_order())
            pending_slots = _mh1_pending_slots(set(stage_variants))
    elif pipeline == "mh0":
        # The MH0 cells resolve the whole-module R1 artifact.
        execution_path = "whole-module"
        stages = ["R1"]
    else:
        from ..mace_nonlinear_execution_contract import MH1_CONTRACT_KEY

        execution_path = "whole-module"
        stages = [MH1_CONTRACT_KEY]
        artifact_recipe = _whole_module_artifact_recipe()
    return {
        "model_type": model_type,
        "pipeline": pipeline,
        "execution_path": execution_path,
        "stages": stages,
        "stage_variants": stage_variants,
        "pending_slots": pending_slots,
        "execution_profile": profile,
        "artifact_recipe": artifact_recipe,
        "dry_run": True,
    }


def _prepare_retained_dry_run_report(args):
    """Report a target-only family's retained route for a non-staged request.

    A staged request for a retained family has a different route -- the
    family's own bundle, or the MH-0 foundation bundle where it declares no
    pipeline entry -- so it returns ``None`` and is reported, or refused by
    name, through ``_prepare_dry_run_report``, exactly as ``prepare_model``
    would answer it. The dispatch seam decides; this report never repeats its
    rule as a family list.
    """

    from pathlib import Path as _Path

    from ..prepare import _read_model_json, retained_route_for

    _, model_data = _read_model_json(_Path(args.model))
    model_type = str(model_data.get("model_type", "MACE"))
    route = retained_route_for(model_type)
    if route is None:
        return None
    if args.stages:
        return None
    return {
        "model_type": model_type,
        "pipeline": None,
        "execution_path": "retained",
        "retained_route": f"{model_type} retains its existing {route} route",
        "stages": [],
        "stage_variants": {},
        "pending_slots": [],
        "execution_profile": None,
        "artifact_recipe": None,
        "dry_run": True,
    }


def _prepare_command(args, parser):
    from pathlib import Path as _Path

    from ..prepare import prepare_model

    if args.model is None:
        parser.error("prepare requires a model JSON")

    if args.dry_run:
        try:
            report = _prepare_retained_dry_run_report(args)
            if report is None:
                report = _prepare_dry_run_report(args)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"symmetrix prepare: {error}", file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2))
        return 0

    try:
        report = prepare_model(
            _Path(args.model),
            backend=args.backend or "host",
            precision=args.precision,
            stages=args.stages,
            execution_profile=args.execution_profile,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"symmetrix prepare: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "model_type": report.model_type,
                "pipeline": report.pipeline,
                "execution_path": report.execution_path,
                "stages": report.stages,
                "stage_variants": report.stage_variants,
                "pending_slots": report.pending_slots,
                "artifacts": [str(path) for path in report.artifacts],
                "execution_profile": report.execution_profile,
                "artifact_recipe": report.artifact_recipe,
            },
            indent=2,
        )
    )
    return 0


def _selection_policy_document():
    """The validated persisted policy, as one JSON-ready document."""

    from .. import policy

    tables = policy.load_policy_tables()
    return {
        "schema": policy.POLICY_SCHEMA,
        "version": policy.POLICY_VERSION,
        "path": policy.resolved_policy_path(),
        "execution_profiles": list(policy.EXECUTION_PROFILES),
        "wildcard": tables.wildcard,
        "bands": [
            {
                "name": band.name,
                "min_atoms": band.min_atoms,
                "max_atoms": band.max_atoms,
                "min_directed_edges": band.min_directed_edges,
                "max_directed_edges": band.max_directed_edges,
                "description": band.description,
                "evidence": band.evidence,
            }
            for band in tables.bands
        ],
        "runtime_thresholds": {
            name: {
                "band": threshold.band,
                "bound": threshold.bound,
                "value": threshold.value,
                "cite": threshold.cite,
            }
            for name, threshold in tables.thresholds.items()
        },
        "admissions": {
            name: {
                "state": admission.state,
                "execution": admission.execution,
                "evidence": list(admission.evidence),
                "provenance": admission.provenance,
                "reason": admission.reason,
            }
            for name, admission in tables.admissions.items()
        },
        "artifact_recipes": {
            name: {
                "model_type": recipe.model_type,
                "pipeline": recipe.pipeline,
                "stage_variants": dict(recipe.stage_variants),
            }
            for name, recipe in tables.artifact_recipes.items()
        },
        "cells": [
            {
                "cell_id": policy.cell_id(*key),
                "pipeline": cell["pipeline"],
                "walk": cell["walk"],
                "compile_policy": cell["compile_policy"],
                "artifact_recipes": {
                    profile: recipe.id
                    for profile, recipe in cell["artifact_recipes"].items()
                },
                "promotion": {
                    "id": cell["promotion"].id,
                    "state": cell["promotion"].state,
                    "execution_profile": cell["promotion"].execution_profile,
                },
                "admission": {
                    "id": cell["admission"].id,
                    "state": cell["admission"].state,
                },
            }
            for key, cell in tables.cells.items()
        ],
    }


def _selection_policy_resolution(args):
    """Resolve one cell (and optionally its size regime) to a report mapping."""

    from .. import policy

    if args.atoms is not None or args.directed_edges is not None:
        if args.atoms is None or args.directed_edges is None:
            raise ValueError("--atoms and --directed-edges must be given together")
        if args.size_regime is not None:
            raise ValueError("--size-regime cannot be combined with --atoms")
        regime = policy.resolve_size_regime(
            args.model_type,
            args.backend,
            args.precision,
            args.atoms,
            args.directed_edges,
            property_set=args.property_set,
            execution_profile=args.execution_profile,
        )
        resolution = regime.cell
        band_report = {
            "band": regime.band.name,
            "band_specific": regime.band_specific,
            "num_atoms": regime.num_atoms,
            "num_directed_edges": regime.num_directed_edges,
        }
    else:
        resolution = policy.resolve_policy(
            args.model_type,
            args.backend,
            args.precision,
            property_set=args.property_set,
            size_regime=args.size_regime or policy.DEFAULT_SIZE_REGIME,
            execution_profile=args.execution_profile,
        )
        band_report = None
    report = {
        "cell_id": resolution.cell_id,
        "pipeline": resolution.pipeline,
        "walk": resolution.walk,
        "compile_policy": resolution.compile_policy,
        "reason": resolution.reason,
        "artifact_recipe": resolution.artifact_recipe,
        "stage_variants": dict(resolution.stage_variants),
        "execution_profile": (
            args.execution_profile
            if args.execution_profile is not None
            else resolution.promotion.execution_profile
        ),
        "promotion": {
            "id": resolution.promotion.id,
            "state": resolution.promotion.state,
            "provenance": resolution.promotion.provenance,
            "reason": resolution.promotion.reason,
        },
        "admission": {
            "id": resolution.admission.id,
            "state": resolution.admission.state,
            "execution": resolution.admission.execution,
            "provenance": resolution.admission.provenance,
            "reason": resolution.admission.reason,
        },
    }
    if band_report is not None:
        report.update(band_report)
    return report


def _selection_policy_show(args):
    from ..policy import SelectionPolicyError

    resolving = any(
        value is not None for value in (args.model_type, args.backend, args.precision)
    )
    try:
        if args.selection_policy_command == "show" and not resolving:
            if args.atoms is not None or args.directed_edges is not None:
                raise ValueError(
                    "a cell resolution requires --model-type, --backend, "
                    "and --precision"
                )
            report = _selection_policy_document()
        else:
            if not all((args.model_type, args.backend, args.precision)):
                raise ValueError(
                    "a cell resolution requires --model-type, --backend, "
                    "and --precision"
                )
            report = _selection_policy_resolution(args)
    except (OSError, ValueError, RuntimeError, SelectionPolicyError) as error:
        print(f"symmetrix selection-policy: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif "cells" in report:
        print(f"selection policy {report['schema']} version {report['version']}")
        print(f"document: {report['path']}")
        print(f"bands: {len(report['bands'])}; cells: {len(report['cells'])}")
    else:
        print(f"cell: {report['cell_id']}")
        print(f"pipeline: {report['pipeline']} walk: {report['walk']}")
        print(
            f"profile: {report['execution_profile']} "
            f"recipe: {report['artifact_recipe']}"
        )
        print(f"admission: {report['admission']['state']}")
    return 0


def _oracle_list_command(args):
    from ..oracle import (
        OracleValidationError,
        default_corpus_root,
        validate_oracle_corpus,
    )

    root = args.corpus_root or default_corpus_root()
    try:
        cases = validate_oracle_corpus(root)
    except (OracleValidationError, OSError) as error:
        print(f"symmetrix oracle list: {error}", file=sys.stderr)
        return 2
    documents = [
        {
            "name": case.name,
            "family": case.manifest.get("family", "MACE_Polar"),
            "dtype": case.dtype,
            "atoms": case.atoms,
            "directed_edges": case.directed_edges,
            "cutoff": case.manifest["cutoff"],
        }
        for case in cases
    ]
    if args.json:
        print(json.dumps(documents, indent=2, sort_keys=True, allow_nan=False))
    else:
        for case in documents:
            print(
                f"{case['name']}: {case['family']} {case['dtype']} "
                f"atoms={case['atoms']} directed_edges={case['directed_edges']}"
            )
    return 0


def _oracle_show_command(args):
    from pathlib import Path

    from ..oracle import OracleValidationError, load_oracle_case

    root = None if args.corpus_root is None else Path(args.corpus_root)
    try:
        case = load_oracle_case(args.case, corpus_root=root)
    except (OracleValidationError, OSError) as error:
        print(f"symmetrix oracle show: {error}", file=sys.stderr)
        return 2
    if args.json:
        arrays = {
            name: array.item() if array.ndim == 0 else array.tolist()
            for name, array in case.arrays.items()
        }
        document = {"manifest": case.manifest, "arrays": arrays}
        print(json.dumps(document, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(f"case: {case.name}")
        print(f"manifest: {case.directory / 'manifest.json'}")
        print(f"values: {case.directory / 'values.npz'}")
        print(f"properties: {', '.join(case.manifest['properties'])}")
        print(f"stages: {', '.join(case.stages)}")
    return 0


def main(argv=None):
    command_argv = sys.argv[1:] if argv is None else list(argv)
    if command_argv and command_argv[0] == "bench":
        from .bench import main as bench_main

        return bench_main(command_argv[1:])
    parser = ArgumentParser(prog="symmetrix")
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser(
        "version",
        help="Print the installed frontend and backend source identities.",
    )
    version.add_argument("--json", action="store_true", help="Emit structured JSON.")
    version.add_argument(
        "--probe",
        dest="probe",
        action="store_true",
        default=True,
        help="Load the selected backend and include native runtime details (default).",
    )
    version.add_argument(
        "--metadata-only",
        dest="probe",
        action="store_false",
        help="Inspect descriptors without loading a native backend.",
    )
    doctor = commands.add_parser(
        "doctor",
        help="Validate the selected CPU/OpenMP or CUDA/HIP native backend.",
    )
    doctor.add_argument("--json", action="store_true", help="Emit structured JSON.")
    doctor.add_argument(
        "--advisory",
        action="store_true",
        help="Warn instead of failing only when the runtime hash differs.",
    )
    backend = commands.add_parser(
        "backend", help="Inspect installed native backend packages."
    )
    backend_commands = backend.add_subparsers(dest="backend_command", required=True)
    backend_list = backend_commands.add_parser(
        "list", help="List descriptors without loading native extensions."
    )
    backend_list.add_argument("--json", action="store_true")
    backend_show = backend_commands.add_parser(
        "show", help="Show the backend that automatic or explicit selection resolves."
    )
    backend_show.add_argument(
        "selector",
        nargs="?",
        help="Optional explicit selector, for example cuda13-sm80.",
    )
    backend_show.add_argument("--json", action="store_true")
    backend_show.add_argument(
        "--probe",
        action="store_true",
        help="Load the selected backend and report runtime details.",
    )
    backend_install = backend_commands.add_parser(
        "install", help="Download and install a matching published backend wheel."
    )
    backend_install.add_argument(
        "--arch",
        default="auto",
        metavar="SELECTOR",
        help="Backend selector, such as cuda13-sm120; default: auto.",
    )
    bench = commands.add_parser(
        "bench", help="Run the standard SrTiO3 MACE-OMAT-0 benchmark."
    )
    bench.set_defaults(_handler="bench")
    prepare = commands.add_parser(
        "prepare",
        help=(
            "Prepare a model JSON's pipeline artifacts, dispatching on "
            "model_type (the prepare engine is native; no Python renderer "
            "runs during preparation)."
        ),
    )
    prepare.add_argument(
        "model",
        help="Compact model JSON to prepare.",
    )
    prepare.add_argument(
        "--backend",
        choices=("host", "cuda", "hip"),
        help="Preparation backend; default: host.",
    )
    prepare.add_argument(
        "--precision",
        choices=("float32", "float64"),
        help="Evaluator precision; default: float64.",
    )
    prepare.add_argument(
        "--execution-profile",
        choices=("capacity", "speed"),
        help=(
            "Select the policy cell's named artifact recipe for this execution "
            "profile; default: the cell promotion's profile."
        ),
    )
    prepare.add_argument(
        "--stages",
        action="store_true",
        help=(
            "MH1 only: resolve and prepare the source-keyed per-stage set "
            "(sequence v3, every artifact slot) instead of the whole-module "
            "plugin. The whole-module plugin remains the M7-A default."
        ),
    )
    prepare.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate model_type and report the stage list without preparing.",
    )
    selection_policy = commands.add_parser(
        "selection-policy",
        help="Inspect the persisted selection policy and resolve one cell.",
    )
    selection_policy_commands = selection_policy.add_subparsers(
        dest="selection_policy_command", required=True
    )
    policy_show = selection_policy_commands.add_parser(
        "show",
        help=(
            "Print the validated policy document, or one resolved cell when "
            "--model-type/--backend/--precision are given."
        ),
    )
    policy_show.add_argument("--json", action="store_true")
    policy_show.add_argument("--model-type")
    policy_show.add_argument("--backend")
    policy_show.add_argument("--precision", choices=("float32", "float64"))
    policy_show.add_argument("--property-set", default="energy_forces_stress")
    policy_show.add_argument("--size-regime")
    policy_show.add_argument("--execution-profile", choices=("capacity", "speed"))
    policy_show.add_argument("--atoms", type=int)
    policy_show.add_argument("--directed-edges", type=int)
    oracle = commands.add_parser(
        "oracle", help="Inspect committed upstream numerical reference data."
    )
    oracle_commands = oracle.add_subparsers(dest="oracle_command", required=True)
    oracle_list = oracle_commands.add_parser(
        "list", help="List and validate the active oracle cases."
    )
    oracle_list.add_argument(
        "--corpus-root", metavar="DIR", help="Override the committed corpus root."
    )
    oracle_list.add_argument(
        "--json", action="store_true", help="Emit structured JSON."
    )
    oracle_show = oracle_commands.add_parser(
        "show", help="Show one case manifest and its numerical reference arrays."
    )
    oracle_show.add_argument("--case", required=True, help="Committed case name.")
    oracle_show.add_argument(
        "--corpus-root", metavar="DIR", help="Override the committed corpus root."
    )
    oracle_show.add_argument(
        "--json", action="store_true", help="Emit structured JSON."
    )
    args = parser.parse_args(argv)

    if args.command == "prepare":
        return _prepare_command(args, parser)
    if args.command == "selection-policy":
        return _selection_policy_show(args)
    if args.command == "oracle" and args.oracle_command == "list":
        return _oracle_list_command(args)
    if args.command == "oracle" and args.oracle_command == "show":
        return _oracle_show_command(args)

    if args.command == "version":
        from ..backend_loader import BackendError

        try:
            report = _version_report(probe=args.probe)
            report["probe_status"] = "ok" if args.probe else "skipped"
        except (BackendError, ImportError, OSError, RuntimeError, ValueError) as error:
            if not args.probe:
                print(f"symmetrix version: {error}", file=sys.stderr)
                return 1
            try:
                report = _version_report(probe=False)
            except (BackendError, ImportError, OSError, RuntimeError, ValueError):
                print(f"symmetrix version: {error}", file=sys.stderr)
                return 1
            report["probe_error"] = str(error)
            report["probe_status"] = "unavailable"
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            _human_version_report(report)
        return 0

    if args.command == "backend":
        from .. import __version__, load_backend
        from ..backend_loader import backend_inventory, select_backend

        if args.backend_command == "install":
            try:
                return _install_backend(args.arch)
            except (RuntimeError, subprocess.CalledProcessError) as error:
                print(f"symmetrix backend install: {error}", file=sys.stderr)
                return 1

        if args.backend_command == "list":
            values = backend_inventory(__version__)
            if args.json:
                print(json.dumps(values, indent=2, sort_keys=True))
            else:
                for value in values:
                    availability = value["availability"]
                    marker = (
                        "*" if availability["status"] in {"usable", "fallback"} else " "
                    )
                    print(
                        f"{marker} {value['selector']}: {value['backend']} "
                        f"{value['architecture']} ({value['distribution']}) "
                        f"[{availability['status']}: {availability['reason']}]"
                    )
            return 0
        value = select_backend(__version__, args.selector).to_dict()
        if args.probe:
            native = load_backend(args.selector)
            query = getattr(native, "_openmp_runtime_info", None)
            value["runtime"] = query() if callable(query) else None
            value["fourier_d3"] = fourier_d3_capability(native).to_dict()
        if args.json:
            print(json.dumps(value, indent=2, sort_keys=True))
        else:
            print(
                f"{value['selector']}: {value['backend']} "
                f"{value['architecture']} ({value['distribution']})"
            )
            if args.probe:
                runtime = value.get("runtime") or {}
                host_blas = runtime.get("host_blas") or {}
                print(
                    "OpenBLAS: " f"{host_blas.get('openblas_config') or 'unavailable'}"
                )
                print(
                    "OpenBLAS OpenMP enabled: "
                    f"{host_blas.get('openblas_openmp_enabled', 'unknown')}"
                )
                print(
                    "OpenBLAS OpenMP runtime compatible: "
                    f"{host_blas.get('openblas_openmp_runtime_compatible', 'unknown')}"
                )
                print(
                    "OpenMP maximum active levels: "
                    f"{runtime.get('omp_max_active_levels', 'unknown')}"
                )
                print(
                    "OpenBLAS threads: "
                    f"{host_blas.get('openblas_threads', 'unknown')}"
                )
                capability = value.get("fourier_d3") or {}
                if capability:
                    print(f"FourierD3: {_fourier_d3_summary(capability)}")
        return 0

    from .. import load_backend, selected_backend
    from ..r0_reporting import r0_reporting_schema

    native = load_backend()
    selected = selected_backend()
    if selected and selected.get("backend") in {"cuda", "hip"}:
        report = accelerator_runtime_diagnostics(native_module=native, backend=selected)
    else:
        report = openmp_runtime_diagnostics(strict=not args.advisory)
        report.setdefault("backend", selected)
    build_info = getattr(native, "_backend_build_info", dict)()
    report["native"] = {
        "extension": getattr(native, "__file__", ""),
        "build_info": build_info,
    }
    report["r0_reporting"] = r0_reporting_schema()
    try:
        installed_validation = _validate_installed_operator_artifacts(
            native, build_info
        )
    except (OSError, ValueError) as error:
        installed_validation = {"status": "error", "message": str(error)}
        report["ok"] = False
        report["status"] = "error"
        report["checks"].append(
            {
                "name": "prebuilt_operator_artifacts",
                "status": "error",
                "message": str(error),
            }
        )
    else:
        if installed_validation is not None:
            report["checks"].append(
                {
                    "name": "prebuilt_operator_artifacts",
                    "status": installed_validation["status"],
                    "message": (
                        "installed generated operator catalog and artifacts match "
                        "compiled provenance"
                        if installed_validation["status"] == "ok"
                        else "prebuilt generated operator package data is disabled"
                    ),
                }
            )
    report["native"]["installed_operator_artifacts"] = installed_validation
    report["fourier_d3"] = fourier_d3_capability(native).to_dict()
    cufft_query = getattr(native, "_cufft_runtime_information", None)
    if callable(cufft_query):
        cufft = dict(cufft_query(True))
        report["native"]["cufft_runtime"] = cufft
        report["checks"].append(
            {
                "name": "cufft_runtime",
                "status": "ok" if cufft["available"] else "error",
                "message": cufft.get("library")
                if cufft["available"]
                else cufft.get("reason"),
            }
        )
        if not cufft["available"]:
            report["ok"] = False
            report["status"] = "error"
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _human_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
