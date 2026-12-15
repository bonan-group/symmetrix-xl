#!/usr/bin/env python3
"""Probe one fresh-process Symmetrix capacity point on cubic SrTiO3."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_axes(value: str) -> tuple[int, int, int]:
    axes = tuple(int(item) for item in value.split(","))
    if len(axes) != 3 or any(item <= 0 for item in axes):
        raise argparse.ArgumentTypeError("axes must contain three positive integers")
    return axes


def build_structure(axes: tuple[int, int, int]):
    import numpy as np
    from ase import Atoms

    return Atoms(
        "SrTiO3",
        scaled_positions=(
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
        ),
        cell=np.eye(3) * 3.905,
        pbc=True,
    ).repeat(axes)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def query_gpu(selector: str) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            selector,
            "--query-gpu=index,uuid,name,memory.total,memory.used,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"expected one GPU row, received {len(rows)}")
    fields = [field.strip() for field in rows[0].split(",")]
    if len(fields) != 7:
        raise RuntimeError(f"expected seven GPU fields, received {len(fields)}")
    return {
        "selector": selector,
        "physical_index": int(fields[0]),
        "uuid": fields[1],
        "name": fields[2],
        "memory_total_mib": int(fields[3]),
        "memory_used_mib": int(fields[4]),
        "driver": fields[5],
        "compute_capability": fields[6],
    }


class GpuMemorySampler:
    def __init__(self, selector: str, interval_s: float):
        self.selector = selector
        self.interval_s = interval_s
        self.baseline: dict[str, Any] | None = None
        self.latest: dict[str, Any] | None = None
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> None:
        row = query_gpu(self.selector)
        self.latest = row
        if self.baseline is None:
            self.baseline = row
        used = int(row["memory_used_mib"])
        self.peak_mib = used if self.peak_mib is None else max(self.peak_mib, used)

    def start(self) -> None:
        self.sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.sample()

    def record(self) -> dict[str, Any]:
        return {
            "gpu": self.latest,
            "baseline_used_mib": (
                None if self.baseline is None else self.baseline["memory_used_mib"]
            ),
            "latest_used_mib": (
                None if self.latest is None else self.latest["memory_used_mib"]
            ),
            "peak_sampled_used_mib": self.peak_mib,
            "sample_interval_ms": 1000.0 * self.interval_s,
        }


def metric(instance, name: str, default=None):
    value = getattr(instance, name, default)
    return value() if callable(value) else value


def selected_plan_id(calculator) -> str | None:
    plan = calculator.execution_plan
    if isinstance(plan, dict):
        selected = plan.get("selected_id")
        return None if selected is None else str(selected)
    return None if plan is None else str(plan)


STAGED_TILED_PLAN_ID = "foundation-pipeline-v3-tiled"
WHOLE_MODULE_TILED_PLAN_IDS = {
    1: "mh0-single-layer-tiled-v1",
    2: "mh0-dual-layer-tiled-v1",
}


def expected_plan_id(
    pipeline: str, use_tiled_execution: bool, num_interactions: int
) -> str | None:
    """Return the plan id the request asks for, or None when it asks for none.

    ``use_tiled_execution`` is the opt-in for a tiled plan, and ``pipeline``
    is the calculator's resolved pipeline (an environment default counts, so a
    tiled request is checked against the route that actually ran). Under the
    staged pipeline the request is the staged tiled plan; under whole-module it
    is the model's own fixed-workspace tiled plan, which the layer count names.
    """

    if not use_tiled_execution:
        return None
    if pipeline == "staged":
        return STAGED_TILED_PLAN_ID
    return WHOLE_MODULE_TILED_PLAN_IDS.get(num_interactions)


def model_interaction_count(path: Path) -> int:
    """Read the model's interaction count, failing by name when it is absent.

    A silent zero would disable the whole-module tiled plan check, so an
    unreadable checkpoint or a missing count raises instead of skipping it.
    """

    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"cannot read the interaction count from the checkpoint {path}: {error}"
        ) from error
    count = payload.get("num_interactions") if isinstance(payload, dict) else None
    if not isinstance(count, int) or isinstance(count, bool):
        raise RuntimeError(f"the checkpoint {path} carries no integer num_interactions")
    return count


def build_calculator(model: Path, args: argparse.Namespace):
    """Build the probe's calculator with the request's pipeline flags."""

    from symmetrix import Symmetrix

    request = {
        "dtype": "float32",
        "streamed_edges": "direct",
        "execution_profile": "capacity",
        "neighbor_skin": args.skin,
        "use_tiled_execution": args.use_tiled_execution,
    }
    if args.execution_pipeline is not None:
        request["execution_pipeline"] = args.execution_pipeline
    return Symmetrix(model, **request)


_UNSERVED = object()
RECEIVER_LIMIT_SOURCE = (
    "evaluator._set_single_layer_workspace_receiver_limit_for_testing"
)


def apply_receiver_limit(calculator, args: argparse.Namespace) -> None:
    """Set the staged tiled plan's tile size through the evaluator seam.

    The seam is the staged tiled walk's tile size. Whole-module's tiled plans
    tile at the evaluator's own layer-specific receiver limits, so a request
    that named a limit for one of them would record a tile size the plan never
    used; that combination is refused by name.
    """

    limit = args.receiver_limit
    if limit is None:
        return
    if calculator.execution_pipeline != "staged":
        raise RuntimeError(
            "--receiver-limit serves the staged tiled plan only; the calculator "
            f"runs execution_pipeline={calculator.execution_pipeline!r}, whose "
            "tiled plans tile at the evaluator's own receiver limit"
        )
    evaluator = calculator.evaluator
    setter = getattr(
        evaluator, "_set_single_layer_workspace_receiver_limit_for_testing", None
    )
    if not callable(setter):
        raise RuntimeError(
            "the evaluator serves no fixed-workspace receiver limit to tile at"
        )
    setter(limit)
    served = getattr(evaluator, "single_layer_workspace_receiver_limit", _UNSERVED)
    if served is _UNSERVED or served is None:
        raise RuntimeError(
            "the evaluator accepted the receiver limit but serves no "
            "single_layer_workspace_receiver_limit"
        )
    if int(served) != limit:
        raise RuntimeError(
            f"requested receiver limit {limit}, the evaluator serves {served}"
        )


def verify_selected_plan(calculator, args, num_interactions: int) -> str | None:
    """Fail unless the selected plan is the one the flags ask for.

    An explicit ``--execution-pipeline`` value must be the pipeline the
    calculator runs, and a tiled request must select the plan its flags name;
    otherwise the record would name a route no flag asked for. Returns the
    requested plan id, or None when the flags name none.
    """

    served_pipeline = calculator.execution_pipeline
    if (
        args.execution_pipeline is not None
        and served_pipeline != args.execution_pipeline
    ):
        raise RuntimeError(
            f"requested execution_pipeline {args.execution_pipeline!r}, "
            f"the calculator runs {served_pipeline!r}"
        )
    requested = expected_plan_id(
        served_pipeline, args.use_tiled_execution, num_interactions
    )
    if requested is None:
        return None
    selected = selected_plan_id(calculator)
    if selected != requested:
        raise RuntimeError(
            f"the flags ask for plan {requested}, the calculator selected {selected}"
        )
    return selected


def failure_class(error: BaseException) -> str:
    message = str(error).lower()
    if any(
        marker in message
        for marker in (
            "out of memory",
            "cudaerrormemoryallocation",
            "cuda memory space failed to allocate",
            "cudaerror_memory_allocation",
        )
    ):
        return "cuda_oom"
    if "illegal memory" in message or "cudaerrorillegaladdress" in message:
        return "cuda_illegal_address"
    return "error"


def run(args: argparse.Namespace) -> dict[str, Any]:
    from symmetrix import backend_loader, selected_backend

    atoms = build_structure(args.axes)
    model = args.model.resolve()
    sampler = GpuMemorySampler(args.gpu_device, args.memory_sample_interval)
    sampler.start()
    memory_stages: dict[str, int] = {
        "before_construction_mib": int(sampler.latest["memory_used_mib"])
    }
    calculator = None
    native = None
    cache = None
    evaluator = None
    phase = "calculator_construction"
    record: dict[str, Any] = {
        "schema": "symmetrix.srtio3-capacity-probe/1",
        "status": "running",
        "pid": os.getpid(),
        "phase": phase,
        "structure": "unperturbed cubic Pm-3m SrTiO3",
        "lattice_A": 3.905,
        "repeat_axes": list(args.axes),
        "atoms": len(atoms),
        "dtype": "float32",
        "requested_profile": "capacity",
        "model": str(model),
        "model_sha256": sha256_file(model),
        "neighbor_skin_A": args.skin,
        "request": {
            "execution_pipeline": args.execution_pipeline,
            "use_tiled_execution": args.use_tiled_execution,
            "receiver_limit": args.receiver_limit,
        },
        "memory": sampler.record(),
        "memory_stages": memory_stages,
    }
    atomic_json(args.output, record)
    try:
        calculator = build_calculator(model, args)
        apply_receiver_limit(calculator, args)
        # The whole-module tiled id depends on the model's layer count; the
        # staged tiled id does not, so the checkpoint is parsed only when the
        # resolved pipeline needs it (an environment default counts).
        plan_layers = (
            model_interaction_count(model)
            if args.use_tiled_execution and calculator.execution_pipeline != "staged"
            else 0
        )
        sampler.sample()
        memory_stages["after_construction_mib"] = int(sampler.latest["memory_used_mib"])
        phase = "neighbor_graph_preparation"
        record["phase"] = phase
        calculator._cached_neighbor_geometry(atoms, native_geometry=True)
        cache = calculator._neighbor_cache
        if cache is None:
            raise RuntimeError("evaluation did not retain a neighbor graph")
        sampler.sample()
        memory_stages["after_neighbor_graph_mib"] = int(
            sampler.latest["memory_used_mib"]
        )
        record.update(
            {
                "directed_edges": int(cache.num_edges),
                "model_cutoff_A": float(calculator.cutoff),
                "effective_cutoff_A": float(calculator.cutoff + args.skin),
                "memory": sampler.record(),
            }
        )
        atomic_json(args.output, record)

        properties = ["energy", "energies", "forces", "stress"]
        phase = "first_evaluation"
        record["phase"] = phase
        setup_started = time.perf_counter_ns()
        calculator.calculate(atoms, properties=properties)
        setup_ms = (time.perf_counter_ns() - setup_started) / 1.0e6
        requested_plan = verify_selected_plan(calculator, args, plan_layers)

        phase = "warmup"
        record["phase"] = phase
        for _ in range(args.warmups):
            calculator.calculate(atoms, properties=properties, system_changes=[])

        phase = "measurement"
        record["phase"] = phase
        samples_ms = []
        for _ in range(args.samples):
            started = time.perf_counter_ns()
            calculator.calculate(atoms, properties=properties, system_changes=[])
            samples_ms.append((time.perf_counter_ns() - started) / 1.0e6)

        evaluator = calculator.evaluator
        fallback_count = int(
            metric(evaluator, "factorized_fallback_evaluation_count", 0)
        )
        if fallback_count:
            raise RuntimeError(f"observed {fallback_count} fallback evaluations")
        native = backend_loader._native_module
        if native is None:
            raise RuntimeError("native backend was not loaded")
        native_path = Path(native.__file__).resolve()
        report = None
        try:
            report = dict(evaluator.foundation_pipeline_report)
        except (AttributeError, TypeError):
            report = None
        median_ms = statistics.median(samples_ms)
        sampler.stop()
        memory_stages["after_measurement_mib"] = int(sampler.latest["memory_used_mib"])
        record.update(
            {
                "status": "success",
                "phase": "complete",
                "selected_plan": selected_plan_id(calculator),
                "requested_plan": requested_plan,
                "execution_pipeline": calculator.execution_pipeline,
                "use_tiled_execution": bool(calculator.use_tiled_execution),
                "receiver_limit": args.receiver_limit,
                "receiver_limit_source": (
                    RECEIVER_LIMIT_SOURCE if args.receiver_limit is not None else None
                ),
                "execution_plan": calculator.execution_plan,
                "foundation_pipeline_report": report,
                "fallback_evaluations": fallback_count,
                "timing": {
                    "boundary": "complete ASE energy+energies+forces+stress evaluation with retained neighbor graph",
                    "first_evaluation_ms": setup_ms,
                    "warmups": args.warmups,
                    "samples": args.samples,
                    "samples_ms": samples_ms,
                    "median_ms": median_ms,
                    "median_us_per_atom": 1000.0 * median_ms / len(atoms),
                    "min_ms": min(samples_ms),
                    "max_ms": max(samples_ms),
                    "min_us_per_atom": 1000.0 * min(samples_ms) / len(atoms),
                    "max_us_per_atom": 1000.0 * max(samples_ms) / len(atoms),
                },
                "jit": {
                    "policy": os.environ.get("SYMMETRIX_JIT_POLICY"),
                    "status": calculator.jit_status,
                    "compiler_backend": calculator.jit_compiler_backend,
                    "artifact_id": calculator.jit_artifact_id,
                    "variant_id": getattr(calculator, "jit_variant_id", None),
                },
                "backend": selected_backend(),
                "kokkos_execution_space": native._kokkos_default_execution_space(),
                "native_extension": str(native_path),
                "native_extension_sha256": sha256_file(native_path),
                "native_build": native._backend_build_info(),
                "memory": sampler.record(),
            }
        )
        atomic_json(args.output, record)
        return record
    except BaseException as error:
        sampler.stop()
        record.update(
            {
                "status": "failure",
                "phase": phase,
                "failure": {
                    "classification": failure_class(error),
                    "exception_type": type(error).__name__,
                    "message": str(error),
                },
                "selected_plan": (
                    None if calculator is None else selected_plan_id(calculator)
                ),
                "execution_plan": (
                    None if calculator is None else calculator.execution_plan
                ),
                "memory": sampler.record(),
            }
        )
        atomic_json(args.output, record)
        raise
    finally:
        # Capacity failures can leave CUDA allocations alive.  Release every
        # Python owner before finalizing Kokkos so its Cuda singleton does not
        # emit a secondary shutdown warning after the real failure.
        if calculator is not None:
            calculator.evaluator = None
        cache = None
        evaluator = None
        calculator = None
        atoms = None
        gc.collect()
        if native is None:
            native = backend_loader._native_module
        is_initialized = getattr(native, "_kokkos_is_initialized", None)
        finalize = getattr(native, "_finalize_kokkos", None)
        if callable(is_initialized) and callable(finalize) and is_initialized():
            finalize()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--axes", type=parse_axes, required=True)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--gpu-device", default="0")
    parser.add_argument("--memory-sample-interval", type=float, default=0.05)
    parser.add_argument(
        "--execution-pipeline",
        choices=("whole-module", "staged"),
        default=None,
        help="evaluation pipeline to request; unset leaves the calculator's default",
    )
    parser.add_argument(
        "--use-tiled-execution",
        action="store_true",
        help="request the tiled plan; the probe already sets the option's "
        "streamed_edges='direct' and execution_profile='capacity'",
    )
    parser.add_argument(
        "--receiver-limit",
        type=int,
        default=None,
        help="the tiled plan's receiver limit (its tile size), set through the "
        "evaluator's testing seam",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.warmups < 0 or args.samples < 1:
        parser.error("warmups must be non-negative and samples must be positive")
    if args.skin < 0.0 or args.memory_sample_interval <= 0.0:
        parser.error("skin must be non-negative and sampling interval positive")
    if args.receiver_limit is not None:
        if args.receiver_limit < 1:
            parser.error("receiver limit must be positive")
        if not args.use_tiled_execution:
            parser.error("--receiver-limit requires --use-tiled-execution")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    result = run(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
