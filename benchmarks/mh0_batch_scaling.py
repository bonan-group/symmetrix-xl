"""Measure end-to-end MH0 batch throughput for a deterministic SrTiO3 prefix."""

import argparse
import gc
import json
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from matscipy.neighbours import neighbour_list

from mh0_applications import structure
from mh0_batch_md import PROPERTIES, digest

SKIN = 0.5


def check_output(frames, output, properties, steps, joined):
    for i, (frame, result) in enumerate(zip(frames, output, strict=True)):
        if not joined:
            if result.info["input_index"] != i or result.info["trajectory"] != i:
                raise ValueError("Output order changed")
            if steps and result.info["steps"] != steps:
                raise ValueError("A system finished before the step limit")
            result = result.calc.results
        shapes = {"energy": (), "forces": (len(frame), 3), "stress": (6,)}
        for key in properties:
            value = result[key]
            if np.shape(value) != shapes[key] or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} for trajectory {i}")


def measure(frames, evaluate, properties, samples, *, steps=0, joined=False):
    # The first reuse also initializes the fixed-cell displacement bounds.
    warmups = 3 if joined else 1
    for _ in range(warmups):
        check_output(frames, evaluate(), properties, steps, joined)
    durations = []
    for _ in range(samples):
        start = perf_counter()
        output = evaluate()
        durations.append(perf_counter() - start)
        check_output(frames, output, properties, steps, joined)
        del output
    atom_steps = sum(map(len, frames)) * max(1, steps)
    return {
        "properties": properties,
        "steps": steps,
        "warmups": warmups,
        "atom_steps": atom_steps,
        "seconds": durations,
        "us_per_atom_step": 1e6 * median(durations) / atom_steps,
    }


def run(args):
    from symmetrix import (
        JoinedBatchEvaluator,
        Symmetrix,
        load_backend,
        relax_batch,
        singlepoint_batch,
    )
    from symmetrix.batch import SOURCE_KEY, Source

    frames = [structure(i, False) for i in range(args.count)]
    calc = Symmetrix(
        str(args.model),
        dtype="float32",
        execution_profile="capacity",
        streamed_edges="direct",
        execution_pipeline="staged",
        neighbor_skin=SKIN,
        joined_neighbor_skin=SKIN,
    )
    native = load_backend()
    if calc.staged_mechanism != "foundation-cursor":
        raise RuntimeError("Expected the staged MH0 foundation cursor")
    edges = [
        [
            len(neighbour_list("i", frame, cutoff))
            for cutoff in (calc.cutoff, calc.cutoff + SKIN)
        ]
        for frame in frames
    ]
    moving = [frame.copy() for frame in frames]
    for frame in moving:
        frame.info[SOURCE_KEY] = Source()
    joined = JoinedBatchEvaluator(calc, neighbor_cache_size=args.count)

    displacement = 0.001

    def evaluate():
        nonlocal displacement
        for frame in moving:
            frame.positions[0, 0] += displacement
        displacement = -displacement
        if len(moving) == 1:
            calc.calculate(moving[0], list(PROPERTIES))
            return [calc.results]
        return joined.evaluate(moving, PROPERTIES)

    records = {
        "joined": measure(moving, evaluate, PROPERTIES, args.samples, joined=True),
        "singlepoint": measure(
            frames,
            lambda: singlepoint_batch(calc, frames, properties=PROPERTIES),
            PROPERTIES,
            args.samples,
        ),
    }
    options = {"steps": args.steps, "fmax": 1e-8}
    for name, variable in (("fire", False), ("cell_fire", True)):
        records[name] = measure(
            frames,
            lambda: relax_batch(calc, frames, variable_cell=variable, **options),
            PROPERTIES if variable else PROPERTIES[:2],
            args.samples,
            steps=args.steps,
        )
    if args.torchsim:
        import torch
        from symmetrix.torchsim import TorchSimModel, relax

        with TorchSimModel(calc, frames, variable_cell=True) as adapter:

            def simulate():
                output = relax(adapter, frames, max_active=args.count, **options)
                if adapter.device.type == "cuda":
                    torch.cuda.synchronize(adapter.device)
                return output

            records["torchsim"] = measure(
                frames,
                simulate,
                PROPERTIES,
                args.samples,
                steps=args.steps,
            )
            records["torchsim"].update(
                torch=torch.__version__,
                torchsim=version("torch-sim-atomistic"),
                device=str(adapter.device),
                dtype=str(adapter.dtype),
                bridge=adapter.bridge,
            )
    return {
        "argv": [sys.executable, *sys.argv],
        "python": sys.version,
        "model_sha256": digest(args.model),
        "precision": "float32",
        "backend": os.environ.get("SYMMETRIX_BACKEND"),
        "space": native._kokkos_default_execution_space(),
        "build": native._backend_build_info(),
        "extension_sha256": digest(native.__file__),
        "jit": calc.jit_artifact_path,
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.endswith("_NUM_THREADS")
            or k.startswith(("SYMMETRIX_JIT", "SYMMETRIX_NEIGHBOR", "OMP_"))
        },
        "affinity": sorted(os.sched_getaffinity(0)),
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "ase": version("ase"),
        "matscipy": version("matscipy"),
        "neighbor": calc.neighbor_graph_backend,
        "cutoff": calc.cutoff,
        "skin": SKIN,
        "effective_cutoff": calc.cutoff + SKIN,
        "sizes": list(map(len, frames)),
        "edges": edges,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--torchsim", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.count, args.steps, args.samples) <= 0:
        parser.error("count, steps and samples must be positive")
    from symmetrix import load_backend

    try:
        record = run(args)
    finally:
        gc.collect()
        native = load_backend()
        if native._kokkos_is_initialized():
            native._finalize_kokkos()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
