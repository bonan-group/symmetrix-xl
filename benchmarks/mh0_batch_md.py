"""Matched periodic MH0 force and velocity-Verlet benchmarks. Run with timeout 58s."""

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import Atoms, units

PROPERTIES = ("energy", "forces", "stress")
DT = 0.5 * units.fs


def nve_step(cells, results, evaluate, dt=DT):
    """One unconstrained fixed-cell velocity Verlet step in ASE units."""
    for atoms, result in zip(cells, results, strict=True):
        if atoms.constraints:
            raise ValueError("unconstrained cells only")
        p = atoms.get_momenta() + (dt / 2) * result["forces"]
        atoms.positions += dt * p / atoms.get_masses()[:, None]
        atoms.set_momenta(p)
    results = evaluate(cells)
    for atoms, result in zip(cells, results, strict=True):
        atoms.set_momenta(atoms.get_momenta() + (dt / 2) * result["forces"])
    return results


def _fixed_evaluation(batch):
    """Cache admission only for an exclusively owned, immutable MH0 calculator."""
    from symmetrix.batch import SOURCE_KEY, _admit_route

    calc = batch.calculator
    if (
        batch.native_atoms is not None
        or calc.alchemical is not None
        or _admit_route(calc) != "staged"
    ):
        raise ValueError("fixed groups require staged MH0 without native routing")
    fixed_key = None

    def evaluate(frames):
        nonlocal fixed_key
        # Never cache neighbor eligibility. The regular joined implementation
        # still checks displacement, image shifts, tuning and graph generations.
        key = tuple(
            (
                id(c),
                c.info[SOURCE_KEY],
                c.numbers.tobytes(),
                c.pbc.tobytes(),
                c.cell.array.tobytes(),
                tuple(c.info),
            )
            for c in frames
        )
        if fixed_key == key:
            return batch.evaluate_joined(frames, PROPERTIES, "staged")
        results = batch.evaluate(frames, PROPERTIES)
        fixed_key = key
        return results

    return evaluate


def joined_nve(batcher, cells, steps, dt=DT, *, fixed_group=False):
    """Mutate caller-owned ASE cells in fixed order, yielding E/F/stress after each step."""
    from symmetrix.batch import SOURCE_KEY, Source

    cells = tuple(cells)
    if len(cells) < 2 or len({id(c) for c in cells}) != len(cells):
        raise ValueError("need two or more distinct cells")
    if any(c.constraints for c in cells):
        raise ValueError("unconstrained cells only")
    for c in cells:
        c.info.setdefault(SOURCE_KEY, Source())
    sources = tuple(c.info[SOURCE_KEY] for c in cells)
    if len(set(sources)) != len(cells) or not all(
        isinstance(s, Source) for s in sources
    ):
        raise ValueError("need a distinct Source per trajectory")

    def evaluate(frames):
        return batcher.evaluate(frames, PROPERTIES)

    if fixed_group:
        evaluate = _fixed_evaluation(batcher)
    results = evaluate(cells)
    for _ in range(steps):
        if tuple(c.info.get(SOURCE_KEY) for c in cells) != sources:
            raise ValueError("trajectory identity changed")
        results = nve_step(cells, results, evaluate, dt)
        yield results


def workload(repeat, count, mixed):
    rng = np.random.default_rng(42)
    cells = []
    for i in range(count):
        shape = (repeat, repeat, repeat + (i % 3 if mixed else 0))
        cell = np.eye(3) * (3.905 + (0.02 * i if mixed else 0))
        if mixed:
            cell[1, 0] = 0.08 * i
        atoms = Atoms(
            "SrTiO3",
            scaled_positions=[
                [0, 0, 0],
                [0.5, 0.5, 0.5],
                [0, 0.5, 0.5],
                [0.5, 0, 0.5],
                [0.5, 0.5, 0],
            ],
            cell=cell,
            pbc=True,
        ).repeat(shape)
        atoms.positions += rng.normal(scale=0.008, size=atoms.positions.shape)
        atoms.set_momenta(
            rng.normal(size=atoms.positions.shape)
            * np.sqrt(units.kB * 100 * atoms.get_masses()[:, None])
        )
        cells.append(atoms)
        if not mixed:
            return [atoms.copy() for _ in range(count)]
    return cells


def joined_cache_reuses(requests, builds, reported_reuses):
    """Count reuse of source-keyed topologies, including fixed-cell fast returns."""
    # Each joined structure resolves exactly one candidate topology. The
    # fixed-cell reuse shortcut does not enter the calculator's cache counter.
    reuses = requests - builds
    if not 0 <= reported_reuses <= reuses:
        raise AssertionError((requests, builds, reported_reuses))
    return reuses


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args, barrier=None):
    os.environ["SYMMETRIX_NEIGHBOR_BACKEND"] = getattr(args, "neighbors", "host")
    from matscipy.neighbours import neighbour_list
    from symmetrix.batch import SOURCE_KEY, Source

    from symmetrix import JoinedBatchEvaluator, Symmetrix, load_backend

    def make():
        return Symmetrix(
            args.model,
            dtype=args.dtype,
            streamed_edges="direct",
            execution_profile="capacity" if args.pipeline == "staged" else "speed",
            execution_pipeline=args.pipeline,
            neighbor_skin=args.skin,
            joined_neighbor_skin=args.skin,
        )

    cells = workload(args.repeat, args.count, args.mixed)
    if args.arm == "reference":
        if args.mixed or args.count != 4:
            raise ValueError("reference requires four replicas")
        cells = [cells[0].repeat((2, 2, 1))]
    calcs = [make() for _ in range(len(cells) if args.arm == "serial" else 1)]
    calc = calcs[0]
    if args.pipeline == "staged":
        assert calc.staged_mechanism == "foundation-cursor"
    assert calc.execution_pipeline == args.pipeline
    batch = None
    if args.arm in ("joined", "torchsim", "oneshot"):
        for c in cells:
            c.info[SOURCE_KEY] = Source()
        if args.arm != "oneshot":
            batch = JoinedBatchEvaluator(calc)

    if getattr(args, "fixed_group", False) and (
        args.arm != "joined" or args.pipeline != "staged"
    ):
        raise ValueError("--fixed-group needs staged joined evaluation")
    fixed = _fixed_evaluation(batch) if getattr(args, "fixed_group", False) else None
    single_counts = np.zeros(3, dtype=int)

    def singles(frames, calculators):
        out = []
        for c, k in zip(frames, calculators, strict=True):
            session = k._mh0_staged_session
            previous = (
                None
                if session is None
                else (
                    session._device_topology
                    if session.graph_backend == "device"
                    else session._host_topology
                )
            )
            k.calculate(c, list(PROPERTIES))
            out.append(k.results)
            if args.pipeline == "staged":
                session = k._mh0_staged_session
                current = (
                    session._device_topology
                    if session.graph_backend == "device"
                    else session._host_topology
                )
                assert current is not None
                single_counts[int(previous is current)] += 1
        return out

    def evaluate(frames):
        if fixed:
            return fixed(frames)
        if batch:
            return batch.evaluate(frames, PROPERTIES)
        if args.arm == "oneshot":
            return calc.evaluate_batch(frames, PROPERTIES)
        return singles(frames, calcs)

    def counters():
        if args.pipeline == "staged" and args.arm in ("reference", "serial"):
            return single_counts.copy()
        return np.array(
            [
                sum(c.neighbor_cache_build_count for c in calcs),
                sum(c.neighbor_cache_reuse_count for c in calcs),
                getattr(batch, "joined_graph_prepare_count", 0),
            ]
        )

    def edges(c):
        return [len(neighbour_list("i", c, calc.cutoff + s)) for s in (0, args.skin)]

    initial = [edges(c) for c in cells]
    n = sum(map(len, cells))
    results = evaluate(cells)
    checks = {}
    if args.check:
        refs = [c.copy() for c in cells]
        for c in refs:
            c.info.pop(SOURCE_KEY, None)
        independent = [make() for c in refs]

        def baseline(frames):
            return singles(frames, independent)

        expected = baseline(refs)

        def compare(key, x, y, tol):
            err = float(np.max(np.abs(np.asarray(x) - y)))
            if not err <= tol:
                raise AssertionError((key, err, tol))
            checks[key] = max(checks.get(key, 0), err)

        tol = 1e-5 if args.dtype == "float32" else 1e-10
        for step in range(4):
            if step:
                results = nve_step(cells, results, evaluate)
                expected = nve_step(refs, expected, baseline)
            for c, r, x, y in zip(cells, refs, results, expected, strict=True):
                for key in (*PROPERTIES, "energies"):
                    compare(key, x[key], y[key], tol)
                compare("positions", c.positions, r.positions, tol)
                compare("momenta", c.get_momenta(), r.get_momenta(), tol)
        if batch:
            frames = [c.copy() for c in reversed(cells)]
            assert all(
                f.info[SOURCE_KEY] is c.info[SOURCE_KEY]
                for f, c in zip(frames, reversed(cells))
            )
            frames[0].set_cell(frames[0].cell * 1.0001, scale_atoms=True)
            frames[-1].positions[0, 0] += 0.6 * args.skin
            frames[0].pbc = [True, True, False]
            fresh = []
            for f in frames:
                r = f.copy()
                r.info.pop(SOURCE_KEY)
                fresh.append(r)
            for x, y in zip(evaluate(frames), baseline(fresh), strict=True):
                for key in PROPERTIES:
                    compare("changed_" + key, x[key], y[key], tol)
            results = evaluate(cells)

    records = {}
    for mode in ["md"] if args.arm == "torchsim" else ["force", "md", "rebuild"]:
        if mode == "rebuild" and not args.rebuild:
            continue
        if args.arm == "torchsim":
            from mh0_torchsim import simulation

            advance, bridge = simulation(cells, batch, DT, args.steps, args.dtype)
        samples = []
        for i in range(args.steps + 2):
            if i == 2:
                before = counters()
                if barrier is not None:
                    barrier.wait()
                if args.profile:
                    import cProfile

                    profile = cProfile.Profile()
                    profile.enable()
            start = perf_counter()
            if args.arm == "torchsim":
                advance()
            elif mode == "md":
                results = nve_step(cells, results, evaluate)
            else:
                for c in cells:
                    c.positions[:: 5 * args.repeat**3, 0] += (-1) ** i * (
                        0.6 * args.skin if mode == "rebuild" else 0.001
                    )
                results = evaluate(cells)
            samples.append((perf_counter() - start) * 1e6)
        if args.profile:
            profile.disable()
            profile.dump_stats(f"{args.profile}-{mode}.prof")
        builds, reuses, prepares = (counters() - before).tolist()
        if args.arm in ("joined", "oneshot", "torchsim"):
            reuses = joined_cache_reuses(len(cells) * args.steps, builds, reuses)
        if mode != "rebuild":
            assert (
                builds == 0 and reuses == len(cells) * args.steps and prepares == 0
            ), (builds, reuses, prepares)
        else:
            assert builds == len(cells) * args.steps
        us = float(np.mean(samples[2:]))
        records[mode] = {
            "us": us,
            "us_atom": us / n,
            "atoms_s": n * 1e6 / us,
            "cells_s": len(cells) * 1e6 / us,
            "builds": builds,
            "reuses": reuses,
            "prepares": prepares,
            "samples_us": samples[2:],
        }
        if args.arm == "torchsim":
            records[mode].update(bridge())
    native = load_backend()
    return {
        "args": vars(args),
        "argv": sys.argv,
        "python": sys.executable,
        "properties": PROPERTIES,
        "model_sha256": digest(args.model),
        "extension": native.__file__,
        "extension_sha256": digest(native.__file__),
        "build": native._backend_build_info(),
        "space": native._kokkos_default_execution_space(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.endswith("_NUM_THREADS")
            or k.startswith(("SYMMETRIX_JIT", "SYMMETRIX_NEIGHBOR", "OMP_"))
        },
        "jit": calc.jit_artifact_path,
        "mechanism": calc.staged_mechanism,
        "neighbor": calc.neighbor_graph_backend,
        "cutoff": calc.cutoff,
        "effective_cutoff": calc.cutoff + calc.joined_neighbor_skin,
        "atoms": list(map(len, cells)),
        "active_candidate": initial,
        "checks": checks,
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument(
        "arm", choices=["reference", "serial", "oneshot", "joined", "torchsim"]
    )
    parser.add_argument(
        "--pipeline", choices=["staged", "whole-module"], default="staged"
    )
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument(
        "--profile",
        help="Write separate cProfile data for each warm loop (diagnostics only)",
    )
    parser.add_argument("--neighbors", choices=["host", "automatic"], default="host")
    parser.add_argument(
        "--fixed-group",
        action="store_true",
        help="Experimentally reuse admission for a dedicated staged joined group",
    )
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if min(args.repeat, args.steps, args.count, args.skin) <= 0:
        parser.error("repeat, steps, count and skin must be positive")
    record = run(args)
    gc.collect()
    from symmetrix import load_backend

    native = load_backend()
    if native._kokkos_is_initialized():
        native._finalize_kokkos()
    print(json.dumps(record, default=str))
