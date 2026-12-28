"""Independent ASE relaxations and fixed-cell NVE with optional comparison drivers."""

import argparse
import gc
import json
import os
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.md.verlet import VelocityVerlet
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE, LBFGS
from mh0_batch_md import (
    DT,
    PROPERTIES,
    _fixed_evaluation,
    digest,
    joined_cache_reuses,
    nve_step,
)

FMAX = 0.05
OPTIMIZERS = {"fire": FIRE, "lbfgs": LBFGS}


def structure(index, md):
    rng = np.random.default_rng(75100 + index)
    shape = (4, 4, 5) if md else [(1, 1, 1), (1, 1, 2), (2, 2, 1)][index % 3]
    eps = rng.normal(0, 0.003, (3, 3))
    lattice = 3.905 * (np.eye(3) + (eps + eps.T) / 2)
    c = Atoms(
        "SrTiO3",
        scaled_positions=[
            [0, 0, 0],
            [0.5, 0.5, 0.5],
            [0, 0.5, 0.5],
            [0.5, 0, 0.5],
            [0.5, 0.5, 0],
        ],
        cell=lattice,
        pbc=True,
    ).repeat(shape)
    c.info["trajectory"] = index
    c.positions += rng.normal(
        0, 0.012 if md else rng.uniform(0.012, 0.045), c.positions.shape
    )
    if md:
        p = rng.normal(size=c.positions.shape) * np.sqrt(
            units.kB * 300 * c.get_masses()[:, None]
        )
        c.set_momenta(p - p.mean(axis=0))
    return c


def peak(r):
    return np.linalg.norm(r["forces"], axis=1).max()


def snapshot(c, r):
    return {
        "energy": float(r["energy"]),
        "forces": np.copy(r["forces"]),
        "stress": np.copy(r["stress"]),
        "positions": c.positions.copy(),
        "momenta": c.get_momenta(),
        "kinetic": c.get_kinetic_energy(),
    }


class Group:
    """Bind one source to each logical ID, independent of scheduler snapshot order."""

    def __init__(self, calc, cells, fixed):
        from symmetrix import JoinedBatchEvaluator

        self.calculator = calc
        self.batch = JoinedBatchEvaluator(calc)
        self.fixed = _fixed_evaluation(self.batch) if fixed else None
        self.cells = {c.info["trajectory"]: c for c in cells}
        self.tokens = {}
        self.calls = []
        self.finished = []
        self.order_changes = 0
        self.seconds = 0.0

    def evaluate(self, frames, properties):
        from symmetrix.batch import SOURCE_KEY

        start = perf_counter()
        ids = [c.info["trajectory"] for c in frames]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate trajectory")
        for c, k in zip(frames, ids, strict=True):
            token = c.info[SOURCE_KEY]
            if self.tokens.setdefault(k, token) is not token:
                raise ValueError("source changed")
        if len(set(self.tokens.values())) != len(self.tokens):
            raise ValueError("shared source")
        self.calls.append(ids)
        if len(frames) == 1:
            self.calculator.calculate(frames[0], list(PROPERTIES))
            out = [self.calculator.results]
        elif self.fixed:
            out = self.fixed(frames)
        else:
            out = self.batch.evaluate(frames, PROPERTIES)
        self.finished.append(perf_counter())
        self.seconds += self.finished[-1] - start
        return out

    def scheduler_call(self, frames, properties):
        from symmetrix.batch import SOURCE_KEY

        # atombatch produces new snapshots in thread arrival order. Restore
        # canonical order for the evaluator, and request order for the scheduler.
        order = sorted(range(len(frames)), key=lambda j: frames[j].info["trajectory"])
        self.order_changes += order != list(range(len(frames)))
        packed = []
        for j in order:
            frame = frames[j]
            c = self.cells[frame.info["trajectory"]]
            assert (
                np.array_equal(c.cell, frame.cell)
                and np.array_equal(c.numbers, frame.numbers)
                and np.array_equal(c.pbc, frame.pbc)
            )
            c.positions[:] = frame.positions
            c.info[SOURCE_KEY] = frame.info[SOURCE_KEY]
            packed.append(c)
        result = [None] * len(frames)
        for j, r in zip(order, self.evaluate(packed, properties), strict=True):
            result[j] = r
        return result


def ase_optimizer(atoms, args, cell_filter=FrechetCellFilter):
    target = cell_filter(atoms) if args.variable_cell else atoms
    return OPTIMIZERS[args.optimizer](target, logfile=None)


def gradient_norm(optimizer):
    target = optimizer.optimizable
    return float(target.gradient_norm(target.get_gradient()))


def relaxation_snapshot(atoms, result, max_gradient=None):
    frame = snapshot(atoms, result)
    if max_gradient is not None:
        frame["cell"] = atoms.cell.array.copy()
        frame["max_gradient"] = max_gradient
    return frame


def ase_group(group, cells, args):
    def evaluate(frames):
        return group.evaluate(frames, PROPERTIES)

    results = evaluate(cells)
    if args.job == "md":
        out = {k: [] for k in group.cells}

        def save():
            for c, r in zip(cells, results, strict=True):
                out[c.info["trajectory"]].append(snapshot(c, r))

        save()
        for _ in range(2):
            for _ in range(args.steps // 2):
                results = nve_step(cells, results, evaluate, DT)
                save()
        return out
    from symmetrix.ase_batch import _cell_filter

    optimizers = {
        k: ase_optimizer(c, args, _cell_filter) for k, c in group.cells.items()
    }
    out = {}
    for step in range(args.steps + 1):
        active = []
        for c, r in zip(cells, results, strict=True):
            k = c.info["trajectory"]
            optimizer = optimizers[k]
            max_gradient = None
            # Cell stress contributes to convergence even at zero atomic force.
            if args.variable_cell:
                c.calc = SinglePointCalculator(c, **{p: r[p] for p in PROPERTIES})
                max_gradient = gradient_norm(optimizer)
            residual = max_gradient if args.variable_cell else peak(r)
            if residual < FMAX or step == args.steps:
                out[k] = [relaxation_snapshot(c, r, max_gradient)]
            else:
                if not args.variable_cell:
                    c.calc = SinglePointCalculator(c, **{p: r[p] for p in PROPERTIES})
                optimizer.step()
                active.append(c)
        if not active:
            break
        cells = active
        results = evaluate(cells)
    return out


def verlet(c, steps):
    dynamics = VelocityVerlet(c, DT, logfile=None)
    history = []

    def save():
        history.append(snapshot(c, c.calc.results))

    dynamics.attach(save, interval=1)
    dynamics.run(steps // 2)
    boundary = c.positions.copy()
    dynamics.run(steps // 2)
    assert len(history) == steps + 1 and np.array_equal(
        boundary, history[steps // 2]["positions"]
    )
    return history


def scheduled(group, cells, args):
    import atombatch as ab
    from atombatch.backends import SOURCE_KEY as key
    from symmetrix.batch import SOURCE_KEY

    assert key == SOURCE_KEY
    scheduler = ab.Scheduler(max_active=min(args.active, len(cells)))
    scheduler.add_model("mh0", ab.FunctionBackend(group.scheduler_call))

    def md_task(image):
        def run(ctx):
            image.calc = ctx.calculator(properties=PROPERTIES)
            return verlet(image, args.steps)

        return run

    observed = {k: [] for k in group.cells}

    def observe(c):
        observed[c.info["trajectory"]].append(snapshot(c, c.calc.results))

    for c in cells:
        if args.job == "relax":
            task = ab.relax(c, fmax=FMAX, steps=args.steps)
        elif args.workflow:
            task = ab.molecular_dynamics(
                c, VelocityVerlet, args.steps, observers=[(observe, 1)], timestep=DT
            )
        else:
            task = md_task(c.copy())
        scheduler.submit(task, "mh0", name=str(c.info["trajectory"]))
    out = {}
    for task in scheduler.run():
        if not task.ok:
            raise task.error
        if args.job == "md":
            out[int(task.name)] = (
                observed[int(task.name)] if args.workflow else task.value
            )
        else:
            c = task.value["atoms"]
            assert int(task.name) == c.info["trajectory"]
            out[int(task.name)] = [snapshot(c, c.calc.results)]
    return out


def independent(group, cells, args):
    from ase.calculators.calculator import Calculator

    class Single(Calculator):
        implemented_properties = PROPERTIES

        def calculate(self, atoms, properties, system_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = group.evaluate([atoms], PROPERTIES)[0]

    out = {}
    for c in cells:
        c.calc = Single()
        if args.job == "md":
            history = verlet(c, args.steps)
        else:
            optimizer = ase_optimizer(c, args)
            optimizer.run(fmax=FMAX, steps=args.steps)
            max_gradient = gradient_norm(optimizer) if args.variable_cell else None
            history = [relaxation_snapshot(c, c.calc.results, max_gradient)]
        out[c.info["trajectory"]] = history
    return out


def torch_driver(group, cells, args, space):
    import torch
    from mh0_torchsim import JoinedModel
    from torch_sim.integrators.nve import nve_init, nve_step
    from torch_sim.io import atoms_to_state
    from torch_sim.optimizers.fire import fire_init, fire_step

    device = torch.device("cuda" if space == "Cuda" else "cpu")
    model = JoinedModel(group, cells, device)
    initial = atoms_to_state(cells, device=device, dtype=model.dtype)
    ids = list(group.cells)
    initial.system_extras["trajectory"] = torch.tensor(ids, device=device)
    model.bind(cells, ids)
    out = {k: [] for k in ids}
    if args.job == "md":
        state = nve_init(initial, model, kT=0.0)
        state.momenta = torch.as_tensor(
            np.concatenate([c.get_momenta() for c in cells]), device=device
        )

        def save():
            momenta = np.split(state.momenta.cpu().numpy(), model.bounds)
            for k, c, p, r in zip(ids, cells, momenta, model.last_results, strict=True):
                c.set_momenta(p)
                out[k].append(snapshot(c, r))

        save()
        for _ in range(2):
            for _ in range(args.steps // 2):
                state = nve_step(state, model, dt=DT)
                save()
    else:
        state = fire_init(initial, model)
        for step in range(args.steps + 1):
            keep = []
            for j, (k, r) in enumerate(zip(ids, model.last_results, strict=True)):
                if peak(r) < FMAX or step == args.steps:
                    out[k].append(snapshot(group.cells[k], r))
                else:
                    keep.append(j)
            if not keep:
                break
            if len(keep) != len(ids):
                state = state[keep]
                ids = [ids[j] for j in keep]
                model.bind([group.cells[k] for k in ids], ids)
            state = fire_step(state, model, fire_flavor="ase_fire")
    model.sync()
    group.bridge = dict(
        zip(
            ("receive_sync", "scatter", "evaluate", "pack", "send_sync"),
            np.mean(model.samples, axis=0),
            strict=True,
        )
    )
    return out


def run(args, barrier=None):
    from matscipy.neighbours import neighbour_list
    from symmetrix.batch import SOURCE_KEY, Source

    from symmetrix import Symmetrix, load_backend

    md = args.job == "md"
    if args.fixed and (args.driver == "serial" or not md or args.count < 2):
        raise ValueError("fixed group requires batched MD")
    if md and args.driver == "atombatch" and args.active < args.count:
        raise ValueError("MD requires all trajectories active together")
    if args.count < 1 or args.steps < 1 or (md and args.steps % 2):
        raise ValueError("positive counts and steps, even MD length required")
    if os.environ.get("SYMMETRIX_NEIGHBOR_BACKEND", "automatic") != "automatic":
        raise ValueError("select automatic neighbor dispatch")
    cells = [structure(j, md) for j in range(args.start, args.start + args.count)]
    for c in cells:
        c.info[SOURCE_KEY] = Source()
    versions = {k: version(k) for k in ["ase", "numpy", "matscipy", "symmetrix-xl"]}
    if args.driver == "atombatch":
        versions["atombatch"] = version("atombatch")
    if args.driver == "torchsim":
        import torch
        import torch_sim  # noqa: F401 - import optional stack before timing

        versions.update(
            torch=torch.__version__, torchsim=version("torch-sim-atomistic")
        )
    skin = getattr(args, "md_skin", 0.04) if md else 0.5
    calc = Symmetrix(
        args.model,
        dtype="float32",
        execution_profile="capacity",
        streamed_edges="direct",
        execution_pipeline="staged",
        neighbor_skin=skin,
        joined_neighbor_skin=skin,
    )
    assert (
        calc.staged_mechanism == "foundation-cursor"
        and calc.execution_pipeline == "staged"
    )
    native = load_backend()
    edges = [
        [len(neighbour_list("i", c, calc.cutoff + s)) for s in [0, skin]] for c in cells
    ]
    group = Group(calc, cells, args.fixed)
    # Warm the route on copies with separate identities before creating the workflow.
    warm = [c.copy() for c in cells[:2]]
    for c in warm:
        c.info[SOURCE_KEY] = Source()
    if args.driver == "serial" or len(warm) == 1:
        calc.calculate(warm[0], list(PROPERTIES))
    else:
        from symmetrix import JoinedBatchEvaluator

        JoinedBatchEvaluator(calc).evaluate(warm, PROPERTIES)

    def counts():
        return np.array(
            [
                calc.neighbor_cache_build_count,
                calc.neighbor_cache_reuse_count,
                group.batch.joined_graph_prepare_count,
            ]
        )

    before = counts()
    if barrier is not None:
        barrier.wait()
    start = perf_counter()
    if args.driver == "ase":
        result = ase_group(group, cells, args)
    elif args.driver == "atombatch":
        result = scheduled(group, cells, args)
    elif args.driver == "serial":
        result = independent(group, cells, args)
    else:
        result = torch_driver(
            group, cells, args, native._kokkos_default_execution_space()
        )
    elapsed = perf_counter() - start
    intervals = None
    if md:
        # Successive force completions include the intervening integration,
        # transfer and observer work. Omit each trajectory's initial call.
        times = np.asarray(group.finished).reshape(-1, args.steps + 1)
        intervals = np.diff(times, axis=1).sum(axis=0).tolist()
    builds, reuses, prepares = (counts() - before).tolist()
    joined_requests = sum(len(ids) for ids in group.calls if len(ids) > 1)
    if joined_requests:
        reuses = joined_cache_reuses(joined_requests, builds, reuses)
    visits = Counter(k for call in group.calls for k in call)
    assert set(result) == set(group.cells) == set(visits)
    summaries = []
    arrays = {}
    for k in sorted(result):
        history = result[k]
        c = group.cells[k]
        steps = visits[k] - 1
        last = history[-1]
        assert steps <= args.steps and np.isfinite(peak(last))
        entry = {
            "id": k,
            "steps": steps,
            "energy": last["energy"],
            "max_force": float(peak(last)),
            "atoms": len(c),
        }
        if md:
            assert steps == args.steps and len(history) == args.steps + 1
            initial = structure(k, True)
            np.testing.assert_allclose(
                history[0]["positions"], initial.positions, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                history[0]["momenta"], initial.get_momenta(), rtol=0, atol=1e-12
            )
            e = np.array([h["energy"] + h["kinetic"] for h in history])
            entry["max_drift_ev_atom"] = float(np.max(np.abs(e - e[0])) / len(c))
        else:
            if args.variable_cell:
                entry["max_gradient"] = last["max_gradient"]
            entry["converged"] = bool(
                last.get("max_gradient", entry["max_force"]) < FMAX
            )
            assert entry["converged"] or steps == args.steps
        summaries.append(entry)
        for field in last:
            arrays[f"{k}_{field}"] = np.stack([h[field] for h in history])
    assert all(np.isfinite(x).all() for x in arrays.values())
    if md and args.driver != "serial" and len(cells) > 1:
        assert all(len(x) == len(cells) for x in group.calls)
        assert builds + reuses == sum(visits.values()) and reuses > 0
        if skin == 0.04 and args.steps >= 12:
            assert builds > len(cells)
    np.savez(args.out + ".npz", **arrays)
    total = sum(s["atoms"] * s["steps"] for s in summaries)
    return {
        "args": vars(args),
        "versions": versions,
        "argv": sys.argv,
        "executable": sys.executable,
        "affinity": sorted(os.sched_getaffinity(0)),
        "threads": {k: v for k, v in os.environ.items() if k.endswith("_NUM_THREADS")},
        "build": native._backend_build_info(),
        "space": native._kokkos_default_execution_space(),
        "extension": native.__file__,
        "extension_sha256": digest(native.__file__),
        "model_sha256": digest(args.model),
        "jit": calc.jit_artifact_path,
        "cache": os.environ["SYMMETRIX_JIT_CACHE"],
        "mechanism": calc.staged_mechanism,
        "neighbor": calc.neighbor_graph_backend,
        "properties": PROPERTIES,
        "cutoff": calc.cutoff,
        "skin": skin,
        "effective_cutoff": calc.cutoff + skin,
        "precision": "float32",
        "active_candidate": edges,
        "calls": group.calls,
        "order_changes": group.order_changes,
        "singleton_calls": sum(len(x) == 1 for x in group.calls),
        "builds": builds,
        "reuses": reuses,
        "prepares": prepares,
        "seconds": elapsed,
        "md_intervals": intervals,
        "initial_call_s": group.finished[0] - start,
        "evaluate_s": group.seconds,
        "bridge": getattr(group, "bridge", None),
        "atom_steps": total,
        "atom_steps_s": total / elapsed,
        "us_atom_step": elapsed * 1e6 / total if total else None,
        "cell_steps_s": sum(s["steps"] for s in summaries) / elapsed,
        "steps_s": args.steps / elapsed if md else None,
        "converged_hour": None
        if md
        else 3600 * sum(s["converged"] for s in summaries) / elapsed,
        "fmax": None if md else FMAX,
        "cells": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("driver", choices=["serial", "ase", "atombatch", "torchsim"])
    parser.add_argument("job", choices=["relax", "md"])
    parser.add_argument(
        "--optimizer",
        choices=OPTIMIZERS,
        default="fire",
        help="ASE optimizer for ase or serial relax (default: fire)",
    )
    parser.add_argument(
        "--variable-cell",
        action="store_true",
        help="Relax lattice and atoms together with FrechetCellFilter",
    )
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--active", type=int, default=32)
    parser.add_argument("--md-skin", type=float, default=0.04)
    parser.add_argument(
        "--workflow",
        action="store_true",
        help="Use the uninterrupted atombatch.molecular_dynamics workflow",
    )
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if (args.variable_cell or args.optimizer != "fire") and (
        args.job != "relax" or args.driver not in ("ase", "serial")
    ):
        parser.error(
            "--variable-cell and --optimizer lbfgs require ase or serial relax"
        )
    if args.workflow and (args.driver != "atombatch" or args.job != "md"):
        parser.error("--workflow requires atombatch md")
    record = run(args)
    gc.collect()
    from symmetrix import load_backend

    load_backend()._finalize_kokkos()
    Path(args.out + ".json").write_text(json.dumps(record, default=str))
