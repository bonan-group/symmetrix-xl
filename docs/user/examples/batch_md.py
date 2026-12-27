"""Run batched small-cell MD with TorchSim or AtomBatch and Symmetrix."""

import argparse
import gc
from pathlib import Path

import numpy as np
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet
from symmetrix import JoinedBatchEvaluator, Symmetrix, load_backend
from symmetrix.batch import SOURCE_KEY


def make_evaluator(calc):
    """Wrap JoinedBatchEvaluator with a single-structure fallback."""
    joined = JoinedBatchEvaluator(calc)

    def evaluate(frames, properties=("energy", "forces")):
        if len(frames) == 1:
            calc.calculate(frames[0], list(properties))
            return [dict(calc.results)]
        return joined.evaluate(frames, properties)

    return evaluate


def _snapshot(atoms, energy, forces, index, steps, *, stress=None):
    frame = atoms.copy()
    frame.info.pop(SOURCE_KEY, None)
    forces = np.asarray(forces, dtype=np.float64)
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise ValueError(f"Nonfinite energy or force in trajectory {index}")
    frame.info.update(
        input_index=index,
        steps=steps,
        temperature_K=float(frame.get_temperature()),
    )
    calc_kwargs = {"energy": float(energy), "forces": forces}
    if stress is not None:
        stress_arr = np.asarray(stress, dtype=np.float64)
        if not np.isfinite(stress_arr).all():
            raise ValueError(f"Nonfinite stress in trajectory {index}")
        calc_kwargs["stress"] = stress_arr
    frame.calc = SinglePointCalculator(frame, **calc_kwargs)
    return frame


def _validate_md_parameters(
    cells,
    *,
    ensemble,
    steps,
    timestep_fs,
    temperature_K,
    friction_per_fs,
    allowed_ensembles,
):
    cells = list(cells)
    if not cells:
        raise ValueError("Expected at least one structure.")
    if ensemble not in allowed_ensembles:
        raise ValueError(f"Unsupported ensemble {ensemble!r}")
    if steps < 0:
        raise ValueError("steps must be nonnegative.")
    if not np.isfinite(timestep_fs) or timestep_fs <= 0.0:
        raise ValueError("timestep_fs must be finite and positive.")
    if not np.isfinite(temperature_K) or temperature_K < 0.0:
        raise ValueError("temperature_K must be finite and nonnegative.")
    if ensemble == "nvt" and (
        not np.isfinite(friction_per_fs) or friction_per_fs <= 0.0
    ):
        raise ValueError("friction_per_fs must be finite and positive for NVT.")
    return cells


def run_torchsim_md(
    model_or_calc,
    cells,
    *,
    ensemble="nvt",
    steps=50,
    timestep_fs=1.0,
    temperature_K=300.0,
    friction_per_fs=0.01,
    bridge="auto",
    seed=42,
):
    """Advance independent fixed cells together with TorchSim NVE or NVT."""
    import torch
    from symmetrix.torchsim import TorchSimModel
    from torch_sim.integrators.nve import nve_init, nve_step
    from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
    from torch_sim.io import atoms_to_state

    if ensemble not in ("nve", "nvt"):
        raise ValueError(
            "TorchSimModel supports fixed-cell 'nve' and 'nvt' (use atombatch for 'npt')."
        )
    cells = _validate_md_parameters(
        cells,
        ensemble=ensemble,
        steps=steps,
        timestep_fs=timestep_fs,
        temperature_K=temperature_K,
        friction_per_fs=friction_per_fs,
        allowed_ensembles=("nve", "nvt"),
    )

    dt = timestep_fs * units.fs
    kT = temperature_K * units.kB
    gamma = friction_per_fs / units.fs

    with TorchSimModel(model_or_calc, cells, bridge=bridge) as model:
        initial = atoms_to_state(cells, device=model.device, dtype=model.dtype)
        initial.system_extras["trajectory"] = torch.arange(
            len(cells), device=model.device, dtype=torch.int64
        )
        initial.rng = seed
        if ensemble == "nve":
            state = nve_init(initial, model, kT=kT)
            for _ in range(steps):
                state = nve_step(state, model, dt=dt)
        else:
            state = nvt_langevin_init(initial, model, kT=kT)
            for _ in range(steps):
                state = nvt_langevin_step(state, model, dt=dt, kT=kT, gamma=gamma)

        positions = state.positions.detach().cpu().numpy()
        momenta = state.momenta.detach().cpu().numpy()
        forces = state.forces.detach().cpu().numpy()
        energies = state.energy.detach().cpu().numpy()

    output = []
    start = 0
    for i, template in enumerate(cells):
        frame = template.copy()
        end = start + len(frame)
        frame.positions[:] = positions[start:end]
        frame.set_momenta(momenta[start:end])
        output.append(_snapshot(frame, energies[i], forces[start:end], i, steps))
        start = end
    return output


def run_atombatch_md(
    cells,
    evaluate,
    *,
    ensemble="nvt",
    steps=50,
    timestep_fs=1.0,
    temperature_K=300.0,
    friction_per_fs=0.01,
    pressure_GPa=0.0,
    max_active=32,
    seed=42,
):
    """Advance independent cells with ASE integrators via AtomBatch."""
    import atombatch as ab

    cells = _validate_md_parameters(
        cells,
        ensemble=ensemble,
        steps=steps,
        timestep_fs=timestep_fs,
        temperature_K=temperature_K,
        friction_per_fs=friction_per_fs,
        allowed_ensembles=("nve", "nvt", "npt"),
    )
    if max_active <= 0:
        raise ValueError("max_active must be a positive integer.")

    dt = timestep_fs * units.fs
    scheduler = ab.Scheduler(max_active=min(max_active, len(cells)))
    scheduler.add_model("symmetrix", ab.FunctionBackend(evaluate))

    for i, template in enumerate(cells):
        atoms = template.copy()
        rng = np.random.default_rng(seed + i)
        thermalize_momenta(atoms, temperature_K=temperature_K, rng=rng)
        Stationary(atoms)

        if ensemble == "nve":
            task = ab.molecular_dynamics(atoms, VelocityVerlet, steps, timestep=dt)
        elif ensemble == "nvt":
            task = ab.molecular_dynamics(
                atoms,
                Langevin,
                steps,
                timestep=dt,
                temperature_K=temperature_K,
                friction=friction_per_fs / units.fs,
                fixcm=False,
                rng=rng,
            )
        elif ensemble == "npt":

            def npt_task(ctx, initial=atoms):
                image = initial.copy()
                image.calc = ctx.calculator(properties=("energy", "forces", "stress"))
                dyn = IsotropicMTKNPT(
                    image,
                    timestep=dt,
                    temperature_K=temperature_K,
                    pressure_au=pressure_GPa * units.GPa,
                    tdamp=100.0 * units.fs,
                    pdamp=1000.0 * units.fs,
                    logfile=None,
                )
                dyn.run(steps)
                return {
                    "atoms": image,
                    "energy": image.get_potential_energy(),
                    "forces": image.get_forces(),
                    "stress": image.get_stress(),
                    "steps": dyn.nsteps,
                }

            task = npt_task
        else:
            raise ValueError(f"Unsupported ensemble {ensemble!r}")

        scheduler.submit(task, "symmetrix", name=str(i))

    output = [None] * len(cells)
    for finished in scheduler.run():
        if not finished.ok:
            raise finished.error
        i = int(finished.name)
        row = finished.value
        output[i] = _snapshot(
            row["atoms"],
            row["energy"],
            row["forces"],
            i,
            row["steps"],
            stress=row.get("stress"),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", choices=("torchsim", "atombatch"))
    parser.add_argument("model", help="Extracted Symmetrix model JSON")
    parser.add_argument("input", help="Input structures in extended XYZ format")
    parser.add_argument("output", help="Final snapshots in extended XYZ format")
    parser.add_argument("--ensemble", choices=("nve", "nvt", "npt"), default="nvt")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--timestep-fs", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--friction-per-fs", type=float, default=0.01)
    parser.add_argument("--pressure-gpa", type=float, default=0.0)
    parser.add_argument("--max-active", type=int, default=32)
    parser.add_argument("--bridge", choices=("auto", "native", "host"), default="auto")
    parser.add_argument(
        "--execution-pipeline", choices=("staged", "whole-module"), default="staged"
    )
    parser.add_argument(
        "--potential-dtype", choices=("float32", "float64"), default="float32"
    )
    args = parser.parse_args()

    if args.driver == "torchsim" and args.ensemble == "npt":
        parser.error(
            "TorchSimModel supports fixed-cell 'nve' and 'nvt' (use atombatch for 'npt')."
        )
    if args.steps < 0:
        parser.error("--steps must be nonnegative.")
    if not np.isfinite(args.timestep_fs) or args.timestep_fs <= 0.0:
        parser.error("--timestep-fs must be finite and positive.")
    if not np.isfinite(args.temperature) or args.temperature < 0.0:
        parser.error("--temperature must be finite and nonnegative.")
    if args.ensemble == "nvt" and (
        not np.isfinite(args.friction_per_fs) or args.friction_per_fs <= 0.0
    ):
        parser.error("--friction-per-fs must be finite and positive for NVT.")
    if args.driver == "atombatch" and args.max_active <= 0:
        parser.error("--max-active must be positive.")

    if Path(args.output).resolve() in {
        Path(args.input).resolve(),
        Path(args.model).resolve(),
    }:
        parser.error("Choose a separate output file.")

    cells = read(args.input, index=":")
    if not cells:
        parser.error("Input file contains no structures.")
    calc = Symmetrix(
        args.model,
        dtype=args.potential_dtype,
        execution_pipeline=args.execution_pipeline,
        streamed_edges="direct",
        neighbor_skin=0.5,
        joined_neighbor_skin=0.5,
    )
    try:
        if args.driver == "torchsim":
            frames = run_torchsim_md(
                calc,
                cells,
                ensemble=args.ensemble,
                steps=args.steps,
                timestep_fs=args.timestep_fs,
                temperature_K=args.temperature,
                friction_per_fs=args.friction_per_fs,
                bridge=args.bridge,
            )
        else:
            frames = run_atombatch_md(
                cells,
                make_evaluator(calc),
                ensemble=args.ensemble,
                steps=args.steps,
                timestep_fs=args.timestep_fs,
                temperature_K=args.temperature,
                friction_per_fs=args.friction_per_fs,
                pressure_GPa=args.pressure_gpa,
                max_active=args.max_active,
            )
    finally:
        calc.close()

    write(args.output, frames, format="extxyz")
    print(f"Wrote {len(frames)} {args.ensemble.upper()} frames to {args.output}")


if __name__ == "__main__":
    main()
    gc.collect()
    native = load_backend()
    if native._kokkos_is_initialized():
        native._finalize_kokkos()
