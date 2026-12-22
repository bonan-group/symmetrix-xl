"""Relax independent fixed cells with AtomBatch or TorchSim and staged MH-0."""

import argparse
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from symmetrix import JoinedBatchEvaluator, Symmetrix
from symmetrix.batch import SOURCE_KEY, Source


def make_evaluator(calc):
    joined = JoinedBatchEvaluator(calc)

    def evaluate(frames, properties=("energy", "forces")):
        if len(frames) == 1:
            calc.calculate(frames[0], list(properties))
            return [calc.results]
        return joined.evaluate(frames, properties)

    return evaluate


def snapshot(atoms, result, index, steps, fmax):
    frame = atoms.copy()
    frame.info.pop(SOURCE_KEY, None)
    forces = np.asarray(result["forces"])
    peak = float(np.linalg.norm(forces, axis=1).max())
    if not np.isfinite(peak) or not np.isfinite(result["energy"]):
        raise ValueError(f"Nonfinite result for frame {index}")
    frame.info.update(
        input_index=index, steps=steps, max_force=peak, converged=peak < fmax
    )
    frame.calc = SinglePointCalculator(
        frame, energy=float(result["energy"]), forces=forces
    )
    return frame


def relax_atombatch(cells, evaluate, fmax, steps):
    import atombatch as ab

    scheduler = ab.Scheduler(max_active=min(32, len(cells)))
    scheduler.add_model("mh0", ab.FunctionBackend(evaluate))
    for i, atoms in enumerate(cells):
        scheduler.submit(ab.relax(atoms, fmax=fmax, steps=steps), "mh0", name=str(i))

    output = [None] * len(cells)
    for task in scheduler.run():
        if not task.ok:
            raise task.error
        i = int(task.name)
        row = task.value
        output[i] = snapshot(row["atoms"], row, i, row["steps"], fmax)
    return output


def relax_torchsim(cells, evaluate, fmax, steps):
    import torch
    from torch_sim.io import atoms_to_state
    from torch_sim.models.interface import ModelInterface
    from torch_sim.optimizers.fire import fire_init, fire_step

    class FixedCellModel(ModelInterface):
        _device = torch.device("cpu")
        _dtype = torch.float64
        _compute_forces = True
        _compute_stress = False

        @torch.no_grad()
        def forward(self, state, **kwargs):
            ids = state.system_extras["trajectory"].tolist()
            frames = [cells[i] for i in ids]
            positions = state.positions.split([len(a) for a in frames])
            for a, xyz in zip(frames, positions, strict=True):
                a.positions[:] = xyz.numpy()
            self.rows = evaluate(frames)
            return {
                "energy": torch.tensor(
                    [r["energy"] for r in self.rows], dtype=self.dtype
                ),
                "forces": torch.as_tensor(
                    np.concatenate([r["forces"] for r in self.rows]), dtype=self.dtype
                ),
            }

    for atoms in cells:
        atoms.info[SOURCE_KEY] = Source()
    model = FixedCellModel()
    initial = atoms_to_state(cells, device=model.device, dtype=model.dtype)
    initial.system_extras["trajectory"] = torch.arange(len(cells))
    state = fire_init(initial, model)
    output = [None] * len(cells)
    for step in range(steps + 1):
        ids = state.system_extras["trajectory"].tolist()
        keep = []
        for j, (i, row) in enumerate(zip(ids, model.rows, strict=True)):
            peak = np.linalg.norm(row["forces"], axis=1).max()
            if not np.isfinite(peak):
                raise ValueError(f"Nonfinite force for frame {i}")
            if peak < fmax or step == steps:
                output[i] = snapshot(cells[i], row, i, step, fmax)
            else:
                keep.append(j)
        if not keep:
            break
        if len(keep) < len(ids):
            state = state[keep]
        state = fire_step(state, model, fire_flavor="ase_fire")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", choices=["atombatch", "torchsim"])
    parser.add_argument("model")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if not np.isfinite(args.fmax) or args.fmax <= 0 or args.steps < 0:
        parser.error(
            "Use a positive finite force tolerance and a nonnegative step limit."
        )
    if Path(args.output).resolve() in {
        Path(args.input).resolve(),
        Path(args.model).resolve(),
    }:
        parser.error("Choose a separate output file.")
    cells = read(args.input, index=":")
    if not cells or any(
        not len(a) or a.constraints or not a.pbc.all() or a.cell.rank != 3
        for a in cells
    ):
        parser.error("Expected nonempty, unconstrained, fully periodic cells.")
    calc = Symmetrix(
        args.model,
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=0.5,
        joined_neighbor_skin=0.5,
    )
    relax = relax_atombatch if args.driver == "atombatch" else relax_torchsim
    output = relax(cells, make_evaluator(calc), args.fmax, args.steps)
    write(args.output, output, format="extxyz")
    count = sum(a.info["converged"] for a in output)
    print(f"{count}/{len(output)} converged")


if __name__ == "__main__":
    main()
