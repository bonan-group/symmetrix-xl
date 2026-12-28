"""Relax independent structures with TorchSim FIRE and Symmetrix batching."""

import argparse
import gc
from pathlib import Path

from ase.io import read, write
from symmetrix import Symmetrix, load_backend
from symmetrix.torchsim import TorchSimModel, relax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", help="Extracted Symmetrix model JSON admitting batch evaluation"
    )
    parser.add_argument("input", help="Input structures in extended XYZ format")
    parser.add_argument("output", help="Relaxed structures in extended XYZ format")
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--max-active", type=int, default=32)
    parser.add_argument("--max-atoms", type=int, default=None)
    parser.add_argument(
        "--variable-cell",
        action="store_true",
        help="Relax fully periodic cells with TorchSim's Frechet filter and host bridge",
    )
    parser.add_argument("--bridge", choices=("auto", "native", "host"), default="auto")
    parser.add_argument(
        "--execution-pipeline", choices=("staged", "whole-module"), default="staged"
    )
    parser.add_argument(
        "--potential-dtype", choices=("float32", "float64"), default="float32"
    )
    args = parser.parse_args()
    if args.variable_cell and args.bridge == "native":
        parser.error("--variable-cell requires --bridge auto or host")
    if Path(args.output).resolve() in {
        Path(args.input).resolve(),
        Path(args.model).resolve(),
    }:
        parser.error("Choose a separate output file.")

    cells = read(args.input, index=":")
    calculator = Symmetrix(
        args.model,
        dtype=args.potential_dtype,
        execution_pipeline=args.execution_pipeline,
        streamed_edges="direct",
        neighbor_skin=0.5,
        joined_neighbor_skin=0.5,
    )
    with TorchSimModel(
        calculator, cells, bridge=args.bridge, variable_cell=args.variable_cell
    ) as model:
        print(f"TorchSim bridge {model.bridge} on {model.device}")
        relaxed = relax(
            model,
            cells,
            fmax=args.fmax,
            steps=args.steps,
            max_active=args.max_active,
            max_atoms=args.max_atoms,
        )

    write(args.output, relaxed, format="extxyz")
    converged = sum(atoms.info["converged"] for atoms in relaxed)
    print(f"{converged}/{len(relaxed)} converged")


if __name__ == "__main__":
    main()
    # Finalize the standalone process before PyTorch tears down CUDA.
    gc.collect()
    load_backend()._finalize_kokkos()
