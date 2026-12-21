"""Relax independent periodic cells with native TorchSim FIRE."""

import argparse
import gc
from pathlib import Path

from ase.io import read, write
from symmetrix import load_backend
from symmetrix.torchsim import TorchSimModel, relax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Extracted staged MH0 model JSON")
    parser.add_argument("input", help="Input structures in extended XYZ format")
    parser.add_argument("output", help="Relaxed structures in extended XYZ format")
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--max-active", type=int, default=32)
    parser.add_argument("--max-atoms", type=int, default=None)
    parser.add_argument("--bridge", choices=("native", "host"), default="native")
    args = parser.parse_args()
    if Path(args.output).resolve() in {
        Path(args.input).resolve(),
        Path(args.model).resolve(),
    }:
        parser.error("Choose a separate output file.")

    cells = read(args.input, index=":")
    with TorchSimModel(args.model, cells, skin=0.5, bridge=args.bridge) as model:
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
