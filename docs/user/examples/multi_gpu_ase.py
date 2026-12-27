"""Run one ASE trajectory across multiple HIP devices on one host."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", help="Staged, field-free, two-interaction FP32 MACE JSON"
    )
    parser.add_argument("structure", help="Initial structure readable by ASE")
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--decomposition", choices=("cpu", "device"), default="cpu")
    parser.add_argument("--no-overlap", action="store_true")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--trajectory", default="multi_gpu.traj")
    args = parser.parse_args()

    from ase import units
    from ase.io import read
    from ase.md.verlet import VelocityVerlet

    from symmetrix import DistributedSymmetrix

    atoms = read(args.structure)
    with DistributedSymmetrix(
        args.model,
        devices=args.devices,
        decomposition=args.decomposition,
        overlap=not args.no_overlap,
    ) as calc:
        atoms.calc = calc
        print(f"Initial potential energy (eV) = {atoms.get_potential_energy():.8f}")
        print(f"Neighbor backend = {calc.neighbor_graph_backend}")
        print(f"Edges per domain = {calc.domain_edges}")
        with VelocityVerlet(
            atoms, timestep=1.0 * units.fs, trajectory=args.trajectory, logfile="-"
        ) as dynamics:
            dynamics.run(args.steps)
        print(f"Graph builds = {calc.rebuilds}")


if __name__ == "__main__":
    main()
