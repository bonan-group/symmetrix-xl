"""Generate independent host-trained MH0 qualification inputs outside the wheel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def generate(output: Path) -> None:
    import numpy as np
    import torch
    from ase import Atoms
    from e3nn import o3
    from mace import modules
    from mace.calculators import MACECalculator

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "symmetrix/source"))
    from symmetrix.extract_mace_data import _extract_single_head_data

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)

    def atoms(r):
        return Atoms(
            "OHH",
            positions=[[0, 0, 0], [r, 0.2, 0.1], [-0.3, 0.93, 0.1]],
            cell=[8.5] * 3,
            pbc=True,
        )

    def write(name, value):
        raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        (output / name).write_bytes(raw)
        print(name, hashlib.sha256(raw).hexdigest())

    for arm, seed in (("A", 7), ("B", 17)):
        torch.manual_seed(seed)
        model = modules.ScaleShiftMACE(
            r_max=4.0,
            num_bessel=8,
            num_polynomial_cutoff=5,
            max_ell=3,
            interaction_cls=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticInteractionBlock"
            ],
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("128x0e+128x1o"),
            MLP_irreps=o3.Irreps("16x0e"),
            gate=torch.nn.functional.silu,
            atomic_energies=np.array([-1.2, -2.3]),
            avg_num_neighbors=10.0,
            atomic_numbers=[1, 8],
            correlation=3,
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
        )
        calc = MACECalculator(models=model, device="cpu", default_dtype="float64")
        model = calc.models[0].train().requires_grad_(True)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        data = [
            (calc._atoms_to_batch(atoms(r)), -4.9 + (r - 1.0) ** 2)
            for r in (0.84, 1.0, 1.29)
        ]
        losses = []
        for step in range(13):
            optimizer.zero_grad()
            loss = sum(
                (
                    model(x.clone().to_dict(), training=True, compute_force=False)[
                        "energy"
                    ].sum()
                    - y
                )
                ** 2
                for x, y in data
            ) / len(data)
            losses.append(loss.item())
            if step < 12:
                loss.backward()
                optimizer.step()
        if not losses[-1] < losses[0]:
            raise RuntimeError(f"MH0 fixture {arm} training failed: {losses}")
        print(arm, seed, losses)
        model.eval().requires_grad_(False)
        props = ["energy", "forces", "stress"]
        calc.calculate(atoms(1.13), properties=props)
        write(
            f"{arm}.upstream.json",
            {k: np.asarray(calc.results[k]).tolist() for k in props},
        )
        write(
            f"{arm}.json",
            _extract_single_head_data(
                model, r1_num_spline_points=1024, spline_grid_min=0.5
            ),
        )
        if arm == "A":
            write(
                "novel.json",
                _extract_single_head_data(
                    model, r1_num_spline_points=256, spline_grid_min=0.5
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args().output)
