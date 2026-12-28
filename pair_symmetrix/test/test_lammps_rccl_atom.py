"""Exercise CommKokkos without a model, JIT cache or pair-level halo."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    "ranks,grid,velocity", [(2, "2 1 1", "no"), (3, "3 1 1", "yes"), (4, "2 2 1", "no")]
)
def test_rccl_atom_swaps(tmp_path, ranks, grid, velocity):
    if os.getenv("SYMMETRIX_TEST_RCCL_ATOM") != "1":
        pytest.skip("Set SYMMETRIX_TEST_RCCL_ATOM=1 for a patched HIP build")
    if int(os.getenv("SYMMETRIX_LAMMPS_KOKKOS_GPUS", "0")) < ranks:
        pytest.skip(f"Requires {ranks} distinct HIP devices")
    executable = Path(os.environ["SYMMETRIX_LAMMPS_EXECUTABLE"]).resolve(strict=True)
    # Prescribed motion keeps coordinates fixed between the two transports.
    # Every fourth step rebuilds the neighbor list and migrates atoms.
    (tmp_path / "in.test").write_text(f"""units lj
atom_style atomic
atom_modify map yes
processors {grid}
lattice fcc 0.85
region box block 0 12 0 8 0 6
create_box 1 box
create_atoms 1 box
mass 1 1
displace_atoms all random 0.025 0.025 0.025 52471 units box
comm_modify vel {velocity}
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
neighbor 0.6 bin
neigh_modify every 4 delay 0 check no
timestep 0.01
fix drift all move linear -4.0 -2.0 0.0 units box
thermo 1
thermo_style custom step pe pxx pyy pzz pxy pxz pyz
thermo_modify format float %.16g
dump check all custom 1 dump.test id proc x y z fx fy fz
dump_modify check sort id format float %.17g
run 12
""")

    def run(setting):
        result = subprocess.run(
            [
                "mpirun",
                "-np",
                str(ranks),
                "--bind-to",
                "none",
                str(executable),
                "-k",
                "on",
                "g",
                str(ranks),
                "-sf",
                "kk",
                "-pk",
                "kokkos",
                "neigh",
                "half",
                "newton",
                "on",
                "gpu/aware",
                "off",
                "-in",
                "in.test",
            ],
            check=False,
            cwd=tmp_path,
            env=dict(os.environ, LAMMPS_KOKKOS_HIP_RCCL=setting),
            text=True,
            stderr=subprocess.STDOUT,
            stdout=subprocess.PIPE,
            timeout=55,
        )
        out = result.stdout
        assert result.returncode == 0, out[-3000:]
        assert ("Kokkos RCCL atom halos enabled" in out) == (setting == "1"), out[
            -3000:
        ]
        assert re.search(r"Neighbor list builds\s*=\s*3\b", out), out[-1500:]
        thermo = out.split("Pyz")[-1].split("Loop time")[0]
        values = np.loadtxt(thermo.splitlines())
        assert values.shape == (13, 8)
        lines = (tmp_path / "dump.test").read_text().splitlines()
        frames = np.asarray(
            [
                np.loadtxt(lines[i + 1 : i + 1 + 2304])
                for i, line in enumerate(lines)
                if line.startswith("ITEM: ATOMS")
            ]
        )
        assert frames.shape == (13, 2304, 8)
        assert np.any(frames[0, :, 1] != frames[-1, :, 1])
        assert np.isfinite(values).all() and np.isfinite(frames).all()
        return values, frames

    baseline, atoms = run("0")
    direct, halos = run("1")
    np.testing.assert_array_equal(halos[:, :, :5], atoms[:, :, :5])
    np.testing.assert_allclose(halos[:, :, 5:], atoms[:, :, 5:], atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(direct, baseline, atol=1e-9, rtol=1e-10)
