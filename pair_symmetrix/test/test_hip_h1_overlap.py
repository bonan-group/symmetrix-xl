"""Opt-in live RCCL overlap test with an already prepared SrTiO3 model."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    "ranks,grid,mode,split",
    [
        (2, "2 1 1", "forward", True),
        (4, "2 2 1", "both", True),
        (4, "4 1 1", "both", False),
    ],
)
def test_hip_h1_overlap_after_migration(tmp_path, ranks, grid, mode, split):
    if not os.getenv("SYMMETRIX_TEST_H1_MODEL"):
        pytest.skip("Requires a prepared OMAT-0 Medium HIP model and periodic STO data")
    if int(os.getenv("SYMMETRIX_LAMMPS_KOKKOS_GPUS", "0")) < ranks:
        pytest.skip(f"Requires {ranks} distinct HIP devices")
    exe = Path(os.environ["SYMMETRIX_LAMMPS_EXECUTABLE"]).resolve(strict=True)
    model = Path(os.environ["SYMMETRIX_TEST_H1_MODEL"]).resolve(strict=True)
    data = Path(os.environ["SYMMETRIX_TEST_H1_DATA"]).resolve(strict=True)
    jit = os.environ["SYMMETRIX_TEST_H1_JIT"]
    # 10 x 10 x 8 unit cells. A four-way split in x leaves no interior
    # rows, while two-way splits give both local and remote dependencies.
    (tmp_path / "in.overlap").write_text(f"""units metal
atom_style atomic
atom_modify map yes
processors {grid}
read_data {data}
newton on
neighbor 0.5 bin
neigh_modify every 4 delay 0 check no
pair_style symmetrix/mace/float32/kk mpi_message_passing streamed_edges direct profile capacity execution_stage_pipeline staged stage_compile_on_miss no {jit}
pair_coeff * * {model} Sr Ti O
timestep 0.001
fix drift all move linear -40.0 -25.0 0.0 units box
thermo 1
thermo_style custom step pe pxx pyy pzz pxy pxz pyz
thermo_modify format float %.16g
dump check all custom 1 dump.test id proc x y z fx fy fz
dump_modify check sort id format float %.17g
run 12
""")

    def run(setting):
        command = [
            "mpirun",
            "-np",
            str(ranks),
            "--bind-to",
            "none",
            str(exe),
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
            "in.overlap",
        ]
        result = subprocess.run(
            command,
            cwd=tmp_path,
            timeout=55,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ,
                SYMMETRIX_MPI_TRANSPORT="rccl",
                SYMMETRIX_FOUNDATION_DIRECT_HALO="1",
                SYMMETRIX_HIP_H1_OVERLAP=setting,
            ),
        )
        log = result.stdout
        assert result.returncode == 0, log[-3000:]
        assert "Foundation H1 halo transport nccl" in log
        assert re.search(r"Neighbor list builds\s*=\s*3\b", log)
        if setting != "0":
            assert f"Foundation HIP H1 overlap {mode}" in log
            partitions = re.findall(
                r"Foundation R1 interior (\d+) boundary (\d+) split (\d)", log
            )
            assert len(partitions) >= 4, log[-3000:]
            for local, remote, active in partitions:
                assert int(remote) > 0
                assert (int(local) > 0) == split == bool(int(active))
        values = np.loadtxt(
            [
                line
                for line in log.splitlines()
                if re.match(r"^\s*\d+\s+-\d", line) and len(line.split()) == 8
            ]
        )
        assert values.shape == (13, 8)
        lines = (tmp_path / "dump.test").read_text().splitlines()
        frames = np.array(
            [
                np.loadtxt(lines[i + 1 : i + 4001])
                for i, line in enumerate(lines)
                if line.startswith("ITEM: ATOMS")
            ]
        )
        assert frames.shape == (13, 4000, 8)
        assert np.any(frames[0, :, 1] != frames[-1, :, 1])
        assert np.isfinite(values).all() and np.isfinite(frames).all()
        return frames, values

    reference, thermal = run("0")
    candidate, actual = run(mode)
    np.testing.assert_array_equal(candidate[:, :, :5], reference[:, :, :5])
    np.testing.assert_allclose(
        candidate[:, :, 5:], reference[:, :, 5:], atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(actual[:, 1], thermal[:, 1], atol=1e-2, rtol=0)
    np.testing.assert_allclose(actual[:, 2:], thermal[:, 2:], atol=1, rtol=0)
