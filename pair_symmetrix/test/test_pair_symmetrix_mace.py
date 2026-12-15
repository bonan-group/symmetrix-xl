import json
import re

import pytest

try:
    from lammps import lammps
except ImportError as exc:
    pytest.skip(
        f"LAMMPS Python module is not available: {exc}", allow_module_level=True
    )


def test_mpi_message_passing_accepts_only_the_qualified_hybrid_overlay():
    cmdargs = ["-screen", "none", "-k", "on", "t", "1", "-sf", "kk"]
    lmp = lammps(cmdargs=cmdargs)
    try:
        with pytest.raises(
            Exception,
            match="mpi_message_passing is supported under hybrid/overlay/kk only",
        ):
            lmp.command(
                "pair_style hybrid symmetrix/mace/kk mpi_message_passing zero 6.0"
            )
        lmp.command(
            "pair_style hybrid/overlay/kk "
            "symmetrix/mace/kk mpi_message_passing zero 6.0"
        )
        lmp.command("pair_style symmetrix/mace/kk mpi_message_passing")
    finally:
        lmp.close()


MESSAGE = (
    "the standard-MACE pair-spline radial representation (export format v1) is "
    "no longer supported; re-export the checkpoint with symmetrix_extract_mace"
)


def test_pair_coeff_rejects_format_one_pair_spline_model(tmp_path):
    payload = {
        "symmetrix_format_version": 1,
        "radial_representation": "pair-splines",
        "atomic_numbers": [1, 8],
    }
    path = tmp_path / "format-one.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    lmp = lammps(cmdargs=["-screen", "none", "-k", "on", "t", "1", "-sf", "kk"])
    try:
        lmp.commands_string(
            "units metal\nregion box block 0 1 0 1 0 1\ncreate_box 2 box"
        )
        lmp.command("pair_style symmetrix/mace/kk")
        with pytest.raises(Exception, match=re.escape(MESSAGE)):
            lmp.command(f"pair_coeff * * {path} H O")
    finally:
        lmp.close()
