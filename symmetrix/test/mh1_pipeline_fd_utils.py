"""Shared target-native radial FD probe for native and independent MH1 walks."""

from __future__ import annotations

import json

import numpy as np

FD_STEPS = (2.0e-3, 4.0e-3)
FD_BAND = 5.0e-4


def energy_sum(energies):
    """The one summation convention used by every MH1 pipeline FD arm."""

    return float(np.sum(np.asarray(energies, dtype=np.float64), dtype=np.float64))


def radial_projection(directed, xyz, edge):
    """Project one directed force onto its edge unit vector in float64."""

    directed = np.asarray(directed, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    unit = xyz[edge] / np.linalg.norm(xyz[edge])
    return -float(np.dot(directed[3 * edge : 3 * edge + 3], unit))


def radial_fd_record(path, directed, xyz, edge, energy_at):
    """Return projection, D1(2e-3), D2(4e-3), Richardson, and errors."""

    d1 = (energy_at(FD_STEPS[0]) - energy_at(-FD_STEPS[0])) / (2.0 * FD_STEPS[0])
    d2 = (energy_at(FD_STEPS[1]) - energy_at(-FD_STEPS[1])) / (2.0 * FD_STEPS[1])
    richardson = (4.0 * d1 - d2) / 3.0
    projection = radial_projection(directed, xyz, edge)
    return {
        "path": str(path),
        "edge": int(edge),
        "projection": projection,
        "d1": float(d1),
        "d2": float(d2),
        "richardson": float(richardson),
        "error_d1": abs(projection - d1),
        "error_d2": abs(projection - d2),
        "error_richardson": abs(projection - richardson),
    }


def assert_radial_fd(path, directed, xyz, edge, energy_at):
    """Assert the analytic radial projection against common Richardson FD."""

    record = radial_fd_record(path, directed, xyz, edge, energy_at)
    print("MH1_RADIAL_FD " + json.dumps(record, sort_keys=True), flush=True)
    assert record["error_richardson"] <= FD_BAND, (
        f"{path} reverse is not the gradient of its forward at edge {edge}: "
        f"projection={record['projection']:.17g}, D1={record['d1']:.17g}, "
        f"D2={record['d2']:.17g}, Richardson={record['richardson']:.17g}, "
        f"errors=({record['error_d1']:.9e}, {record['error_d2']:.9e}, "
        f"{record['error_richardson']:.9e}), band={FD_BAND}"
    )
    return record
