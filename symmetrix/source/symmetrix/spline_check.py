"""Check compact MH0 radial splines on the contacts in an ASE structure set."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from ase.data import chemical_symbols
from ase.io import iread
from ase.neighborlist import neighbor_list
from scipy.interpolate import CubicHermiteSpline
from scipy.special import expit

from .jit_codegen_common import spline_derivative_row
from .mp0 import warn_if_mp0


def _load_radial(path, points, r1_points):
    path = Path(path).expanduser()
    with path.open("rb") as stream:
        is_json = path.suffix.lower() == ".json" or stream.read(64).lstrip().startswith(
            b"{"
        )
    if is_json:
        with path.open(encoding="utf-8") as stream:
            model = json.load(stream)
        radial = model.get("compact_radial")
        if not radial:
            raise ValueError("Expected a compact MH0 model with compact_radial data.")
        numbers = model["atomic_numbers"]
    else:
        import torch

        from .extract_mace_data import (
            COMPACT_GRID_DEFAULT_MIN,
            _load_mace_checkpoint,
            _serialize_compact_radial,
        )

        model = _load_mace_checkpoint(path, torch.device("cpu")).double().eval()
        if len(model.interactions) not in (1, 2):
            raise ValueError("Expected a one- or two-interaction compact MH0 model.")
        numbers = sorted(model.atomic_numbers.tolist())
        radial = _serialize_compact_radial(
            model, numbers, 256, None, COMPACT_GRID_DEFAULT_MIN
        )
    warn_if_mp0(radial)
    if points is not None:
        radial["num_spline_points"] = points
        radial.pop("num_spline_points_by_interaction", None)
    if r1_points is not None:
        if "R1" not in radial["networks"]:
            raise ValueError("An R1 grid requires a two-interaction model.")
        radial.setdefault("num_spline_points_by_interaction", {})["1"] = r1_points
    if (
        any(name not in ("R0", "R1", "A0", "A1") for name in radial["networks"])
        or "R0" not in radial["networks"]
    ):
        raise ValueError("Expected compact MH0 interaction networks.")
    return radial, numbers


def _features(radial, pair, radii):
    """Bessel features and their exact derivatives with respect to distance."""
    transform = radial["distance_transform"]
    x = radii
    dx = np.ones_like(radii)
    if transform["type"] == "agnesi":
        sizes = transform["covalent_radii"]
        scaled = radii / (0.5 * (sizes[pair[0]] + sizes[pair[1]]))
        q, p = transform["q"], transform["p"]
        power = scaled ** (q - p)
        term = transform["a"] * scaled**q / (1 + power)
        x = 1 / (1 + term)
        dx = -(x**2) * term * (q + p * power) / ((1 + power) * radii)
    elif transform["type"] != "none":
        raise ValueError("Only untransformed and Agnesi distances are supported.")

    cutoff = radial["cutoff"]
    p = cutoff["p"]
    u = radii / cutoff["r_max"]
    envelope = 1 - u**p * (
        (p + 1) * (p + 2) / 2 - p * (p + 2) * u + p * (p + 1) / 2 * u**2
    )
    slope = -p * (p + 1) * (p + 2) / 2 * u ** (p - 1) * (1 - u) ** 2 / cutoff["r_max"]
    envelope[u >= 1] = 0
    slope[u >= 1] = 0
    basis = radial["basis"]
    if basis["type"] != "bessel" or cutoff["type"] != "polynomial":
        raise ValueError("Expected a Bessel basis and polynomial cutoff.")
    weights = np.asarray(basis["weights"])
    phase = x[:, None] * weights
    sinc = np.sinc(phase / np.pi)
    # The series avoids cancellation at the first knot, normally 1e-12 Å.
    dsinc = -phase / 3
    np.divide(np.cos(phase) - sinc, phase, out=dsinc, where=abs(phase) >= 1e-4)
    value = basis["prefactor"] * weights * sinc
    gradient = basis["prefactor"] * weights**2 * dsinc * dx[:, None]
    return value * envelope[:, None], gradient * envelope[:, None] + value * slope[
        :, None
    ]


def _network(network, features):
    if network["activation"] != "silu" or network.get("postprocess") not in (
        None,
        "tanh-square",
    ):
        raise ValueError("Unsupported compact radial activation or postprocessing.")
    value, gradient = features
    shape = network["shape"]
    for layer, weights in enumerate(network["weights"]):
        matrix = np.asarray(weights).reshape(shape[layer + 1], shape[layer])
        value = value @ matrix.T
        gradient = gradient @ matrix.T
        if layer < len(shape) - 2:
            sigmoid = expit(value)
            scale = network["activation_scale"]
            gradient *= scale * sigmoid * (1 + value * (1 - sigmoid))
            value = scale * value * sigmoid
    if network.get("postprocess") == "tanh-square":
        density = np.tanh(value**2)
        gradient *= 2 * value * (1 - density**2)
        value = density
    return value, gradient


def _contacts(paths, numbers, cutoff, minimum):
    indices = {number: i for i, number in enumerate(numbers)}
    contacts = defaultdict(dict)
    frames = 0
    edges = 0
    for path in paths:
        for frame, atoms in enumerate(iread(path, index=":")):
            frames += 1
            missing = set(atoms.numbers) - indices.keys()
            if missing:
                raise ValueError(
                    f"{path} frame {frame} contains unsupported atomic numbers {sorted(missing)}."
                )
            i, j, distances = neighbor_list("ijd", atoms, cutoff)
            edges += len(distances)
            for a, b, distance in zip(i, j, distances):
                if distance < minimum:
                    raise ValueError(
                        f"{path} frame {frame} atoms {a}, {b} are below the spline grid minimum."
                    )
                pair = tuple(
                    sorted((indices[atoms.numbers[a]], indices[atoms.numbers[b]]))
                )
                contacts[pair].setdefault(
                    float(distance), (str(path), frame, int(a), int(b))
                )
    if not frames:
        raise ValueError("No structure frames were read.")
    return contacts, frames, edges


def _deviation(spline, radial, network, pair, distances, intervals):
    value, gradient = _network(network, _features(radial, pair, distances))
    errors = abs(spline(distances) - value)
    derivative_errors = abs(spline(distances, 1) - gradient)
    per_distance = derivative_errors.max(axis=1)
    peak = abs(gradient).max(axis=1)
    worst = int(per_distance.argmax())
    return {
        "max_value_error": float(errors.max()),
        "max_derivative_error": float(per_distance[worst]),
        "peak_relative_derivative_error": float(per_distance[worst] / peak.max())
        if peak.max()
        else None,
        "distance": float(distances[worst]),
        "channel": int(derivative_errors[worst].argmax()),
        "interval": int(intervals[worst]),
    }


def check_splines(model, structures, *, num_spline_points=None, r1_spline_points=None):
    """Return per-pair deviations at actual distances and within occupied intervals."""
    radial, numbers = _load_radial(model, num_spline_points, r1_spline_points)
    cutoff = radial["cutoff"]["r_max"]
    minimum = radial["spline_grid_min"]
    if not 0 < minimum < cutoff:
        raise ValueError(
            "The spline grid minimum must be positive and below the cutoff."
        )
    contacts, frames, edges = _contacts(structures, numbers, cutoff, minimum)
    report = {
        "model": str(model),
        "frames": frames,
        "directed_edges": edges,
        "cutoff": cutoff,
        "spline_grid_min": minimum,
        "pairs": [],
    }
    overrides = radial.get("num_spline_points_by_interaction", {})
    grids = {}
    for name in radial["networks"]:
        points = overrides.get(name[-1], radial["num_spline_points"])
        if not isinstance(points, int) or points < 4:
            raise ValueError("At least four spline points are required.")
        grids[name] = np.linspace(minimum, cutoff, points)
    for pair, locations in sorted(contacts.items()):
        distances = np.fromiter(locations, dtype=float)
        entry = {
            "species": [chemical_symbols[numbers[i]] for i in pair],
            "unique_distances": len(distances),
            "networks": {},
        }
        report["pairs"].append(entry)
        for name, network in radial["networks"].items():
            grid = grids[name]
            points = len(grid)
            h = grid[1] - grid[0]
            intervals = np.minimum(
                np.searchsorted(grid, distances, side="right") - 1, points - 2
            )
            occupied = np.unique(intervals)
            probes = (grid[occupied, None] + h * np.array([0.25, 0.5, 0.75])).ravel()
            values, _ = _network(network, _features(radial, pair, grid))
            slopes = np.asarray([spline_derivative_row(row, h) for row in values.T]).T
            spline = CubicHermiteSpline(grid, values, slopes)
            actual = _deviation(spline, radial, network, pair, distances, intervals)
            path, frame, a, b = locations[actual["distance"]]
            actual.update(file=path, frame=frame, atoms=[a, b])
            sampled = _deviation(
                spline, radial, network, pair, probes, np.repeat(occupied, 3)
            )
            entry["networks"][name] = {
                "points": points,
                "occupied_intervals": len(occupied),
                "actual": actual,
                "probes": sampled,
            }
    return report
