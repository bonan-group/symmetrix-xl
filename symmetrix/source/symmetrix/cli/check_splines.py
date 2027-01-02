"""Command-line access to the compact radial spline diagnostic."""

import json
import math
import sys
from contextlib import redirect_stdout


def add_parser(commands):
    parser = commands.add_parser(
        "check-splines",
        help="Check compact MH0 spline deviations on ASE structures and trajectories.",
    )
    parser.add_argument("model", help="Trusted MACE checkpoint or compact MH0 JSON.")
    parser.add_argument(
        "structures", nargs="+", help="ASE-readable files. All frames are checked."
    )
    parser.add_argument(
        "--num-spline-points", type=int, help="Override both grids for this check."
    )
    parser.add_argument(
        "--r1-spline-points", type=int, help="Override the second interaction grid."
    )
    parser.add_argument(
        "--max-derivative-error",
        type=float,
        help="Exit 1 if any actual or probed radial derivative error exceeds this limit.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit the full report as JSON."
    )


def run(args, parser):
    from ..spline_check import check_splines

    limit = args.max_derivative_error
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("--max-derivative-error must be finite and non-negative")
    for count in (args.num_spline_points, args.r1_spline_points):
        if count is not None and count < 4:
            parser.error("Spline point counts must be at least four.")
    try:
        # Some optional checkpoint dependencies print import notices on stdout.
        with redirect_stdout(sys.stderr):
            report = check_splines(
                args.model,
                args.structures,
                num_spline_points=args.num_spline_points,
                r1_spline_points=args.r1_spline_points,
            )
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        AttributeError,
    ) as error:
        print(f"symmetrix check-splines: {error}", file=sys.stderr)
        return 1

    worst = max(
        (
            result[where]["max_derivative_error"]
            for pair in report["pairs"]
            for result in pair["networks"].values()
            for where in ("actual", "probes")
        ),
        default=0.0,
    )
    report["max_derivative_error"] = worst
    report["derivative_error_limit"] = limit
    report["exceeds_limit"] = limit is not None and worst > limit
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(
            f"{report['frames']} frames, {report['directed_edges']} directed edges, "
            f"{len(report['pairs'])} species pairs within {report['cutoff']:g} Å"
        )
        print(
            "Pair   Network   Points   Max |Δvalue|   Max |Δderivative|   Probe |Δderivative|   Worst actual contact"
        )
        for pair in report["pairs"]:
            species = "-".join(pair["species"])
            for name, result in pair["networks"].items():
                actual, probes = result["actual"], result["probes"]
                a, b = actual["atoms"]
                print(
                    f"{species:6} {name:7} {result['points']:7}  "
                    f"{actual['max_value_error']:13.5g}  {actual['max_derivative_error']:16.5g}  "
                    f"{probes['max_derivative_error']:18.5g}  "
                    f"{actual['distance']:.7g} Å  {actual['file']} frame {actual['frame']} atoms {a},{b}"
                )
        if report["exceeds_limit"]:
            print(f"Maximum radial derivative error {worst:.6g} exceeds {limit:g}.")
    return int(report["exceeds_limit"])
