#!/usr/bin/env python3

import gc
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

from .. import symmetrix as native_symmetrix
from ..mace_jit_host_artifact import JitHostArtifactError
from ..prepare import prepare_legacy_host_artifact as prepare_jit_host_artifact


def _finalize_owned_kokkos(initialized_before):
    if initialized_before or not native_symmetrix._kokkos_is_initialized():
        return
    gc.collect()
    live_objects = native_symmetrix._kokkos_live_object_count()
    if live_objects:
        raise RuntimeError(
            f"cannot finalize CLI-owned Kokkos with {live_objects} live evaluator(s)"
        )
    native_symmetrix._finalize_kokkos()


def _lammps_token(value):
    text = str(value)
    if not text or any(character.isspace() or character in "'\"" for character in text):
        return json.dumps(text)
    return text


def _format_lammps_arguments(result):
    """The staged-MH0 pair_style fragment: R1 plus the state-free M0/R0 host plugins.

    Artifact paths and the M0 schedule come from the prepared operator-module
    records, never from a path heuristic. The pair style loads the same
    `jit_m0_device_artifact`/`jit_r0_device_artifact` keywords on a host build
    as the host plugins this fragment names. A one-interaction model has no R1
    network, so its fragment omits `jit_host_artifact` and names both operator
    keywords: the pair style admits that shape from them alone.
    """

    arguments = []
    # An operator-only result carries no R1 artifact; `Path()` stringifies to
    # "." and must not become a keyword value.
    artifact_path = getattr(result, "artifact_path", Path())
    if artifact_path is not None and Path(artifact_path) != Path():
        arguments.extend(("jit_host_artifact", _lammps_token(artifact_path)))
    operator_modules = getattr(result, "operator_modules", {})
    if not isinstance(operator_modules, dict):
        raise JitHostArtifactError(
            "the prepared result contains invalid M0/R0 module metadata"
        )
    m0_module = operator_modules.get("M0", {})
    if m0_module.get("implementation") == "host_plugin":
        schedule = m0_module.get("schedule")
        if schedule not in ("chunk32", "table"):
            raise JitHostArtifactError(
                "the prepared M0 host plugin has an invalid schedule"
            )
        arguments.extend(
            (
                "jit_m0_device_artifact",
                _lammps_token(m0_module["artifact_path"]),
                "jit_m0_device_schedule",
                schedule,
            )
        )
    r0_module = operator_modules.get("R0", {})
    if (
        r0_module.get("implementation") == "generated"
        and r0_module.get("backend") == "host"
    ):
        arguments.extend(
            ("jit_r0_device_artifact", _lammps_token(r0_module["artifact_path"]))
        )
    if not arguments:
        raise JitHostArtifactError(
            "the prepared result names neither an R1 artifact nor a state-free "
            "M0/R0 host plugin"
        )
    return " ".join(arguments)


def main(argv=None):
    parser = ArgumentParser(
        description=(
            "Prepare and validate a cached JIT host R1 artifact for ASE or "
            "pair_symmetrix."
        )
    )
    parser.add_argument("--model", "-m", required=True, help="Compact model JSON.")
    parser.add_argument(
        "--precision",
        required=True,
        action="append",
        choices=("float32", "float64"),
        help=(
            "Must match the consumer: float64 for symmetrix/mace/kk or float32 "
            "for symmetrix/mace/float32/kk. Repeat to prepare both."
        ),
    )
    parser.add_argument("--cache-root")
    parser.add_argument(
        "--host-target",
        choices=("automatic", "native", "portable"),
        help="Override SYMMETRIX_JIT_HOST_TARGET for this artifact.",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--path-only",
        action="store_true",
        help="Print only the validated artifact path.",
    )
    output_group.add_argument(
        "--lammps-arguments",
        action="store_true",
        help=(
            "Print the complete validated staged-MH0 pair_style fragment "
            "(R1 host artifact plus the state-free M0/R0 host plugins and the "
            "M0 schedule); requires exactly one precision."
        ),
    )
    args = parser.parse_args(argv)

    precisions = tuple(dict.fromkeys(args.precision))
    if args.lammps_arguments and len(precisions) != 1:
        parser.error("--lammps-arguments requires exactly one unique precision")

    initialized_before = native_symmetrix._kokkos_is_initialized()
    results = []
    error = None
    try:
        for precision in precisions:
            results.append(
                prepare_jit_host_artifact(
                    args.model,
                    precision=precision,
                    cache_root=args.cache_root,
                    host_target=args.host_target,
                    include_low_memory_operators=args.lammps_arguments,
                )
            )
    except (JitHostArtifactError, ValueError) as caught:
        error = caught
    try:
        _finalize_owned_kokkos(initialized_before)
    # Native runtime queries and finalization cross the pybind boundary.
    except Exception as cleanup_error:  # noqa: BLE001
        if error is None:
            error = JitHostArtifactError(
                f"could not finalize the CLI-owned Kokkos runtime: {cleanup_error}"
            )

    if error is not None:
        payload = {
            "status": "error",
            "available": False,
            "cache_key": getattr(error, "cache_key", None),
            "reason": str(error),
            "diagnostics": list(getattr(error, "diagnostics", ())),
        }
        print(json.dumps(payload, sort_keys=True, indent=2), file=sys.stderr)
        return 1

    assert results
    if args.path_only:
        for result in results:
            if Path(result.artifact_path) == Path():
                print(
                    json.dumps(
                        {
                            "status": "error",
                            "available": False,
                            "cache_key": None,
                            "reason": (
                                "a one-interaction model prepares no R1 "
                                "artifact path; use --lammps-arguments for its "
                                "operator-only pair-style fragment"
                            ),
                            "diagnostics": [],
                        },
                        sort_keys=True,
                        indent=2,
                    ),
                    file=sys.stderr,
                )
                return 1
            print(result.artifact_path)
    elif args.lammps_arguments:
        try:
            print(_format_lammps_arguments(results[0]))
        except (JitHostArtifactError, KeyError) as format_error:
            print(
                json.dumps(
                    {
                        "status": "error",
                        "available": False,
                        "cache_key": getattr(results[0], "cache_key", None),
                        "reason": str(format_error),
                        "diagnostics": [],
                    },
                    sort_keys=True,
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 1
    elif len(results) == 1:
        print(json.dumps(results[0].as_dict(), sort_keys=True, indent=2))
    else:
        print(
            json.dumps(
                [result.as_dict() for result in results], sort_keys=True, indent=2
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
