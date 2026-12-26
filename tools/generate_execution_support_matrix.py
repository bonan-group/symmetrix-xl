"""Generate the execution support matrix from the declared family registry.

The public execution requests, the accepted spellings, the model boundary, the
declared evaluator capabilities, and the execution spaces are read from the
family declarations the frontend dispatches on, so a family that gains a mode
or a capability cannot leave the matrix behind.  Only the documentation facts
that no code declares -- which artifact a request needs, what LAMMPS admits,
and how far a capability is qualified -- live here, and the registry
cross-checks them:

* every canonical mode a family declares has exactly one request row,
* every request row names a declared mode and a declared family,
* every capability row names a key the native query publishes, and the union
  of the rows covers that whole key set,
* a request whose family declares a prepared surface must name the artifact it
  needs, and a rejected request must give its reason.

The generated block is delimited by :data:`BEGIN_MARKER` and :data:`END_MARKER`
in :data:`DOCUMENT`; ``--check`` verifies the document is current and writes
nothing, which is what the drift test runs.

Usage::

    python tools/generate_execution_support_matrix.py [--check]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = REPOSITORY_ROOT / "docs" / "reference" / "execution_support_matrix.md"

BEGIN_MARKER = "<!-- BEGIN GENERATED EXECUTION SUPPORT MATRIX -->"
END_MARKER = "<!-- END GENERATED EXECUTION SUPPORT MATRIX -->"

#: The execution spaces the shipped Kokkos backends provide.  This is a build
#: fact rather than a family fact, so it is stated once for every family.
KOKKOS_BACKENDS = "Serial, OpenMP, CUDA, HIP"
FAMILY_KOKKOS_BACKENDS = {}


@dataclass(frozen=True)
class RequestRow:
    """One public execution request of one family."""

    mode: str
    label: str
    admitted: bool
    artifact: str
    lammps: str
    reason: str = ""


@dataclass(frozen=True)
class CapabilityRow:
    """One declared evaluator capability of one family."""

    key: str
    status: str
    scope: str
    limits: str


@dataclass(frozen=True)
class PreparationRoute:
    """One documented artifact-preparation lifecycle.

    ``pipeline`` is a selection-policy pipeline token, so the route table
    cannot omit a pipeline the policy can select.
    """

    pipeline: str
    label: str
    entry_point: str
    lifecycle: str
    compilation: str
    writes: str


@dataclass(frozen=True)
class StageRecordRow:
    """One stage record kind and the admission rule that gates it."""

    element: str
    contents: str
    admission: str


@dataclass(frozen=True)
class LammpsStagedCell:
    """One family's LAMMPS staged execution space."""

    family: str
    model_types: tuple[str, ...]
    pipeline: str
    host: str
    sm120: str
    hip: str
    other_cuda: str
    default: str


@dataclass(frozen=True)
class RemovedInterfaceRow:
    """One stage interface this design removed, with its replacement."""

    interface: str
    replacement: str


@dataclass(frozen=True)
class ExplicitStageCell:
    """One model type's explicit stage-bundle admission across backends.

    Mirrors ``EXPLICIT_STAGE_RECIPES`` in the selection policy: the cells name
    the recipe an explicit ``stages=True`` preparation compiles, and a backend
    without an admitting cell refuses the request by name with no fallback.
    """

    model_type: str
    recipe: str
    host: str
    sm120: str
    hip: str
    other_cuda: str
    notes: str


@dataclass(frozen=True)
class BatchFamilyRow:
    """One family's public multi-structure batch-evaluation admission.

    Admission is capability-based at runtime, so ``qualified_backend`` records
    the qualification evidence, not the admission rule; the table must not
    claim a device qualification that has not been recorded.
    """

    family: str
    dtypes: str
    qualified_backend: str
    parity: str


#: Every artifact-preparation lifecycle the selection policy can select. The
#: set of ``pipeline`` values is validated against the policy's recipes.
PREPARATION_ROUTES: tuple[PreparationRoute, ...] = (
    PreparationRoute(
        pipeline="bundle",
        label="Runtime JIT (primary)",
        entry_point=(
            "`Symmetrix(..., execution_pipeline='staged')`, "
            "`prepare_model(..., stages=True)`, and the "
            "MH1 `resolve_mh1_stage_set_bundle` flow"
        ),
        lifecycle=(
            "Cold preparation renders the model's stage sources once, probes "
            "each stage key independently, and compiles only the missing "
            "stages. Warm preparation reuses validated entries; no stage is "
            "reparsed or rerendered per lookup arm."
        ),
        compilation=(
            "At most four workers compile distinct missing stages "
            "concurrently by default. A positive override bounds the pool, "
            "and `stage_jobs=1` compiles sequentially. Cache and package hits "
            "do not consume a worker; worker count is scheduling policy and "
            "never enters identity."
        ),
        writes=(
            "Compilation publishes only to the user stage cache; installed "
            "package roots are read-only."
        ),
    ),
    PreparationRoute(
        pipeline="bundle",
        label="Standalone native prebuild",
        entry_point=(
            "`python tools/symmetrix_build.py stage-package --model ... "
            "--pipeline mh0|mh1 "
            "--target host|sm_120|gfx<arch> --output-root ...`, which runs the "
            "native `symmetrix-stage-bundle-prepare` executable"
        ),
        lifecycle=(
            "Runs only after a native build produced the prepare executable "
            "and invokes the same native registry, resolver, source hashing, "
            "scheduler, and loader as runtime. Identical stage keys hit "
            "existing artifacts and compile nothing. It has no "
            "configure-time or build-time dependency."
        ),
        compilation=(
            "The same four-worker default and explicit `--stage-jobs` "
            "override as runtime preparation."
        ),
        writes=(
            "Writes hash-addressed per-stage entries under `--output-root`; "
            "`--wheel/--output-wheel` injects a validated source-free root "
            "into a new wheel and never edits a wheel in place."
        ),
    ),
    PreparationRoute(
        pipeline="whole-module",
        label="Whole-module plugin (retained default)",
        entry_point="Default `direct` execution for `MACE_Nonlinear`; no stage set is loaded.",
        lifecycle=(
            "Loads one whole-module host or device plugin. The staged and "
            "whole-module owners never fall back to each other."
        ),
        compilation=(
            "The whole-module plugin uses its own JIT path; the stage "
            "scheduler is not used."
        ),
        writes="User cache only.",
    ),
    PreparationRoute(
        pipeline="whole-module",
        label="Direct R1 whole-module (retained default)",
        entry_point="Default `direct` execution for `MACE`/`MACEField`.",
        lifecycle=(
            "Resolves the matching R1 specialization. Admitted single-layer "
            "models use prepared M0/R0 execution without an R1 stage."
        ),
        compilation=("Generated-operator resolution, not the per-stage scheduler."),
        writes="User cache only.",
    ),
)

#: The per-stage records and what each one admits. Local entries retain
#: generated source and recompute the identity; installed entries carry only
#: the artifact and manifest and trust the release's recorded source hash.
STAGE_RECORDS: tuple[StageRecordRow, ...] = (
    StageRecordRow(
        element="Stage key",
        contents=(
            "SHA-256 of the semantic generated source: the exact source "
            "bytes with exactly one delimited query-only metadata block "
            "removed."
        ),
        admission=(
            "Recomputed from stored source on every user-cache hit. No bundle "
            "key, request key, model-file key, or path participates; a "
            "metadata-only difference never recompiles."
        ),
    ),
    StageRecordRow(
        element="User cache entry",
        contents="Generated source, compiled artifact, and a per-stage manifest.",
        admission=(
            "Re-hashes the stored source, checks the stage-key directory "
            "name, artifact size, and SHA-256, then admits the entry."
        ),
    ),
    StageRecordRow(
        element="Installed package entry",
        contents=(
            "Installed package entries contain only the artifact and its "
            "per-stage manifest; there is no generated-source payload."
        ),
        admission=(
            "Admitted from the hash-addressed location, manifest, artifact "
            "digest and size, and generic module structure. The recorded "
            "source hash is trusted release provenance and cannot be "
            "recomputed locally."
        ),
    ),
    StageRecordRow(
        element="Write boundary",
        contents=(
            "Installed package roots are read-only and are never a write target."
        ),
        admission=(
            "Compilation writes only to the user stage cache. A cache root "
            "equal to or inside a package root is refused before any probe "
            "or compiler runs."
        ),
    ),
)

#: LAMMPS staged execution spaces. ``host``, ``sm120``, and the qualified HIP
#: ``gfx1151`` target are implemented and qualified; every other device cell
#: derives its stage target from the loaded device with no fallback.
#: ``MACE_Polar`` models mount the MH-1 stage set through
#: ``symmetrix/mace/polar[/float32]/kk``; ``MACELES`` has no LAMMPS pair-style
#: route despite its native MH0 bundle recipe.
LAMMPS_STAGED_CELLS: tuple[LammpsStagedCell, ...] = (
    LammpsStagedCell(
        family="MACE",
        model_types=("MACE",),
        pipeline="mh0",
        host=(
            "supported, including `tile_mode tile-v4` (single-rank and "
            "multi-rank `mpi_message_passing` with $T$-hop ghosts)"
        ),
        sm120=(
            "supported, including `tile_mode tile-v4` (single-rank and "
            "multi-rank `mpi_message_passing` with $T$-hop ghosts) and the "
            "staged tiled plan (`use_tiled_execution yes`) on one rank and on "
            "two ranks on one GPU under `mpi_message_passing`"
        ),
        hip="supported: the stage target derives from the loaded device (gfx1151 qualified)",
        other_cuda="supported: the stage target derives from the loaded device",
        default="Native monolith direct (R1); staged is an explicit opt-in",
    ),
    LammpsStagedCell(
        family="MACE",
        model_types=("MACEField",),
        pipeline="mh0",
        host=(
            "supported for compatible models on one untiled rank, and on "
            "single-rank or multi-rank `mpi_message_passing` under "
            "`tile_mode tile-v4`"
        ),
        sm120=(
            "supported for compatible models on one untiled rank, and on "
            "single-rank or multi-rank `mpi_message_passing` under "
            "`tile_mode tile-v4`"
        ),
        hip=(
            "supported: the stage target derives from the loaded device. "
            "Requires a compatible model on one untiled rank (or `tile_mode tile-v4`)."
        ),
        other_cuda=(
            "supported: the stage target derives from the loaded device. "
            "Requires a compatible model on one untiled rank (or `tile_mode tile-v4`)."
        ),
        default="Native monolith direct (R1); staged is an explicit opt-in",
    ),
    LammpsStagedCell(
        family="MACE",
        model_types=("MACELES",),
        pipeline="none",
        host="unsupported: no MACELES LAMMPS pair style",
        sm120="unsupported: no MACELES LAMMPS pair style",
        hip="unsupported: no MACELES LAMMPS pair style",
        other_cuda="unsupported: no MACELES LAMMPS pair style",
        default="Not supported in LAMMPS; native generated R1 remains the default",
    ),
    LammpsStagedCell(
        family="MACE_Nonlinear",
        model_types=("MACE_Nonlinear",),
        pipeline="mh1",
        host=(
            "supported with explicit MPI halo exchange and under "
            "`tile_mode tile-v4` (single-rank and multi-rank MPI)"
        ),
        sm120=(
            "supported, including `tile_mode tile-v4` (single-rank and "
            "multi-rank MPI)"
        ),
        hip=(
            "supported: the stage target derives from the loaded device. "
            "Qualification covers one rank on `gfx1151` with legacy L0."
        ),
        other_cuda="supported: the stage target derives from the loaded device",
        default="Whole-module plugin on host and CUDA. HIP uses the explicit staged route.",
    ),
    LammpsStagedCell(
        family="MACE_Polar",
        model_types=("MACE_Polar",),
        pipeline="mh1",
        host=(
            "supported, including `tile_mode tile-v4` (single-rank and "
            "multi-rank MPI with distributed PME)"
        ),
        sm120=(
            "supported, including `tile_mode tile-v4` (single-rank and "
            "multi-rank MPI with distributed PME)"
        ),
        hip="supported: the stage target derives from the loaded device (gfx1151 qualified)",
        other_cuda="supported: the stage target derives from the loaded device",
        default=(
            "Native whole-model pair style by default. Explicit staged FP32 and "
            "FP64 backbones for one to three interactions. Domain decomposition "
            "requires explicit PME and `mpi_message_passing`."
        ),
    ),
)

#: Explicit stage-bundle admission by model type, mirroring the policy's
#: ``EXPLICIT_STAGE_RECIPES`` table. A backend column states ``supported``
#: exactly when the policy admits that ``(model_type, backend)`` cell; every
#: non-admitting backend is an explicit by-name refusal with no fallback.
#: ``MACEField`` and ``MACELES`` are FP32-only: the staged contract refuses an
#: FP64 request before any compile. The standard ``MACE`` cell serves FP64 on
#: the host and CUDA ``sm_120`` targets, as an availability route, and
#: refuses an FP64 request on the HIP device targets by name.
EXPLICIT_STAGE_CELLS: tuple[ExplicitStageCell, ...] = (
    ExplicitStageCell(
        model_type="MACE",
        recipe="mh0-foundation-bundle",
        host="supported",
        sm120="supported",
        hip="supported: the stage target derives from the loaded device (gfx1151 qualified)",
        other_cuda="supported: the stage target derives from the loaded device",
        notes=(
            "Retained default is the generated R1 direct route; "
            "`stages=True` is explicit opt-in; shapes derive from the model "
            "(channels 32..256 in steps of 32, edge l_max 0..3, hidden "
            "L_max 0..2, with scalar edges requiring scalar hidden features). "
            "HIP `gfx1151` FP32 coverage includes OFF23-small (C96, L_max=0) "
            "and OFF23-medium (C128, L_max=1). "
            "First-interaction residuals use the split `pre_linear_up` basis "
            "for two interactions and a fused addition for one interaction. "
            "Residual models require an untiled walk. "
            "The qualified width grid is R0 hidden 32, 64, 128, "
            "or 256 by readout hidden 8, 16, 32, 64, or 128 on host and CUDA "
            "`sm_120`; other admitted widths up to 256 are a feasibility "
            "bound, not a qualification claim. FP64 (`dtype='float64'`) is "
            "served on the host and CUDA `sm_120` targets as an availability "
            "route — staged matches whole-module `MACEKokkos<double>` "
            "within `rtol` 1e-9 / `atol` 1e-10 on the default shape and the "
            "default-profile width grid, with no performance claim — while "
            "an FP64 request on the HIP device targets refuses by name; on CUDA `sm_80`, the opt-in "
            "`SYMMETRIX_STAGED_FUSED_FP16_GEMM=1` serves the staged MH-0 "
            "float whole-product GEMMs through the fused 3xFP16 kernel (see "
            "the opt-in section below)"
        ),
    ),
    ExplicitStageCell(
        model_type="MACEField",
        recipe="macefield-foundation-bundle",
        host="supported",
        sm120="supported",
        hip="supported: the stage target derives from the loaded device (gfx1151 qualified)",
        other_cuda="supported: the stage target derives from the loaded device",
        notes=(
            "Two-layer field models only; single-layer field coupling has no "
            "staged route and refuses by name. FP32-only: an FP64 request "
            "refuses by name before any compile. Alchemical message mixing "
            "(`alchemical=`) is admitted on staged two-layer `MACEField` "
            "(v4 `pre_linear_up` H1 basis, host and CUDA `sm_120`, FP32): "
            "each virtual copy receives the same external electric field, "
            "node-weighted readout seeds flow through `field_reverse`, "
            "virtual reference energies (`E0s`), energies, forces, stress, "
            "and total polarization reduce onto physical atoms, and all six "
            "perturbed-field evaluations carry the expanded alchemical "
            "topology and weights with physical-atom `becs` reduction "
            "(whole-module `MACEField` alchemical and unweighted field "
            "wrappers remain refused by name). `polarizability` and `becs` are "
            "served by central field differences of the staged `polarization` "
            "and forces at six perturbed electric fields with one step (six "
            "further staged evaluations, shared when both are requested) and "
            "meet the oracle tolerances; the native response entries keep "
            "their refusals. Qualified on host, CUDA `sm_120` and HIP `gfx1151`. "
            "Device tests verify the selected stage target for each field "
            "difference. Retained default is the generated "
            "R1 direct route; `stages=True` is explicit opt-in"
        ),
    ),
    ExplicitStageCell(
        model_type="MACELES",
        recipe="mh0-les-foundation-bundle",
        host="supported",
        sm120="supported",
        hip="supported: the stage target derives from the loaded device (gfx1151 qualified)",
        other_cuda="supported: the stage target derives from the loaded device",
        notes=(
            "FP32-only: an FP64 request refuses by name before any compile. "
            "Residual-first models use the `pre_linear_up` basis. "
            "Retained default is the generated R1 route; the pipeline-session "
            "route refuses MACELES by name, so parity evidence comes from the "
            "calculator route"
        ),
    ),
    ExplicitStageCell(
        model_type="MACE_Nonlinear",
        recipe="mh1-host-bundle",
        host="supported",
        sm120="supported",
        hip="supported with the legacy L0 route on `gfx1151`. Factored L0 requires host or CUDA.",
        other_cuda="supported: the stage target derives from the loaded device",
        notes=(
            "Retained default is the whole-module plugin; `stages=True` is "
            "explicit opt-in. The stage target follows the loaded CUDA "
            "device, so a staged artifact builds and loads on any qualified "
            "`sm_<arch>`; `sm_120` is the runtime-qualified reference and "
            "another CUDA architecture is a separate cross-architecture gate"
        ),
    ),
    ExplicitStageCell(
        model_type="MACE_Polar",
        recipe="polar-mh1-backbone-bundle",
        host="supported",
        sm120="supported",
        hip="supported: the stage target derives from the loaded device (gfx1151 qualified)",
        other_cuda="supported: the stage target derives from the loaded device",
        notes=(
            "Admitted through the shared MH-1 backbone cells: the polar model "
            "projects through the MH-1 node program while the family's global "
            "half stays native, so the stage target follows the loaded device "
            "exactly as `MACE_Nonlinear`'s does, with `sm_120` the "
            "runtime-qualified reference. Retained default is the native "
            "whole-model polar route. Staged S, M and L require one product tree "
            "per layer. HIP evidence covers M in FP32 and FP64."
        ),
    ),
)

#: Interfaces this lifecycle removed. They are listed as removed rather than
#: described as available paths.
REMOVED_STAGE_INTERFACES: tuple[RemovedInterfaceRow, ...] = (
    RemovedInterfaceRow(
        interface="CMake stage-prebuild planner and targets",
        replacement=(
            "Removed. Stage packaging is the standalone `stage-package` "
            "command after a native build, with no configure-time or "
            "build-time dependency."
        ),
    ),
    RemovedInterfaceRow(
        interface=(
            "LAMMPS pair keywords `execution_mh1_pipeline`, `mh1_bundle`, "
            "`mh1_prepare_request`, `mh1_package_bundles`, and "
            "`mh1_compile_on_miss`"
        ),
        replacement=(
            "Removed without aliases. The current pair keywords are "
            "`execution_stage_pipeline`, `stage_prepare_request`, "
            "`stage_package_root`, `stage_compile_on_miss`, and `mh1_walk`."
        ),
    ),
    RemovedInterfaceRow(
        interface="Bundle manifest and request-keyed stage transport",
        replacement=(
            "Removed. Each entry is resolved independently by its semantic "
            "source key; an ordered stage set is assembled without another "
            "identity."
        ),
    ),
)


#: The public multi-structure batch-evaluation surface. Admission is
#: capability-based at runtime -- any backend whose evaluator exposes the
#: batch surfaces is admitted, and a backend that does not refuses by name --
#: so ``qualified_backend`` records the qualification evidence, not the
#: admission rule. Qualification varies by family and route.
BATCH_FAMILIES: tuple[BatchFamilyRow, ...] = (
    BatchFamilyRow(
        family="`MACE` (MH-0)",
        dtypes="`float32`, `float64`",
        qualified_backend="host CPU/OpenMP, CUDA `sm_120`, HIP `gfx1151`",
        parity=(
            "whole-module `dE 4.3e-07 eV`, `dF 8.7e-13 eV/A`, "
            "`dS 1.1e-14` (float32), `dF 3.6e-15 eV/A` (float64); staged "
            "bit-exact energy, `dF 7.9e-18 eV/A`, `dS 2.2e-19` (float32), "
            "`dF 2.6e-26 eV/A` (float64)"
        ),
    ),
    BatchFamilyRow(
        family="`MACE_Nonlinear` (MH-1)",
        dtypes="`float32`, `float64`",
        qualified_backend="host CPU/OpenMP, CUDA `sm_120`",
        parity=(
            "whole-module bit-exact energy and forces, `dS 1.4e-20` (float32); "
            "`dF 1.4e-17 eV/A`, `dS 5.1e-20` (float64). Staged batch tests "
            "compare energy, per-atom energies, forces and stress with absolute "
            "tolerances of `1e-5` (float32) and `1e-12` (float64)"
        ),
    ),
    BatchFamilyRow(
        family="`MACEField`",
        dtypes="`float32`, `float64` (whole-module); `float32` (staged)",
        qualified_backend="host CPU/OpenMP, CUDA `sm_120`",
        parity=(
            "whole-module `dE 6.6e-09 eV`, `dF 2.2e-16 eV/A`, `dS 1.7e-18`, "
            "`dP 8.6e-21` (float32), bit-exact energy, `dF 2.2e-16 eV/A`, "
            "`dP 2.8e-28` (float64); staged `dE 1.1e-16 eV`, bit-exact "
            "per-atom energies, `dF 2.2e-16 eV/A`, `dP 4.3e-21` (float32)"
        ),
    ),
    BatchFamilyRow(
        family="`MACELES`",
        dtypes="`float32`, `float64` (whole-module); `float32` (staged)",
        qualified_backend="host CPU/OpenMP, CUDA `sm_120`",
        parity=(
            "whole-module `dE 6.5e-07 eV`, `dF 1.4e-14 eV/A`, `dq 5.4e-20` "
            "(float32), `dE 3.6e-15 eV`, `dF 5.9e-14 eV/A`, `dq 1.6e-19` "
            "(float64); staged `dE 4.4e-07 eV`, `dF 4.8e-07 eV/A`, "
            "`dS 5.7e-10`, `dE_les 2.1e-22`, `dq 2.0e-20` (float32)"
        ),
    ),
    BatchFamilyRow(
        family="`MACE_Polar`",
        dtypes="`float32`, `float64`",
        qualified_backend="host CPU/OpenMP, CUDA `sm_120`",
        parity=(
            "joined backbone + per-segment polar delta chain: "
            "`dE 9.7e-07 eV`, `dF 2.3e-06 eV/A`, `dS 4.2e-09`, "
            "`dmu 1.9e-06` (float32); `dE 9.1e-13 eV`, `dF 4.4e-15 eV/A`, "
            "`dS 4.3e-18`, `dmu 2.2e-16` (float64)"
        ),
    ),
)


#: The requests each family publishes, keyed by the family entry's key.  The
#: ``mode`` of every row is a canonical mode of that family's declaration.
FAMILY_REQUESTS: Mapping[str, tuple[RequestRow, ...]] = {
    "MACE_Nonlinear": (
        RequestRow(
            mode="direct",
            label="`direct`",
            admitted=True,
            artifact=(
                "The generated MH-1 node program; a host or device plugin "
                "artifact is required"
            ),
            lammps=(
                "Compatible MH-1 models use one rank with "
                "`no_domain_decomposition` or `mpi_message_passing` with ghost exchange. See the staged LAMMPS table "
                "for backend coverage."
            ),
        ),
    ),
    "MACE": (
        RequestRow(
            mode="direct",
            label="`direct`",
            admitted=True,
            artifact=(
                "Two-interaction MACE, MACEField, and MACELES require an R1 "
                "artifact; MACELES evaluates its LES term in the direct "
                "routing. MACELES does not support fixed-workspace plans; "
                "single-layer standard MACE runs without R1 specialization, "
                "but capacity may specialize M0/R0"
            ),
            lammps=(
                "Standard MACE and MACEField; the R1 artifact is required for "
                "two-interaction models, but not for single-layer models. "
                "MACELES is not supported in LAMMPS"
            ),
        ),
    ),
    "MACE_Polar": (
        RequestRow(
            mode="direct",
            label="`direct`",
            admitted=True,
            artifact=(
                "None; the whole-model direct route needs no generated "
                "artifact, while the long-range polar program remains native"
            ),
            lammps=(
                "`symmetrix/mace/polar/kk` (FP64) and "
                "`symmetrix/mace/polar/float32/kk` (FP32) default to the "
                "artifact-free portable `pair_spline_v1` backbone with "
                "one MPI rank owning the complete system. MPI domain decomposition "
                "requires `mpi_message_passing` and explicit PME. S/M/L admit "
                "explicit `execution_stage_pipeline staged` opt-in mounting "
                "the MH-1 backbone stage set. Fully periodic PME accepts "
                "`polar_pme_mesh` and `polar_pme_order` with an enabled FFT provider"
            ),
        ),
    ),
}

#: The declared capabilities each family reports, keyed by the family entry's
#: key.  Every ``key`` is one of the native capability keys.
FAMILY_CAPABILITIES: Mapping[str, tuple[CapabilityRow, ...]] = {
    "MACE_Nonlinear": (
        CapabilityRow(
            "target",
            "build-dependent",
            "the default execution space",
            "host, CUDA, or HIP",
        ),
        CapabilityRow("precision", "qualified", "float32 and float64", "none"),
        CapabilityRow(
            "reference",
            "qualified",
            "host-build prepared execution",
            "mace-torch remains the reference implementation",
        ),
        CapabilityRow(
            "portable",
            "qualified",
            "the prepared Kokkos path without an artifact",
            "no artifact required",
        ),
        CapabilityRow(
            "generated",
            "qualified",
            "the generated node program",
            "a prepared artifact is required",
        ),
        CapabilityRow(
            "stress", "qualified", "the prepared-path stress reduction", "none"
        ),
        CapabilityRow(
            "field",
            "qualified",
            "a model property",
            "present only when the model couples a field",
        ),
        CapabilityRow(
            "parameter_gradients", "unsupported", "-", "not implemented for this family"
        ),
        CapabilityRow("host_artifact", "qualified", "every build", "none"),
        CapabilityRow(
            "device_artifact",
            "build-dependent",
            "device execution spaces",
            "an accelerator-capable build is required: CUDA, or HIP on a gfx "
            "target where the family route is qualified. HIP `gfx1151` "
            "qualifies staged FP32 and FP64 energy, forces and stress with "
            "unfactored R0 and R1 forward and reverse. HIP refuses factored "
            "R0 by name because its forward kernel assumes a 32-lane "
            "`__syncwarp` barrier. Other HIP architectures remain unqualified",
        ),
    ),
    "MACE": (
        CapabilityRow(
            "target",
            "build-dependent",
            "the default execution space",
            "host, CUDA, or HIP",
        ),
        CapabilityRow("precision", "qualified", "float32 and float64", "none"),
        CapabilityRow(
            "reference",
            "qualified",
            "host-build prepared execution",
            "mace-torch remains the reference implementation",
        ),
        CapabilityRow(
            "portable",
            "qualified",
            "the prepared Kokkos path without an artifact",
            "no artifact required",
        ),
        CapabilityRow(
            "generated",
            "qualified",
            "the JIT/RTC artifact or a frozen built-in module",
            "a prepared artifact is required",
        ),
        CapabilityRow(
            "stress", "qualified", "the prepared-path stress reduction", "none"
        ),
        CapabilityRow(
            "field",
            "qualified",
            "MACEField models",
            "ordinary MACE declares no field coupling",
        ),
        CapabilityRow(
            "parameter_gradients",
            "qualified",
            "the prepared factorized path and the staged foundation walk",
            "the staged route serves the thirteen groups H0_weights, "
            "A0_weights.l*, A1_weights.l*, compact_radial.R0.weights.* and "
            "compact_radial.R1.weights.* (the R1 and A1 groups only when "
            "the model has an R1) and refuses the compact density families "
            "compact_radial.A0.weights.* and compact_radial.A1.weights.* by "
            "name — the staged replay does not chain the density networks, "
            "and whole-module computes them from the density adjoints; a "
            "name the model does not carry is refused by name there",
        ),
        CapabilityRow("host_artifact", "qualified", "every build", "none"),
        CapabilityRow(
            "device_artifact",
            "build-dependent",
            "device execution spaces",
            "an accelerator-capable build is required: CUDA, or HIP with the "
            "qualified gfx1151 target; other HIP architectures remain "
            "unqualified",
        ),
    ),
    "MACE_Polar": (
        CapabilityRow(
            "target",
            "build-dependent",
            "the default execution space",
            "CPU and CUDA are runtime-qualified; HIP gfx1151 is runtime-qualified from source builds only; other HIP architectures remain unqualified",
        ),
        CapabilityRow("precision", "qualified", "float32 and float64", "none"),
        CapabilityRow(
            "reference",
            "qualified",
            "the artifact-free portable MH-1 backbone and native polar program",
            "CPU and CUDA runtime-qualified; HIP gfx1151 is runtime-qualified from source builds only; other HIP architectures remain unqualified",
        ),
        CapabilityRow(
            "portable",
            "qualified",
            "the layer-local MH-1 fast path and the long-range kind group's portable nodes",
            "independent per-layer UVU widths; supported keep-last layouts only",
        ),
        CapabilityRow(
            "generated",
            "qualified",
            "the generated MH-1 backbone subprogram with retained outputs and external product seeds",
            "a prepared artifact and a recognized keep-last schedule are required; CPU and CUDA are runtime-qualified, while HIP gfx1151 is runtime-qualified from source builds only; other HIP architectures remain unqualified",
        ),
        CapabilityRow(
            "stress",
            "qualified",
            "released M FP32/FP64 EFS: exact-zero isolated stress and composed periodic stress",
            "CPU and CUDA sm120; HIP gfx1151 source-build/runtime evidence covers Polar S/M/L FP32/FP64 direct molecule, slab, and bulk energy/forces/stress; this HIP qualification excludes wheels, other HIP architectures, distributed execution and PME. Distributed Polar LAMMPS requires explicit PME on OpenMP or CUDA with an FFT provider",
        ),
        CapabilityRow(
            "field",
            "qualified",
            "a program property",
            "declared when the model's compiled program carries the external-field projection node",
        ),
        CapabilityRow(
            "parameter_gradients", "unsupported", "-", "not implemented for this family"
        ),
        CapabilityRow("host_artifact", "qualified", "every build", "none"),
        CapabilityRow(
            "device_artifact",
            "build-dependent",
            "device execution spaces",
            "an accelerator-capable build is required: CUDA or HIP; HIP "
            "gfx1151 is runtime-qualified from source builds only, and other "
            "HIP architectures remain unqualified",
        ),
    ),
}


def _registry():
    from symmetrix import family_registry

    return family_registry


def _policy():
    from symmetrix.policy import load_policy_tables

    return load_policy_tables()


def _boundary(entry) -> str:
    detection = entry.detection
    parts = []
    if detection.model_types:
        rendered = "/".join(f"`{name}`" for name in detection.model_types)
        parts.append(f"`model_type` {rendered}")
    if detection.architectures:
        rendered = "/".join(f"`{name}`" for name in detection.architectures)
        parts.append(f"`architecture` {rendered}")
    return "; ".join(parts)


def _evaluator_spaces(entry) -> str:
    """Return evaluator spaces, precisions, and model-type scopes."""

    groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for variant in entry.evaluators:
        space = "Kokkos" if variant.kokkos else "serial"
        groups.setdefault((space, variant.model_types), []).append(variant.precision)
    return "; ".join(
        (
            f"{space} ({', '.join(sorted(set(precisions)))}"
            + (
                "; `model_type` "
                + "/".join(f"`{model_type}`" for model_type in model_types)
                if model_types
                else ""
            )
            + ")"
        )
        for (space, model_types), precisions in groups.items()
    )


def _spellings(entry, row: RequestRow) -> str:
    """Return every spelling that resolves to this request's canonical mode."""

    vocabulary = entry.modes
    label = row.label.strip("`")
    others = sorted(
        spelling
        for spelling in vocabulary.aliases
        if spelling != label and vocabulary.canonical_mode(spelling) == row.mode
    )
    if not others:
        return row.label
    rendered = [f"{row.label} (public)"]
    for spelling in others:
        if spelling in vocabulary.deprecated:
            kind = "deprecated"
        elif spelling in vocabulary.primary:
            kind = "primary"
        else:
            kind = "alias"
        rendered.append(f"`{spelling}` ({kind})")
    return ", ".join(rendered)


def _family_heading(entry) -> str:
    return f"`{entry.key}` ({entry.capabilities.family})"


def _request_table(entries: Sequence) -> list[str]:
    lines = [
        "| Family | Public request | Accepted spellings | Model boundary | Declared evaluator spaces | Shipped Kokkos backends | Runtime artifact | LAMMPS |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for entry in entries:
        for row in FAMILY_REQUESTS[entry.key]:
            request = (
                row.label if row.admitted else f"{row.label} (rejected: {row.reason})"
            )
            lines.append(
                "| "
                + " | ".join(
                    (
                        _family_heading(entry),
                        request,
                        _spellings(entry, row),
                        _boundary(entry),
                        _evaluator_spaces(entry),
                        FAMILY_KOKKOS_BACKENDS.get(entry.key, KOKKOS_BACKENDS),
                        row.artifact,
                        row.lammps,
                    )
                )
                + " |"
            )
    return lines


def _capability_table(entries: Sequence) -> list[str]:
    lines = [
        "| Family | Capability | Declared status | Scope | Limits |",
        "|---|---|---|---|---|",
    ]
    for entry in entries:
        for row in FAMILY_CAPABILITIES[entry.key]:
            lines.append(
                "| "
                + " | ".join(
                    (
                        _family_heading(entry),
                        f"`{row.key}`",
                        row.status,
                        row.scope,
                        row.limits,
                    )
                )
                + " |"
            )
    return lines


def _explicit_stage_table() -> list[str]:
    lines = [
        "| Model type | Stage recipe | Host CPU | CUDA `sm_120` | HIP | Other CUDA architectures | Contract notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for cell in EXPLICIT_STAGE_CELLS:
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{cell.model_type}`",
                    f"`{cell.recipe}`",
                    cell.host,
                    cell.sm120,
                    cell.hip,
                    cell.other_cuda,
                    cell.notes,
                )
            )
            + " |"
        )
    return lines


def _preparation_table() -> list[str]:
    lines = [
        "| Route | Policy pipeline | Public entry point | Preparation lifecycle | Compilation and workers | Writes |",
        "|---|---|---|---|---|---|",
    ]
    for route in PREPARATION_ROUTES:
        lines.append(
            "| "
            + " | ".join(
                (
                    route.label,
                    f"`{route.pipeline}`",
                    route.entry_point,
                    route.lifecycle,
                    route.compilation,
                    route.writes,
                )
            )
            + " |"
        )
    return lines


def _stage_record_table() -> list[str]:
    lines = [
        "| Record | Contents | Admission |",
        "|---|---|---|",
    ]
    for row in STAGE_RECORDS:
        lines.append(
            "| " + " | ".join((row.element, row.contents, row.admission)) + " |"
        )
    return lines


def _lammps_staged_table() -> list[str]:
    lines = [
        "| Family | Model types | Staged pipeline | Host CPU | CUDA `sm_120` | HIP | Other CUDA architectures | Retained default without staged |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cell in LAMMPS_STAGED_CELLS:
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{cell.family}`",
                    ", ".join(f"`{model_type}`" for model_type in cell.model_types),
                    f"`{cell.pipeline}`" if cell.pipeline != "none" else "none",
                    cell.host,
                    cell.sm120,
                    cell.hip,
                    cell.other_cuda,
                    cell.default,
                )
            )
            + " |"
        )
    return lines


def _removed_interface_table() -> list[str]:
    lines = [
        "| Removed interface | Status and replacement |",
        "|---|---|",
    ]
    for row in REMOVED_STAGE_INTERFACES:
        lines.append(f"| {row.interface} | {row.replacement} |")
    return lines


def _batch_table() -> list[str]:
    lines = [
        "| Family | Dtypes | Qualified backend | Joined-versus-single parity (host) |",
        "|---|---|---|---|",
    ]
    for row in BATCH_FAMILIES:
        lines.append(
            "| "
            + " | ".join((row.family, row.dtypes, row.qualified_backend, row.parity))
            + " |"
        )
    return lines


def render_matrix(entries: Sequence | None = None) -> str:
    """Return the generated block for the declared families."""

    if entries is None:
        entries = _registry().declared_entries()
    validate(entries)
    lines = [
        BEGIN_MARKER,
        "Generated from the declared family registry and selection policy by",
        "`tools/generate_execution_support_matrix.py`; regenerate it instead of",
        "editing this block.",
        "",
        "## Public execution requests",
        "",
        *_request_table(entries),
        "",
        "## Declared evaluator capabilities",
        "",
        *_capability_table(entries),
        "",
        "## Multi-structure batch evaluation",
        "",
        (
            '`Symmetrix.evaluate_batch(structures, properties=("energy", '
            '"forces"))` and `JoinedBatchEvaluator(calculator, *, '
            "native_atoms=None, neighbor_cache_size=64)` evaluate a sequence "
            "of `ase.Atoms` as one joined, disconnected neighbor graph and "
            "return one `dict` per input structure, index-aligned with the "
            "input sequence -- that is the ordering guarantee. Each dict "
            "carries `energy` (the FP64 sum of that structure's node "
            "energies), `free_energy` (the same float), `energies` (per-atom, "
            "shape `(n,)`), and `forces` (shape `(n, 3)`); `stress` (ASE "
            'Voigt 6) is present only when `"stress"` is requested. '
            "Unrequested keys are absent. The whole-module direct route "
            "serves `MACE` (MH-0), `MACE_Nonlinear` (MH-1), `MACEField`, "
            "`MACELES`, and `MACE_Polar`. Staged execution uses the MH-0 "
            "foundation cursor (`foundation-cursor` for `MACE` and "
            "`MACEField`), the in-evaluator MH-0 bundle "
            "(`foundation-in-evaluator` for `MACELES`), or the MH-1 bundle "
            "(`mh1-bundle` for `MACE_Nonlinear` and `MACE_Polar`). "
            "`MACEField` batches share the calculator's electric field and "
            "publish `node_energy` plus per-structure `polarization` when "
            "requested; `MACELES` publishes `les_energy`, `mace_les_energy`, "
            "and `latent_charges` with per-segment monopole evaluation; "
            "`MACE_Polar` shares one joined backbone pass across structures "
            "while allowing per-structure `total_charge`, `total_spin`, "
            "`fermi_level`, and `electric_field` and publishing `dipole` when "
            "requested. Admission requires the evaluator's batch surfaces and "
            "the requested precision on the selected target. There is no "
            "backend fallback."
        ),
        "",
        (
            "Staged MH-1 requires an untiled native walk "
            '(`execution_staged={"pipeline_walk": "native"}`) and host-built neighbor lists '
            "(`SYMMETRIX_NEIGHBOR_BACKEND=automatic` or `host`). One retained "
            "cursor evaluates the joined graph in `float32` or `float64` "
            "where admitted. Each structure keeps its own periodic images, "
            "cell and stress normalization."
        ),
        "",
        (
            "Two-layer standard `MACE` also supports alchemical batches on "
            "both routes with one selected prediction head. `ElementMixture` "
            "resolves the reference element independently in each structure. "
            "`AlchemicalConfig` shares site indices across equal-size structures. "
            "The joined graph retains zero-weight copies across updates and "
            "reduces energies and forces to physical atoms."
        ),
        "",
        *_batch_table(),
        "",
        (
            "Refused by name, each a `ValueError` naming the limit and the "
            "remedy: an inactive MH-1 bundle, a staged MH-1 Python reference "
            "walk or an explicit `SYMMETRIX_NEIGHBOR_BACKEND=kokkos` request "
            "on staged MH-1; an unmatched staged mechanism; an execution mode "
            "that is not a prepared direct mode; mixed prediction heads or "
            "unequal site counts with indexed alchemical groups; "
            "second-order field responses (`polarizability`, `becs`) or "
            "family-mismatched properties (`polarization`, `dipole`, "
            "`latent_charges`); `MACE_Polar` evaluators without configured "
            "polar deltas or empty structures; mixed-axis PBC on `MACELES`; "
            "a selected fixed-workspace "
            "tiled plan (`use_tiled_execution=True`); a missing evaluator "
            "batch surface (the message names the missing surface); a "
            "non-polar structure carrying `atoms.info` keys `total_charge`, "
            "`total_spin`, or `electric_field`; stress requested while a "
            "structure has no three-dimensional cell; an atomic number the "
            "model does not support; a non-invertible cell on the plain "
            "whole-module arm or a periodic zero lattice vector on the staged or alchemical "
            "arm; and the joined segment-group branch not being taken (a "
            "defensive refusal rather than a silent fallback)."
        ),
        "",
        (
            "An empty sequence returns `[]`; fewer than two structures in "
            "the joined set refuses by name (the joined path requires at "
            "least two segments). Head selection is load-time, so a batch "
            "cannot mix heads. Caller `Atoms` are never mutated and never "
            "retain batch state. `JoinedBatchEvaluator` keeps one neighbor "
            "cache per trajectory (a `Source` token in "
            '`Atoms.info["atombatch_source"]`) and the joined graph across '
            "calls, so a molecular-dynamics loop pays for neighbor lists and "
            "the joined schedule once per topology change; `native_atoms` "
            "optionally routes structures at or above that atom count "
            "through the calculator's own single-structure path. The "
            "atombatch 0.1.x compatibility surface is unchanged."
        ),
        "",
        "## Preparation routes",
        "",
        *_preparation_table(),
        "",
        "## Stage identity and package/cache behavior",
        "",
        *_stage_record_table(),
        "",
        "## Explicit staged preparation",
        "",
        (
            "`prepare_model(..., stages=True)` and the calculator's explicit "
            "stage request select a named bundle recipe, never a cell's "
            "execution profile or a registry default. A backend without an "
            "admitting cell refuses the request by name; there is no host, "
            "whole-module, or other-device fallback. The staged MACELES "
            "and MACEField contracts are FP32-only: an FP64 request refuses "
            "before any compile, on every backend. The standard MACE "
            "contract serves FP64 on the host and CUDA `sm_120` targets as "
            "an availability route (staged matches whole-module "
            "MACEKokkos<double> within rtol 1e-9 / atol 1e-10 on the "
            "default shape and the default-profile width grid; no "
            "performance claim), and an FP64 request on the HIP device "
            "targets refuses by name."
        ),
        (
            "For `MACE_Nonlinear`, `use_tiled_execution=True` under staged "
            "direct capacity execution selects the native MH1 cursor's node "
            "tiles on host and CUDA `sm_120` in FP32 and FP64. "
            'Use `execution_staged={"tile_rows": 128}` to pin the grid or '
            "leave the row count at zero for automatic selection. "
            "`Pipeline(..., use_tiled_execution=True)` selects the same "
            "MH1 mode. The tile estimate covers both layers' tile buffers. "
            "Full-graph state and lazy host mirrors are accounted separately. "
            "The Python reference walk refuses the flag. Staged Polar S, M and L "
            "can tile the native node programs with legacy layer zero. The "
            "graph, retained features and long-range workspace remain global. "
            "The third layer retains a full-graph product adjoint."
        ),
        (
            "`Symmetrix(..., execution_pipeline='staged', "
            "use_tiled_execution=True)` (with `streamed_edges='direct'` "
            "and `execution_profile='capacity'`, the option's own "
            "requirements) is the explicit request for the staged tiled "
            "plan `foundation-pipeline-v3-tiled` (the "
            "`_debug_execution_plan` spelling of that id translates to "
            "it): the route runs the staged walk tile by tile at the "
            "workspace receiver limit on host and device backends, for one- and "
            "two-layer field-free standard MACE (including hidden L_max=0, "
            "and two-layer standard MACE with `alchemical=` in FP32 and FP64 "
            "on host and CUDA `sm_120`) with "
            "`full-retention-v1`, and the plan's report carries its "
            "workspace estimate beside the accounted peak in exact bytes: "
            "both count the tile's row slabs (`workspace_nodes`, the "
            "tile's row count) and the largest tile's compact active "
            "stream (`workspace_edges`, including per-tile alchemical "
            "`edge_weights` when active), plus the graph-sized terms -- "
            "the receiver offsets, the per-species neighbour offsets and "
            "active counts, the four density rows (dots and inverses), "
            "the row/node maps, graph-sized alchemical `node_weights` when "
            "active, and, for two layers, the whole-graph "
            "`h1` and `h1_adj` plus the skip-seed carry (one graph-sized "
            "scalar row per node: pass B's readout writes each tile's "
            "`m0_scalar_adj` rows, pass C's `m0_reverse` reads them "
            "back). A two-layer walk makes three passes over "
            "the tiles (ZBL and the first layer's forward; the second "
            "layer's forward and reverse over the whole-graph "
            "`h1`/`h1_adj`; the first layer's reverse from the complete "
            "`h1_adj` after recomputing the tile's own first-layer "
            "primals and restoring its skip seed), with two named "
            "execution-space fences between the passes (`Dual-layer tiled "
            "walk H1 boundary`, `Dual-layer tiled walk H1 adjoint "
            "boundary`) "
            "and a once-only `h1_adj` zero, and its counters are "
            "`stage_launch_count == 12*tiles` and `launch_count == "
            "20*tiles + 1`. The tile size is the evaluator's "
            "`single_layer_workspace_receiver_limit`; no public calculator "
            "parameter sets it, and the walk refuses a tile size that "
            "differs from it. Refused by name: field "
            "coupling, MACELES, single-layer alchemical, "
            "execution parameter "
            "gradients, a bound execution observer, adjoint reuse, "
            '`execution_staged={"deterministic": True}`, and a three-interaction '
            "model (by the model-level interaction count). The allocated "
            "bytes exceed `logical_workspace_bytes` by 32 B per candidate "
            "edge (the cursor's geometry staging: on the untiled staged "
            "route 125,152 against 124,960 at the three-node water "
            "fixture). No session exercises the deterministic kernels "
            "under a tile window (the windowed folds accumulate through "
            "atomics), and the calculator refuses the combination by "
            "name: the ordered folds composed with the tiled walk (the "
            "design's D6) are not delivered. An automatic capacity "
            "request never selects a tiled plan. Qualified on CUDA "
            "`sm_120`: the single-layer tiled walk matches the untiled "
            "staged route at receiver limits 2, 4, and 8, and the "
            "estimate and the accounted peak are the native accounting "
            "(sums of allocated extents, computed outside the walk), not "
            "an allocation measurement, agreeing in exact bytes at every "
            "swept limit. The two-layer arm is qualified on the same device "
            "by `test_foundation_pipeline_cuda.py` at receiver limits 2, 4 "
            "and 8: inside the cell's `rtol 2e-4` and `atol 5e-4`, the "
            "six-row dimer's energy difference is 0.000e+00, forces agree "
            "to 1.1e-08 of 10.47 eV/A (1e-9 relative), and the compared "
            "stress is the ZBL-dominated one (6.6e-03), the learned stress "
            "(8.8e-12 without ZBL) sitting below the device's float32 "
            "cancellation floor for this model family (1.6e-12 without "
            "defect); the real-scale stress agreement is the README-case "
            "acceptance (largest difference 1.4e-08 of 0.33 at nine tile "
            "limits on `cuda13-sm120`)."
        ),
        (
            "Under `execution_pipeline='staged'`, "
            '`execution_staged={"tile_mode": "tile-v4"}` (optionally with '
            "`tile_atoms` or `memory_budget_bytes`) selects memory-bounded "
            "spatial-tile streaming (`foundation-pipeline-v4-tiled` for "
            "1L/2L `MACE`, 2L `MACEField` with in-tile response differences, "
            "2L alchemical `MACE`/`MACEField` with lazy per-tile virtual "
            "expansion, and 2L `MACELES`, "
            "`mh1-pipeline-v4-tiled` for `MACE_Nonlinear`, and "
            "`polar-pipeline-v4-tiled` for `MACE_Polar` S/M/L). `tile-v4` "
            "adapts the Morton-ordered T-shell halo tiling and "
            "barrier-partitioned rematerialization strategy of ERStream "
            '(Xiaoyun Yu, Yicheng Chen, and Peichen Zhong, *"Scaling '
            "charge-aware machine learning molecular dynamics through "
            'memory-bounded GPU streaming"*, arXiv:2611.37665) onto '
            "Symmetrix-XL's native Kokkos staged execution engine so heavy "
            "neural activations remain O(B) independent of atom count N."
        ),
        "",
        *(_explicit_stage_table()),
        "",
        "## Staged MH0 fused FP16x3 GEMM opt-in",
        "",
        (
            "CUDA `sm_80` (A100) supports the opt-in "
            "`SYMMETRIX_STAGED_FUSED_FP16_GEMM=1` for FP32 MH0 staged "
            "whole-product GEMMs. The fused kernel uses three FP16 "
            "tensor-core products and checks each served operand. The "
            "staged finalizer raises a named error before publishing "
            "results when a fused operand is non-finite or has magnitude "
            "at least 65504. FP32 cuBLAS remains the default and handles "
            "shapes the fused kernel does not admit. The option is refused "
            "by name on CPU, HIP, and CUDA builds or devices outside "
            "`sm_80`."
        ),
        "",
        "## Staged execution observers",
        "",
        (
            "Execution observers are admitted on the staged MH-0 `MACE` and "
            "`MACEField` routes. `_set_factorized_observer` copies the cursor's retained "
            "fields (`phi0`, `a0`, `m0`, `h1`, `phi1`, `a1`, `m1` and their "
            "adjoints) into evaluator-owned host storage bounded by its "
            "`max_bytes`, exposes them through "
            "`evaluator.foundation_pipeline_observer`, and the calculator "
            "publishes the same mapping under `factorized_observer`. Enabling "
            "it pins `full-retention-v1`, and enabling it while that policy "
            "is pinned refuses by name. Per-l R1 tile states and force "
            "deltas are not published on the staged route, and the staged "
            "`MACELES` foundation-in-evaluator route and the staged tiled "
            "request refuse the observer by name."
        ),
        "",
        "## Staged MH-0 fine-tuning",
        "",
        (
            "`DirectMACEEnergyTrainer` uses the staged two-layer ordinary "
            "compact MACE walk with full retention on CPU and CUDA "
            "`sm_120` in FP64 or FP32. It trains readouts or the "
            "`easily-trainable-v1` subset in the coupled product basis. "
            "Energy gradients use retained adjoints. Joint force and periodic "
            "stress losses combine both directions in one fixed-graph "
            "central-difference pair. Gradient accumulation and optimizer "
            "updates run in the evaluator's Kokkos execution space. "
            "Single-layer, residual-first, field, LES, MH-1 and Polar "
            "models are unsupported. `MacePolarTrainer` separately trains "
            "the local-electron-energy MLP of `MACE_Polar` on energies and "
            "forces."
        ),
        "",
        "## Staged parameter gradients",
        "",
        (
            "Parameter gradients are admitted on the staged MH-0 `MACE` and "
            "`MACEField` routes for whole-module's parameter-gradient groups "
            "minus the two compact density-network families: `H0_weights`, "
            "`A0_weights.l*`, `A1_weights.l*`, "
            "`compact_radial.R0.weights.*` and `compact_radial.R1.weights.*`, "
            "thirteen groups on the two-layer model, the `R1` and `A1` "
            "groups only when the model has an `R1`, while "
            "`compact_radial.A0.weights.*` and `compact_radial.A1.weights.*` "
            "are refused by name on a model that carries the networks (the "
            "staged replay does not chain the density networks; whole-module "
            "computes both families from the density adjoints). A "
            "single-layer staged model serves its `R0` group with `H0` and "
            "`A0`, while whole-module refuses gradients for models without "
            "an R1 compact network. `set_execution_parameter_gradients` "
            "publishes them after the walk under the same "
            "`symmetrix.execution.parameter-gradients` schema as "
            "whole-module (version 1, dtype float64, names, layouts, "
            "shapes; the staged result declares the "
            "`staged-table-fold-v1` parameterization, the "
            "`staged-reverse-pass-replay` coverage and the "
            "`source_checkpoint_mapping` "
            "`R0-A0-H0-A1-R1-staged-table-fold`), as a replay over "
            "the retained forward and adjoint slabs chained through the "
            "transposes of the staged table folds, the a1 forward GEMM "
            "and the chain's `projection · dQ` and `A0 · dQ^T` products, "
            "within the recorded tolerance `rtol=1e-3, atol=1e-14` of the "
            "whole-module FP64 replay on host and on the device (measured "
            "two-layer maxima on host: 7.5e-15 absolute, 1.9e-4 relative); "
            "single-layer models have no whole-module reference and are "
            "covered by the finite difference. Every group runs on `sm_120` "
            "(measured on one NVIDIA GeForce RTX 5090, driver 610.43.02, "
            "compute capability 12.0: against whole-module on the same "
            "backend 1.2e-14 absolute and 9.5e-4 relative, against the host "
            "staged route 4.6e-15 absolute and 1.1e-3 relative, gated in "
            "the device test at `rtol=1.0e-2, atol=1.0e-13`; one-model "
            "measurements, no speed claim). "
            "`execution_parameter_gradient_group(name)` refuses a name the "
            "model does not carry by name, naming the staged route and the "
            "served groups. An evaluation admitted through the distributed "
            "staged entries is refused before anything is published when "
            "gradients are on: 'Foundation pipeline parameter gradients "
            "are not gathered across ranks on a distributed staged walk.' "
            "Enabling gradients pins `full-retention-v1`, enabling them "
            "while that policy is pinned is refused by name, and the "
            "staged `MACELES` foundation-in-evaluator route refuses them "
            "by name. The replay mode is selected with "
            "`set_execution_parameter_gradient_replay` (`host` or "
            "`kokkos`, read back through the "
            "`execution_parameter_gradient_replay` property, any other "
            "value refused by name; `host` stays the default, the exact "
            "reference): `host` mirrors the walk's per-node and per-edge "
            "slabs to the host and runs the folds as host loops and the "
            "chain's products through the host BLAS path, while `kokkos` "
            "runs the two "
            "per-edge folds as a fixed-order two-phase reduce on the "
            "execution space in chunks of 16 compact edges (phase one: "
            "one work item per chunk and table function writes a "
            "partials entry it alone sums in compact edge order; phase "
            "two: one work item per cell, cubic order and function "
            "combines the cell's chunks in ascending order and writes "
            "the table entry once; no atomics, so a replay is bitwise "
            "repeatable), and the node-slab products as double GEMMs "
            "over double copies of the retained slabs, downloading the "
            "small results once and scattering them on the host. The "
            "summation order differs from the host fold's, so the "
            "`compact_radial.*` groups agree with `host` within "
            "`rtol=1e-10` and `atol=1e-12*max(abs(host group))`; every "
            "other group keeps its comparison. After the folds both "
            "modes run one chain, which `host` shares: the "
            "`A0_weights.l*` group is the neighbour sum of `H0` times "
            "the `projection · dQ` product, computed as two products "
            "through the same GEMM path (device GEMMs, or the host BLAS "
            "path on the host backend) with the old nest's reduction "
            "index as the GEMM's `k` index, and the `H0_weights` and "
            "projection-adjoint groups are the elementwise kernels over "
            "those products; the operands, products and deltas are "
            "evaluator-owned views that keep capacity across replays, "
            "and the chain reads evaluator-owned caches rebuilt when "
            "their key changes (the Phi1 host mirrors by the Phi1 "
            "tables' data-pointer identity; the per-pair factorized "
            "`R0` tables by the species pair and the compact model's "
            "identity; the network forward activations by (network, "
            "species pair), their model identity and the reverse "
            "extent; and the `R1` term table by the node count and the "
            "per-`l` path counts). The `A0` groups moved in the last "
            "bit when their products became GEMMs — a maximum relative "
            "difference around `1e-13` on the two-layer capture, every "
            "other group bitwise equal — within contract A. On the "
            "record `kokkos` "
            "is the faster mode at every measured size (7.7 against "
            "979.4 us/atom of gradient cost at 1,029 atoms, below "
            "eleven us/atom and below ten times the walk), so it is "
            "selected for a cell the `host` admission refuses on its "
            "host-bytes budget, and the refusal names it. The folds' "
            "chunk partials (per fold, the per-cell sum of "
            "`ceil(cell_edges/16)` entries of `4*functions` "
            "doubles; 264,192 and 5,283,840 bytes for R0 and "
            "R1 at 1,029 atoms, 1,024,000 and 20,480,000 bytes at "
            "3,993 atoms) are summed with the coefficient tables, so on "
            "every backend they count against the host-bytes budget. "
            "The scratch budget bounds host bytes only: in `kokkos` "
            "mode the execution-space double copies (about 360 MB at "
            "the 3,993-atom cell) are allocated outside the budget, so "
            "the budget does not bound device memory, and on a device "
            "too small for them the failure is the CUDA allocation "
            "error, not the named refusal; on the host backend the "
            "retained chain views and the double copies are host bytes "
            "outside that admission (on a device backend they are "
            "execution-space memory), so the admission's sums do not "
            "change and the `host` estimate-against-measured gap widens "
            "by the retained capacity. Parameter gradients are not "
            "served on the Kokkos device graph; the neighbor graph "
            "falls back to the host builder when they are enabled."
        ),
        "",
        "## Staged deterministic execution",
        "",
        (
            'The `deterministic` staged option (`execution_staged={"deterministic": True}`) '
            "defaults to `False` and is the opt-in beside `execution_pipeline='staged'` "
            "that selects the `deterministic` variant of every reverse radial stage the "
            "model's stage order declares (`r0_reverse`, and `r1_reverse` "
            "for a two-layer model), on top of the admitted stage recipe; "
            "the recipe's other variants stay, and a single-layer model "
            "names no `r1_reverse`. The selection takes the ordered "
            "finalize and the ordered stress fold, so energy, forces and "
            "stress are bitwise equal across repeated evaluations of the "
            "same atoms on the same graph and target, on host and CUDA "
            "`sm_120`, for the single-layer and two-layer `MACE` staged "
            "routes, including alchemical weights on two-layer models only. "
            "The FP64 host and CUDA "
            "`sm_120` targets render the same deterministic variants. The "
            "LAMMPS spelling is the "
            "pair-style keyword `execution_deterministic yes`, which sets "
            "the native stage-set request's `deterministic` flag; the "
            "resolver applies the same overlay where the model's stage "
            "order is known. In LAMMPS the keyword is qualified on host "
            "CPU on one rank; the device arm runs the same resolver and "
            "the same stage kernels as the calculator route, whose CUDA "
            "`sm_120` qualification is the calculator's evidence, and no "
            "LAMMPS device run is part of it. No "
            "`SYMMETRIX_*` environment variable selects it. Refused by "
            "name, those messages naming `execution_deterministic`: "
            "whole-module; an MH1 model (`MACE_Nonlinear`, `MACE_Polar`); "
            "`MACEField` and `MACELES` until their deterministic bodies "
            "are qualified; the tiled plan (`use_tiled_execution=True` "
            "or a fixed-workspace `_debug_execution_plan`: "
            "`mh0-single-layer-tiled-v1`, `mh0-dual-layer-tiled-v1`, "
            "`foundation-pipeline-v3-tiled`); and a "
            "multi-rank staged distributed walk: refused in the calculator "
            "at the staged distributed begin, and in LAMMPS at the "
            "`execution_deterministic` keyword (one rank is required). "
            "A target without a deterministic body fails through the check "
            "that owns it, naming the variant or the precision rather than "
            "the switch: the R0 deterministic body specialises hidden "
            "widths 32 and 64 only, and FP64 on a device target the FP64 "
            "staged route does not serve — every HIP target — is refused by "
            "the route's own named precision refusal. "
            "The default changes nothing: without the switch every "
            "selected variant, recorded number, pin and message is as "
            "without it."
        ),
        "",
        "## LAMMPS staged execution",
        "",
        (
            "`execution_stage_pipeline staged` is admitted on host CPU, HIP, "
            "and CUDA builds for MH0, MH1, and `MACE_Polar`, with "
            "the device stage target derived from the loaded device's "
            "architecture. For `MACE_Polar` (`symmetrix/mace/polar/kk` for "
            "FP64 and `symmetrix/mace/polar/float32/kk` for FP32), staged "
            "execution mounts 9, 17 or 25 MH-1 stages for S, M or L. The "
            "long-range chain stays native. Multiple ranks require explicit "
            "PME and `mpi_message_passing`. Each FFT rank stores a local x slab "
            "with spline overlap and local frequency pencils. CUDA uses a "
            "tiled transpose and skips self transfers. The MH-1 and Polar "
            "node programs run on owned receivers. Periodic images share "
            "one source row per distinct atom on each rank. Polar PME and "
            "MH-1 hidden rows share `SYMMETRIX_MPI_TRANSPORT`. The default "
            "`auto` selects NCCL on distinct CUDA devices when available, "
            "then GPU-aware MPI, then host-staged MPI. Rank zero reports the "
            "selection. Explicit `nccl`, `gpu-aware-mpi` and `host-staged-mpi` "
            "requests require the chosen transport. Development and "
            "qualification happen on `sm_120`, `sm_80`, and `gfx1151`; those "
            "are the architectures with recorded evidence, not an admission "
            "list. Any other CUDA or HIP architecture is not refused by name — "
            "the stage target derives from the loaded device and any build or "
            "run failure surfaces; there is no host, whole-module, or "
            "other-device fallback. MH0 retains the nine-stage "
            "two-interaction set and uses five stages for admitted "
            "one-interaction standard MACE. Without `execution_stage_pipeline "
            "staged`, MH1 executes the whole-module plugin, MH0 executes "
            "the native monolith direct route, and `MACE_Polar` executes its "
            "native whole-model route; staged is explicit opt-in for "
            "all admitted families. On host CPU a staged "
            "single-layer model is also served under `mpi_message_passing` on "
            "one rank and on two, and a staged two-layer model on one rank "
            "(the serial path) and on two ranks (the staged distributed "
            "entries), where the two-rank run matches one-rank staged and "
            "whole-module two-rank energies, forces, and virials over repeated "
            "re-neighbored steps. The CUDA `sm_120` qualification covers "
            "two ranks on one GPU with a 2×1×1 processor grid. Four ranks "
            "on one GPU remain unqualified. A staged MACEField model is refused "
            "by name under `mpi_message_passing` at every rank count, and the "
            "native distributed entries refuse alchemical weights and a "
            "non-identity receiver map by name."
        ),
        "",
        (
            "The staged MH-0 pair styles run the staged adjoint-reuse "
            "default: an active staged route with an unpinned "
            "`execution_mh0_state_policy` resolves to `reuse-adjoints-v1` "
            "through the native predicate whenever the admission conditions "
            "hold, except on a graph whose receivers are a subset of its "
            "feature nodes (a rank under `mpi_message_passing`), where the "
            "default is `full-retention-v1` and a pinned `reuse-adjoints-v1` "
            "is refused by name. The staged "
            "MACELES calculator route is the exception: it refuses reuse and "
            "stays on `full-retention-v1` because its charge readout is not "
            "reuse-safe; MACELES has no LAMMPS pair style."
        ),
        "",
        (
            "On CUDA (`sm_120` is the qualified reference), "
            "`use_tiled_execution yes` beside "
            "`execution_stage_pipeline staged` requests the staged tiled plan "
            "`foundation-pipeline-v3-tiled` in FP32: on one rank under "
            "`no_domain_decomposition`, and on two ranks on one GPU under "
            "`mpi_message_passing` with `-k on g 1`. The plan prepares the "
            "reduced graph its walk reads, prints `Symmetrix staged tiled "
            "plan:` with the workspace numbers, and leaves the untiled staged "
            "plan `foundation-pipeline-v2-active-csr` unchanged without the "
            "option. A host build, HIP, "
            "`execution_deterministic yes`, a field-coupled or MACELES model, "
            "and a model the walk does not serve refuse the request by name; "
            "four ranks on one GPU are not qualified. The tile size is the "
            "plan's `single_layer_workspace_receiver_limit`, and no "
            "pair-style keyword sets it."
        ),
        "",
        (
            "Current pair keywords: `execution_stage_pipeline staged|whole-module`, "
            "`execution_deterministic yes|no`, "
            "`use_tiled_execution yes|no`, "
            "`stage_prepare_request <path>`, `stage_package_root <dir>`, "
            "`stage_compile_on_miss yes|no|package-only`, and "
            "`mh1_walk auto|native|whole-module`."
        ),
        "",
        *_lammps_staged_table(),
        "",
        "## Removed stage interfaces",
        "",
        *_removed_interface_table(),
        END_MARKER,
    ]
    return "\n".join(lines) + "\n"


def validate(entries: Sequence | None = None) -> None:
    """Reject a declaration the documentation tables cannot describe."""

    registry = _registry()
    if entries is None:
        entries = registry.declared_entries()
    keys = {entry.key for entry in entries}
    undeclared = sorted(set(FAMILY_REQUESTS) ^ keys)
    if undeclared:
        raise ValueError(
            f"the request table does not cover the declared families: {undeclared}"
        )
    undeclared = sorted(set(FAMILY_CAPABILITIES) ^ keys)
    if undeclared:
        raise ValueError(
            f"the capability table does not cover the declared families: {undeclared}"
        )
    documented = set()
    for entry in entries:
        rows = FAMILY_REQUESTS[entry.key]
        modes = [row.mode for row in rows]
        if len(set(modes)) != len(modes):
            raise ValueError(f"family {entry.key!r} documents a mode twice")
        if set(modes) != set(entry.modes.canonical_modes):
            raise ValueError(
                f"family {entry.key!r} declares modes {sorted(entry.modes.canonical_modes)} "
                f"but the request table documents {sorted(modes)}"
            )
        for row in rows:
            if not row.admitted and not row.reason:
                raise ValueError(
                    f"family {entry.key!r} rejects {row.mode!r} without a reason"
                )
            if row.mode == "direct" and not row.artifact and not row.lammps:
                raise ValueError(
                    f"family {entry.key!r} documents no artifact for {row.mode!r}"
                )
        capabilities = FAMILY_CAPABILITIES[entry.key]
        for row in capabilities:
            if row.key not in registry.CAPABILITY_KEYS:
                raise ValueError(
                    f"family {entry.key!r} documents undeclared capability {row.key!r}"
                )
            documented.add(row.key)
    missing = sorted(set(registry.CAPABILITY_KEYS) - documented)
    if missing:
        raise ValueError(f"the capability table omits the declared keys {missing}")
    _validate_explicit_stage_cells(declared_families=keys)
    _validate_preparation_routes(keys)


def _validate_explicit_stage_cells(declared_families: set[str]) -> None:
    """Reject an explicit stage cell the policy does not admit."""

    policy = _policy()
    admitted = dict(policy.explicit_stage_recipes)
    documented = {cell.model_type for cell in EXPLICIT_STAGE_CELLS}
    if documented != {model_type for model_type, _ in admitted}:
        raise ValueError(
            "the explicit stage table documents "
            f"{sorted(documented)} but the selection policy admits "
            f"{sorted({model_type for model_type, _ in admitted})}"
        )
    for cell in EXPLICIT_STAGE_CELLS:
        expected = admitted.get((cell.model_type, "host"))
        if expected is None or expected != cell.recipe:
            raise ValueError(
                f"the {cell.model_type} explicit stage cell must state the "
                f"host recipe the policy selects ({expected!r})"
            )
        for backend, column in (
            ("host", cell.host),
            ("cuda", cell.sm120),
            ("hip", cell.hip),
        ):
            is_admitted = (cell.model_type, backend) in admitted
            states_supported = column.startswith("supported")
            if is_admitted != states_supported:
                raise ValueError(
                    f"the {cell.model_type} explicit stage cell {backend} "
                    f"column states {column!r} but the policy "
                    + ("admits" if is_admitted else "refuses")
                    + " that cell"
                )
        if not (
            cell.other_cuda.startswith("unsupported")
            or cell.other_cuda.startswith(
                "supported: the stage target derives from the loaded device"
            )
        ):
            raise ValueError(
                f"the {cell.model_type} explicit stage cell must state the "
                "non-SM120 outcome: the by-name refusal, or the "
                "device-derived admission MH0 serves"
            )
        family = _family_for_model_type(cell.model_type, declared_families)
        if family is None:
            raise ValueError(
                f"the explicit stage table names model type "
                f"{cell.model_type!r} with no declared family"
            )


def _family_for_model_type(model_type: str, declared_families: set[str]) -> str | None:
    """Return the declared family a model type resolves to, if any."""

    entry = _registry().declared_registry().detect(model_type=model_type)
    if entry is None or entry.key not in declared_families:
        return None
    return entry.key


def _validate_preparation_routes(declared_families: set[str]) -> None:
    """Reject a policy pipeline or staged cell the tables cannot describe."""

    recipes = tuple(_policy().artifact_recipes.values())
    documented = {route.pipeline for route in PREPARATION_ROUTES}
    pipelines = {recipe.pipeline for recipe in recipes}
    if documented != pipelines:
        raise ValueError(
            "the preparation routes document "
            f"{sorted(documented)} but the selection policy declares "
            f"{sorted(pipelines)}"
        )
    bundle_model_types = {
        recipe.model_type for recipe in recipes if recipe.pipeline == "bundle"
    }
    staged_model_types: set[str] = set()
    for cell in LAMMPS_STAGED_CELLS:
        if cell.family not in declared_families:
            raise ValueError(
                f"the LAMMPS staged table names undeclared family {cell.family!r}"
            )
        if cell.pipeline not in ("mh0", "mh1", "none"):
            raise ValueError(
                f"the LAMMPS staged table names unknown pipeline {cell.pipeline!r}"
            )
        if cell.pipeline in ("mh0", "mh1"):
            if not cell.host.startswith("supported") or not cell.sm120.startswith(
                "supported"
            ):
                raise ValueError(
                    f"the {cell.family} staged cell must state host and sm_120 support"
                )
            if not cell.hip.startswith(
                "supported: the stage target derives from the loaded device"
            ):
                raise ValueError(
                    f"the {cell.family} staged cell must state device-derived "
                    "HIP stage-target admission"
                )
            if not (
                cell.other_cuda.startswith("unsupported")
                or cell.other_cuda.startswith(
                    "supported: the stage target derives from the loaded device"
                )
            ):
                raise ValueError(
                    f"the {cell.family} staged cell must state the explicit "
                    "non-SM120 outcome: the by-name refusal, or the "
                    "device-derived admission the mh0 pipeline serves"
                )
            for model_type in cell.model_types:
                if model_type not in bundle_model_types:
                    raise ValueError(
                        f"the {cell.family} staged cell names model type "
                        f"{model_type!r}, which the selection policy exposes "
                        "through no bundle recipe"
                    )
        else:
            if cell.default == "":
                raise ValueError(
                    f"the {cell.family} non-staged cell must state its retained default"
                )
        staged_model_types.update(cell.model_types)
    missing = sorted(bundle_model_types - staged_model_types)
    if missing:
        raise ValueError(f"the LAMMPS staged table omits bundle model types {missing}")


def apply(document: str, generated: str) -> str:
    """Return ``document`` with its generated block replaced."""

    begin = document.find(BEGIN_MARKER)
    end = document.find(END_MARKER)
    if begin < 0 or end < 0 or end < begin:
        raise ValueError(f"the document has no {BEGIN_MARKER} ... {END_MARKER} block")
    if document.count(BEGIN_MARKER) != 1 or document.count(END_MARKER) != 1:
        raise ValueError("the document carries more than one generated block")
    return document[:begin] + generated + document[end + len(END_MARKER) + 1 :]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the document is current without writing it",
    )
    arguments = parser.parse_args(argv)
    current = DOCUMENT.read_text()
    expected = apply(current, render_matrix())
    if arguments.check:
        if current != expected:
            print(
                f"{DOCUMENT} is not current; run "
                "tools/generate_execution_support_matrix.py",
                file=sys.stderr,
            )
            return 1
        return 0
    if current != expected:
        DOCUMENT.write_text(expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
