"""Family declaration for compact MACE, MACEField, and MACELES models.

The entry is discovered by the family registry from this module's
``_family`` suffix, so the basename and the exported constant are the whole
declaration surface.  Detection, evaluators, the model variant that routes
without an R1 specialization, the R1 contract, the lazy symbols for the
family's schema, extractor, generators, artifact adapters, and native
capability query, and the staged execution surface with its option table all
live here and nowhere else; the execution-mode vocabulary the compact frontend
resolves is shared by every family it serves and is declared beside the
registry's data model instead.
"""

from __future__ import annotations

from typing import Any, Mapping

from .family_registry import (
    ArtifactAdapter,
    CapabilityDeclaration,
    COMPACT_MODE_VOCABULARY,
    ContractDeclaration,
    Detection,
    EvaluatorSurface,
    EvaluatorVariant,
    FamilyEntry,
    Routing,
    StagedDeclaration,
    StagedOption,
    Symbol,
    Variant,
)
from .staged_options import validate_autotune, validate_r1_schedule

# The MH-0 state-storage policies the staged surface accepts, in the same
# spelling the native evaluator's predicate reads.
_MH0_STATE_POLICIES = frozenset(("full-retention-v1", "reuse-adjoints-v1"))
_MH0_TILE_MODES = frozenset(("untiled", "tile-v3", "tile-v4"))


def _is_single_layer_compact_model(model_data: Mapping[str, Any]) -> bool:
    """Return whether an MH-0 model carries the single-layer invariant readout.

    The readout variant is declared for the compact model type itself: a field
    variant that carries the flag keeps its R1 specialization, which is the
    routing the frontend applied before this declaration existed.
    """

    return model_data.get("model_type", "MACE") == "MACE" and bool(
        model_data.get("single_layer_readout")
    )


def _validate_state_policy(policy: Any) -> Any:
    """Normalize the MH-0 state-storage policy request.

    ``None`` means unset: the frontend keeps its own default (the staged route
    reuses dead forward tensors through its native predicate when its
    admission conditions hold).  Any other value must name a declared policy,
    and the message is the one the calculator raises for that rejection.
    """

    if policy is None:
        return None
    if not isinstance(policy, str) or policy not in _MH0_STATE_POLICIES:
        choices = ", ".join(repr(value) for value in sorted(_MH0_STATE_POLICIES))
        raise ValueError(f"execution_mh0_state_policy must be one of {choices}.")
    return policy


def _validate_stage_variants(stage_variants: Any) -> Any:
    """Normalize the per-stage variant request.

    ``None`` means unset, so the frontend resolves the policy recipe's own
    variant map.  A request must be a mapping, which is the check the staged
    bundle loader applies before it narrows the map to the model's stages.
    """

    if stage_variants is None:
        return None
    if not isinstance(stage_variants, Mapping):
        raise ValueError("stage_variants must be a mapping of stage names to variants")
    return stage_variants


def _validate_compile_policy(compile_policy: Any) -> Any:
    """Return the requested compile policy unchanged.

    A cell's compile policy is its own declaration -- ``prepare-on-miss``,
    ``package-only``, or ``none`` -- and the loader that admits the stage set
    owns the refusal of a policy that forbids compilation, so no second
    accepted set is restated here.
    """

    return compile_policy


def _validate_policy_cell(policy_cell: Any) -> Any:
    """Return the requested policy cell identity unchanged.

    The cell id is a diagnostic and cache label the frontend already
    resolved; validating it here would restate the policy tables.
    """

    return policy_cell


def _validate_deterministic(deterministic: Any) -> Any:
    """Normalize the deterministic-overlay switch."""

    if not isinstance(deterministic, bool):
        raise ValueError("execution_deterministic must be a bool.")
    return deterministic


def _validate_tile_mode(mode: Any) -> str:
    """Normalize the MH-0 staged tiling mode request."""

    if not isinstance(mode, str) or mode not in _MH0_TILE_MODES:
        choices = ", ".join(repr(value) for value in sorted(_MH0_TILE_MODES))
        raise ValueError(f"tile_mode must be one of {choices}.")
    return mode


def _validate_tile_atoms(tile_atoms: Any) -> int:
    """Normalize the tile-v4 owned-atoms-per-tile request."""

    if tile_atoms is None:
        return 0
    if (
        isinstance(tile_atoms, bool)
        or not isinstance(tile_atoms, int)
        or tile_atoms < 0
    ):
        raise ValueError(
            "tile_atoms must be a non-negative integer "
            "(0 selects automatic tile planning)."
        )
    return tile_atoms


def _validate_memory_budget_bytes(budget: Any) -> int:
    """Normalize the tile-v4 workspace memory budget request."""

    if budget is None:
        return 0
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(
            "memory_budget_bytes must be a non-negative integer "
            "(0 leaves the tile budget unset)."
        )
    return budget


# The staged execution surface this family publishes.  The symbols name the
# foundation cursor's own entry points lazily, so importing this declaration
# never imports the pipeline, artifact, or stage modules; the option table
# states every knob the surface accepts and the validator that normalizes it.
MH0_STAGED = StagedDeclaration(
    cursor_family="foundation",
    stage_sequence=Symbol("foundation_pipeline_stages", "foundation_stage_order"),
    stage_specs=Symbol("foundation_pipeline_source", "load_foundation_stage_registry"),
    resolve_stage_set=Symbol(
        "foundation_pipeline_artifact", "resolve_foundation_stage_set"
    ),
    prepare_stage_artifact=Symbol(
        "foundation_pipeline_artifact", "prepare_foundation_stage_artifact"
    ),
    prepare_artifacts=Symbol("pipeline_artifacts", "prepare_foundation_artifacts"),
    target_records=Symbol("foundation_pipeline_artifact", "_cuda_identity_record"),
    options=(
        StagedOption(
            name="state_policy",
            default=None,
            validate=_validate_state_policy,
            alias="execution_mh0_state_policy",
        ),
        # The admission knobs the staged route accepts today and the session
        # surface gains: ``stage_variants``, ``compile_policy``, and
        # ``policy_cell`` have no calculator keyword, so no retired spelling
        # to alias; ``deterministic`` retires ``execution_deterministic``.
        StagedOption(
            name="autotune",
            default=False,
            validate=validate_autotune,
        ),
        StagedOption(
            name="r1_schedule",
            default="auto",
            validate=validate_r1_schedule,
        ),
        StagedOption(
            name="stage_variants",
            default=None,
            validate=_validate_stage_variants,
        ),
        StagedOption(
            name="compile_policy",
            default="prepare-on-miss",
            validate=_validate_compile_policy,
        ),
        StagedOption(
            name="policy_cell",
            default=None,
            validate=_validate_policy_cell,
        ),
        StagedOption(
            name="deterministic",
            default=False,
            validate=_validate_deterministic,
            alias="execution_deterministic",
        ),
        StagedOption(
            name="tile_mode",
            default="untiled",
            validate=_validate_tile_mode,
        ),
        StagedOption(
            name="tile_atoms",
            default=0,
            validate=_validate_tile_atoms,
        ),
        StagedOption(
            name="memory_budget_bytes",
            default=0,
            validate=_validate_memory_budget_bytes,
        ),
    ),
)


FAMILY_ENTRY = FamilyEntry(
    key="MACE",
    # The compact frontend resolved the nonlinear family first, then this one.
    precedence=1,
    detection=Detection(model_types=("MACE", "MACELES", "MACEField")),
    evaluators=(
        EvaluatorVariant(
            kokkos=True,
            precision="float64",
            class_name="MACEKokkos",
            model_types=("MACE", "MACEField"),
        ),
        EvaluatorVariant(
            kokkos=True,
            precision="float32",
            class_name="MACEKokkosFloat",
            model_types=("MACE", "MACEField"),
        ),
        EvaluatorVariant(
            kokkos=True,
            precision="float64",
            class_name="MACELESKokkos",
            model_types=("MACELES",),
        ),
        EvaluatorVariant(
            kokkos=True,
            precision="float32",
            class_name="MACELESKokkosFloat",
            model_types=("MACELES",),
        ),
    ),
    modes=COMPACT_MODE_VOCABULARY,
    # The one routing: ``direct`` runs the prepared factorized plan and needs a
    # qualified generated artifact.  It reduces stress.
    routings=(Routing(key="direct", native_mode="direct", surface="prepared"),),
    schema=Symbol("mace_execution_contract"),
    extractor=Symbol("extract_mace_data", "extract_mace_data"),
    contract=ContractDeclaration(
        builder=Symbol("mace_execution_contract", "normalize_jit_r1_contract"),
        json_key="R1",
        specialization="r1",
    ),
    generated_contract=ContractDeclaration(
        builder=Symbol("mace_execution_contract", "normalize_jit_r1_contract"),
        json_key="R1",
        specialization="r1",
    ),
    codegen=(
        Symbol("mace_jit_codegen"),
        Symbol("mace_jit_operator_codegen"),
    ),
    adapters=(
        Symbol("mace_jit_host_artifact"),
        Symbol("mace_jit_device_artifact"),
        Symbol("mace_jit_operator_artifact"),
    ),
    # The direct routing runs a prepared artifact, so it declares the entry
    # point that prepares one per execution target: the factorized host plugin
    # for the host target, and the same device entry point for the CUDA and HIP
    # targets, which derives the active backend from the evaluator's own device
    # execution environment.  The frontend hands the evaluator the prepared
    # library positionally -- ``_load_jit_host_plugin(path)`` and
    # ``_load_jit_cuda_plugin(path, ...)`` -- and reads the published identity
    # back off the evaluator (``jit_host_plugin_artifact_id`` and
    # ``jit_cuda_plugin_artifact_id``), so neither adapter declares an evaluator
    # or identity keyword.  The reference routing runs the whole-evaluator entry
    # point and declares no artifact at all.
    artifacts=(
        ArtifactAdapter(
            routing="direct",
            target="host",
            prepare=Symbol("mace_jit_host_artifact", "prepare_jit_host_artifact"),
        ),
        ArtifactAdapter(
            routing="direct",
            target="cuda",
            prepare=Symbol("mace_jit_device_artifact", "prepare_jit_device_artifact"),
            manifest_path="manifest_path",
        ),
        ArtifactAdapter(
            routing="direct",
            target="hip",
            prepare=Symbol("mace_jit_device_artifact", "prepare_jit_device_artifact"),
            manifest_path="manifest_path",
        ),
    ),
    capabilities=CapabilityDeclaration(family="MH-0 compact model"),
    variants=(Variant(key="single_layer", matches=_is_single_layer_compact_model),),
    # The evaluator surface the compact frontend reads.  Every method is named
    # once here, so a frontend that has committed to a mode fails with the
    # missing method instead of silently evaluating through a slower path, and
    # the sites that choose between two admitted policies ask the same
    # declaration instead of probing the evaluator.  The mode handshake and the
    # prepared and field-coupled surfaces are the evaluator's work; the reduced
    # surfaces are the whole-evaluator entry points every routing can reach.
    surfaces=(
        EvaluatorSurface(
            key="mode_handshake",
            methods=("set_streamed_edges",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="mace_les_geometry",
            methods=("_set_les_geometry",),
            kokkos=True,
            model_types=("MACELES",),
        ),
        EvaluatorSurface(
            key="prepared",
            methods=("_prepare_factorized_graph", "_compute_prepared_factorized"),
            readiness=("portable", "generated"),
            kokkos=True,
        ),
        # The weight-aware packet surface the alchemical execution of this
        # family's ``direct`` routing requires.  The frontend requires it by
        # name when a caller asks for alchemical mixing, so a backend without it
        # fails naming the missing method instead of evaluating through an
        # unweighted path.  Only the publishing entry point is bound: the
        # ``alchemical_weights_active`` query is a state property the suites read
        # for diagnostics, not a method the frontend calls.
        EvaluatorSurface(
            key="alchemical",
            methods=("_set_alchemical_weights",),
            readiness=("portable", "generated"),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_graph",
            methods=("_prepare_factorized_graph",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_positions",
            methods=("_compute_prepared_factorized_positions",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_geometry",
            methods=("_prepare_factorized_geometry",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_shift_geometry",
            methods=("_prepare_factorized_shift_geometry",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_fractional_geometry",
            methods=("_prepare_factorized_fractional_geometry",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_cell_update",
            methods=("_update_factorized_cell",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_field",
            methods=("_prepare_factorized_graph", "_compute_prepared_factorized_field"),
            readiness=("portable", "generated"),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_field_positions",
            methods=("_compute_prepared_factorized_positions_field",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared_field_response",
            methods=("_compute_prepared_factorized_field_response",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="reduced",
            methods=("compute_node_energies_forces",),
        ),
        EvaluatorSurface(
            key="reduced_field",
            methods=("compute_node_energies_forces_field",),
        ),
        EvaluatorSurface(
            key="reduced_stress",
            methods=("_reduce_stress",),
            kokkos=True,
        ),
    ),
    staged=MH0_STAGED,
)
