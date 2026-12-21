"""Family declaration for the nonlinear compact models (MH-1).

The entry is discovered by the family registry from this module's ``_family``
suffix.  The family is detected by its own model type, admits only the
generated node-program contract, refuses the serial float32 form its serial
evaluator cannot serve, and shares the compact frontend's execution-mode
vocabulary, which the family registry declares beside its data model.  It also
declares the MH-1 staged execution surface and its option table, which the
polar family mounts unchanged instead of restating.
"""

from __future__ import annotations

from typing import Any

from .family_registry import (
    COMPACT_MODE_VOCABULARY,
    ArtifactAdapter,
    CapabilityDeclaration,
    ContractDeclaration,
    Detection,
    EvaluatorSurface,
    EvaluatorVariant,
    FamilyEntry,
    Routing,
    StagedDeclaration,
    StagedOption,
    Symbol,
)

# Both compact families share one frontend and therefore one vocabulary; the
# entry still declares it, so a consumer reads the accepted spellings from the
# family it detected instead of from the frontend it happens to run inside.

# The MH-1 staged surface's accepted values, in the spelling the frontend and
# the native walk read today.
_MH1_PIPELINE_WALKS = ("native", "python")
_MH1_NODE_STATE_POLICIES = frozenset(
    (
        "full-retention-v1",
        "recompute-v1",
        "reuse-adjoints-v1",
        "retain-interaction-v1",
    )
)
_MH1_NODE_ARENA_POLICIES = frozenset(("throughput-v1", "capacity-v1"))
_MH1_TILE_MODES = frozenset(("untiled", "tiled", "tile-v4"))
_MH1_L0_ROUTES = frozenset(("auto", "legacy"))


def _validate_pipeline_walk(policy: Any) -> Any:
    """Normalize the bundle path's evaluation walk request.

    ``None`` means unset: the frontend keeps its own precedence (an explicit
    argument, then ``SYMMETRIX_MH1_WALK``, then the native composition pair),
    which is why an unset request is not resolved here.
    """

    if policy is None:
        return None
    if not isinstance(policy, str) or policy not in _MH1_PIPELINE_WALKS:
        raise ValueError(
            f"mh1_pipeline_walk must be one of {list(_MH1_PIPELINE_WALKS)}; "
            f"got {policy!r}."
        )
    return policy


def _validate_node_state_policy(policy: Any) -> Any:
    """Normalize the staged workspace's node-state policy request."""

    if not isinstance(policy, str) or policy not in _MH1_NODE_STATE_POLICIES:
        choices = ", ".join(repr(value) for value in sorted(_MH1_NODE_STATE_POLICIES))
        raise ValueError(f"execution_mh1_node_state_policy must be one of {choices}.")
    return policy


def _validate_node_arena_policy(policy: Any) -> Any:
    """Normalize the transient node-arena policy request."""

    if not isinstance(policy, str) or policy not in _MH1_NODE_ARENA_POLICIES:
        choices = ", ".join(repr(value) for value in sorted(_MH1_NODE_ARENA_POLICIES))
        raise ValueError(f"execution_mh1_node_arena_policy must be one of {choices}.")
    return policy


def _validate_tile_mode(mode: Any) -> Any:
    """Normalize the staged node-tiling mode request."""

    if not isinstance(mode, str) or mode not in _MH1_TILE_MODES:
        choices = ", ".join(repr(value) for value in sorted(_MH1_TILE_MODES))
        raise ValueError(f"execution_mh1_tile_mode must be one of {choices}.")
    return mode


def _validate_tile_rows(rows: Any) -> Any:
    """Normalize the staged tile grid's row count request."""

    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(
            "execution_mh1_tile_rows must be a non-negative integer "
            "(0 selects from the device window)."
        )
    return rows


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


def _validate_l0_route(route: Any) -> Any:
    """Normalize the staged layer-0 route request."""

    if not isinstance(route, str) or route not in _MH1_L0_ROUTES:
        choices = ", ".join(repr(value) for value in sorted(_MH1_L0_ROUTES))
        raise ValueError(f"execution_mh1_l0_route must be one of {choices}.")
    return route


def _validate_scratch_budget_bytes(budget: Any) -> Any:
    """Normalize the compact-phi workspace budget request."""

    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 0
    ):
        raise ValueError(
            "execution_mh1_scratch_budget_bytes must be a non-negative integer "
            "or None."
        )
    return budget


# The MH-1 staged execution surface.  The symbols name the MH-1 bundle's own
# entry points lazily, so importing this declaration never imports the
# pipeline, artifact, or stage modules.  The polar family mounts this same
# declaration unchanged rather than restating it.
MH1_STAGED = StagedDeclaration(
    cursor_family="mh1",
    stage_sequence=Symbol("mh1_pipeline_stages", "mh1_stage_order"),
    # The MH1 registry is this module's own stage table and spec accessor, so
    # the loader returns it as one object; the sequence is native data, so no
    # source-root stage module is loaded as the foundation registry does.
    stage_specs=Symbol("mh1_pipeline_stages", "mh1_stage_specs"),
    resolve_stage_set=Symbol("mh1_pipeline_artifact", "resolve_mh1_stage_set_bundle"),
    prepare_stage_artifact=Symbol(
        "mh1_pipeline_artifact", "prepare_mh1_pipeline_stage_artifact"
    ),
    prepare_artifacts=Symbol("pipeline_artifacts", "prepare_mh1_artifacts"),
    # The MH-1 stage-set policy binds the same CUDA runtime identity fields the
    # foundation policy binds, so both cursor families name one helper.
    target_records=Symbol("foundation_pipeline_artifact", "_cuda_identity_record"),
    options=(
        StagedOption(
            name="pipeline_walk",
            default=None,
            validate=_validate_pipeline_walk,
            alias="mh1_pipeline_walk",
        ),
        StagedOption(
            name="node_state_policy",
            default="full-retention-v1",
            validate=_validate_node_state_policy,
            alias="execution_mh1_node_state_policy",
        ),
        StagedOption(
            name="node_arena_policy",
            default="throughput-v1",
            validate=_validate_node_arena_policy,
            alias="execution_mh1_node_arena_policy",
        ),
        StagedOption(
            name="tile_mode",
            default="untiled",
            validate=_validate_tile_mode,
            alias="execution_mh1_tile_mode",
        ),
        StagedOption(
            name="tile_rows",
            default=0,
            validate=_validate_tile_rows,
            alias="execution_mh1_tile_rows",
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
        StagedOption(
            name="l0_route",
            default="auto",
            validate=_validate_l0_route,
            alias="execution_mh1_l0_route",
        ),
        StagedOption(
            name="scratch_budget_bytes",
            default=None,
            validate=_validate_scratch_budget_bytes,
            alias="execution_mh1_scratch_budget_bytes",
        ),
    ),
)

FAMILY_ENTRY = FamilyEntry(
    key="MACE_Nonlinear",
    # The compact frontend resolved this family before the compact model family.
    precedence=0,
    detection=Detection(model_types=("MACE_Nonlinear",)),
    evaluators=(
        EvaluatorVariant(
            kokkos=True,
            precision="float64",
            class_name="MACENonlinearKokkos",
            declared_error=(
                "This Symmetrix build does not provide the requested "
                "native MACE_Nonlinear Kokkos evaluator."
            ),
        ),
        EvaluatorVariant(
            kokkos=True,
            precision="float32",
            class_name="MACENonlinearKokkosFloat",
            declared_error=(
                "This Symmetrix build does not provide the requested "
                "native MACE_Nonlinear Kokkos evaluator."
            ),
        ),
    ),
    # The serial MH-1 evaluator required float64, and its removal retires that
    # restriction with it: both Kokkos precisions serve the family, so no
    # precision and execution space is refused by contract.
    modes=COMPACT_MODE_VOCABULARY,
    routings=(Routing(key="direct", native_mode="direct", surface="prepared"),),
    schema=Symbol("mace_nonlinear_execution_contract"),
    extractor=Symbol("extract_mace_nonlinear", "extract_mace_nonlinear_data"),
    contract=ContractDeclaration(
        builder=Symbol(
            "mace_nonlinear_execution_contract", "make_execution_mh1_contract"
        ),
        validator=Symbol(
            "mace_nonlinear_execution_contract",
            "validate_execution_mh1_v4_contract_for_model",
        ),
        json_key="MH1_UVU",
        specialization="mh1",
    ),
    generated_contract=ContractDeclaration(
        builder=Symbol(
            "mace_nonlinear_execution_contract", "make_execution_mh1_contract"
        ),
        validator=Symbol(
            "mace_nonlinear_execution_contract",
            "validate_execution_mh1_v4_contract_for_model",
        ),
        json_key="MH1_UVU",
        specialization="mh1",
    ),
    # The nonlinear generator owns interaction, conditioning, gates,
    # product-linear/skip/readout, and their reverse phases. Every product
    # contraction crosses the canonical, type-agnostic M0/M1 boundary and is
    # emitted only by the ordinary generated-operator codegen.
    codegen=(
        Symbol("mace_nonlinear_jit_codegen"),
        Symbol("generated_operator_codegen"),
    ),
    # The full staged plugin and each canonical product module resolve
    # independently. A prebuilt M0/M1 module does not make the model-specific
    # MH-1 plugin prebuilt; diagnostics must preserve both origins.
    adapters=(
        Symbol("jit", "prepare_jit_artifact"),
        Symbol("mace_jit_operator_artifact"),
    ),
    # The direct routing runs a prepared artifact.  The shared JIT entry point
    # takes rendered source, and the MH-1 host plugin's source is rendered from
    # the model's staged node contract by this family's own code generator, so
    # the family declares its own host entry point instead.  The frontend hands
    # the evaluator the prepared library positionally through
    # ``_load_jit_mh1_host_plugin_v7(path)`` -- the binding declares no keyword
    # for it -- and reads the published identity back off the evaluator
    # (``jit_mh1_host_plugin_artifact_id``), so neither an evaluator keyword nor
    # an identity keyword is declared.  MH-1 declares no device adapter: its
    # generated CUDA and HIP modules are rendered against the device plan during
    # calculator construction, not prepared from a model file. The common
    # M0/M1 modules still use the operator adapter declared above.
    artifacts=(
        ArtifactAdapter(
            routing="direct",
            target="host",
            prepare=Symbol("mace_nonlinear_jit_artifact", "prepare_mh1_host_artifact"),
            manifest_path="manifest_path",
        ),
    ),
    capabilities=CapabilityDeclaration(family="mace-nonlinear"),
    # MH-1 shares the compact frontend, so it declares the same surface keys
    # with the methods its own evaluator binds: it has no field coupling, no
    # fractional geometry, and no all-interactions block.  The mode handshake
    # and the prepared surfaces are the evaluator's work; the reduced surface is
    # the whole-evaluator entry point every routing can reach.
    surfaces=(
        EvaluatorSurface(
            key="mode_handshake",
            methods=("set_streamed_edges",),
            kokkos=True,
        ),
        EvaluatorSurface(
            key="prepared",
            methods=("_prepare_factorized_graph", "_compute_prepared_factorized"),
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
            key="reduced",
            methods=("compute_node_energies_forces",),
        ),
        EvaluatorSurface(
            key="reduced_stress",
            methods=("_reduce_stress",),
            kokkos=True,
        ),
    ),
    staged=MH1_STAGED,
)
