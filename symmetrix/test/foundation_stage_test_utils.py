"""Test-local foundation-stage canaries, fixtures, and measured comparisons."""

from __future__ import annotations

import gc
import sys

import numpy as np
from ase import Atoms


def _pipeline_capture_model(
    atomic_numbers=(1, 8),
    channels=128,
    *,
    r0_hidden=64,
    readout_hidden=16,
    has_zbl=True,
    m0_stage=None,
):
    """The integrated two-layer model at the declared channel count.

    ``channels=128`` is the historical integrated fixture; the channel-delta
    second shape (96, C128-matching harmonics) passes ``channels=96`` and
    every payload/contract/expanded table is re-derived at that width.
    ``r0_hidden`` and ``readout_hidden`` are the compact R0 hidden width and
    the scalar readout hidden width; every table and contract field that
    carries the width follows them (R0 weights, the R0 ``radial_embedding``,
    the readout MLP weights, ``readout_2_hidden_size``). The defaults return
    the historical model. ``has_zbl=False`` returns the same model without
    the ZBL section (the extractor reads the ZBL parameters only while
    ``has_zbl`` is set).
    ``m0_stage`` replaces the stock M0 stage (the phase-C sensitive
    variant) before the fingerprint, monomials and contracts rebuild from
    it.
    """

    from symmetrix.mace_execution_contract import (
        make_standard_m0_contract,
        normalize_standard_r0_contract,
    )
    from test_foundation_pipeline_stages import (
        _compact_model,
        _coupled_stage,
        _expanded_m0,
        _expanded_m1,
        _fingerprint,
    )

    model = _compact_model(atomic_numbers, channels=channels)
    model.update(
        num_interactions=2,
        single_layer_readout=False,
        first_interaction_residual=False,
        readout_2_hidden_size=readout_hidden,
        has_zbl=has_zbl,
    )
    if has_zbl:
        model.update(
            zbl_a_exp=0.3,
            zbl_a_prefactor=0.4543,
            zbl_c=[0.1818, 0.5099, 0.2802, 0.02817],
            zbl_covalent_radii=[1.0] * 119,
            zbl_p=6,
        )
    for name, network in model["compact_radial"]["networks"].items():
        input_width, output_width = network["shape"]
        hidden_width = r0_hidden if name == "R0" else 64
        network["shape"] = [input_width, hidden_width, output_width]
        network["weights"] = [
            [
                0.01 * (1 + (input_index + hidden) % 3)
                if hidden == input_index % hidden_width
                else 0.0
                for input_index in range(input_width)
                for hidden in range(hidden_width)
            ],
            [
                0.02 * (1 + (hidden + output) % 5)
                if hidden == output % hidden_width
                else 0.0
                for hidden in range(hidden_width)
                for output in range(output_width)
            ],
        ]
    readout_first = [0.0] * (readout_hidden * channels)
    for hidden in range(readout_hidden):
        readout_first[hidden * channels + hidden % channels] = 0.4
    model["readout_2_weights_1"] = readout_first
    model["readout_2_weights_2"] = [0.4] * readout_hidden
    # Full-width coverage: the stock compact payload basis only makes input
    # components 0,1,2 observable.  Add a direct nonzero basis path for every
    # component 3..15 (through `_coupled_stage` so weights and stage
    # fingerprints stay canonical), recompute the payload fingerprint through
    # the production helper, and regenerate the expanded monomial/weight
    # tables BEFORE the M0 execution contract rebuild below.
    stages = model["foundation_pipeline"]["stages"]
    # An explicit ``m0_stage`` overrides the stock stage; the fingerprint,
    # the expanded monomials and the M0 execution contract below all
    # rebuild from whatever stage sits here.
    stages["M0"] = (
        m0_stage
        if m0_stage is not None
        else _coupled_stage(
            output_components=4,
            basis=[[0, 17, 1], [1, 0, 1], [2, 1, 1], [3, 2, 1]]
            + [[component % 4, component, 1] for component in range(3, 16)],
            species_count=len(atomic_numbers),
            channels=channels,
        )
    )
    stages["M1"] = _coupled_stage(
        output_components=1,
        basis=[[0, 17, 1]] + [[0, component, 1] for component in range(3, 16)],
        species_count=len(atomic_numbers),
        channels=channels,
    )
    # The fingerprint canonicalizes the payload without its own fingerprint
    # key; drop the stale value before recomputing.
    model["foundation_pipeline"].pop("fingerprint")
    model["foundation_pipeline"]["fingerprint"] = _fingerprint(
        model["foundation_pipeline"]
    )
    model["M0_monomials"], model["M0_weights"] = _expanded_m0(
        stages["M0"], species_count=len(atomic_numbers), channels=channels
    )
    model["M1_monomials"], model["M1_weights"] = _expanded_m1(
        stages["M1"], species_count=len(atomic_numbers), channels=channels
    )
    # Channel-delta fixtures must re-derive every contract identity.  The
    # stock C128 R0 paths otherwise retain a stale [128, 1] shape at C96;
    # generated-R0 admission correctly rejects that inconsistent contract.
    r0_contract = model["execution_contracts"]["R0"]
    r0_contract["radial_embedding"] = r0_hidden
    for path in r0_contract["paths"]:
        path["path_shape"] = [channels, 1]
    for key in ("generation_fingerprint", "fingerprint", "structure_fingerprint"):
        r0_contract.pop(key, None)
    model["execution_contracts"]["R0"] = normalize_standard_r0_contract(r0_contract)
    # Replacing the expanded M0 monomials leaves execution_contracts.M0 stale
    # for the retained capacity plan; rebuild it canonically from the
    # overwritten monomials instead of bypassing admission.
    model["execution_contracts"]["M0"] = make_standard_m0_contract(
        channels=channels,
        type_count=len(atomic_numbers),
        input_l_max=3,
        output_l_max=1,
        correlation=3,
        monomials=model["M0_monomials"],
    )
    return model


def _sensitive_m0_stage(species_count, channels):
    """M0 whose nonlinear path's adjoint is the linear terms' own order.

    The stock capture stage's only nonlinear term is the cube of three
    ~1e-3 inputs with a ~0.01 weight, so the reverse kernel's value-stack
    rebuild (the only place a stale ``a0`` row shows) contributes ~1e-6 of
    the linear terms and the two-layer tiled walk's phase-C defect is
    invisible on the capture model. This stage keeps the stock monomial
    structure and scales the cube's basis weight so the product path's
    adjoint -- weight times two ~1e-3 inputs, ~5e-7 at the stock weight --
    sits two orders above the linear terms' ~0.01: a stale ``a0`` row
    turns into an O(1) error of the learned force. Only the weight
    changes, so the executed kernel, its monomial extents and the M0 host
    plugin's cache identity all stay the stock model's.
    """

    from test_foundation_pipeline_stages import _coupled_stage, _fingerprint

    stage = _coupled_stage(
        output_components=4,
        basis=[[0, 17, 1], [1, 0, 1], [2, 1, 1], [3, 2, 1]]
        + [[component % 4, component, 1] for component in range(3, 16)],
        species_count=species_count,
        channels=channels,
    )
    # The cube rides basis index 0 (output 0 from value 17); scale its
    # weight (per species and channel, keeping the stock formula's shape)
    # so the product path dominates the adjoint.
    weights = [[list(row) for row in species_rows] for species_rows in stage["weights"]]
    for species_rows in weights:
        for channel in range(channels):
            species_rows[0][channel] *= 2.0e8
    stage["weights"] = weights
    # The fingerprint canonicalizes the stage without its own key, so drop
    # the stale value before recomputing exactly as the payload flow does.
    stage.pop("fingerprint", None)
    stage["fingerprint"] = _fingerprint(stage)
    return stage


def _prevalidate_model_projection(model_data, head=None):
    """Mirror enable_foundation_pipeline's head selection, then validate.

    enable_foundation_pipeline installs the ``select_prediction_head``
    projection, so model-level admission must judge that projected object,
    never the raw file JSON.  Returns the projection so focused tests can
    assert that a multi-head projection is the object validated.
    """

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )
    from symmetrix.prediction_heads import select_prediction_head

    projected = select_prediction_head(model_data, head)
    validate_foundation_pipeline_model(projected)
    return projected


def _calculator(model_path, *, stage_variants=None):
    import json
    from pathlib import Path

    from symmetrix import Symmetrix

    # Production admission order runs model-level validation BEFORE any
    # native evaluator exists ("reject unsupported native graphs before
    # target-specific compilation").  Refusing here first keeps a refused
    # construction from ever allocating the evaluator whose half-built
    # calculator would otherwise survive in the retained traceback of the
    # refusal -- the session-finalization gate would report exactly that as
    # a live-evaluator RuntimeError and pytest 9 would convert it into a
    # second wasxfail teardown report on the marked item.  The projection
    # mirrors enable_foundation_pipeline exactly: this helper constructs
    # with the Symmetrix default head, so prevalidation judges the
    # select_prediction_head output for that same head.
    _prevalidate_model_projection(json.loads(Path(model_path).read_text()))
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    refusal = None
    try:
        calculator.jit_operator_modules["foundation_pipeline"] = (
            enable_foundation_pipeline(
                calculator, model_path, stage_variants=stage_variants
            )
        )
        calculator.configure_direct_jit()
    except BaseException as exc:
        # A staged-install refusal (or any later construction failure) on an
        # admitted model must not leave a persistent native evaluator: drop
        # the evaluator (it may be fully or only partially constructed) and
        # reduce the refusal to its type-and-message text.  Pytest retains
        # strict-xfail tracebacks until session finalization, and production
        # frame locals along the install path (for example
        # install_foundation_staged_bundle's evaluator handle) root the
        # evaluator while those frames are alive; Python 3.12 frame-local
        # writes cannot reach them.  Leaving the except block drops the
        # exception and its traceback; only after a full collection is a
        # fresh exception of the original type raised, carrying
        # "Type: message", so a retained report -- and --runxfail's
        # --tb=line output -- still names the real refusal while keeping no
        # evaluator alive.  A Symmetrix constructor failure has no
        # calculator handle to clean up at all, so that residual stays
        # documented here rather than being wrapped in ineffective cleanup.
        refusal_type = type(exc)
        refusal = refusal_type.__name__ + ": " + str(exc)
        calculator.evaluator = None
    if refusal is not None:
        gc.collect()
        raise refusal_type(refusal)
    return calculator


def _water_atoms():
    return Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _wide_dimer_atoms():
    # Second water sits 4.7 A above the first: cross pairs are candidate edges
    # (neighbor cutoff 5.0 A) but outside the 4.5 A foundation cutoff, so the
    # active compact count is strictly below the candidate count.
    first = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    second = [[x, y, z + 4.7] for x, y, z in first]
    return Atoms(
        "O2H4",
        positions=first + second,
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _require_pipeline_cursor():
    """Skip when the loaded native build lacks the public cursor bindings."""

    import pytest

    from symmetrix import symmetrix as native

    if not hasattr(native, "_make_foundation_pipeline_cursor"):
        pytest.skip("requires the native public pipeline cursor bindings")


def _open_pipeline_session(
    model_path,
    atoms,
    cache_root,
    *,
    monkeypatch,
    target=None,
    variants=None,
    edge_tile=None,
    profile=None,
):
    """Prepare one public ``PipelineSession`` with test-scoped native policy.

    ``Pipeline`` is the approved public seam for source overrides, but its
    artifact preparation derives stage variants, the launch edge tile, and the
    kernel profile from the registry rather than from a caller argument.  The
    native loader also requires an override source to declare the same variant
    as its bundle request, so an override cannot select a different variant.
    Tests therefore inject the same policy the calculator path receives
    through ``enable_foundation_pipeline`` at the production resolution seam
    for the duration of preparation only.  Everything observed afterwards is
    the public session API.
    """

    from symmetrix.pipeline import Pipeline

    if target is None:
        from symmetrix import symmetrix as native
        from symmetrix.pipeline_artifacts import _loaded_pipeline_target

        if not native._kokkos_is_initialized():
            native._init_kokkos()
        target = _loaded_pipeline_target()
    pipeline = Pipeline(
        model_path,
        target=target,
        precision="float32",
        cache_root=cache_root,
    )
    if variants is None and edge_tile is None and profile is None:
        return pipeline.prepare(atoms)
    from symmetrix import foundation_pipeline_artifact as artifact_module
    from symmetrix.foundation_pipeline_source import FoundationStageRegistry

    original = artifact_module.resolve_foundation_stage_set
    with monkeypatch.context() as patch:
        if variants is not None:
            table = dict(variants)
            patch.setattr(
                FoundationStageRegistry,
                "DEFAULT_STAGE_VARIANTS",
                property(lambda self: dict(table)),
            )
            patch.setattr(
                FoundationStageRegistry,
                "HOST_STAGE_VARIANTS",
                property(lambda self: dict(table)),
            )

        def _forced(*args, **kwargs):
            if edge_tile is not None:
                kwargs["edge_tile"] = edge_tile
            if profile is not None:
                kwargs["profile"] = profile
            return original(*args, **kwargs)

        patch.setattr(artifact_module, "resolve_foundation_stage_set", _forced)
        return pipeline.prepare(atoms)


def _assert_pipeline_field_match(
    reference, development, field, *, output_tolerances=None
):
    """Compare one public session field under the requested policy.

    With no ``output_tolerances`` the native same-source declared policy
    applies (bitwise forward fields, measured reverse fields).  Passing one
    field's ``{"atol", "rtol"}`` policy selects an explicit cross-variant
    tolerance instead, as the former host variant parity did.
    """

    from symmetrix.pipeline_compare import compare_state

    overrides = None if output_tolerances is None else {field: dict(output_tolerances)}
    report = compare_state(
        reference,
        development,
        fields=[field],
        output_tolerances=overrides,
    )
    assert report.structural_errors == (), report.structural_errors
    if output_tolerances is not None:
        assert report.fields[field]["policy_source"] == "override"
    assert report.failing_fields == (), report.failing_fields
    assert report.ok is True
    return report


def _foundation_pipeline_profile(stage_variants):
    """Select the closed native profile implied by explicit stage variants."""

    if stage_variants and any(
        variant == "upstream_v03" for variant in stage_variants.values()
    ):
        from symmetrix.foundation_pipeline_stages import FOUNDATION_STAGE_PROFILE_V3

        return FOUNDATION_STAGE_PROFILE_V3
    return None


def enable_foundation_pipeline(
    calculator,
    model_path,
    *,
    stage_variants=None,
    edge_tile=64,
    debug_plan="mh0-direct-capacity-retained",
):
    """Configure the native pipeline without the retired calculator kwargs."""

    import json

    from symmetrix.prediction_heads import select_prediction_head
    from symmetrix.staged_bundle import install_foundation_staged_bundle

    with open(model_path, encoding="utf-8") as stream:
        model_data = json.load(stream)
    model_data = select_prediction_head(model_data, calculator.head)
    # The deferred direct constructor has not derived the low-memory request
    # yet, so update it with the native route before JIT configuration.
    native_profile = "speed" if debug_plan == "mh0-direct-speed" else "capacity"
    calculator.execution_profile = native_profile
    calculator.low_memory_request = native_profile == "capacity"
    return install_foundation_staged_bundle(
        calculator,
        model_data=model_data,
        stage_variants=stage_variants,
        compile_policy="prepare-on-miss",
        profile=_foundation_pipeline_profile(stage_variants),
        edge_tile=edge_tile,
        debug_plan=debug_plan,
    )


def _f32_ordered_int64(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("ULP distance requires finite float32 values")
    bits = values.view(np.int32).astype(np.int64) & np.int64(0xFFFFFFFF)
    return np.where(
        bits >= np.int64(0x80000000),
        np.int64(0x80000000) - (bits & np.int64(0x7FFFFFFF)),
        np.int64(0x80000000) + bits,
    )


def _r_ulp_distance(reference, candidate):
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    distance = np.abs(
        _f32_ordered_int64(reference) - _f32_ordered_int64(candidate)
    ).astype(np.float64)
    return np.where(reference == candidate, 0.0, distance)


_REL_SCALE_FLOOR = np.float64(1.0e-30)


def _r_compare_measured(reference, candidate, policy, label):
    """Apply the source registry's measured abs/rel/ULP atomic policy."""

    reference32 = np.ascontiguousarray(reference, dtype=np.float32)
    candidate32 = np.ascontiguousarray(candidate, dtype=np.float32)
    if not np.all(np.isfinite(reference32)) or not np.all(np.isfinite(candidate32)):
        raise ValueError(f"{label}: atomic outputs must be finite")
    reference64 = reference32.astype(np.float64)
    candidate64 = candidate32.astype(np.float64)
    spread = np.abs(candidate64 - reference64)
    if np.any(spread > np.float64(policy["max_abs"])):
        raise ValueError(f"{label}: absolute spread exceeds the measured policy")
    scale = np.maximum(np.abs(reference64), np.abs(candidate64))
    meaningful = scale >= _REL_SCALE_FLOOR
    if np.any((spread > np.float64(policy["max_rel"]) * scale) & meaningful):
        raise ValueError(f"{label}: relative spread exceeds the measured policy")
    ulp_distance = _r_ulp_distance(reference32, candidate32)
    ulp_excess = (ulp_distance > np.float64(policy["max_ulp"])) & meaningful
    if np.any(ulp_excess):
        advisory = policy.get("ulp_enforcement") == "advisory"
        detail = (
            f"{np.count_nonzero(ulp_excess)} elements exceed max_ulp="
            f"{policy['max_ulp']:.3g} (max distance "
            f"{float(ulp_distance[ulp_excess].max()):.3g})"
        )
        if advisory:
            print(
                f"WARNING: {label}: ULP distance exceeds the measured "
                f"policy (advisory): {detail}",
                file=sys.stderr,
            )
        else:
            raise ValueError(
                f"{label}: ULP distance exceeds the measured policy: {detail}"
            )
