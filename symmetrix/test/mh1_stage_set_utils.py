"""Test-only MH1 stage-set preparation through the retained native path.

The resolver and loader below are the production seams the calculator and the
LAMMPS pair style use: native per-stage resolution, source-keyed lookup and
compile, then the kind-5 bundle loader. Tests use this helper instead of the
retired request/manifest transport.
"""

from __future__ import annotations

# Official checkpoint betas (omat_pbe): the values the density finite-difference
# oracle and the nonzero-density reverse controls use, so test models carry
# production betas where the qualified model is gated at ``beta == 0``.
DENSITY_BETAS = (0.0788, 0.0624)


def device_stage_target():
    """The staged target the loaded backend derives, exactly as production does.

    A suite that names an architecture here asserts the derivation instead of
    following it: it passes on that one device and refuses every other one,
    which is neither the release rule nor a property of the route. Delegate to
    the resolver so a test can never disagree with the route it drives.
    """

    from symmetrix.pipeline_artifacts import _loaded_pipeline_target

    return _loaded_pipeline_target()


def prepare_mh1_stage_set(
    model_data,
    *,
    target="host",
    cache_root=None,
    evaluator=None,
    stage_variants=None,
    compile_policy="prepare-on-miss",
    package_roots=(),
    requested_roots=(),
    model_identity=None,
    precision="float32",
):
    """Resolve the MH1 stage set, and load it when an evaluator is given.

    Returns the resolver's per-stage records, the executor bundle manifest, and
    the packet/model extents. A non-ready selection raises: the caller asked
    for a complete staged set.
    """

    from symmetrix.mace_nonlinear_execution_contract import (
        make_execution_mh1_v4_contract,
    )
    from symmetrix.mh1_pipeline_artifact import resolve_mh1_stage_set_bundle
    from symmetrix.mh1_pipeline_topology import (
        load_mh1_pipeline_bundle,
        mh1_model_extents,
        mh1_packet_extents,
        mh1_pipeline_artifact_stages,
        mh1_pipeline_bundle_json,
    )

    contract = make_execution_mh1_v4_contract(model_data)
    packet_extents = mh1_packet_extents(contract)
    model_extents = mh1_model_extents(model_data)
    selection = resolve_mh1_stage_set_bundle(
        model_data,
        evaluator=evaluator,
        target=target,
        compile_policy=compile_policy,
        stage_variants=stage_variants,
        model_identity=model_identity,
        cache_root=cache_root,
        package_roots=package_roots,
        requested_roots=requested_roots,
        precision=precision,
    )
    if selection["status"] != "ready":
        raise RuntimeError(
            selection.get("reason") or "the MH1 stage set did not resolve"
        )
    outcomes = selection["lookup"]["outcomes"]
    records = {item["stage"]: dict(item["record"]) for item in outcomes}
    pending = {
        item["stage"]: item["reason"]
        for item in outcomes
        if item["status"] == "pending"
    }
    stage_requests = []
    for stage in mh1_pipeline_artifact_stages():
        record = dict(records[stage])
        record.setdefault(
            "artifact_sha256",
            record.get("so_sha256") or record.get("cubin_sha256"),
        )
        stage_requests.append(record)
    bundle = mh1_pipeline_bundle_json(packet_extents, stage_requests)
    if evaluator is not None:
        load_mh1_pipeline_bundle(evaluator, bundle, packet_extents, model_extents)
    return {
        "status": selection["status"],
        "source": selection["source"],
        "stages": records,
        "pending": pending,
        "bundle": bundle,
        "packet_extents": packet_extents,
        "model_extents": model_extents,
        "selection": selection,
    }
