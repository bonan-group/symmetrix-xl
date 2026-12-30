from __future__ import annotations

import hashlib
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from symmetrix.foundation_pipeline_contract import _fingerprint
from symmetrix.foundation_pipeline_export import _export_foundation_pipeline_impl
from symmetrix.foundation_pipeline_contract import validate_foundation_pipeline


def _stage(*, input_components=4, output_components=4, weight=0.25, channels=2):
    return {
        "input_components": input_components,
        "output_components": output_components,
        "value_count": input_components,
        "products": [],
        "coefficients": [],
        "basis": [[0, 0, output_components]],
        "weights": [
            [[weight + 0.5 * species + 0.125 * channel for channel in range(channels)]]
            for species in range(2)
        ],
        "input_irreps": f"{input_components}x0e",
        "output_irreps": f"{output_components}x0e",
    }


class _Channels:
    def count(self, value):
        assert value == "0e"
        return 2


def _product(label, correlation=3):
    contractions = SimpleNamespace(
        label=label, contractions=[SimpleNamespace(correlation=correlation)]
    )
    return SimpleNamespace(label=label, symmetric_contractions=contractions)


def _single_layer_model():
    return SimpleNamespace(
        interactions=[object()],
        products=[_product("interaction-M0")],
        readout_products=[_product("nonlinear-readout-M1", correlation=2)],
        readouts=[object()],
        use_reduced_cg=False,
        atomic_numbers=np.array([1, 8]),
        node_embedding=SimpleNamespace(linear=SimpleNamespace(irreps_out=_Channels())),
    )


def test_single_layer_export_sources_m1_from_readout_product(monkeypatch):
    calls = []

    def transform(module, elements, layer, expanded_model, use_cueq_cg):
        calls.append((module.label, layer, elements, expanded_model, use_cueq_cg))
        return _stage(
            output_components=4 if layer == 0 else 1,
            weight=0.25 if layer == 0 else 1.25,
        )

    monkeypatch.setattr(
        "symmetrix.foundation_pipeline_export._symmetric_contraction", transform
    )
    model = _single_layer_model()

    result = _export_foundation_pipeline_impl(model, [1, 8], None)

    assert result is not None
    assert [call[:2] for call in calls] == [
        ("interaction-M0", 0),
        ("nonlinear-readout-M1", 1),
    ]
    assert result["stages"]["M1"]["weights"][0][0] == [1.25, 1.375]
    assert result["stages"]["M1"]["input_components"] == 4
    assert result["stages"]["M1"]["output_components"] == 1


def _extracted_single_layer_model(hidden_irreps):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("mace")
    from e3nn import o3
    from mace import modules
    from mace.modules.blocks import EquivariantProductBasisBlock, NonLinearReadoutBlock
    from symmetrix.extract_mace_data import _extract_single_head_data

    torch.manual_seed(17)
    model = modules.ScaleShiftMACE(
        r_max=4.0,
        num_bessel=3,
        num_polynomial_cutoff=5,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticInteractionBlock"
        ],
        num_interactions=1,
        num_elements=2,
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([-1.2, -2.3]),
        avg_num_neighbors=10.0,
        atomic_numbers=[1, 8],
        correlation=3,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
        readout_cls=NonLinearReadoutBlock,
        keep_last_layer_irreps=True,
    ).eval()
    model.readout_products = torch.nn.ModuleList(
        [
            EquivariantProductBasisBlock(
                model.products[0].linear.irreps_out,
                o3.Irreps("32x0e"),
                correlation=2,
                use_sc=False,
                num_elements=2,
            )
        ]
    )
    model.readout_reshapes = torch.nn.ModuleList([torch.nn.Identity()])
    model.readouts = torch.nn.ModuleList(
        [
            NonLinearReadoutBlock(
                model.products[0].linear.irreps_out,
                o3.Irreps("16x0e"),
                torch.nn.functional.silu,
                o3.Irreps("1x0e"),
                1,
            )
        ]
    )

    return _extract_single_head_data(model, species=[1, 8], num_spline_points=4)


@pytest.mark.parametrize(
    ("hidden_irreps", "components"),
    [("32x0e+32x1o", 4), ("32x0e+32x1o+32x2e", 9)],
)
def test_single_layer_extraction_emits_foundation_pipeline_before_return(
    hidden_irreps, components
):
    data = _extracted_single_layer_model(hidden_irreps)

    assert data["num_interactions"] == 1
    assert data["single_layer_readout"] is True
    assert (
        data["foundation_pipeline"]["stages"]["M0"]["output_components"] == components
    )
    assert data["foundation_pipeline"]["stages"]["M1"]["input_components"] == components
    assert data["foundation_pipeline"]["stages"]["M1"]["output_components"] == 1

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    validate_foundation_pipeline_model(data)

    import symmetrix
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
    from test_mh0_stage_registry import _policy

    registry = load_foundation_stage_registry(None)
    policy = _policy(data, registry, target="host", variants=HOST_STAGE_VARIANTS)
    policy["sequence_version"] = "angular-slabs-single-layer-v1"
    resolution = symmetrix._resolve_mh0_stage_set(data, policy)
    by_stage = {row["stage"]: row for row in resolution["stages"]}
    assert by_stage["m0_forward"]["topology"]["output_components"] == components
    assert by_stage["m0_reverse"]["topology"]["output_components"] == components


@pytest.mark.parametrize("hidden_l_max", [0, 1])
def test_single_layer_payload_rejects_m1_width_inconsistent_with_num_lm(hidden_l_max):
    num_lm = (hidden_l_max + 1) ** 2
    m0 = _stage(channels=1)
    m1 = _stage(input_components=3, output_components=1, weight=1.25, channels=1)
    m0["weights"] = m0["weights"][:1]
    m1["weights"] = m1["weights"][:1]
    for stage in (m0, m1):
        stage["fingerprint"] = _fingerprint(stage)
    payload = {
        "version": 1,
        "atomic_numbers": [1],
        "channels": 1,
        "correlation": 3,
        "stages": {"M0": m0, "M1": m1},
    }
    payload["fingerprint"] = _fingerprint(payload)
    model = {
        "atomic_numbers": [1],
        "num_interactions": 1,
        "single_layer_readout": True,
        "num_channels": 1,
        "L_max": hidden_l_max,
        "num_LM": num_lm,
        "M0_correlation": 3,
        "M0_weights": {"0": {str(output): {"0": [0.25]} for output in range(4)}},
        "M0_monomials": {str(output): [[output]] for output in range(4)},
        "M1_weights": {"0": {"0": [1.25, 0.0, 0.0]}},
        "M1_monomials": [[0], [1], [2]],
    }

    with pytest.raises(ValueError, match=rf"M1.input_components.*num_LM.*{num_lm}"):
        validate_foundation_pipeline(deepcopy(payload), model=model)


def _canonical_single_layer_model():
    from test_foundation_pipeline_stages import _compact_model, _expanded_m1

    model = deepcopy(_compact_model())
    model.update(
        {
            "num_interactions": 1,
            "single_layer_readout": True,
            "Phi1_l": [],
            "readout_2_hidden_size": 16,
        }
    )
    model["compact_radial"]["networks"].pop("R1")
    model["compact_radial"]["networks"]["R0"]["shape"] = [8, 64, 512]
    model["execution_contracts"].pop("R1", None)
    m1 = _stage(input_components=4, output_components=1, channels=128)
    m1["fingerprint"] = _fingerprint(m1)
    model["foundation_pipeline"]["stages"]["M1"] = m1
    model["foundation_pipeline"]["fingerprint"] = _fingerprint(
        {
            key: value
            for key, value in model["foundation_pipeline"].items()
            if key != "fingerprint"
        }
    )
    model["M1_monomials"], model["M1_weights"] = _expanded_m1(
        m1, species_count=2, channels=128
    )
    model.pop("num_LM", None)
    return model


def _executable_single_layer_model():
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model()
    canonical = _canonical_single_layer_model()
    model.update(
        num_interactions=1,
        single_layer_readout=True,
        readout_2_hidden_size=16,
    )
    for key in ("Phi1_l", "Phi1_l1", "Phi1_l2"):
        model[key] = []
    model["compact_radial"]["networks"].pop("R1", None)
    model["execution_contracts"].pop("R1", None)
    model["foundation_pipeline"]["stages"]["M1"] = deepcopy(
        canonical["foundation_pipeline"]["stages"]["M1"]
    )
    model["M1_monomials"] = canonical["M1_monomials"]
    model["M1_weights"] = canonical["M1_weights"]
    model["foundation_pipeline"]["fingerprint"] = _fingerprint(
        {
            key: value
            for key, value in model["foundation_pipeline"].items()
            if key != "fingerprint"
        }
    )
    model.pop("num_LM", None)
    return model


@pytest.mark.parametrize("bad_l_max", (True, "2", 2.0, None))
def test_single_layer_resolution_rejects_non_integer_hidden_l_max_by_name(
    bad_l_max,
):
    """Bool, string, float, and null L_max fail with the named admission
    error, never a raw nlohmann type_error from json::value."""

    import symmetrix
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
    from test_mh0_stage_registry import _policy

    model = _executable_single_layer_model()
    model["L_max"] = bad_l_max
    registry = load_foundation_stage_registry(None)
    policy = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
    policy["sequence_version"] = "angular-slabs-single-layer-v1"
    with pytest.raises(ValueError, match=r"L_max"):
        symmetrix._resolve_mh0_stage_set(model, policy)


def test_single_layer_payload_derives_num_lm_from_l_max():
    model = _canonical_single_layer_model()

    normalized = validate_foundation_pipeline(model["foundation_pipeline"], model=model)

    assert normalized["stages"]["M1"]["input_components"] == 4


def test_single_layer_stage_order_has_distinct_sequence_identity():
    from symmetrix import foundation_pipeline_stages as stages

    model = _canonical_single_layer_model()
    assert stages.foundation_stage_order(model) == (
        "r0_forward",
        "m0_forward",
        "readout",
        "m0_reverse",
        "r0_reverse",
    )
    assert stages.foundation_stage_sequence_version(model) == (
        "angular-slabs-single-layer-v1"
    )
    two_layer = {"num_interactions": 2, "single_layer_readout": False}
    assert stages.foundation_stage_order(two_layer) == stages.STAGE_ORDER
    assert stages.foundation_stage_sequence_version(two_layer) == "angular-slabs-v1"


def test_two_layer_native_stage_keys_match_the_recorded_literals():
    import symmetrix
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
    from test_foundation_pipeline_stages import _compact_model
    from test_mh0_stage_registry import _policy

    # The literals moved with the packet identity: staged/mh0-alchemical
    # (merged at 95782325) took the foundation ABI to 5 and re-rendered the
    # stage bodies, so the base-commit keys no longer resolve here.
    # Moved once by packet ABI 6 and the scalar-precision key fields: removing
    # the precision fields and reverting the ABI tag/version to /5:5 restores
    # each previously recorded literal (seat D1 audit, nine stages).
    # Moved again by the version-7 tile window: 163dcb46 (the window fields in
    # the packet header) and 6fa8df9f (the window-bounded stage bodies); the
    # pre-branch ABI-6 keys are seat T3's tip_keys.json record, and
    # reverting exactly the window bound expressions restores the 60ef2dcc
    # keys (seat T3b audit, 18/18 rows), so the move is explained end to end.
    # Moved once more by the tiled ladder's stream seat (L2, 18/18 rows
    # audited by reversal): the r0 bodies index the per-edge stream by the
    # tile-local edge, so only the two r0 keys move.
    # Moved once more by the two-layer plan's L4 (15f69fcc): the second
    # interaction indexes its row slabs by the tile-local row, the r1 access
    # lists already named the window fields, and the rendered source is a key
    # input, so the two r1 keys move and the other seven stand (audited by
    # reversal: the two moved rows' sources reverse to 15f69fcc's text).
    # Moved once more by the ABI 8 slab origin (seat R1, all nine rows): the
    # packet gained slab_row_begin/slab_rows/slab_edge_begin, every stage
    # access list names them, the registry tag moved to /8, and every body
    # localizes rows by the slab origin, so every key moves (audited: the
    # base 00ab59e4 renderer reproduces the previous nine literals —
    # $TWOL/logs/r1-old-attest.log, 272 passed — and reverting the nine
    # bodies' slab expressions reproduces each previous key input).
    # Moved once more by the commit-2 slab-edge origin (seat R1b): the r0/r1
    # bodies localize the per-edge stream by packet.slab_edge_begin, so the
    # two r0 and two r1 keys move and the other five stand; audited by the
    # oracle reversal over the same renders ($TWOL/scratch/r1/audit.py) and
    # the old side's green run on the pre-edit install
    # ($TWOL/logs/r1b-old-attest.log).
    # Pinned to the portable host-isa-x86-64-v3 host policy (C1): previously
    # _policy() resolved the machine-local -march=native host_policy
    # (nonportable, embedding local CPU identity), so the recorded literals
    # matched only the authoring CPU and failed on every other CPU (e.g. AMD
    # Strix Halo / gfx1151 host). With a fixed portable host_policy, all nine
    # keys are bit-identical across hosts and independent of ambient
    # SYMMETRIX_JIT_HOST_* environment variables.
    # Moved r1_forward and r1_reverse only when r1-staged-kernel-latency
    # (0b0c6648) transposed the R1 spline coefficient table to [interval][output][4]
    # in jit_stage_render_r1.cpp; the other seven keys stand unchanged.
    # Moved r0_forward, m0_forward, r1_forward, m1_reverse and m0_reverse
    # when staged/host-optimization was merged onto 4e681655 (hoisted Phi0
    # offset in host r0_forward, value-only cubic in host r1_forward/eb_tiled
    # on the transposed cc layout, vectorized baseline m0_forward/m0_reverse/
    # m1_reverse channel loops); the other four keys stand unchanged.
    # ABI 8 updates all nine keys. The host R1 reverse also reuses worker
    # scratch and computes weighted harmonics once per edge.
    expected = {
        "r0_forward": "b5a73ef4aa21520d260796b50c739e1800a499efd14fab97c2926fb09fe0fbec",
        "m0_forward": "c14ec3509bc4d6cdb9880d019eb14b8f8ca1db8320c9e822ce6cb8139adbcec6",
        "r1_forward": "e3ee1b4e4ce81159290e5a703c496db80f467f5991f79ebbf7d2e8567f724060",
        "m1_forward": "4522e012d99f48b6f99728f860672757684194d8ad52efc76089446b6e2310d6",
        "readout": "9e0191685d34a3800370dd12d4a7ad891c43f821b3d8294d50ad657bb36c2ebe",
        "m1_reverse": "a84ddeb410d6a4e6325532a9814076cb1432861412cc4265be8f814e1f683745",
        "r1_reverse": "e6d08b82fdd50bde880559dbdda9cbd7c265f9ce74118fb94645bd8fb49606d7",
        "m0_reverse": "31ba70487e3a4c3127b9f0ccc0b3b9a3f4d1b870bac5f578ed3b90c5346ac028",
        "r0_reverse": "95dd19463144658b061caff621ed298fb2233fb8602973aadc45fa092c09e9b5",
    }
    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    policy = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
    policy["host_policy"] = {
        "schema": "symmetrix.jit.host-policy/2",
        "requested": "x86-64-v3",
        "selected": "target:x86-64-v3",
        "effective_target": "host-isa-x86-64-v3",
        "flags": ["-ffast-math", "-march=x86-64-v3"],
    }
    policy["cxx_flags"] = ["-ffast-math", "-march=x86-64-v3", "-fopenmp"]

    resolution = symmetrix._resolve_mh0_stage_set(model, policy)

    assert policy["jit_generation_version"] == 20
    assert resolution["sequence_version"] == "angular-slabs-v1"
    assert resolution["layout"] == "angular-slabs-v1"
    assert {row["stage"]: row["stage_key"] for row in resolution["stages"]} == expected


def test_native_single_layer_resolution_uses_five_stable_launch_ids():
    import symmetrix
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
    from test_mh0_stage_registry import _policy

    model = _canonical_single_layer_model()
    registry = load_foundation_stage_registry(None)
    policy = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
    policy["sequence_version"] = "angular-slabs-single-layer-v1"

    resolution = symmetrix._resolve_mh0_stage_set(model, policy)

    assert resolution["sequence_version"] == "angular-slabs-single-layer-v1"
    assert resolution["layout"] == "angular-slabs-single-layer-v1"
    assert resolution["render_count"] == 5
    assert [row["stage"] for row in resolution["stages"]] == [
        "r0_forward",
        "m0_forward",
        "readout",
        "m0_reverse",
        "r0_reverse",
    ]
    assert [row["launch_id"] for row in resolution["stages"]] == [0, 1, 4, 7, 8]
    assert all(row["layout"] == "angular-slabs-v1" for row in resolution["stages"])


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda model: model.update(model_type="MACEField"), "model family"),
        (
            lambda model: model.update(single_layer_readout=False),
            "single_layer_readout",
        ),
        (lambda model: model.update(Phi1_l=[0]), "Phi1_l"),
        (lambda model: model.update(l_max=4), "l_max"),
        (lambda model: model.update(L_max=3), "L_max"),
        (lambda model: model.update(L_max=2), r"num_LM.*9"),
        (
            lambda model: model["compact_radial"]["networks"].__setitem__(
                "R1", model["compact_radial"]["networks"]["R0"]
            ),
            "R1",
        ),
        (
            lambda model: model["compact_radial"]["networks"]["R0"].update(
                postprocess=True
            ),
            "R0 postprocessing",
        ),
        (lambda model: model.update(readout_2_hidden_size=257), "1\\.\\.256"),
        (lambda model: model.update(has_field_coupling=True), "MACEField"),
        (
            lambda model: model.update(first_interaction_residual=True),
            "first-layer residual",
        ),
        (lambda model: model.update(h1_affine_mode="pre_linear_up"), "pre_linear_up"),
    ],
)
def test_single_layer_refusals_happen_before_native_resolution_or_output(
    monkeypatch, tmp_path, mutation, message
):
    import symmetrix
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_pipeline_module,
    )

    model = _canonical_single_layer_model()
    mutation(model)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("native resolution or compilation must not run")

    monkeypatch.setattr(symmetrix, "_resolve_mh0_stage_set", forbidden)
    monkeypatch.setattr(symmetrix, "_resolve_stage_set", forbidden)
    cache_root = tmp_path / "cache"

    with pytest.raises(ValueError, match=message):
        prepare_foundation_pipeline_module(
            object(), model, cache_root=cache_root, target="host"
        )

    assert calls == []
    assert not cache_root.exists()


def test_standalone_single_layer_refusal_precedes_output_and_cache_roots(tmp_path):
    import json
    from pathlib import Path
    from symmetrix import foundation_pipeline_artifact

    from test_cpp_stage_prepare import _stage_prepare_executable

    executable = _stage_prepare_executable()
    if executable is None:
        pytest.skip("native stage prepare executable is unavailable")
    model = _canonical_single_layer_model()
    model["compact_radial"]["networks"]["R1"] = deepcopy(
        model["compact_radial"]["networks"]["R0"]
    )
    model_path = tmp_path / "single-layer.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    package = tmp_path / "package"
    cache = tmp_path / "cache"
    completed = subprocess.run(
        [
            str(executable),
            str(model_path),
            "--abi-header",
            str(
                Path(foundation_pipeline_artifact.__file__).with_name(
                    "foundation_pipeline_abi.h"
                )
            ),
            "--pipeline",
            "mh0",
            "--target",
            "host",
            "--precision",
            "float32",
            "--output-root",
            str(package),
            "--cache-root",
            str(cache),
            "--stage-jobs",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        check=False,
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    result = json.loads(completed.stdout)
    assert result["status"] == "rejected"
    assert "R1 network" in result["reason"]
    assert not package.exists()
    assert not cache.exists()


@pytest.mark.parametrize(
    ("target", "variant"),
    [("host", "baseline"), ("sm_120", "warp_float")],
)
def test_single_layer_readout_fuses_m1_and_owns_h1_adjoint(target, variant):
    from symmetrix.foundation_pipeline_stages import render_foundation_pipeline_stage

    source = render_foundation_pipeline_stage(
        _canonical_single_layer_model(),
        "readout",
        variant=variant,
        artifact_id=f"readout:{variant}",
        stage_fingerprint="single-layer-readout",
        target=target,
    )

    assert "packet.m1_weights" in source
    assert "packet.h1[" in source
    assert "packet.h1_adj[" in source
    assert "packet.m1[" not in source
    assert "packet.m1_adj" not in source
    assert "packet.inverse_density1" not in source


# Re-recorded once for the version-7 tile window: 163dcb46 (the window fields
# in the packet header) and 6fa8df9f (the window-bounded row loop) moved the
# module; the pre-branch digests are proven by reconstruction (spelled ABI-6
# header, reverted descriptor tag and window bounds hash to each previous pin
# byte-for-byte; seat T3d audit).
# Re-recorded once more for the ABI 8 slab origin (seat R1): the spelled
# packet header gained the three slab fields and the readout row terms
# localize by packet.slab_row_begin; the previous four pins are attested by
# the base 00ab59e4 renderer's own green run ($TWOL/logs/r1-old-attest.log,
# 272 passed) and this tree's renders by the re-recorded run.
@pytest.mark.parametrize(
    ("target", "variant", "digest"),
    [
        (
            "host",
            "baseline",
            "8779cda460da60a1a171a4a5c565f1846888d121878e94a5eafec6cad617b0e0",
        ),
        (
            "sm_120",
            "baseline",
            "1163dc46bab0285d690d9f8bab25028809b67167312f3c5068fbef349d818b27",
        ),
        (
            "sm_120",
            "warp_float",
            "1bd7ef4f7e91a2222a0181d620b52d44d48e4e39e466480ec139ad62cd3d30a5",
        ),
        (
            "sm_120",
            "warp_double",
            "2f73fc25419e3040a5cfef4b0becbc1f4af3d343c175641e0ba3290c6d7981f1",
        ),
    ],
)
def test_two_layer_readout_renderer_digest_is_unchanged(target, variant, digest):
    from test_foundation_pipeline_stages import _compact_model
    from symmetrix.foundation_pipeline_stages import render_foundation_pipeline_stage

    source = render_foundation_pipeline_stage(
        _compact_model(),
        "readout",
        variant=variant,
        artifact_id=f"readout:{variant}",
        stage_fingerprint="digest-control",
        target=target,
    )
    assert hashlib.sha256(source.encode()).hexdigest() == digest
